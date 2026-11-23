"""Bayesian checks of the selection model (selection.py) for a few fit rounds, used by notebooks/selection_checks.ipynb.

For each position and fit round r (the fit on the rounds before r, scored on round r, as in selection.py), with the
features the production pipeline chose for that round, the final model is refitted under several VARIANTS and kept with
its full trace, its pointwise log-likelihood (one observation per training round) and its log prior:

  1. inference: R-hat, bulk and tail ESS (intercept and beta), divergences, E-BFMI, rank plots; simulation-based
     calibration (sbc) for one position and round
  2. model checking: prior predictive and posterior predictive checks of round statistics, leave-future-out PIT of
     each player's pick count
  3. prediction: exact leave-future-out ELPD of round r's counts (log of the posterior mean of the round's
     probability), compared between variants; in-sample PSIS-LOO over the training rounds for reference
  4. sensitivity: the production priors against the tighter base priors, power-scaling (az.psens), and two other
     likelihoods (per-player overdispersion, none)

The base variant uses tighter priors than selection.py (the first run of these checks found the production priors
implausibly wide a priori, with equal predictive performance), and the rounds start at 6: at fit round 5 there is a
single training round and no feature survives the HDI pruning.

Usage (from src/):
  python selection_checks.py                                                  # rounds 6-10, every variant (resumable)
  python selection_checks.py --rounds 11-15 --variants base production multinomial
  python selection_checks.py --rounds 11-15 --sbc GK 15 400 --sbc DEF 15 200      # further SBCs, stored in that cache
"""

import os
from contextlib import contextmanager

import joblib
import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp
from scipy.stats import chisquare

import config
import selection as sel

ROUNDS = list(range(6, 11))  # fit rounds: the fit on the rounds before r (at least 2), scored on round r
SEED = sel.SEED
N_PRED = 1000  # posterior predictive draws for round r
# ELPD of a new round under the player-effect model integrates over fresh player effects u: averaged over
# ELPD_DRAWS posterior draws x ELPD_U draws of u (a single draw of u per posterior draw underestimates it)
ELPD_DRAWS, ELPD_U = 1000, 50

# beta_sd, intercept_sd: prior sds; likelihood: "dirmult" (selection.py), "dirmult_player" (a player-round effect,
# alpha_jt = exp(b0 + x_jt' beta + u_jt), u_jt ~ N(0, sigma_player), sigma_player ~ N+(0, player_sd): each player's
# share varies from round to round beyond what the shared concentration allows), "multinomial" (no overdispersion: every
# manager picks from the expected shares; a lower bound)
VARIANTS = {
    "base": {"beta_sd": 0.5, "intercept_sd": 1.0, "likelihood": "dirmult"},
    "production": {"beta_sd": 1.0, "intercept_sd": 2.0, "likelihood": "dirmult"},  # selection.py's priors
    "player_effect": {"beta_sd": 0.5, "intercept_sd": 1.0, "likelihood": "dirmult_player", "player_sd": 0.5,
                      "target_accept": 0.97},  # 0.9 left divergences
    "multinomial": {"beta_sd": 0.5, "intercept_sd": 1.0, "likelihood": "multinomial"},
}
DIRMULT_PRIORS = ["base", "production"]  # prior predictive checks


# ---------------------------------------------------------------------------- design and model
def design(data, pos, fit_round, feats):
    """Training rounds (before fit_round, with picks) and the target round, standardized with the training rows."""
    train = data[(data["position"] == pos) & (data["round"] < fit_round) & data["has_picks"]]
    test = data[(data["position"] == pos) & (data["round"] == fit_round)]
    X, mean, std = sel.standardize(train, feats)
    return {
        "pos": pos, "round": fit_round, "feats": feats, "X": X, "counts": train["fg_picks"].to_numpy(float),
        "round_idx": pd.factorize(train["round"])[0], "train_rounds": np.sort(train["round"].unique()),
        "X_test": (test[feats].to_numpy(float) - mean) / std, "c_test": test["fg_picks"].to_numpy(float),
        "names_test": test["name"].to_numpy(),
    }


def build_model(X, counts, round_idx, beta_sd, intercept_sd, likelihood, player_sd=0.5):
    """The selection model with these priors and likelihood; the counts are pm.Data so sbc can swap them."""
    import pymc as pm
    import pytensor.tensor as pt

    n_rounds = int(round_idx.max()) + 1
    n_t = np.bincount(round_idx, weights=counts, minlength=n_rounds)
    with pm.Model() as model:
        c = pm.Data("counts", counts)
        n = pm.Data("n_t", n_t)
        intercept = pm.Normal("intercept", 0.0, intercept_sd)
        beta = pm.Normal("beta", 0.0, beta_sd, shape=X.shape[1])
        eta = intercept + pt.dot(X, beta)
        if likelihood in ("dirmult_player", "multinomial_player"):  # non-centred: u = sigma * z
            sigma_player = pm.HalfNormal("sigma_player", player_sd)
            z_player = pm.Normal("z_player", 0.0, 1.0, shape=len(counts))
            eta = eta + sigma_player * z_player
        alpha = pt.exp(pt.clip(eta, -20, 20))
        A = pt.inc_subtensor(pt.zeros(n_rounds)[round_idx], alpha)
        if likelihood in ("multinomial", "multinomial_player"):
            pm.Potential("loglik", pt.sum(c * (pt.log(alpha) - pt.log(A)[round_idx])))
        else:
            pm.Potential("loglik", pt.sum(pt.gammaln(A) - pt.gammaln(n + A)) + pt.sum(pt.gammaln(c + alpha) - pt.gammaln(alpha)))
    return model


# ---------------------------------------------------------------------------- log densities from posterior draws
def _flat(idata, name):
    v = idata.posterior[name].values
    return v.reshape(v.shape[0] * v.shape[1], *v.shape[2:])


def round_logpmf(c, alpha, likelihood):
    """log p(c | alpha) of one round's counts for each row of alpha (draws x players), multinomial coefficient
    included so that the likelihoods are comparable."""
    n = c.sum()
    const = gammaln(n + 1) - gammaln(c + 1).sum()
    A = alpha.sum(axis=1)
    if likelihood in ("multinomial", "multinomial_player"):
        return const + (c * (np.log(alpha) - np.log(A)[:, None])).sum(axis=1)
    return const + gammaln(A) - gammaln(n + A) + (gammaln(c + alpha) - gammaln(alpha)).sum(axis=1)


def _eta(d, idata, X, train=False, rng=None):
    """alpha (draws x rows) for the training rows (train=True: with their posterior player effects) or the rows of a
    new round (player effects drawn fresh, u ~ N(0, sigma_player), in the player-effect model)."""
    eta = _flat(idata, "intercept")[:, None] + _flat(idata, "beta") @ X.T
    if "sigma_player" in idata.posterior:
        sigma = _flat(idata, "sigma_player")[:, None]
        z = _flat(idata, "z_player") if train else rng.standard_normal(eta.shape)
        eta = eta + sigma * z
    return np.exp(np.clip(eta, -20, 20))


def add_log_densities(idata, d, v):
    """log_likelihood (one value per training round) and log_prior groups, for LOO and az.psens."""
    alpha = _eta(d, idata, d["X"], train=True)
    S = alpha.shape[0]
    ll = np.stack([round_logpmf(d["counts"][d["round_idx"] == t], alpha[:, d["round_idx"] == t], v["likelihood"])
                   for t in range(d["round_idx"].max() + 1)], axis=1)
    b0, b = _flat(idata, "intercept"), _flat(idata, "beta")
    lp = (-0.5 * (b0 / v["intercept_sd"]) ** 2 - 0.5 * ((b / v["beta_sd"]) ** 2).sum(axis=1)
          - np.log(v["intercept_sd"]) - b.shape[1] * np.log(v["beta_sd"]))
    if "sigma_player" in idata.posterior:
        s, z = _flat(idata, "sigma_player"), _flat(idata, "z_player")
        lp = lp - 0.5 * (s / v["player_sd"]) ** 2 - 0.5 * (z ** 2).sum(axis=1)
    shape = idata.posterior["intercept"].shape  # (chain, draw)
    idata.add_groups({"log_likelihood": {"counts": ll.reshape(*shape, -1)}, "log_prior": {"lp": lp.reshape(shape)}},
                     dims={"counts": ["train_round"]}, coords={"train_round": d["train_rounds"]})
    assert ll.shape[0] == S
    return idata


# ---------------------------------------------------------------------------- one fit and its checks on round r
def fit(d, variant, draws=1000, tune=1000, chains=4):
    import pymc as pm

    v = VARIANTS[variant]
    with build_model(d["X"], d["counts"], d["round_idx"], **{k: x for k, x in v.items() if k != "target_accept"}):
        idata = pm.sample(draws, tune=tune, chains=chains, cores=chains, target_accept=v.get("target_accept", 0.9),
                          random_seed=SEED, progressbar=False)
    idata = add_log_densities(idata, d, v)
    if "z_player" in idata.posterior:  # one per player-round: only needed for the log-likelihood above (keeps the cache small)
        idata.posterior = idata.posterior.drop_vars("z_player")
    return idata


def round_r_checks(d, idata, variant, seed=SEED):
    """Leave-future-out on round r: ELPD, per-player PIT and the round statistics' posterior predictive p-values."""
    rng = np.random.default_rng(seed)
    v = VARIANTS[variant]
    c = d["c_test"]
    alpha = _eta(d, idata, d["X_test"], rng=rng)
    lp = round_logpmf(c, alpha, v["likelihood"])
    elpd = elpd_single_u = logsumexp(lp) - np.log(len(lp))
    if "sigma_player" in idata.posterior:  # integrate over the new round's player effects
        idx = rng.choice(len(alpha), size=min(ELPD_DRAWS, len(alpha)), replace=False)
        eta0 = (_flat(idata, "intercept")[idx, None] + _flat(idata, "beta")[idx] @ d["X_test"].T)
        sigma = _flat(idata, "sigma_player")[idx, None]
        lps = [round_logpmf(c, np.exp(np.clip(eta0 + sigma * rng.standard_normal(eta0.shape), -20, 20)), v["likelihood"])
               for _ in range(ELPD_U)]
        lps = np.concatenate(lps)
        elpd = logsumexp(lps) - np.log(len(lps))
    # posterior predictive draws of round r's counts
    a = alpha[rng.integers(len(alpha), size=N_PRED)]
    if v["likelihood"] in ("multinomial", "multinomial_player"):
        p = a / a.sum(axis=1, keepdims=True)
    else:
        g = rng.gamma(a)
        p = np.where(g.sum(axis=1, keepdims=True) > 0, g, a)
        p = p / p.sum(axis=1, keepdims=True)
    sims = rng.multinomial(int(c.sum()), p)
    pit = (sims < c).mean(axis=0) + rng.uniform(size=len(c)) * (sims == c).mean(axis=0)
    expected = (alpha / alpha.sum(axis=1, keepdims=True)).mean(axis=0)
    observed = sel.round_stats(c)
    rep = pd.DataFrame([sel.round_stats(s) for s in sims])
    ppc = {f"p_{k}": (rep[k] >= obs).mean() for k, obs in observed.items()} | \
          {f"obs_{k}": obs for k, obs in observed.items()} | {f"rep_{k}": rep[k].median() for k in observed}
    players = pd.DataFrame({"name": d["names_test"], "picks": c, "actual": c / c.sum(), "expected": expected,
                            "lo90": np.quantile(sims, 0.05, axis=0) / c.sum(), "hi90": np.quantile(sims, 0.95, axis=0) / c.sum(),
                            "pit": pit})
    return {"elpd": elpd, "elpd_single_u": elpd_single_u, "ppc": ppc, "players": players}


def diagnostics(idata):
    import arviz as az

    names = [n for n in ["intercept", "beta", "sigma_player"] if n in idata.posterior]
    s = az.summary(idata, var_names=names)
    return {"max_r_hat": s["r_hat"].max(), "min_ess_bulk": s["ess_bulk"].min(), "min_ess_tail": s["ess_tail"].min(),
            "divergences": int(idata.sample_stats["diverging"].sum()), "min_bfmi": float(np.min(az.bfmi(idata)))}


# ---------------------------------------------------------------------------- prior predictive and SBC
def prior_predictive(d, variant="base", draws=1000, seed=SEED):
    """Round statistics of rounds simulated from the priors alone, on the last training round's players and picks."""
    rng = np.random.default_rng(seed)
    v = VARIANTS[variant]
    last = d["round_idx"] == d["round_idx"].max()
    X, n = d["X"][last], int(d["counts"][last].sum())
    rows = []
    for _ in range(draws):
        eta = rng.normal(0, v["intercept_sd"]) + X @ rng.normal(0, v["beta_sd"], X.shape[1])
        a = np.exp(np.clip(eta, -20, 20))
        g = rng.gamma(a)
        p = g / g.sum() if g.sum() > 0 else a / a.sum()
        rows.append(sel.round_stats(rng.multinomial(n, p)) | {"log10_A": np.log10(a.sum())})
    return pd.DataFrame(rows)


def observed_round_stats(d):
    return pd.DataFrame([sel.round_stats(d["counts"][d["round_idx"] == t].astype(int))
                         for t in range(d["round_idx"].max() + 1)], index=d["train_rounds"])


def sbc(d, n_sims=100, draws=500, tune=500, thin=10, seed=SEED, verbose=True):
    """Simulation-based calibration of the base model on this design: draw the parameters from the prior, simulate
    every training round's counts (same players and pick totals), fit, and rank each true value among the thinned
    posterior draws. Calibrated: ranks uniform on 0..draws*2/thin."""
    import pymc as pm

    rng = np.random.default_rng(seed)
    v = VARIANTS["base"]
    model = build_model(d["X"], d["counts"], d["round_idx"], **v)
    n_t = np.bincount(d["round_idx"], weights=d["counts"]).astype(int)
    rows = []
    for k in range(n_sims):
        b0, b = rng.normal(0, v["intercept_sd"]), rng.normal(0, v["beta_sd"], d["X"].shape[1])
        a = np.exp(np.clip(b0 + d["X"] @ b, -20, 20))
        sim = np.zeros(len(a))
        for t, n in enumerate(n_t):
            idx = d["round_idx"] == t
            g = rng.gamma(a[idx])
            p = g / g.sum() if g.sum() > 0 else a[idx] / a[idx].sum()
            sim[idx] = rng.multinomial(n, p)
        with model:
            pm.set_data({"counts": sim})
            idata = pm.sample(draws, tune=tune, chains=2, cores=1, target_accept=0.9, random_seed=seed + k,
                              progressbar=False, compute_convergence_checks=False)
        post_b0 = _flat(idata, "intercept")[::thin]
        post_b = _flat(idata, "beta")[::thin]
        row = {"sim": k, "divergences": int(idata.sample_stats["diverging"].sum()), "true_intercept": b0,
               "rank_intercept": int((post_b0 < b0).sum())}
        for j, f in enumerate(d["feats"]):
            row[f"rank_{f}"] = int((post_b[:, j] < b[j]).sum())
        rows.append(row)
        if verbose and (k + 1) % 10 == 0:
            print(f"  SBC {k + 1}/{n_sims}", flush=True)
    return pd.DataFrame(rows), len(post_b0)


def sbc_uniformity(ranks, n_draws, bins=10):
    """Chi-square test of uniform ranks per parameter (p < 0.01: miscalibrated)."""
    out = {}
    for col in [c for c in ranks if c.startswith("rank_")]:
        counts = np.histogram(ranks[col], bins=bins, range=(0, n_draws + 1))[0]
        out[col.removeprefix("rank_")] = {"chi2_p": chisquare(counts).pvalue, "min_bin": counts.min(), "max_bin": counts.max()}
    return pd.DataFrame(out).T


# ---------------------------------------------------------------------------- everything, cached
def cache_path(season="23-24", rounds=ROUNDS):
    return f"{config.paths(season).selection_dir}/checks_gw{rounds[0]}-{rounds[-1]}.joblib"


def missing(cache, rounds=ROUNDS, variants=None):
    """What run() has not computed yet (variants: the ones the cache was made for, default all)."""
    variants = variants or cache.get("variants", list(VARIANTS))
    out = [f"{v} {p} GW{r}" for v in variants for p in sel.POSITIONS for r in rounds if (v, p, r) not in cache["fits"]]
    return out + [k for k in ["prior_predictive", "sbc"] if k not in cache]


def _cli(rounds):
    return f"`cd src && python selection_checks.py --rounds {rounds[0]}-{rounds[-1]}`"


def load(season="23-24", rounds=ROUNDS):
    """The cached checks for these fit rounds and the data, without computing anything (safe while run() is working:
    saves are atomic). Raises if anything is missing."""
    rounds = list(rounds)
    path = cache_path(season, rounds)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist: run {_cli(rounds)} first")
    cache = joblib.load(path)
    todo = missing(cache, rounds)
    if todo:
        running = " (selection_checks.py is running now)" if os.path.exists(path + ".lock") else ""
        raise RuntimeError(f"{len(todo)} items not computed yet{running}, e.g. {todo[:3]}; finish them with {_cli(rounds)}")
    return cache, sel.load_data(season)[0]


@contextmanager
def _locked(path):
    """One writer per cache: a .lock file next to it (delete it if a run was killed)."""
    lock = path + ".lock"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"another run holds {lock}; wait for it, or delete the file if that run was killed") from None
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        yield
    finally:
        os.remove(lock)


def _save(cache, path):  # atomic: a reader never sees a half-written file
    joblib.dump(cache, path + ".tmp")
    os.replace(path + ".tmp", path)


def run_sbc(pos, fit_round, n_sims, season="23-24", rounds=ROUNDS, chunk=25, verbose=True):
    """A further SBC of the base model on one design, stored in the cache of `rounds` as sbc_extra[(pos, fit_round)];
    saved every `chunk` simulations (each chunk with its own seed, so a resumed run continues with new simulations)."""
    rounds = list(rounds)
    path = cache_path(season, rounds)
    with _locked(path):
        cache = joblib.load(path)
        data, _ = sel.load_data(season)
        if (pos, fit_round) not in cache["features"]:
            raise KeyError(f"no features for {pos} fit round {fit_round} in {path}")
        d = design(data, pos, fit_round, cache["features"][pos, fit_round])
        extra = cache.setdefault("sbc_extra", {})
        entry = extra.setdefault((pos, fit_round), {"ranks": pd.DataFrame(), "n_draws": None})
        while len(entry["ranks"]) < n_sims:
            k = len(entry["ranks"]) // chunk
            ranks, n_draws = sbc(d, n_sims=min(chunk, n_sims - len(entry["ranks"])), seed=SEED + 10_000 * (k + 1),
                                 verbose=False)
            ranks["sim"] += len(entry["ranks"])
            entry["ranks"] = pd.concat([entry["ranks"], ranks], ignore_index=True)
            entry["n_draws"] = n_draws
            _save(cache, path)
            if verbose:
                print(f"SBC {pos} fit round {fit_round}: {len(entry['ranks'])}/{n_sims}", flush=True)
    return entry


def sbc_summary(ranks, n_draws):
    """Per parameter: mean rank (0.5 unbiased), share in the outer 20% (0.2; more: posterior too narrow, less: too
    wide), KS and chi-square p-values of uniformity."""
    from scipy.stats import kstest
    out = {}
    for col in [c for c in ranks if c.startswith("rank_")]:
        x = ranks[col].to_numpy() / n_draws
        counts = np.histogram(ranks[col], bins=10, range=(0, n_draws + 1))[0]
        out[col.removeprefix("rank_")] = {"mean_rank": x.mean(), "outer_20pct": ((x < .1) | (x > .9)).mean(),
                                          "ks_p": kstest(x, "uniform").pvalue, "chi2_p": chisquare(counts).pvalue}
    return pd.DataFrame(out).T


def run(season="23-24", rounds=ROUNDS, variants=None, sbc_pos="GK", sbc_round=None, n_sbc=100, verbose=True):
    """Every variant's fit for every position and fit round, its diagnostics and round-r checks, the prior predictive
    draws (last round) and the SBC (sbc_pos, default the last round); cached after every fit (resumable). One run at a
    time per cache (a .lock file next to it; delete it if a run was killed)."""
    rounds, variants = list(rounds), list(variants or VARIANTS)
    path = cache_path(season, rounds)
    with _locked(path):
        return _run(season, path, rounds, variants, sbc_pos, sbc_round or rounds[-1], n_sbc, verbose)


def _run(season, path, rounds, variants, sbc_pos, sbc_round, n_sbc, verbose):
    cache = joblib.load(path) if os.path.exists(path) else {"fits": {}, "features": {}}
    cache["variants"] = sorted(set(cache.get("variants", [])) | set(variants), key=list(VARIANTS).index)
    data, _ = sel.load_data(season)
    prod = joblib.load(f"{config.paths(season).selection_dir}/league_models.pkl")

    def save():
        _save(cache, path)

    for pos in sel.POSITIONS:
        for r in rounds:
            if (pos, r) not in cache["features"]:  # the production pipeline's features for this round
                cache["features"][pos, r] = (prod[pos][r]["feats"] if r in prod.get(pos, {})
                                             else sel.fit_position(data, pos, r, verbose=False)["feats"])
                save()
            d = design(data, pos, r, cache["features"][pos, r])
            for variant in variants:
                if (variant, pos, r) in cache["fits"]:
                    continue
                idata = fit(d, variant)
                cache["fits"][variant, pos, r] = {"idata": idata, "diagnostics": diagnostics(idata),
                                                  **round_r_checks(d, idata, variant)}
                save()
                if verbose:
                    print(f"{variant:20s} {pos} GW{r}: elpd {cache['fits'][variant, pos, r]['elpd']:.1f}", flush=True)
    if "prior_predictive" not in cache:
        cache["prior_predictive"] = {(pos, r): {variant: prior_predictive(design(data, pos, r, cache["features"][pos, r]), variant)
                                                for variant in DIRMULT_PRIORS}
                                     for pos in sel.POSITIONS for r in [rounds[-1]]}
        save()
    if "sbc" not in cache:
        d = design(data, sbc_pos, sbc_round, cache["features"][sbc_pos, sbc_round])
        ranks, n_draws = sbc(d, n_sims=n_sbc, verbose=verbose)
        cache["sbc"] = {"pos": sbc_pos, "round": sbc_round, "ranks": ranks, "n_draws": n_draws}
        save()
    return cache, data


def designs(cache, data):
    return {(pos, r): design(data, pos, r, f) for (pos, r), f in cache["features"].items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", default=f"{ROUNDS[0]}-{ROUNDS[-1]}", help="fit rounds, e.g. 11-15")
    parser.add_argument("--variants", nargs="*", choices=list(VARIANTS), help="default: every variant")
    parser.add_argument("--sbc", nargs=3, action="append", metavar=("POS", "ROUND", "N"),
                        help="only a further SBC of the base model, e.g. --sbc GK 15 400 (repeatable)")
    args = parser.parse_args()
    lo, _, hi = args.rounds.partition("-")
    rounds = list(range(int(lo), int(hi or lo) + 1))
    if args.sbc:
        for pos, r, n in args.sbc:
            run_sbc(pos, int(r), int(n), rounds=rounds)
    else:
        run(rounds=rounds, variants=args.variants)
    print(f"Wrote {cache_path(rounds=rounds)}")
