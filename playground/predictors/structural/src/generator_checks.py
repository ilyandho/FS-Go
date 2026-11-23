"""Checks of the MVT's team generator (the simulated field W_o, mvt.simulate_field) against the real FantasyGo field.

The generator stands in for the field the MVT has to beat: the MVT team is chosen to maximize Prob{w'delta > G}, where
G is the top-(1 - r_pct) score of the field, and the optimizer only sees the field through G's distribution and
cov(delta, G). Per gameweek, n_fields simulated fields of each variant are compared with the real contest entries of
that gameweek (which the generator never sees) on:

  1. the pieces of a team
     picks        each player's pick share against its spread over the simulated fields: rank correlation, 90%
                  coverage and PIT, overall and for the popular players
     spread       top-5 share and effective number of players (exp entropy of the pick shares) per position, and the
                  expected overlap of two teams (players in common)
     structure    formations (total variation distance from the real ones), cost, club stacks (teams with 3 players of
                  one club, GK-DEF and MID-FWD teammate pairs), captains (the team's best-predicted player? the most
                  popular captain's share)
  2. what the MVT uses
     cut          the field's top-(1 - r_pct) score on the actual points: is the real cut inside the simulated ones
                  (PIT over the fields)?
     G, cov       with one set of Monte Carlo draws of delta (as in mvt.run_gameweek), G's mean and sd and cov(delta, G)
                  of each field against the real field's: correlation and relative error of cov over the shortlist
  3. ablations   variants that switch off one piece of the generator (VARIANTS), and the previous gameweek's real
                  teams (the "previous" field, field="previous" in mvt.py)
  4. oracle      the MVT solved with the real field of the gameweek itself, against the simulated and previous fields:
                  lambda*, the team, the predicted Prob(beat) and the actual points and rank (run_oracle)

Caches in paths(season).mvt_dir: generator_checks_gw{a}-{b}.joblib (checks 1-3, one entry per gameweek) and
generator_oracle.joblib (check 4, one entry per gameweek and field). Both are saved after every gameweek (atomic, one
writer per cache through a .lock file), so a run resumes where it stopped; load() reads them without writing.

Usage (from src/):
  python generator_checks.py --gws 6-15            # checks 1-3
  python generator_checks.py --gws 6-15 --oracle   # check 4
"""

import argparse
import copy
import os
from contextlib import contextmanager
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
import mvt

GWS = list(range(6, 16))
N_FIELDS = 20  # simulated fields per variant and gameweek
POPULAR = 0.10  # pick share above which a player counts as popular
# variant: (Settings overrides, Inputs change). "default" is the MVT's generator.
VARIANTS = {
    "default": ({}, None),
    "no_tilt": ({"play_tilt": False}, None),  # the selection model's alphas without the p_play tilt (mvt.fit_play_tilt)
    "per_team_p": ({"shared_p": False}, None),  # one selection vector per team instead of one for the field
    "no_kappa": ({}, "no_kappa"),  # the selection model's alphas without the sharpening power kappa
    "no_stack": ({"q_stack": 0.0}, None),  # no teammate stacks
    "no_budget_lb": ({"budget_lb_quantile": 0.0}, None),  # bound = the cheapest earlier real team, about no bound
}
SEED = 2024


# ---------------------------------------------------------------------------- one field's statistics
def pick_shares(teams):
    """Each picked player's share of the teams that picked him."""
    if not teams:
        return pd.Series(dtype=float)
    return pd.Series(np.concatenate([ids for ids, _ in teams])).value_counts() / len(teams)


def field_stats(teams, gw, players, inp, s):
    """Scalar statistics of one field (list of (fpl ids, multipliers)), scored on the actual points of gw."""
    if not teams:
        return {"teams": 0}
    actual = mvt.actual_points(gw, inp)  # the contest's scale (both fixtures of a double gameweek)
    pred, club = players["pred"], players["team"]
    value = latest_values(gw, inp)  # also for picked players without a fixture in gw
    pos = inp.positions
    out = {"teams": len(teams)}
    points, cost, three, gk_def, mid_fwd, cap_top, captains, cap_points = [], [], [], [], [], [], [], []
    forms = []
    for ids, m in teams:
        points.append(float((actual.reindex(ids).fillna(0).to_numpy() * m).sum()))
        cost.append(float(value.reindex(ids).sum()))
        clubs = club.reindex(ids)
        p = pos.reindex(ids).to_numpy()
        three.append(clubs.value_counts().max() >= 3 if clubs.notna().any() else False)
        gk_def.append(bool(set(clubs[p == "GK"].dropna()) & set(clubs[p == "DEF"].dropna())))
        mid_fwd.append(bool(set(clubs[p == "MID"].dropna()) & set(clubs[p == "FWD"].dropna())))
        cap = ids[np.argmax(m)]
        captains.append(cap)
        cap_top.append(pred.reindex(ids).fillna(-np.inf).idxmax() == cap)
        cap_points.append(float(actual.get(cap, 0.0)))
        forms.append(tuple((p == q).sum() for q in ["DEF", "MID", "FWD"]))
    points = np.array(points)
    out |= {"cut_points": np.quantile(points, s.r_pct), "mean_points": points.mean(), "cost": np.mean(cost),
            "cost_q25": np.quantile(cost, 0.25), "three_from_club": np.mean(three), "gk_def_pair": np.mean(gk_def),
            "mid_fwd_pair": np.mean(mid_fwd), "captain_is_top_pred": np.mean(cap_top),
            "top_captain_share": pd.Series(captains).value_counts().iloc[0] / len(teams),
            "captain_points": np.mean(cap_points)}
    counts = pd.Series(np.concatenate([ids for ids, _ in teams])).value_counts()
    n = len(teams)
    out["overlap"] = float((counts * (counts - 1)).sum() / (n * (n - 1))) if n > 1 else np.nan  # players in common
    cpos = counts.index.map(pos)
    for q in mvt.POS_ORDER:
        c = counts[cpos == q]
        share = c / c.sum()
        out[f"top5_{q}"] = c.nlargest(5).sum() / c.sum()
        out[f"eff_{q}"] = float(np.exp(-(share * np.log(share)).sum()))
        out[f"distinct_{q}"] = len(c)
    out["formations"] = pd.Series(forms).value_counts(normalize=True).to_dict()
    return out


_VALUES = {}


def latest_values(gw, inp):
    """Each player's price at gw, or his latest one before it (players without a fixture in gw)."""
    if (id(inp), gw) not in _VALUES:
        p = inp.preds[inp.preds["round"] <= gw].sort_values("round")
        _VALUES[(id(inp), gw)] = p.drop_duplicates("fpl_id", keep="last").set_index("fpl_id")["value"]
    return _VALUES[(id(inp), gw)]


def tv_distance(a, b):
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def mc_draws(gw, inp, s):
    """(players, delta draws, shortlist positions) for gw, as in mvt.run_gameweek."""
    players, mu, sigma = mvt.build_mu_sigma(gw, inp, s)
    rng = np.random.default_rng(SEED + gw)
    delta = rng.multivariate_normal(mu, sigma, size=s.n_mc, method="eigh")
    return players, delta, mvt.shortlist(players, s.shortlist)


def g_stats(teams, players, delta, s):
    """G's draws and cov(delta, G) over every player for one field."""
    W_o = mvt.teams_matrix(teams, players)
    k = min(max(int(np.ceil((1 - s.r_pct) * len(W_o))), 1), len(W_o))
    G = np.sort(delta @ W_o.T, axis=1)[:, -k]
    cov = ((delta - delta.mean(axis=0)) * (G - G.mean())[:, None]).mean(axis=0)
    return G, cov


# ---------------------------------------------------------------------------- one gameweek
def variant_inputs(inp, change):
    if change != "no_kappa":
        return inp
    out = copy.copy(inp)
    out.alpha = {gw: {pos: {**d, "power": 1.0} for pos, d in a.items()} for gw, a in inp.alpha.items()}
    out._tilt_data, out._tilt = None, {}  # the p_play tilt refitted on the unsharpened shares
    return out


def check_gameweek(gw, inp, s, variants=VARIANTS, n_fields=N_FIELDS, verbose=True):
    """Every field of gw: {"real": ..., "previous": ..., variant: [per field]}, each with its stats, pick shares,
    G (mean, sd) and cov(delta, G) on the shortlist."""
    players, delta, short = mc_draws(gw, inp, s)
    players = players.copy()

    def record(teams, budget=None):
        G, cov = g_stats(teams, players, delta, s)
        return {"stats": field_stats(teams, gw, players, inp, s), "shares": pick_shares(teams),
                "G_mean": G.mean(), "G_sd": G.std(), "cov": cov[short], "budget": budget}

    out = {"shortlist_ids": players.index[short].to_numpy(),
           "real": record(mvt.entries(gw, inp)),
           "previous": record(mvt.entries(mvt.last_contest_before(gw, inp), inp))}
    for name, (overrides, change) in variants.items():
        sv, iv = mvt.Settings(**{**asdict(s), **overrides}), variant_inputs(inp, change)
        rng = np.random.default_rng([SEED, gw, list(VARIANTS).index(name)])
        fields = []
        for _ in range(n_fields):
            teams, accepted, budget = mvt.simulate_field(gw, players, iv, sv, rng, return_budget=True)
            fields.append(record(teams, {**budget, "accept_rate": accepted}))
        out[name] = fields
        if verbose:
            print(f"  GW{gw} {name}: {np.mean([f['stats']['teams'] for f in fields]):.0f} teams per field", flush=True)
    return out


# ---------------------------------------------------------------------------- cache
def cache_path(season, gws):
    return f"{config.paths(season).mvt_dir}/generator_checks_gw{min(gws)}-{max(gws)}.joblib"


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


def _save(obj, path):  # atomic: a reader never sees a half-written file
    joblib.dump(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _key(s, variants, n_fields):
    return {"settings": asdict(s), "variants": {k: v[0] | {"change": v[1]} for k, v in variants.items()},
            "n_fields": n_fields, "seed": SEED}


def run(gws=GWS, season="23-24", variants=VARIANTS, n_fields=N_FIELDS, verbose=True):
    """Checks 1-3 for every gameweek in gws (default: those with a usable contest), cached after each one."""
    s = mvt.Settings(season=season)
    inp = mvt.Inputs(s)
    gws = mvt.gameweeks(inp, s, gws)
    path = cache_path(season, gws)
    key = _key(s, variants, n_fields)
    with _locked(path):
        cache = joblib.load(path) if os.path.exists(path) else {"key": key, "gws": {}}
        if cache["key"] != key:
            raise ValueError(f"{path} was made with other settings; delete it to rerun")
        for gw in gws:
            if gw in cache["gws"]:
                continue
            cache["gws"][gw] = check_gameweek(gw, inp, s, variants, n_fields, verbose)
            _save(cache, path)
            if verbose:
                print(f"GW{gw} done", flush=True)
    return cache


def load(season="23-24", gws=GWS):
    """The cache of checks 1-3 (read only)."""
    path = cache_path(season, gws)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run `python generator_checks.py --gws {min(gws)}-{max(gws)}`")
    return joblib.load(path)


# ---------------------------------------------------------------------------- tables
def fields_table(cache):
    """One row per field: gameweek, field (real / previous / variant), draw and its statistics."""
    rows = []
    for gw, res in cache["gws"].items():
        real_form = res["real"]["stats"].get("formations", {})
        cov_real, G_real = res["real"]["cov"], res["real"]["G_mean"]
        for name, recs in res.items():
            if name == "shortlist_ids":
                continue
            for k, r in enumerate(recs if isinstance(recs, list) else [recs]):
                st = {key: v for key, v in r["stats"].items() if key != "formations"}
                row = {"round": gw, "field": name, "draw": k, **st,
                       "formation_tv": tv_distance(r["stats"].get("formations", {}), real_form),
                       "G_mean": r["G_mean"], "G_sd": r["G_sd"], "G_mean_error": r["G_mean"] - G_real,
                       "cov_corr": np.corrcoef(r["cov"], cov_real)[0, 1],
                       "cov_rel_error": np.linalg.norm(r["cov"] - cov_real) / np.linalg.norm(cov_real)}
                if r["shares"] is not None and len(r["shares"]):
                    both = pd.concat([r["shares"], res["real"]["shares"]], axis=1).fillna(0)
                    row["share_corr"] = spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0]
                row |= {f"budget_{b}": v for b, v in (r["budget"] or {}).items()}
                rows.append(row)
    return pd.DataFrame(rows)


def player_pit(cache, field="default", seed=0):
    """Per gameweek and player (picked in the real field or in any simulated one): the real pick share, the simulated
    shares' mean and 5-95% range, coverage and a randomized PIT."""
    rng = np.random.default_rng(seed)
    rows = []
    for gw, res in cache["gws"].items():
        sims = pd.concat([f["shares"] for f in res[field]], axis=1).fillna(0)
        real = res["real"]["shares"]
        sims = sims.reindex(sims.index.union(real.index), fill_value=0.0)
        real = real.reindex(sims.index, fill_value=0.0)
        S = sims.to_numpy()
        lo, hi = np.quantile(S, 0.05, axis=1), np.quantile(S, 0.95, axis=1)
        below, equal = (S < real.to_numpy()[:, None]).mean(axis=1), (S == real.to_numpy()[:, None]).mean(axis=1)
        rows.append(pd.DataFrame({"round": gw, "fpl_id": sims.index, "position": sims.index.map(cache_positions(cache)),
                                  "real": real.to_numpy(), "sim_mean": S.mean(axis=1), "lo": lo, "hi": hi,
                                  "covered": (real.to_numpy() >= lo) & (real.to_numpy() <= hi),
                                  "pit": below + equal * rng.random(len(S))}))
    return pd.concat(rows, ignore_index=True)


_POSITIONS = {}


def cache_positions(cache):
    season = cache["key"]["settings"]["season"]
    if season not in _POSITIONS:
        _POSITIONS[season] = mvt.Inputs(mvt.Settings(season=season)).positions
    return _POSITIONS[season]


def pick_calibration(cache, fields=None):
    """Per field: 90% coverage of the real pick shares, overall and for the popular players (real or simulated mean
    share >= POPULAR), and the PIT's mean and share in the outer 10% on each side."""
    fields = fields or [f for f in ["default", *VARIANTS] if f in next(iter(cache["gws"].values()))]
    rows = []
    for f in dict.fromkeys(fields):
        p = player_pit(cache, f)
        pop = p[(p["real"] >= POPULAR) | (p["sim_mean"] >= POPULAR)]
        rows.append({"field": f, "players": len(p), "coverage": p["covered"].mean(), "popular": len(pop),
                     "coverage_popular": pop["covered"].mean(), "pit_mean_popular": pop["pit"].mean(),
                     "pit_low_popular": (pop["pit"] < 0.1).mean(), "pit_high_popular": (pop["pit"] > 0.9).mean()})
    return pd.DataFrame(rows).set_index("field")


def cut_coverage(table):
    """Per simulated field type: where the real cut (and G mean, mean points) falls among the simulated fields."""
    real = table[table["field"] == "real"].set_index("round")
    rows = []
    for (f, gw), g in table[~table["field"].isin(["real"])].groupby(["field", "round"]):
        rc = real.loc[gw, "cut_points"]
        c = g["cut_points"].dropna().to_numpy()
        rows.append({"field": f, "round": gw, "real_cut": rc, "sim_cut_mean": c.mean() if len(c) else np.nan,
                     "sim_cut_sd": c.std() if len(c) > 1 else np.nan,
                     "pit": ((c < rc).mean() + 0.5 * (c == rc).mean()) if len(c) else np.nan,
                     "outside": (rc < c.min() or rc > c.max()) if len(c) > 1 else np.nan})
    return pd.DataFrame(rows)


def summary(table, cache):
    """Per field type, the means over gameweeks and fields of the statistics in checks 1-3."""
    cols = ["teams", "cost", "cost_q25", "cut_points", "mean_points", "share_corr", "overlap",
            *[f"top5_{q}" for q in mvt.POS_ORDER], *[f"eff_{q}" for q in mvt.POS_ORDER], "formation_tv",
            "three_from_club", "gk_def_pair", "mid_fwd_pair", "captain_is_top_pred", "top_captain_share",
            "captain_points", "G_mean", "G_sd", "G_mean_error", "cov_corr", "cov_rel_error"]
    order = ["real", "previous", *[v for v in VARIANTS if v in table["field"].unique()]]
    return table.groupby("field")[[c for c in cols if c in table]].mean().loc[order].T


# ---------------------------------------------------------------------------- 4: oracle
def oracle_path(season):
    return f"{config.paths(season).mvt_dir}/generator_oracle.joblib"


def run_oracle(gws=GWS, season="23-24", fields=("real", "previous", "simulated"), verbose=True):
    """The MVT for each gameweek with each field: the real teams of the gameweek (oracle), the previous gameweek's
    teams, and one simulated field (as in mvt.run). Cached per (gameweek, field)."""
    s = mvt.Settings(season=season)
    inp = mvt.Inputs(s)
    gws = mvt.gameweeks(inp, s, gws)
    path = oracle_path(season)
    with _locked(path):
        cache = joblib.load(path) if os.path.exists(path) else {"settings": asdict(s), "results": {}}
        if cache["settings"] != asdict(s):
            raise ValueError(f"{path} was made with other settings; delete it to rerun")
        for gw in gws:
            for f in fields:
                if (gw, f) in cache["results"]:
                    continue
                if verbose:
                    print(f"{f}: ", end="", flush=True)
                if f == "real":
                    res = mvt.run_gameweek(gw, inp, s, verbose, teams=mvt.entries(gw, inp))
                else:
                    res = mvt.run_gameweek(gw, inp, mvt.Settings(**{**asdict(s), "field": f}), verbose)
                cache["results"][(gw, f)] = res
                _save(cache, path)
    return cache


def load_oracle(season="23-24"):
    path = oracle_path(season)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run `python generator_checks.py --gws 6-15 --oracle`")
    return joblib.load(path)


def oracle_table(cache, season="23-24"):
    """Per gameweek and field: lambda*, predicted Prob(beat) and G mean, the chosen team's actual points and rank, and
    its overlap (players in common) with the oracle's team."""
    s = mvt.Settings(season=season)
    inp = mvt.Inputs(s)
    rows = []
    for (gw, f), res in cache["results"].items():
        team = res["teams"][res["lambda_star"]]
        points = mvt.team_points(team, gw, inp)
        rank, n, prize = mvt.contest_rank(points, gw, inp)
        fr = res["frontier"].set_index("lambda").loc[res["lambda_star"]]
        rows.append({"round": gw, "field": f, "lambda_star": res["lambda_star"], "prob_beat": fr["prob_beat"],
                     "G_mean": res["G_mean"], "G_sd": res["G_sd"], "points": points, "rank_pct": rank / n,
                     "top_20pct": rank <= np.ceil((1 - s.r_pct) * n), "prize": prize,
                     "ids": frozenset(team["fpl_id"])})
    t = pd.DataFrame(rows)
    oracle = t[t["field"] == "real"].set_index("round")["ids"]
    t["same_players_as_oracle"] = [len(i & oracle.get(gw, frozenset())) for gw, i in zip(t["round"], t["ids"])]
    return t.drop(columns="ids").sort_values(["round", "field"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--season", default="23-24")
    parser.add_argument("--gws", default="6-15")
    parser.add_argument("--oracle", action="store_true", help="check 4 (MVT solves) instead of checks 1-3")
    parser.add_argument("--n-fields", type=int, default=N_FIELDS)
    args = parser.parse_args()
    lo, _, hi = args.gws.partition("-")
    gws = list(range(int(lo), int(hi or lo) + 1))
    if args.oracle:
        print(oracle_table(run_oracle(gws, args.season), args.season).round(3).to_string())
    else:
        cache = run(gws, args.season, n_fields=args.n_fields)
        table = fields_table(cache)
        print(summary(table, cache).round(3).to_string())


if __name__ == "__main__":
    main()
