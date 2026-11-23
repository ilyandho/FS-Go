"""One gameweek of the MVT taken apart: does each step do what it should? (notebook mvt_week.ipynb)

  1. inputs     are mu and Sigma right for the week: the players' standardized errors (actual - mu) / sigma, and the
                predicted mean and sd of each lambda team against its actual points
  2. field, G   where the real top-(1 - r) cut falls in G's distribution, with the simulated field and with the real
                field of the gameweek (oracle): the gap split into the field's part and the predictions' part
  3. optimizer  every lambda team meets the rules; the MIQP's objective against a local search over feasible teams;
                the frontier on an extended lambda grid, in both directions (risk-averse and risk-seeking)
  4. lambda*    Prob(beat) of each team on fresh draws of delta and of the field (lambda* is chosen and scored on the
                same draws in mvt.run_gameweek), the MVT - base difference, and lambda* over seeds
  5. risk       does risk help at all: Prob(beat) against the real field, which teams beat the real cut, and the
                frontier for higher r (top 10%, top 1%)

Everything is recomputed the way mvt.run_gameweek does it (same seeds), so lambda = the cached solution. Cached in
paths(season).mvt_dir/week_gw{gw}.joblib, one entry per part.

Usage (from src/):
  python mvt_week.py --gw 21
"""

import argparse
import os
from dataclasses import asdict, replace

import joblib
import numpy as np
import pandas as pd

import config
import mvt

EXTENDED = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
R_LEVELS = (0.8, 0.9, 0.99)
FRESH_MC, FRESH_FIELDS = 20_000, 5
SEEDS = (0, 1, 2, 3, 4)


# ---------------------------------------------------------------------------- the week, as in mvt.run_gameweek
def setup(gw, inp, s, teams=None):
    """mu, Sigma, the field, the Monte Carlo draws and the shortlist for gw, exactly as mvt.run_gameweek builds them.
    teams: a given field (the real entries) instead of s.field."""
    rng = np.random.default_rng(s.seed + gw)
    players, mu, sigma = mvt.build_mu_sigma(gw, inp, s)
    W_o = mvt.field_matrix(gw, players, inp, s, rng) if teams is None else mvt.teams_matrix(teams, players)
    delta, G, cov = mvt.monte_carlo(mu, sigma, W_o, s, rng, mvt.g_correction(gw, inp, s))
    idx = mvt.shortlist(players, s.shortlist)
    cands = players.reset_index().iloc[idx].reset_index(drop=True)
    return {"gw": gw, "s": s, "players": players, "mu": mu, "sigma": sigma, "W_o": W_o, "delta": delta, "G": G,
            "cov": cov, "idx": idx, "cands": cands, "mu_c": mu[idx], "sigma_c": sigma[np.ix_(idx, idx)],
            "cov_c": cov[idx]}


def weights(team, n):
    w = np.zeros(n)
    w[team.index] = (team["w"] * 2).round() / 2
    return w


def objective(w, d, lam, sense):
    return d["mu_c"] @ w - sense * lam * (w @ d["sigma_c"] @ w - 2 * d["cov_c"] @ w)


def real_cut(gw, inp, s):
    """The real contest's score at the target rank (contest points)."""
    pts = inp.managers.loc[inp.managers["gameweek"] == gw, "points"].sort_values(ascending=False).to_numpy()
    return float(pts[int(np.ceil((1 - s.r_pct) * len(pts))) - 1])


def frontier(d, lambdas, senses=(1, -1)):
    """The MIQP's team for every lambda and sign (+1: minus lambda * variance, risk-averse; -1: risk-seeking)."""
    rows, teams = [], {}
    n = len(d["cands"])
    for sense in senses:
        for lam in lambdas:
            if lam == 0 and sense == -1:
                continue
            team, status = mvt.solve_for_lambda(d["cands"], d["mu_c"], d["sigma_c"], d["cov_c"], lam, d["s"], sense)
            if team is None:
                rows.append({"lambda": lam, "sense": sense, "status": status})
                continue
            w = weights(team, n)
            Y = d["delta"][:, d["idx"]] @ w - d["G"]
            rows.append({"lambda": lam, "sense": sense, "status": status, "mean": d["mu_c"] @ w,
                         "sd": np.sqrt(w @ d["sigma_c"] @ w), "cov_G": d["cov_c"] @ w, "prob_beat": (Y > 0).mean(),
                         "objective": objective(w, d, lam, sense)})
            teams[(lam, sense)] = team
    return pd.DataFrame(rows), teams


# ---------------------------------------------------------------------------- 1. inputs
def player_errors(d, gw, inp):
    """Per player with a fixture: mu, sigma, the actual (contest) points and z = (actual - mu) / sigma."""
    p = d["players"]
    actual = mvt.actual_points(gw, inp).reindex(p.index).fillna(0.0)
    sd = np.sqrt(np.diag(d["sigma"]))
    out = pd.DataFrame({"pos": p["pos"], "team": p["team"], "mu": d["mu"], "sd": sd, "actual": actual.to_numpy()},
                       index=p.index)
    out["z"] = (out["actual"] - out["mu"]) / out["sd"]
    out["shortlist"] = np.isin(np.arange(len(p)), d["idx"])
    return out


def error_summary(errors):
    """z's mean and sd and the share inside the central 90% normal interval, for all players, the shortlist and the
    players expected to score most (mu >= 4)."""
    rows = []
    for name, e in [("all", errors), ("shortlist", errors[errors["shortlist"]]), ("mu >= 4", errors[errors["mu"] >= 4])]:
        rows.append({"players": len(e), "mean_error": (e["actual"] - e["mu"]).mean(), "z_mean": e["z"].mean(),
                     "z_sd": e["z"].std(), "inside_90": (e["z"].abs() <= 1.645).mean()})
    return pd.DataFrame(rows, index=["all", "shortlist", "mu >= 4"])


# ---------------------------------------------------------------------------- 3. optimizer
RULES = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}


def check_rules(team):
    """The FantasyGo rules for one team: 11 players, formation, budget, 3 per club, one captain (x2), one vice (x1.5)."""
    w = (team["w"] * 2).round() / 2
    counts = team["pos"].value_counts()
    return {"players": len(team) == mvt.XI_SIZE,
            "formation": all(lo <= counts.get(p, 0) <= hi for p, (lo, hi) in RULES.items()),
            "budget": team["value"].sum() <= mvt.BUDGET + 1e-6,
            "per_club": team["team"].value_counts().max() <= mvt.MAX_PER_TEAM,
            "captain_vice": sorted(w.tolist())[-2:] == [mvt.VICE, mvt.CAPTAIN] and (w == 1).sum() == 9,
            "cost": team["value"].sum()}


def _best_armband(picks, d, lam, sense):
    """Captain and vice for a fixed XI that maximize the objective (all 110 pairs)."""
    n = len(d["cands"])
    best, best_w = -np.inf, None
    for c in picks:
        for v in picks:
            if c == v:
                continue
            w = np.zeros(n)
            w[picks] = 1.0
            w[c], w[v] = mvt.CAPTAIN, mvt.VICE
            o = objective(w, d, lam, sense)
            if o > best:
                best, best_w = o, w
    return best, best_w


def _feasible(picks, c):
    pos, team, value = c["pos"].to_numpy(), c["team"].to_numpy(), c["value"].to_numpy()
    counts = pd.Series(pos[picks]).value_counts()
    return (all(lo <= counts.get(p, 0) <= hi for p, (lo, hi) in RULES.items())
            and value[picks].sum() <= mvt.BUDGET + 1e-9 and pd.Series(team[picks]).value_counts().max() <= mvt.MAX_PER_TEAM)


def local_search(d, lam, sense, restarts=10, seed=0, return_w=False):
    """Best objective found by swap-improvement from random feasible XIs: swaps keep the armband (the incoming player
    takes the outgoing one's multiplier), and captain and vice are re-chosen optimally after every pass. A check on
    the MIQP: it should never find a better team. return_w: also return the best team's multipliers."""
    rng = np.random.default_rng(seed)
    c = d["cands"]
    n = len(c)
    pos = c["pos"].to_numpy()
    by_pos = {p: np.where(pos == p)[0] for p in RULES}
    best, best_w = -np.inf, None
    for _ in range(restarts):
        for _ in range(10_000):  # a random feasible start
            form = mvt.FORMATIONS[rng.integers(len(mvt.FORMATIONS))]
            picks = np.concatenate([rng.choice(by_pos["GK"], 1, replace=False)] +
                                   [rng.choice(by_pos[p], k, replace=False) for p, k in zip(["DEF", "MID", "FWD"], form)])
            if _feasible(picks, c):
                break
        cur, w = _best_armband(picks, d, lam, sense)
        while True:
            improved = False
            for i in range(len(picks)):
                for j in np.setdiff1d(np.arange(n), picks):
                    new = picks.copy()
                    new[i] = j
                    if not _feasible(new, c):
                        continue
                    w_new = w.copy()
                    w_new[j], w_new[picks[i]] = w[picks[i]], 0.0
                    o = objective(w_new, d, lam, sense)
                    if o > cur + 1e-9:
                        picks, w, cur, improved = new, w_new, o, True
            o, w_arm = _best_armband(picks, d, lam, sense)
            if o > cur + 1e-9:
                cur, w, improved = o, w_arm, True
            if not improved:
                break
        if cur > best:
            best, best_w = cur, w.copy()
    return (best, best_w) if return_w else best


def shortlist_check(d, s):
    """The base team (max mean) on the full pool against the shortlist's: does the shortlist lose anything?"""
    p = d["players"].reset_index()
    full = {**d, "cands": p, "mu_c": d["mu"], "sigma_c": d["sigma"], "cov_c": d["cov"]}
    team_full, _ = mvt.solve_for_lambda(p, d["mu"], d["sigma"], d["cov"], 0.0, s)
    team_short, _ = mvt.solve_for_lambda(d["cands"], d["mu_c"], d["sigma_c"], d["cov_c"], 0.0, s)
    return {"mean_full_pool": d["mu"] @ weights(team_full, len(p)),
            "mean_shortlist": d["mu_c"] @ weights(team_short, len(d["cands"])),
            "same_players": len(set(team_full["fpl_id"]) & set(team_short["fpl_id"]))}


# ---------------------------------------------------------------------------- 4. lambda* on fresh draws
def fresh_prob(d, teams, gw, inp, s, n_mc=FRESH_MC, n_fields=FRESH_FIELDS, seed=12345):
    """Prob(beat) of every team on new draws: n_fields new simulated fields, n_mc new delta draws each. Returns per
    team the mean and its standard error over the fields, and the paired difference to the base team."""
    rng = np.random.default_rng(seed)
    probs = {k: [] for k in teams}
    correction = mvt.g_correction(gw, inp, s)
    for _ in range(n_fields):
        W_o = mvt.field_matrix(gw, d["players"], inp, s, rng)
        delta, G, _ = mvt.monte_carlo(d["mu"], d["sigma"], W_o, replace(s, n_mc=n_mc), rng, correction)
        for key, team in teams.items():
            probs[key].append(((delta[:, d["idx"]] @ weights(team, len(d["cands"]))) > G).mean())
    out = pd.DataFrame({k: v for k, v in probs.items()}).T
    base = out.loc[[k for k in out.index if k[0] == 0.0][0]]
    return pd.DataFrame({"prob_fresh": out.mean(axis=1), "se_fields": out.std(axis=1) / np.sqrt(n_fields),
                         "minus_base": (out - base).mean(axis=1), "minus_base_se": (out - base).std(axis=1) / np.sqrt(n_fields)})


def seed_stability(gw, inp, s, seeds=SEEDS):
    """mvt.run_gameweek with other seeds (another simulated field and other Monte Carlo draws): lambda*, Prob(beat)
    and the team."""
    rows = []
    for seed in seeds:
        res = mvt.run_gameweek(gw, inp, replace(s, seed=seed), verbose=False)
        team = res["teams"][res["lambda_star"]]
        rows.append({"seed": seed, "lambda_star": res["lambda_star"], "prob_beat": res["frontier"]["prob_beat"].max(),
                     "G_mean": res["G_mean"], "ids": frozenset(team["fpl_id"]),
                     "points": mvt.team_points(team, gw, inp)})
    t = pd.DataFrame(rows)
    t["same_players_as_seed0"] = [len(i & t["ids"].iloc[0]) for i in t["ids"]]
    return t.drop(columns="ids")


# ---------------------------------------------------------------------------- 5. outcomes and risk
def outcomes(teams, gw, inp, s):
    """Each team's actual points and contest rank, and whether it beat the real cut."""
    cut = real_cut(gw, inp, s)
    rows = []
    for (lam, sense), team in teams.items():
        pts = mvt.team_points(team, gw, inp)
        rank, n, prize = mvt.contest_rank(pts, gw, inp)
        rows.append({"lambda": lam, "sense": sense, "points": pts, "rank": rank, "entries": n, "beat_cut": pts > cut,
                     "prize": prize})
    return pd.DataFrame(rows)


def team_table(teams, d, gw, inp):
    """Players of each team: one row per player, a column per (lambda, sense) with its multiplier."""
    actual = mvt.actual_points(gw, inp)
    cols = {}
    for key, team in teams.items():
        cols[f"{'+' if key[1] == 1 else '-'}{key[0]:g}"] = pd.Series(((team["w"] * 2).round() / 2).to_numpy(), index=team["fpl_id"].to_numpy())
    t = pd.DataFrame(cols).fillna(0.0)
    info = d["players"].loc[t.index, ["pos", "team", "value", "pred"]]
    info["actual"] = actual.reindex(t.index).fillna(0).to_numpy()
    info["name"] = inp.preds.drop_duplicates("fpl_id").set_index("fpl_id").reindex(t.index).get("name", pd.Series(index=t.index))
    return info.join(t).sort_values(["pos", "pred"], ascending=[True, False])


# ---------------------------------------------------------------------------- run
def cache_path(season, gw):
    return f"{config.paths(season).mvt_dir}/week_gw{gw}.joblib"


def run(gw, season="23-24", parts=("inputs", "field", "optimizer", "fresh", "seeds", "outcomes", "r_levels"),
        verbose=True):
    s = mvt.Settings(season=season)
    inp = mvt.Inputs(s)
    path = cache_path(season, gw)
    cache = joblib.load(path) if os.path.exists(path) else {"settings": asdict(s)}
    if cache["settings"] != asdict(s):
        raise ValueError(f"{path} was made with other settings; delete it to rerun")

    def save():
        joblib.dump(cache, path + ".tmp")
        os.replace(path + ".tmp", path)

    d = setup(gw, inp, s)
    if "frontier" not in cache:
        cache["frontier"], cache["teams"] = frontier(d, EXTENDED)
        save()
    if verbose:
        print("frontier done", flush=True)
    for part in parts:
        if part in cache:
            continue
        if part == "inputs":
            cache[part] = player_errors(d, gw, inp)
        elif part == "field":
            real = setup(gw, inp, s, teams=mvt.entries(gw, inp))
            fr_real, teams_real = frontier(real, EXTENDED)
            cache[part] = {"G_sim": d["G"], "G_real_field": real["G"], "real_cut": real_cut(gw, inp, s),
                           "frontier_real_field": fr_real, "teams_real_field": teams_real,
                           "cov_corr": np.corrcoef(d["cov_c"], real["cov_c"])[0, 1]}
        elif part == "optimizer":
            rows = []
            for (lam, sense), team in cache["teams"].items():
                ls = local_search(d, lam, sense)
                rows.append({"lambda": lam, "sense": sense, **check_rules(team),
                             "miqp_objective": objective(weights(team, len(d["cands"])), d, lam, sense),
                             "local_search_best": ls})
            cache[part] = {"rules": pd.DataFrame(rows), "shortlist": shortlist_check(d, s)}
        elif part == "fresh":
            cache[part] = fresh_prob(d, cache["teams"], gw, inp, s)
        elif part == "seeds":
            cache[part] = seed_stability(gw, inp, s)
        elif part == "outcomes":
            cache[part] = outcomes(cache["teams"], gw, inp, s)
        elif part == "r_levels":
            out = {}
            for r in R_LEVELS:
                sr = replace(s, r_pct=r)
                dr = setup(gw, inp, sr)
                fr, tm = (cache["frontier"], cache["teams"]) if r == s.r_pct else frontier(dr, EXTENDED)
                out[r] = {"frontier": fr, "outcomes": outcomes(tm, gw, inp, sr), "real_cut": real_cut(gw, inp, sr),
                          "G_mean": dr["G"].mean()}
            cache[part] = out
        save()
        if verbose:
            print(f"{part} done", flush=True)
    return cache


def load(gw, season="23-24"):
    path = cache_path(season, gw)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run `python mvt_week.py --gw {gw}`")
    return joblib.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gw", type=int, default=21)
    parser.add_argument("--season", default="23-24")
    args = parser.parse_args()
    run(args.gw, args.season)


if __name__ == "__main__":
    main()
