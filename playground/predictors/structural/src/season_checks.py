"""Check mvt.py's optimizer in every gameweek of a season run, as mvt_week.py does for one gameweek.

For each gameweek of the cached season result (mvt.Settings().cache()), rebuilt exactly as mvt.run_gameweek built it
(mvt_week.setup: same seed, field, Monte Carlo draws and G correction):

  reproduced   the rebuilt G mean and the frontier teams' Prob(beat) equal the cached ones
  rules        every frontier team: 11 players, formation, budget, 3 per club, one captain (x2) and one vice (x1.5)
  optimal      at every lambda, with the sense the run used (+1: minus lambda * variance when the base team's mean is
               at least G's mean, else -1), the team's objective against the best of mvt_week.local_search (random
               restarts, swap improvement, captain and vice re-chosen): shortfall = local search - team, should be <= 0
  shortlist    the base team on the full player pool against the shortlist's (mvt_week.shortlist_check)
  lambda*      the cached lambda* is the frontier's argmax of Prob(beat)

Results are cached per gameweek in mvt_dir/season_checks_r{pct}.joblib.

Usage (from src/):
  python season_checks.py                # every gameweek in the season result, 4 processes
  python season_checks.py --gws 6-21 --jobs 2
"""

import argparse
import os
import pickle

import joblib
import numpy as np
import pandas as pd

import config
import mvt
import mvt_week

RESTARTS = 10


def check_gameweek(gw, res, s, restarts=RESTARTS):
    """The checks for one gameweek of a season result res (mvt.run_gameweek's output)."""
    inp = mvt.Inputs(s)
    d = mvt_week.setup(gw, inp, s)
    n = len(d["cands"])
    lams = sorted(res["teams"])
    base_w = mvt_week.weights(res["teams"][0.0], n)
    sense = 1 if d["mu_c"] @ base_w - d["G"].mean() >= 0 else -1
    cached = res["frontier"].set_index("lambda")
    rows = []
    for lam in lams:
        team = res["teams"][lam]
        w = mvt_week.weights(team, n)
        sn = 1 if lam == 0 else sense
        obj = mvt_week.objective(w, d, lam, sn)
        best_ls = mvt_week.local_search(d, lam, sn, restarts=restarts, seed=gw)
        Y = d["delta"][:, d["idx"]] @ w - d["G"]
        rules = mvt_week.check_rules(team)
        rows.append({"round": gw, "lambda": lam, "sense": sn, "status": cached.loc[lam, "status"],
                     "objective": obj, "local_search": best_ls, "shortfall": best_ls - obj,
                     "prob_beat": (Y > 0).mean(), "prob_beat_cached": cached.loc[lam, "prob_beat"],
                     "rules_ok": all(v for k, v in rules.items() if k != "cost"), "cost": rules["cost"]})
    out = pd.DataFrame(rows)
    sl = mvt_week.shortlist_check(d, s)
    best = cached["prob_beat"].idxmax()
    return {"rows": out,
            "summary": {"round": gw, "sense": sense, "G_mean": d["G"].mean(), "G_mean_cached": res["G_mean"],
                        "max_prob_diff": (out["prob_beat"] - out["prob_beat_cached"]).abs().max(),
                        "all_rules_ok": out["rules_ok"].all(), "max_shortfall": out["shortfall"].max(),
                        "timelimit_lambdas": int(out["status"].str.startswith("timelimit").sum()),
                        "polished_lambdas": int(out["status"].str.contains("polished").sum()),
                        "shortlist_loss": sl["mean_full_pool"] - sl["mean_shortlist"],
                        "lambda_star": res["lambda_star"], "lambda_star_is_argmax": res["lambda_star"] == best}}


def cache_path(s):
    return os.path.join(config.paths(s.season).mvt_dir, f"season_checks_r{round(s.r_pct * 100)}.joblib")


def run(gws=None, jobs=4, s=None):
    s = s or mvt.Settings()
    season = pickle.load(open(s.cache(), "rb"))
    results = season["results"]
    gws = [g for g in (gws or sorted(results)) if g in results]
    path = cache_path(s)
    cache = joblib.load(path) if os.path.exists(path) else {}
    todo = [g for g in gws if g not in cache]
    done = joblib.Parallel(n_jobs=jobs, verbose=5)(joblib.delayed(check_gameweek)(g, results[g], s) for g in todo)
    cache.update(dict(zip(todo, done)))
    joblib.dump(cache, path)
    return cache


def summary(cache):
    return pd.DataFrame([cache[g]["summary"] for g in sorted(cache)]).set_index("round")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gws", help="e.g. 6-21")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    gws = None
    if args.gws:
        lo, _, hi = args.gws.partition("-")
        gws = list(range(int(lo), int(hi or lo) + 1))
    cache = run(gws, args.jobs)
    pd.set_option("display.width", 200)
    print(summary(cache).round(4).to_string())


if __name__ == "__main__":
    main()
