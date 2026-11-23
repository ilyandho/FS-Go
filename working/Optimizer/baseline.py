"""Blind points maximizer against the MVT, both managing a squad through the 2024-25 FPL H2H season.

Every manager plays a normal FPL head-to-head season from our real GW5 squad (team 205, as h2h.py): each gameweek
they keep last week's squad, may make up to their free transfers (unused ones roll over, at most 5; no hits, no
chips), pick an XI in a valid formation and a captain, within the budget (squad value at current prices + money in the
bank) and at most 3 players per club. mu = the structural model's `pred`, Sigma = h2h.build_mu_sigma (team factor on
the earlier gameweeks' errors). After the gameweek each is scored on real minutes and points (h2h.lineup_points:
auto-subs, vice rule) against the week's opponent in the league's seeded round robin (his real FFS score,
h2h.real_points). At the deadline the MVT knows who the opponent is and his squad of the previous gameweek, nothing
of this week's.

  blind    does not use the opponent; learns the result only after the gameweek. Maximizes expected points (the
           MIQP with lambda = 0); transfers when they add more than xp_margin expected points.
  mvt_mix  benchmark = the opponent as a mixture (lineups.py): his plausible squads from the opponent model (selection
           fits, keep/buy, sparse C-vine; weighted by the sampler's counts; his previous squad without a fit), every
           XI of each squad and every captain, weighted by softmaxes on expected points whose temperatures are fitted
           on the league's real line-ups before the gameweek. Exact Prob(beat) = sum_k p_k Phi(mu'(v - w_k) / sd_k).
           Haugh & Singal's frontier: max mu'v - sense * lambda (v'Sigma v - 2 v' cov(delta, G)) over the lambda grid,
           sense +1 when holding's expected score beats mu_G, else -1; the lambda with the highest Prob(beat) is played
           if it beats holding by transfer_margin (as h2h.run_gameweek).

`prob_mix` is each manager's Prob(beat) under the mixture benchmark (the blind manager's too, for calibration).

Usage (ds_env):
  python baseline.py                      # GW6-38, cached per gameweek in outputs/rolling_h2h.pkl (resumes)
  python baseline.py --methods mvt_mix --recompute
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "playground/predictors/structural/src"
OUT = HERE / "outputs"
CACHE = OUT / "rolling_h2h.pkl"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))
os.chdir(SRC)  # config's paths are relative to src/

import h2h  # noqa: E402
import lineups  # noqa: E402

MANAGERS = ("blind", "mvt_mix")


def problem(gw, inp, s, squad, bank):
    """The week's universe (players with a fixture and a price, plus our squad's players without a fixture), mu,
    Sigma, prices and what we own."""
    players, mu_all, sigma_all, diag_all = h2h.build_mu_sigma(gw, inp, s)
    latest = inp.latest(gw)
    predicted = [e for e in players.index if e in latest.index]
    extra = sorted(set(squad) - set(predicted))
    universe = predicted + extra
    idx = np.array([players.index.get_loc(e) for e in predicted])
    n, n_x = len(universe), len(extra)
    mu = np.concatenate([mu_all[idx], np.zeros(n_x)])
    sigma = np.zeros((n, n))
    sigma[:len(predicted), :len(predicted)] = sigma_all[np.ix_(idx, idx)]
    sigma[len(predicted):, len(predicted):] = 1e-4 * np.eye(n_x)
    diag = np.concatenate([diag_all[idx], np.full(n_x, 1e-4)])
    return {"gw": gw, "universe": universe, "mu": mu, "sigma": sigma, "diag": diag,
            "price": latest.loc[universe, "value"].to_numpy(dtype=float),
            "pos": np.array([inp.position[e] for e in universe]), "club": latest.loc[universe, "team"].to_numpy(),
            "owned": np.array([float(e in squad) for e in universe]),
            "budget": float(latest.loc[sorted(squad), "value"].sum()) + bank,
            "mu_map": dict(zip(universe, mu)), "at": {e: i for i, e in enumerate(universe)},
            "cov_g": np.zeros(n)}


def decide(method, gw, inp, s, squad, ft, bank, lm):
    """One manager's gameweek: hold or the MIQP's squad, its line-up, transfers and the result against the opponent."""
    pr = problem(gw, inp, s, squad, bank)
    opp = inp.opponent_of[gw]
    bm = lineups.benchmark(gw, opp, pr, inp, s, lm)
    prob, mu_g, cov_g = (lambda v: lineups.prob_beat(v, pr, bm)), bm["mu_G"], pr["sigma"] @ bm["wbar"]
    hold_lineup = h2h.pick_lineup(sorted(squad), pr["mu_map"], inp.position)
    hold_v = h2h.lineup_vector(hold_lineup, pr)
    p_hold = prob(hold_v)
    lam_star, sense = 0.0, 1
    if method == "blind":
        w, v = h2h.solve_gurobi(h2h.build_gurobi(pr, ft, 1, s), 0.0)
        p = prob(v)
        adopt = float(pr["mu"] @ (v - hold_v)) > s.xp_margin
    else:
        pr["cov_g"] = cov_g
        sense = 1 if pr["mu"] @ hold_v - mu_g >= 0 else -1
        model = h2h.build_gurobi(pr, ft, sense, s)
        frontier = [(prob(sol[1]), lam, sol) for lam in s.lambda_grid
                    if (sol := h2h.solve_gurobi(model, lam)) is not None]
        p, lam_star, (w, v) = max(frontier, key=lambda f: f[0])
        adopt = p > p_hold + s.transfer_margin
    if adopt:
        new_squad, lineup = h2h.lineup_from_solution(w, v, pr, inp)
    else:
        new_squad, lineup, p, v = sorted(squad), hold_lineup, p_hold, hold_v
    n_tr = len(set(new_squad) - set(squad))
    _, pts = h2h.lineup_points(lineup, inp.week(gw), inp.position)
    real = h2h.real_lineup(opp, gw, inp)
    return {"gw": gw, "opponent": opp, "squad_before": sorted(squad), "squad": sorted(new_squad), "lineup": lineup,
            "n_transfers": n_tr, "ft_before": ft, "ft_after": min(h2h.FT_CAP, ft - n_tr + 1),
            "bank_after": pr["budget"] - float(pr["price"] @ np.array([e in new_squad for e in pr["universe"]])),
            "pred": float(pr["mu"] @ v), "sd": float(np.sqrt(v @ pr["sigma"] @ v)), "prob": p,
            "prob_mix": lineups.prob_beat(v, pr, bm), "mu_G": mu_g, "mix_mu_G": bm["mu_G"],
            "mix_sd_G": float(np.sqrt(bm["var_G"])), "lambda_star": lam_star if adopt else None, "sense": sense,
            "points": pts, "opponent_points": h2h.real_points(opp, gw, inp),
            "real_points": h2h.real_points(inp.own, gw, inp),
            "opp_overlap": len(set(lineup[0]) & set(real[0][0] if real else ())),
            "mix": {k: bm[k] for k in ("n_squads", "top_squad_share", "mass_kept", "fallback", "tau_xi", "tau_cap",
                                        "n_obs")}}


def season(method, inp, s, gws, cache, lm):
    rows = cache.setdefault(method, {})
    squad = set(inp.league.squad_players(inp.own, s.start_gw - 1))
    ft, bank = inp.league.free_transfers(inp.own, s.start_gw), 0.0
    for gw in range(s.start_gw, max(gws) + 1):
        if gw not in rows:
            rows[gw] = decide(method, gw, inp, s, squad, ft, bank, lm)
            CACHE.write_bytes(pickle.dumps(cache))
            r = rows[gw]
            print(f"[{method}] GW{gw}: {r['n_transfers']} transfers, pred {r['pred']:.1f} vs mu_G {r['mu_G']:.1f}, "
                  f"P(beat) {r['prob']:.2f} (mixture {r['prob_mix']:.2f}), points {r['points']:.0f} vs opponent "
                  f"{r['opponent_points']:.0f}", flush=True)
        squad, ft, bank = set(rows[gw]["squad"]), rows[gw]["ft_after"], rows[gw]["bank_after"]
    return pd.DataFrame([rows[g] for g in gws]).set_index("gw")


def summary(rollouts):
    any_r = next(iter(rollouts.values()))
    opp = any_r["opponent_points"].to_numpy(dtype=float)
    out = {}
    for name, own in [("real (205)", any_r["real_points"])] + [(m, r["points"]) for m, r in rollouts.items()]:
        own = own.to_numpy(dtype=float)
        win = own > opp
        row = {"points": own.sum(), "margin": own.sum() - opp.sum(), "W": int(win.sum()),
               "D": int((own == opp).sum()), "L": int((own < opp).sum()),
               "H2H points": int(h2h.h2h_result(own, opp).sum()), "win rate": win.mean()}
        if name in rollouts:
            r = rollouts[name]
            row |= {"transfers": int(r["n_transfers"].sum()), "mean pred": r["pred"].mean(),
                    "mean P(beat)": r["prob"].mean(), "mean P mixture": r["prob_mix"].mean(),
                    "Brier mixture": ((r["prob_mix"] - win) ** 2).mean(), "XI overlap": r["opp_overlap"].mean()}
        out[name] = row
    return pd.DataFrame(out).T


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gws", default="6-38")
    parser.add_argument("--methods", nargs="*", default=list(MANAGERS), choices=MANAGERS)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    lo, _, hi = args.gws.partition("-")
    gws = list(range(int(lo), int(hi or lo) + 1))

    s = h2h.Settings()
    inp = h2h.Inputs(s)
    lm = lineups.LineupModel(inp)
    OUT.mkdir(exist_ok=True)
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    for m in args.methods if args.recompute else ():
        cache.pop(m, None)
    rollouts = {m: season(m, inp, s, gws, cache, lm) for m in MANAGERS if m in cache or m in args.methods}
    print(f"\nGW{gws[0]}-{gws[-1]}, opponents' real points {rollouts['blind']['opponent_points'].sum():.0f}")
    print(summary(rollouts).to_string(float_format=lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.0f}"))
    for m in rollouts:
        if m != "blind":
            d = rollouts[m]["points"] - rollouts["blind"]["points"]
            print(f"{m} - blind per gameweek: mean {d.mean():+.2f}, sd {d.std():.2f}, "
                  f"t {d.mean() / (d.std() / np.sqrt(len(d))):+.2f}")
    fits = pd.DataFrame([r["mix"] for r in rollouts[next(iter(rollouts))].to_dict("records")], index=gws)
    print(f"\nLine-up model: tau_xi {fits.tau_xi.min():.2f}-{fits.tau_xi.max():.2f}, tau_cap "
          f"{fits.tau_cap.min():.2f}-{fits.tau_cap.max():.2f}; squads per week median {fits.n_squads.median():.0f}, "
          f"top squad share median {fits.top_squad_share.median():.2f}, mass kept min {fits.mass_kept.min():.2f}, "
          f"fallback weeks {int(fits.fallback.sum())}")


if __name__ == "__main__":
    main()
