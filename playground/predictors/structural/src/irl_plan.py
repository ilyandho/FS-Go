"""The 2024-25 IRL decision solved exactly, as a multi-week plan with hits, chips and double gameweeks.

irl_h2h.py learns a reward from Fantasy Football Scout's top leagues and picks the best of a few thousand candidates
(holding, single and double transfers, the MIQP's squads) under it, one week at a time and without chips. Here the
learned reward is maximized by Gurobi over every legal decision, inside h2h_plan.py's rolling-horizon plan:

  reward    irl_h2h's linear reward, refitted each gameweek on the demonstrations of the weeks before (MaxEnt IRL,
            experts = FFS Leagues 1-3, contrast = Leagues 7-8), with every feature written exactly in the plan's
            variables for each week h of the horizon:
              XI expected points net of hits   mu_h'(x + c + t + y) - 4 hits (the Triple Captain's and Bench Boost's
                                               extra points included), z-scored as irl_h2h
              XI sd                            sqrt(v'Sigma v), v = x + c, linearized at the reference sd s0:
                                               (v'Sigma v / s0 + s0) / 2 (exact at s0; v'Sigma v = y'y + d'(x + 3c))
              bench expected points            mu_h'(p - x)
              ownership, captain ownership     own'x / 11, cap_own'c (FFS managers, the week before)
              captain gap                      M - mu_h'c with M = mu_h's, s <= x one starter, M >= mu_h,i x_i: the
                                               best starter's expected points exactly
              transfers, hits, transfer gain   sum tin_h, hits_h, (XI expected points net of hits) - the held squad's
                                               best XI (week 1 of the plan only)
              club entropy                     each club's weight in the XI (x + c) is 0-4: an indicator per club and
                                               weight gives sum_c -(w_c / 12) log(w_c / 12) exactly
              correlation terms                -v'R+ v / 144 and v'R- v / 144 (irl_h2h's), quadratic
  plan      h2h_plan's squads, transfers, free-transfer bank, hits and chips (Wildcard per half, Free Hit, Bench Boost,
            Triple Captain; Bench Boost and Triple Captain in double gameweeks, Free Hit in blank ones); future weeks'
            expected points are each player's rate times his fixtures that week. Objective:
            sum_h gamma^h R_h - (chip option costs + (hit_price - 4) hits) x the reward's value of a point
            (its XI expected points coefficient / the reference sd), so chips and the hit price are priced as in
            h2h_plan

Trust region: outside a Wildcard or Free Hit at most `max_hits` hits a week (default 1). The reward is learned from
decisions with rarely more than 3 transfers (95th percentile) and has no information about more: optimized without the
limit it bought the whole template squad with 6 hits in GW7 (each standard deviation of ownership was worth about 7
expected points to it, and its hits coefficient was slightly positive). irl_h2h's candidate search had the same limit
implicitly (single and double transfers, the MIQP with one hit).

The demonstrations come from irl_h2h's feature cache (run `python irl_h2h.py --features-only` first).

Usage (from src/):
  python irl_plan.py                         # 3-week plan with chips, hit price 8
  python irl_plan.py --horizon 1 --no-chips  # the exact one-week decision: irl_h2h's problem without its search gap
"""

import argparse
import math
import pickle

import gurobipy as gp
import numpy as np
import torch

import config
import h2h
import h2h_plan as hp
import irl_h2h as ih

POINT_FLOOR = 1e-3  # the reward's value of a point if its XI expected points coefficient is not positive


def method_name(s, use_chips, standardize, max_hits=1):
    return ("irl_plan" + (f"_h{s.horizon}" if s.horizon != 3 else "") + ("" if use_chips else "_nochips")
            + ("_std" if standardize else "") + ("" if max_hits == 1 else f"_mh{max_hits}"))


def load_demonstrations(s_irl):
    path = config.paths("24-25").h2h_dir + "/irl_features.pkl"
    cached = pickle.loads(open(path, "rb").read())
    if cached["settings"] != ih.feature_key(s_irl):
        raise ValueError(f"{path} was built with other settings; run python irl_h2h.py --features-only")
    return cached["weeks"], cached["demos"]


def reward_coefficients(reward, scale):
    """The reward's linear coefficient on each (z-scored) feature, folding in the standardization (x - m) / sd."""
    coef = reward.coefficients()
    return np.array([coef[f] for f in ih.FEATURES]) / scale[1]


def plan_reward(m, P, V, wk, coef, squad, gw):
    """The learned reward of each week of the plan, as expressions in its variables (see the module docstring)."""
    pr, keep, H = P["pr"], P["keep"], P["H"]
    u = np.array(pr["universe"])[keep]
    n = len(u)
    ia = np.array([wk.at.get(e, -1) for e in u])
    present = ia >= 0

    def pick(vec):
        out = np.zeros(n)
        out[present] = vec[ia[present]]
        return out

    def pick2(mat):
        out = np.zeros((n, n))
        idx = np.where(present)[0]
        out[np.ix_(idx, idx)] = mat[np.ix_(ia[idx], ia[idx])]
        return out

    own, cap_own, Rp, Rn = pick(wk.own), pick(wk.cap_own), pick2(wk.rho_pos_low), pick2(wk.rho_neg_high)
    sigma, diag = pr["sigma"][np.ix_(keep, keep)], pr["diag"][keep]
    vals, vecs = np.linalg.eigh(sigma - np.diag(diag))
    big = vals > 1e-9 * max(vals.max(), 1e-12)
    L = vecs[:, big] * np.sqrt(vals[big])
    rm, rs = wk.ref_mean, wk.ref_std  # XI mean, XI sd, bench mean
    s0 = rm[1]
    hold = h2h.pick_lineup(sorted(squad), pr["mu_map"], wk.pos)
    hold_mean = float(ih.lineup_vec(wk, hold) @ wk.mu)
    clubs = sorted(set(P["club"]))
    g = {k: (-(k / 12) * math.log(k / 12) if k else 0.0) for k in range(5)}
    out = []
    for h in range(H):
        x, c, t, y, p = V["x"][h], V["c"][h], V["t"][h], V["y"][h], V["p"][h]
        mu = P["mu"][h]
        v = x + c
        xm = mu @ (x + c + t + y) - ih.HIT * V["hits"][h]
        z = m.addMVar(L.shape[1], lb=-gp.GRB.INFINITY)
        m.addConstr(z == L.T @ v)
        var = z @ z + diag @ x + (3 * diag) @ c
        sd = (var / s0 + s0) / 2
        bench = mu @ (p - x)
        sel = m.addMVar(n, vtype=gp.GRB.BINARY)
        best = m.addMVar(1, lb=-gp.GRB.INFINITY)
        m.addConstr(sel <= x)
        m.addConstr(sel.sum() == 1)
        m.addConstr(best.sum() == mu @ sel)
        m.addConstr(mu * x <= best)
        ent = 0
        for cl in clubs:
            idx = np.where(P["club"] == cl)[0]
            ind = m.addMVar(5, vtype=gp.GRB.BINARY)
            m.addConstr(ind.sum() == 1)
            m.addConstr(v[idx].sum() == np.arange(5) @ ind)
            ent += np.array([g[k] for k in range(5)]) @ ind
        feats = [(xm - rm[0]) / rs[0], (sd - rm[1]) / rs[1], (bench - rm[2]) / rs[2], own @ x / 11, cap_own @ c,
                 best.sum() - mu @ c, V["tin"][h].sum(), V["hits"][h], (xm - hold_mean) if h == 0 else 0, ent,
                 -(v @ Rp @ v) / 144, (v @ Rn @ v) / 144]
        out.append(sum(cf * f for cf, f in zip(coef, feats) if abs(cf) > 1e-9 and not (isinstance(f, int) and f == 0)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--no-chips", action="store_true")
    parser.add_argument("--standardize", action="store_true", help="irl_h2h's standardized features")
    parser.add_argument("--hit-price", type=float, default=8.0)
    parser.add_argument("--max-hits", type=int, default=1, help="hits a week outside a Wildcard / Free Hit")
    parser.add_argument("--gws", help="e.g. 6-38 (default: the whole season from GW6)")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    s = hp.Settings(horizon=args.horizon, hit_price=args.hit_price)
    s_irl = ih.Settings(standardize=args.standardize)
    use_chips = not args.no_chips
    method = method_name(s, use_chips, args.standardize, args.max_hits)
    torch.set_num_threads(s_irl.threads)
    weeks, demos = load_demonstrations(s_irl)
    inp0 = h2h.Inputs(s)
    ffs = ih.FFS(s_irl, inp0.own)
    reward = ih.Reward()
    state = {"fitted": False}

    def decide(gw, inp, s_, squad, ft, bank, chips):
        torch.manual_seed(s_irl.seed + gw)
        demo_weeks = list(range(s_irl.first_demo_gw, gw))
        scale = (np.zeros(len(ih.FEATURES)), np.ones(len(ih.FEATURES)))
        if s_irl.standardize:
            pooled = np.vstack([demos[t][k] for t in demo_weeks for k in ("expert", "contrast")])
            scale = (pooled.mean(0), np.where(pooled.std(0) > 1e-9, pooled.std(0), 1.0))
        scaled = {t: {k: (demos[t][k] - scale[0]) / scale[1] for k in ("expert", "contrast")} for t in demo_weeks}
        loss = ih.fit_reward(reward, scaled, demo_weeks, s_irl, s_irl.steps_next if state["fitted"] else s_irl.steps_first)
        state["fitted"] = True
        coef = reward_coefficients(reward, scale)
        wk = ih.Week(gw, inp, ffs, s_irl, s_)
        wk.ref_mean, wk.ref_std = weeks[gw]
        point = max(coef[ih.FEATURES.index("xi_mean")] / wk.ref_std[0], POINT_FLOOR)  # the reward's value of a point

        P = hp.plan_setup(gw, inp, s_, squad, bank, chips)
        m = gp.Model(env=h2h._gurobi_env())
        m.Params.TimeLimit = s_.plan_time_limit
        m.Params.NonConvex = 2
        V = hp.plan_variables(m, P, gw, ft, use_chips)
        m.addConstr(V["hits"] <= args.max_hits)  # the trust region (Wildcard transfers are not hits)
        R = plan_reward(m, P, V, wk, coef, squad, gw)
        obj = 0
        for h in range(P["H"]):
            obj += s_.gamma ** h * R[h]
            obj -= point * (s_.hit_price - ih.HIT) * s_.gamma ** h * V["hits"][h]
            obj -= point * sum(hp.chip_option_cost(k, gw, h, s_, P["later"]) * V["chip"][k][h] for k in hp.CHIPS)
        m.setObjective(obj, gp.GRB.MAXIMIZE)
        m.optimize()
        if m.SolCount == 0:
            raise RuntimeError(f"IRL plan infeasible at GW{gw} (status {m.Status})")
        return hp.play_plan(gw, inp, s_, P, V, m, squad, ft, chips,
                            {"irl_loss": loss, "coefficients": dict(zip(ih.FEATURES, coef.round(4))),
                             "point_value": point, "mip_gap": m.MIPGap})

    hp.DECISIONS[method] = decide
    gws = None
    if args.gws:
        lo, _, hi = args.gws.partition("-")
        gws = range(int(lo), int(hi or lo) + 1)
    rollout, inp = hp.run(s, method, gws, args.recompute)
    summary, _, _ = h2h.evaluate({hp.label(method, s): rollout}, inp)
    print(summary.to_string())


if __name__ == "__main__":
    main()
