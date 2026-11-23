"""Two more decisions for the 2024-25 head-to-head league (h2h.py): a direct Prob(beat) optimizer and a multi-week planner
with hits and chips. Both are rolled through the season like h2h.py's base and MVT, against the same opponents.

saa   Sample average approximation of Haugh & Singal's objective itself: the squad, XI and captain that beat the
      opponent's G^(r') in the most of n_saa Monte Carlo scenarios (max sum_s z_s, v'delta_s - G_s >= -M_s (1 - z_s)),
      under the same rules as h2h.py (budget, at most the free transfers, 3 per club, no chips). The scenarios are drawn
      apart from the n_mc draws its Prob(beat) is estimated on, and the MVT's lambda-grid squads are its MIP starts. It
      transfers when its Prob(beat) beats holding's by transfer_margin, like the MVT.

plan  A rolling-horizon plan over `horizon` gameweeks (only the first is played, the plan is solved again each week):
        squad b_h (persistent) and playing squad p_h per week, p_h = b_h unless the Free Hit is played (then b_h = b_{h-1}
        and p_h is any legal squad for that week); transfers t_h >= b_h - b_{h-1}; free transfers f_h banked up to 5,
        n_h = free_h + hits_h + wildcard_h, free_h <= f_h, f_{h+1} <= f_h - free_h + 1; a hit costs 4 points
        chips (2024-25): a Wildcard per half (its transfers are free), one Free Hit, Bench Boost (the bench scores) and
        Triple Captain (the captain x3); at most one a week
        objective: sum_h gamma^h (mu_h'(XI + captain [+ captain] [+ bench]) - 4 hits_h) - chip option costs
      mu_h for a later week is the player's current expected points per match (pred / fixtures at the deadline) times
      his number of fixtures that week, so blank and double gameweeks are planned for; fixture difficulty is not (the
      structural model's own predictions for later weeks were fitted on data after the deadline). A chip carries an
      option cost, its typical gain in an ordinary week (chip_cost), so it is played when it beats that; the cost falls
      to 0 as the gameweeks left to play it (in its half, for the Wildcard) run out.

Hits are deducted from the plan's actual points; Triple Captain and Bench Boost score as in FPL (h2h.lineup_points).

Usage (from src/):
  python h2h_plan.py --methods saa plan
"""

import argparse
import pickle
from dataclasses import asdict, dataclass

import gurobipy as gp
from scipy.stats import norm
import numpy as np
import pandas as pd

import config
import h2h

HIT = 4.0
# a denser lambda grid where lambda* falls (it was 0 in 23 of 33 gameweeks, never above 0.16, on h2h's 11-value grid)
DENSE_GRID = (0.0, 0.001, 0.002, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.16, 0.3, 1.0)
CHIPS = ("wc", "fh", "bb", "tc")


@dataclass
class Settings(h2h.Settings):
    n_saa: int = 1000
    saa_time_limit: int = 180
    horizon: int = 3
    gamma: float = 0.9
    plan_shortlist: int = 40  # candidates per position for the plan (by expected points over the horizon), plus the squad
    plan_time_limit: int = 120
    chip_cost: tuple = (("wc", 15.0), ("fh", 12.0), ("bb", 8.0), ("tc", 8.0))  # typical gain in an ordinary week
    chip_decay_weeks: int = 10  # the option cost falls linearly to 0 over the last this many weeks a chip can be played
    # Bench Boost and Triple Captain only in double gameweeks, the Free Hit only in blank ones (fewer than 20 clubs
    # play), while such a week is left; the fixture list is the season's final one (rescheduled matches included)
    chip_weeks: bool = True
    # a hit's cost in the plan's objective (the actual score still loses 4): the players whose predicted gain looks
    # largest are the ones most likely over-predicted, so at 4 the plan took a hit in most gameweeks (36 in GW6-38)
    hit_price: float = 4.0
    mvt_plan_time_limit: int = 60  # per lambda (mvt_plan)
    # later weeks' expected points adjusted to each fixture's strength: the player's rate per match at this week's
    # fixtures, moved to each later fixture by exp(b_pos (Elo - opponent Elo) / 100 + h_pos home), Elo frozen at the
    # deadline, (b, h) fitted on the previous season's predictions (elo_multipliers). 1-3 weeks ahead it lowers the
    # error against the points scored and lifts the top-60 forecast's points by 4-5% in both seasons (rate x fixtures
    # otherwise; FPL's fixture difficulty does almost as well, bookmaker odds are not known weeks ahead)
    elo_forecast: bool = False
    # mvt_plan: weight a later week's expected points by how much a point moves that week's chance of beating its
    # known opponent, relative to this week's (phi(d / s) / s at the expected score difference d, clipped to
    # [0.25, 4]); the aim is to win matches, not points
    win_weights: bool = False
    # mvt_plan: choose lambda on an independent set of n_mc draws (the reported Prob(beat) stays on pr's draws), so a
    # denser grid does not pick a lambda for its Monte Carlo noise
    lambda_select_draws: bool = False


# ---------------------------------------------------------------------------- saa
def saa_decision(gw, inp, s, squad, ft, bank, chips):
    """The direct Prob(beat) squad (or holding), at most ft transfers, no chips."""
    pr = h2h.gameweek_problem(gw, inp, s, squad, bank, inp.opponent_of[gw])
    hold = h2h.pick_lineup(sorted(squad), pr["mu_map"], inp.position)
    hold_v = h2h.lineup_vector(hold, pr)
    prob_hold = float((pr["delta"] @ hold_v - pr["G"] > 0).mean())
    sense = 1 if pr["mu"] @ hold_v - pr["G"].mean() >= 0 else -1
    starts = [sol for lam in s.lambda_grid if (sol := h2h.solve(pr, ft, sense, lam, s)) is not None]

    rng = np.random.default_rng(s.seed + gw + 100_000)
    d_fit = rng.multivariate_normal(pr["mu"], pr["sigma"], size=s.n_saa, method="eigh")
    k = min(max(int(np.ceil((1 - s.r_pct) * len(pr["W_o"]))), 1), len(pr["W_o"]))
    G_fit = np.sort(d_fit @ pr["W_o"].T, axis=1)[:, -k]
    low = np.sort(d_fit, axis=1)
    M = np.maximum(G_fit - (low[:, :h2h.N_STARTERS].sum(axis=1) + np.minimum(low[:, 0], 0)), 0) + 1.0

    model = h2h.build_gurobi(pr, ft, 1, s)
    m, x, c, w = model["m"], model["x"], model["c"], model["w"]
    m.Params.TimeLimit = s.saa_time_limit
    z = m.addMVar(s.n_saa, vtype=gp.GRB.BINARY)
    m.addConstr(d_fit @ (x + c) - G_fit >= -M * (1 - z))
    m.setObjective(z.sum(), gp.GRB.MAXIMIZE)
    if starts:
        sw, sv = max(starts, key=lambda sol: (d_fit @ sol[1] - G_fit > 0).sum())
        w.Start, x.Start, c.Start = sw, (sv > 0).astype(float), (sv == 2).astype(float)
        z.Start = (d_fit @ sv - G_fit > 0).astype(float)
    m.optimize()
    adopt, prob, fit = False, prob_hold, np.nan
    if m.SolCount:
        sw, sv = np.round(w.X), np.round(x.X) + np.round(c.X)
        prob_saa = float((pr["delta"] @ sv - pr["G"] > 0).mean())
        fit = float((d_fit @ sv - G_fit > 0).mean())
        adopt = prob_saa > prob_hold + s.transfer_margin
    if adopt:
        new_squad, lineup = h2h.lineup_from_solution(sw, sv, pr, inp)
        prob = prob_saa
    else:
        new_squad, lineup = sorted(squad), hold
    row = h2h.finish(gw, inp, pr, squad, new_squad, lineup, ft, prob,
                     {"made_transfer": adopt, "prob_hold": prob_hold, "saa_fit_share": fit,
                      "saa_status": m.Status, "chip": None, "hits": 0})
    return row, chips


# ---------------------------------------------------------------------------- plan
def fixtures_per_week(inp, gws):
    """{gw: {club: number of fixtures}}."""
    o = inp.opponents[inp.opponents["round"].isin(gws)]
    return {g: d.groupby("team").size().to_dict() for g, d in o.groupby("round")}


PREVIOUS = {"24-25": ("23-24", "22-23"), "23-24": ("22-23", None)}  # season: (previous season, its training history)
_ELO = {}


def elo_multipliers(season):
    """{pos: (b, h)}: log(pred per match / the player's mean) ~ b (Elo - opponent Elo) / 100 + h home, by position,
    fitted on the previous season's structural predictions (pred > 0.3)."""
    if season not in _ELO:
        prev, hist = PREVIOUS[season]
        p = pd.read_csv(config.output_path(prev, (hist,) if hist else ()))
        x = pd.read_csv(f"{config.DATA}/{prev}/players.csv", usecols=["round", "fpl_id", "fixture", "was_home", "elo",
                                                                     "opp_elo"], low_memory=False)
        d = p[p["has_target"]].merge(x, on=["round", "fpl_id", "fixture"])
        d = d[d["pred"] > 0.3]
        y = np.log(d["pred"]) - np.log(d.groupby("fpl_id")["pred"].transform("mean"))
        out = {}
        for pos, g in d.groupby("pos"):
            X = np.column_stack([np.ones(len(g)), (g["elo"] - g["opp_elo"]) / 100, g["was_home"]])
            out[pos] = tuple(np.linalg.lstsq(X, y[g.index], rcond=None)[0][1:])
        _ELO[season] = out
    return _ELO[season]


def fixture_list(inp):
    """(round, team, opp, home) for every fixture of the season (two rows each), from the fixture list."""
    if getattr(inp, "_fixtures", None) is None:
        src = config.paths(inp.league_season).vaastav_cache
        names = pd.read_csv(f"{src}/teams.csv").set_index("id")["name"]
        fx = pd.read_csv(f"{src}/fixtures.csv").dropna(subset=["event"])
        fx["event"] = fx["event"].astype(int)
        inp._fixtures = pd.concat([
            pd.DataFrame({"round": fx["event"], "team": fx["team_h"].map(names), "opp": fx["team_a"].map(names), "home": 1}),
            pd.DataFrame({"round": fx["event"], "team": fx["team_a"].map(names), "opp": fx["team_h"].map(names), "home": 0})],
            ignore_index=True)
    return inp._fixtures


def elo_at_deadline(gw, inp):
    """{club: Elo} known at gameweek gw's deadline: its pre-match Elo for gw, else its latest earlier one."""
    if getattr(inp, "_elo_rows", None) is None:
        d = pd.read_csv(f"{config.DATA}/{inp.league_season}/players.csv", usecols=["round", "team", "elo"],
                        low_memory=False)
        inp._elo_rows = d.dropna().drop_duplicates(["round", "team"])
    d = inp._elo_rows[inp._elo_rows["round"] <= gw].sort_values("round")
    return d.drop_duplicates("team", keep="last").set_index("team")["elo"].to_dict()


def fixture_strength(gw, weeks, clubs, pos, inp, season):
    """(len(weeks), players): the sum over each player's fixtures in each week of exp(b (Elo - opp Elo) / 100 + h home),
    Elo frozen at gw's deadline (0 in a blank week, two terms in a double)."""
    coef = elo_multipliers(season)
    elo = elo_at_deadline(gw, inp)
    fx = fixture_list(inp)
    out = np.zeros((len(weeks), len(clubs)))
    for j, w in enumerate(weeks):
        f = fx[fx["round"] == w]
        by_club = {c: list(zip(g["opp"], g["home"])) for c, g in f.groupby("team")}
        for i, (club, p) in enumerate(zip(clubs, pos)):
            b, h = coef.get(p, (0.0, 0.0))
            out[j, i] = sum(np.exp(b * (elo.get(club, 1500) - elo.get(o, 1500)) / 100 + h * home)
                            for o, home in by_club.get(club, []))
    return out


def horizon_mu(gw, pr, inp, H, return_rate=False, s=None):
    """(H, players) expected points: week gw's mu, then each player's mu per match times his fixtures that week
    (and the per-match rate with return_rate); with s.elo_forecast each later fixture is weighted by its strength
    (fixture_strength) relative to this week's."""
    week = inp.week(gw)
    hist = inp.preds[inp.preds["round"] < gw].sort_values("round").drop_duplicates("fpl_id", keep="last")
    rate_hist = pd.Series((hist["pred"] / hist["n_fixtures"].clip(lower=1)).to_numpy(), index=hist["fpl_id"])
    fx = fixtures_per_week(inp, range(gw, gw + H))
    rate = np.array([
        pr["mu"][i] / week.at[e, "n_fixtures"] if e in week.index and week.at[e, "n_fixtures"] > 0
        else rate_hist.get(e, 0.0) for i, e in enumerate(pr["universe"])])
    mu = np.zeros((H, len(rate)))
    mu[0] = pr["mu"]
    if s is not None and s.elo_forecast and H > 1:
        S = fixture_strength(gw, range(gw, gw + H), pr["club"], pr["pos"], inp, inp.league_season)
        n0 = np.array([fx.get(gw, {}).get(c, 0) for c in pr["club"]])
        neutral = np.where(S[0] > 0, rate * np.maximum(n0, 1) / np.where(S[0] > 0, S[0], 1), rate)  # rate at strength 1
        for h in range(1, H):
            mu[h] = neutral * S[h]
        return (mu, rate) if return_rate else mu
    for h in range(1, H):
        n = fx.get(gw + h, {})
        mu[h] = rate * np.array([n.get(c, 0) for c in pr["club"]])
    return (mu, rate) if return_rate else mu


def later_chip_values(gw, H, pr, rate, inp, squad):
    """{chip: best estimated value in a week after the horizon} for Triple Captain (the squad's best captain: his rate
    times his fixtures that week) and Bench Boost (the squad's rule-based bench that week), each over the weeks it can
    still be played; 0 when none is left."""
    fx = fixtures_per_week(inp, range(gw + H, 39))
    idx = [pr["at"][e] for e in squad if e in pr["at"]]
    out = {"tc": 0.0, "bb": 0.0}
    for g, n in fx.items():
        val = {pr["universe"][i]: rate[i] * n.get(pr["club"][i], 0) for i in idx}
        out["tc"] = max(out["tc"], max(val.values(), default=0.0))
        bench = h2h.pick_lineup(list(val), val, inp.position)[3]
        out["bb"] = max(out["bb"], sum(val[e] for e in bench))
    return out


def chips_available(gw, chips_used, fx=None):
    """{chip: [the gameweeks it may be played in]} from the 2024-25 rules (a Wildcard per half); with fx (fixtures per
    week) Bench Boost and Triple Captain are kept to double gameweeks and the Free Hit to blank ones while one is left."""
    out = {"wc": [g for g in range(gw, 39) if not chips_used.get("wc1" if g <= 19 else "wc2")]}
    weeks = list(range(gw, 39))
    special = {"bb": weeks, "tc": weeks, "fh": weeks}
    if fx is not None:
        double = [g for g in weeks if any(v >= 2 for v in fx.get(g, {}).values())]
        blank = [g for g in weeks if len(fx.get(g, {})) < 20]
        special = {"bb": double or weeks, "tc": double or weeks, "fh": blank or weeks}
    for c in ("fh", "bb", "tc"):
        out[c] = [] if chips_used.get(c) else special[c]
    return out


def chip_option_cost(chip, gw, h, s, later=None):
    """The chip's option cost when played in week gw + h: the larger of its typical gain in an ordinary week
    (chip_cost, falling to 0 over the last chip_decay_weeks weeks in which it can be played: its half, for the
    Wildcard) and its best estimated value in a week after the horizon (later_chip_values: Triple Captain and Bench
    Boost wait for a coming double gameweek)."""
    g = gw + h
    last = 19 if chip == "wc" and g <= 19 else 38
    typical = dict(s.chip_cost)[chip] * min(1.0, max(last - g, 0) / s.chip_decay_weeks)
    return max(typical, (later or {}).get(chip, 0.0))


def plan_setup(gw, inp, s, squad, bank, chips):
    """The gameweek's problem, the horizon, its expected points and the shortlist the plan chooses from."""
    pr = h2h.gameweek_problem(gw, inp, s, squad, bank, inp.opponent_of[gw])
    H = min(s.horizon, 38 - gw + 1)
    mu_all, rate = horizon_mu(gw, pr, inp, H, return_rate=True, s=s)
    later = later_chip_values(gw, H, pr, rate, inp, squad)
    pos_all, owned_all = pr["pos"], pr["owned"]
    keep = set(np.where(owned_all > 0)[0])
    total = mu_all.sum(axis=0)
    for p in h2h.SQUAD_SLOTS:
        idx = np.where(pos_all == p)[0]
        keep |= set(idx[np.argsort(-total[idx])[:s.plan_shortlist]])
    keep = np.array(sorted(keep))
    avail = chips_available(gw, chips, fixtures_per_week(inp, range(gw, 39)) if s.chip_weeks else None)
    return {"pr": pr, "H": H, "keep": keep, "mu": mu_all[:, keep], "pos": pos_all[keep], "club": pr["club"][keep],
            "price": pr["price"][keep], "owned": owned_all[keep], "avail": avail, "later": later}


def plan_variables(m, P, gw, ft, use_chips=True):
    """The plan's variables and FPL rules over P["H"] weeks (see the module docstring): {b, p, x, c, t, y, tin, chip,
    free, hits, wctr, f}. use_chips=False keeps every chip off."""
    H, pos, club, price, owned = P["H"], P["pos"], P["club"], P["price"], P["owned"]
    n = len(pos)
    B = lambda: m.addMVar((H, n), vtype=gp.GRB.BINARY)  # noqa: E731
    b, p_, x, c, t, y, tin = B(), B(), B(), B(), B(), B(), B()
    chip = {k: m.addMVar(H, vtype=gp.GRB.BINARY) for k in CHIPS}
    free, hits, wctr = (m.addMVar(H, vtype=gp.GRB.INTEGER, lb=0, ub=15) for _ in range(3))
    f = m.addMVar(H + 1, vtype=gp.GRB.INTEGER, lb=0, ub=h2h.FT_CAP)
    m.addConstr(f[0] == ft)
    for h in range(H):
        for sq in (b[h], p_[h]):
            m.addConstr(sq.sum() == 15)
            for q, k in h2h.SQUAD_SLOTS.items():
                m.addConstr(sq[np.where(pos == q)[0]].sum() == k)
            for team in np.unique(club):
                m.addConstr(sq[np.where(club == team)[0]].sum() <= h2h.MAX_PER_CLUB)
            m.addConstr(price @ sq <= P["pr"]["budget"])
        m.addConstr(p_[h] - b[h] <= chip["fh"][h])
        m.addConstr(b[h] - p_[h] <= chip["fh"][h])
        prev = owned if h == 0 else b[h - 1]
        m.addConstr(tin[h] >= b[h] - prev)
        m.addConstr(tin[h].sum() <= 15 * (1 - chip["fh"][h]))
        m.addConstr(tin[h].sum() == free[h] + hits[h] + wctr[h])
        m.addConstr(free[h] <= f[h])
        m.addConstr(wctr[h] <= 15 * chip["wc"][h])
        m.addConstr(f[h + 1] <= f[h] - free[h] + 1)
        m.addConstr(x[h] <= p_[h])
        m.addConstr(x[h].sum() == h2h.N_STARTERS)
        for q, k in h2h.FORMATION_MIN.items():
            n_q = x[h][np.where(pos == q)[0]].sum()
            m.addConstr(n_q == k) if q == "GK" else m.addConstr(n_q >= k)
        m.addConstr(c[h] <= x[h])
        m.addConstr(c[h].sum() == 1)
        m.addConstr(t[h] <= c[h])
        m.addConstr(t[h].sum() <= chip["tc"][h])
        m.addConstr(y[h] <= p_[h] - x[h])
        m.addConstr(y[h] <= chip["bb"][h])
        m.addConstr(sum(chip[k][h] for k in CHIPS) <= 1)
        for k in CHIPS:
            if not use_chips or gw + h not in P["avail"][k]:
                m.addConstr(chip[k][h] == 0)
    for k in ("fh", "bb", "tc"):
        m.addConstr(chip[k].sum() <= 1)
    for half in (range(gw, 20), range(20, 39)):  # a Wildcard per half
        hs = [h for h in range(H) if gw + h in half]
        if hs:
            m.addConstr(sum(chip["wc"][h] for h in hs) <= 1)
    return {"b": b, "p": p_, "x": x, "c": c, "t": t, "y": y, "tin": tin, "chip": chip, "free": free, "hits": hits,
            "wctr": wctr, "f": f}


def play_plan(gw, inp, s, P, V, m, squad, ft, chips, extra=None):
    """Play the solved plan's first week: (rollout row, chips used after it)."""
    pr, keep = P["pr"], P["keep"]
    u = np.array(pr["universe"])[keep]
    played = {k: bool(round(V["chip"][k].X[0])) for k in CHIPS}
    base_sq = sorted(u[np.round(V["b"].X[0]) > 0.5].tolist())
    play_sq = u[np.round(V["p"].X[0]) > 0.5].tolist()
    starters = u[np.round(V["x"].X[0]) > 0.5].tolist()
    captain = u[np.argmax(np.round(V["c"].X[0]))]
    mu_map = pr["mu_map"]
    vice = next(e for e in sorted(starters, key=lambda e: -mu_map.get(e, 0)) if e != captain)
    rule_bench = h2h.pick_lineup(play_sq, mu_map, inp.position)[3]
    bench = [e for e in rule_bench if e not in starters] + [e for e in play_sq if e not in starters and e not in rule_bench]
    lineup = (starters, captain, vice, bench)
    n_tr = int(round(V["tin"].X[0].sum()))
    n_hits = int(round(V["hits"].X[0]))
    week = inp.week(gw)
    pred, pts = h2h.lineup_points(lineup, week, inp.position, captain_mult=3.0 if played["tc"] else 2.0,
                                  bench_boost=played["bb"])
    v = h2h.lineup_vector(lineup, pr)
    if played["tc"]:
        v[pr["at"][captain]] = 3.0
    if played["bb"]:
        for e in bench:
            v[pr["at"][e]] = 1.0
    prob = float((pr["delta"] @ v - HIT * n_hits - pr["G"] > 0).mean())
    used = dict(chips)
    name = None
    for k, on in played.items():
        if on:
            name = k
            used["wc1" if k == "wc" and gw <= 19 else "wc2" if k == "wc" else k] = gw
    row = h2h.finish(gw, inp, pr, squad, base_sq, lineup, ft, prob,
                     {"chip": name, "hits": n_hits, "plan_status": m.Status, "plan_objective": m.ObjVal,
                      "chip_costs": {k: chip_option_cost(k, gw, 0, s, P["later"]) for k in CHIPS},
                      "playing_squad": sorted(play_sq),
                      "plan_chips": {k: V["chip"][k].X.round().tolist() for k in CHIPS},
                      "plan_transfers": [int(round(V["tin"].X[h].sum())) for h in range(P["H"])], **(extra or {})})
    row["n_transfers"] = n_tr
    row["pred"], row["points"] = pred - HIT * n_hits, pts - HIT * n_hits
    row["ft_after"] = min(h2h.FT_CAP, ft - int(round(V["free"].X[0])) + 1)
    return row, used


def plan_decision(gw, inp, s, squad, ft, bank, chips):
    """Solve the rolling-horizon plan (discounted expected points minus hits and chip option costs) and play its
    first week."""
    P = plan_setup(gw, inp, s, squad, bank, chips)
    m = gp.Model(env=h2h._gurobi_env())
    m.Params.TimeLimit = s.plan_time_limit
    V = plan_variables(m, P, gw, ft)
    obj = 0
    for h in range(P["H"]):
        obj += s.gamma ** h * (P["mu"][h] @ (V["x"][h] + V["c"][h] + V["t"][h] + V["y"][h]) - s.hit_price * V["hits"][h])
        obj -= sum(chip_option_cost(k, gw, h, s, P["later"]) * V["chip"][k][h] for k in CHIPS)
    m.setObjective(obj, gp.GRB.MAXIMIZE)
    m.optimize()
    if m.SolCount == 0:
        raise RuntimeError(f"plan infeasible at GW{gw} (status {m.Status})")
    return play_plan(gw, inp, s, P, V, m, squad, ft, chips)


def win_weights(gw, P, inp, s, squad):
    """Per week of the plan, how much an expected point moves the chance of beating that week's opponent, relative to
    this week's: phi(d / sd) / sd at d = our held squad's best XI minus the opponent's latest squad's (expected points,
    sd from Sigma over both XIs), this week's from the Monte Carlo of (our score - G); clipped to [0.25, 4]."""
    pr, keep, H = P["pr"], P["keep"], P["H"]
    mu_full = np.zeros((H, len(pr["universe"])))
    mu_full[:, keep] = P["mu"]
    hold = h2h.pick_lineup(sorted(squad), pr["mu_map"], inp.position)
    v0 = h2h.lineup_vector(hold, pr)
    diff = pr["delta"] @ v0 - pr["G"]
    slope0 = norm.pdf(diff.mean() / diff.std()) / diff.std()
    out = [1.0]
    for h in range(1, H):
        mu_map = dict(zip(pr["universe"], mu_full[h]))
        ours = h2h.lineup_vector(h2h.pick_lineup(sorted(squad), mu_map, inp.position), pr)
        opp_squad = inp.league.squad_players(inp.opponent_of[gw + h], gw - 1) or set()
        their_lineup = h2h.pick_lineup(sorted(opp_squad), mu_map, inp.position)
        theirs = h2h.lineup_vector(their_lineup, pr)
        d = mu_full[h] @ (ours - theirs)
        if s.opponent_chips:  # his expected Triple Captain and Bench Boost gain that week
            pc = h2h.opponent_chip_probs(inp, inp.opponent_of[gw + h], gw + h, gw, s.opponent_chips)
            d -= pc.get("tc", 0.0) * mu_map.get(their_lineup[1], 0.0)
            d -= pc.get("bb", 0.0) * sum(mu_map.get(e, 0.0) for e in their_lineup[3])
        sd = np.sqrt(ours @ pr["sigma"] @ ours + theirs @ pr["sigma"] @ theirs)
        out.append(float(np.clip(norm.pdf(d / sd) / sd / slope0, 0.25, 4.0)))
    return np.array(out)


def mvt_plan_decision(gw, inp, s, squad, ft, bank, chips):
    """The MVT inside the plan: this week mean - sense lambda (variance - 2 cov(delta, G)) on the multipliers
    v = x + c + t + y (Triple Captain and Bench Boost included; v_i^2 = x + 3c + 5t + y), later weeks discounted
    expected points, hits at hit_price and chip option costs as in plan_decision; the plan is solved for every lambda
    of the grid and the one whose first week beats G^(r') in most Monte Carlo draws is played."""
    P = plan_setup(gw, inp, s, squad, bank, chips)
    pr, keep, H = P["pr"], P["keep"], P["H"]
    m = gp.Model(env=h2h._gurobi_env())
    m.Params.TimeLimit = s.mvt_plan_time_limit
    m.Params.NonConvex = 2
    V = plan_variables(m, P, gw, ft)
    x0, c0, t0, y0 = V["x"][0], V["c"][0], V["t"][0], V["y"][0]
    v0 = x0 + c0 + t0 + y0
    diag = pr["diag"][keep]
    vals, vecs = np.linalg.eigh(pr["sigma"][np.ix_(keep, keep)] - np.diag(diag))
    big = vals > 1e-9 * max(vals.max(), 1e-12)
    L = vecs[:, big] * np.sqrt(vals[big])
    z = m.addMVar(L.shape[1], lb=-gp.GRB.INFINITY)
    m.addConstr(z == L.T @ v0)
    variance = z @ z + diag @ (x0 + 3 * c0 + 5 * t0 + y0)
    mean0, cov0 = P["mu"][0] @ v0, pr["cov_g"][keep] @ v0
    weights = win_weights(gw, P, inp, s, squad) if s.win_weights else np.ones(H)
    rest = 0
    for h in range(H):
        if h:
            rest += s.gamma ** h * weights[h] * (P["mu"][h] @ (V["x"][h] + V["c"][h] + V["t"][h] + V["y"][h]))
        rest -= s.gamma ** h * s.hit_price * V["hits"][h]
        rest -= sum(chip_option_cost(k, gw, h, s, P["later"]) * V["chip"][k][h] for k in CHIPS)
    hold = h2h.pick_lineup(sorted(squad), pr["mu_map"], inp.position)
    hold_v = h2h.lineup_vector(hold, pr)
    sense = 1 if pr["mu"] @ hold_v - pr["G"].mean() >= 0 else -1

    def week0_vector():
        v = np.zeros(len(pr["universe"]))
        v[keep] = np.round(x0.X) + np.round(c0.X) + np.round(t0.X) + np.round(y0.X)
        return v

    d_sel, G_sel = pr["delta"], pr["G"]
    if s.lambda_select_draws:
        rng = np.random.default_rng(s.seed + gw + 300_000)
        d_sel = rng.multivariate_normal(pr["mu"], pr["sigma"], size=s.n_mc, method="eigh")
        k = min(max(int(np.ceil((1 - s.r_pct) * len(pr["W_o"]))), 1), len(pr["W_o"]))
        G_sel = np.sort(d_sel @ pr["W_o"].T, axis=1)[:, -k]
    frontier = []
    for lam in s.lambda_grid:
        m.setObjective(mean0 - sense * lam * (variance - 2 * cov0) + rest, gp.GRB.MAXIMIZE)
        m.optimize()
        if m.SolCount == 0:
            continue
        v = week0_vector()
        hit_pts = HIT * round(V["hits"].X[0])  # a hit's real cost, in every draw (it was left out at first: 25 hits)
        frontier.append({"lambda": lam, "prob_beat": float((d_sel @ v - hit_pts - G_sel > 0).mean()),
                         "mean": float(pr["mu"] @ v), "status": m.Status})
    if not frontier:
        raise RuntimeError(f"MVT plan infeasible at GW{gw}")
    best = max(frontier, key=lambda r: r["prob_beat"])["lambda"]
    m.setObjective(mean0 - sense * best * (variance - 2 * cov0) + rest, gp.GRB.MAXIMIZE)
    m.optimize()
    return play_plan(gw, inp, s, P, V, m, squad, ft, chips,
                     {"lambda_star": best, "sense": sense, "frontier": frontier, "win_weights": weights.tolist(),
                      "prob_hold": float((pr["delta"] @ hold_v - pr["G"] > 0).mean())})


# ---------------------------------------------------------------------------- the season
DECISIONS = {"saa": saa_decision, "plan": plan_decision, "mvt_plan": mvt_plan_decision}


def label(method, s):
    """The rollout's name: the method, with the plan's hit price when it is not the real 4."""
    planned = method in ("plan", "mvt_plan") or method.startswith("irl_plan")
    return (method + (f"_hit{s.hit_price:g}" if planned and s.hit_price != HIT else "")
            + ("_elo" if planned and s.elo_forecast else "") + ("_win" if method == "mvt_plan" and s.win_weights else "")
            + ("_lamdense" if method == "mvt_plan" and s.lambda_grid == DENSE_GRID else "")
            + ("_lamsel" if method == "mvt_plan" and s.lambda_select_draws else ""))


def run(s: Settings, method, gws=None, recompute=False, verbose=True):
    """A rolling season with chips carried as state (squad, free transfers, bank, chips used), cached per gameweek."""
    inp = h2h.Inputs(s)
    path = s.cache(label(method, s))
    cache = (pickle.loads(path.read_bytes()) if path.exists() and not recompute
             else {"settings": asdict(s), "rows": {}})
    cache["settings"].setdefault("hit_price", HIT)  # added later
    for k in ("elo_forecast", "win_weights"):
        cache["settings"].setdefault(k, False)
    cache["settings"].setdefault("opponent_chips", "")
    cache["settings"].setdefault("lambda_select_draws", False)
    cache["settings"].setdefault("own_team_id", 0)
    cache["settings"].setdefault("opponent_fit", "personal")
    for k, v in (("benchmark", "opponent"), ("elite_k", 4), ("elite_mix", 0.0)):
        cache["settings"].setdefault(k, v)
    if cache["settings"] != asdict(s):
        raise ValueError(f"{path} was made with other settings; delete it or pass recompute=True")
    gws = list(gws or range(s.start_gw, s.end_gw + 1))
    squad = set(inp.league.squad_players(inp.own, s.start_gw - 1))
    ft, bank = inp.league.free_transfers(inp.own, s.start_gw), 0.0
    import h2h_chips  # the chips the manager had already played before the first gameweek
    hist = h2h_chips.chip_histories(inp.picks[inp.picks["team_id"] == inp.own])
    chips = h2h_chips.used_before(hist, s.start_gw)
    for gw in range(s.start_gw, max(gws) + 1):
        if gw not in cache["rows"]:
            row, used = DECISIONS[method](gw, inp, s, squad, ft, bank, chips)
            row["chips_after"] = used
            cache["rows"][gw] = row
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(cache))
            if verbose:
                r = row
                res = "W" if r["points"] > (r["opponent_points"] or 0) else ("D" if r["points"] == r["opponent_points"] else "L")
                print(f"[{label(method, s)}] GW{gw}: {r['n_transfers']} transfers ({r.get('hits', 0)} hits)"
                      f"{' chip ' + r['chip'] if r.get('chip') else ''}, P(beat) {r['prob_beat']:.2f}, "
                      f"pred {r['pred']:.1f}, points {r['points']:.0f} vs opponent {r['opponent_points']} [{res}] "
                      f"| real us {r['real_points']}", flush=True)
        row = cache["rows"][gw]
        squad, ft, bank, chips = set(row["squad"]), row["ft_after"], row["bank_after"], row["chips_after"]
    return pd.DataFrame([cache["rows"][g] for g in gws]).set_index("gw"), inp


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--methods", nargs="*", default=["saa", "plan"], choices=list(DECISIONS))
    parser.add_argument("--gws", help="e.g. 6-38 (default: the whole season from GW6)")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--hit-price", type=float, default=HIT, help="a hit's cost in the plan's objective")
    parser.add_argument("--r-pct", type=float, default=0.5, help="G^(r'): the r-th best of the opponent's squads")
    parser.add_argument("--elo", action="store_true", help="later weeks' expected points adjusted by fixture Elo")
    parser.add_argument("--win-weights", action="store_true", help="mvt_plan: weight later weeks by their matchup")
    parser.add_argument("--opponent-chips", default="", choices=["", "hazard", "population"])
    parser.add_argument("--dense-lambda", action="store_true", help="mvt_plan: DENSE_GRID instead of h2h's grid")
    parser.add_argument("--lambda-select-draws", action="store_true", help="mvt_plan: choose lambda on other draws")
    parser.add_argument("--team", type=int, default=0, help="the league manager whose team is managed (default 205)")
    parser.add_argument("--opponent-fit", default="personal", choices=["personal", "average"])
    parser.add_argument("--benchmark", default="opponent", choices=["opponent", "elite"],
                        help="G: the opponent's likely squads, or the league's elite consensus team")
    parser.add_argument("--elite-k", type=int, default=4, help="elite managers (top of the real table to date)")
    parser.add_argument("--elite-mix", type=float, default=0.0, help="weight of the opponent's G with --benchmark elite")
    args = parser.parse_args()
    s = Settings(hit_price=args.hit_price, r_pct=args.r_pct, elo_forecast=args.elo, win_weights=args.win_weights,
                 opponent_chips=args.opponent_chips, lambda_select_draws=args.lambda_select_draws,
                 own_team_id=args.team, opponent_fit=args.opponent_fit, benchmark=args.benchmark,
                 elite_k=args.elite_k, elite_mix=args.elite_mix,
                 **({"lambda_grid": DENSE_GRID} if args.dense_lambda else {}))
    gws = None
    if args.gws:
        lo, _, hi = args.gws.partition("-")
        gws = range(int(lo), int(hi or lo) + 1)
    rollouts = {}
    for method in args.methods:
        rollouts[label(method, s)], inp = run(s, method, gws, args.recompute)
    summary, _, _ = h2h.evaluate(rollouts, inp)
    print(summary.to_string())


if __name__ == "__main__":
    main()
