"""Inverse RL for the 2024-25 head-to-head league: the whole weekly decision learned from Fantasy Football Scout's best.

The 2023-24 IRL (irl.py) learned from each contest's top 20%, chosen on the same week's points, and copied their luck.
Here the experts are chosen before the season: Fantasy Football Scout's H2H leagues are a promotion/relegation
pyramid, so its top leagues hold managers who have beaten the others over earlier seasons.

  experts       every manager with picks in FFS Leagues 1-3 (139, our own team left out), contrasted with a seeded
                sample of `n_contrast` managers of Leagues 7-8 (the "field" contrast of irl.py)
  demonstration (state, action) per manager and gameweek: the state is his previous squad and his free transfers (FPL's
                accrual rule on his squads, h2h_opponents.League.free_transfers' logic); the action is his squad, XI,
                captain and transfers. Weeks with a chip (Wildcard / Free Hit: more than 8 changes; Bench Boost; Triple
                Captain) are left out
  features      on gameweek t's structural mu and Sigma (h2h.build_mu_sigma), all known at the deadline:
                  base       XI expected points (captain x2) net of hits (4 points each), XI sd, bench expected points,
                             the XI's ownership and the
                             captain's captaincy among all FFS managers the week before, captain gap (best starter's mu
                             minus the captain's)
                  transfers  number of transfers, hits (transfers beyond the free ones), transfer gain (XI expected
                             points net of hits minus the best XI of the squad held). Before the net-of-hits terms the
                             reward put no weight on hits and the search took one almost every week
                  ind        entropy of the XI's club shares
                  pos, neg   irl.py's correlation terms with momentum (mean points over the last 3 gameweeks)
                XI mean, sd and bench mean are z-scored per gameweek against every FFS manager's held squad (last week's
                squad, rule line-up, scored on this week), known before the deadline
  reward        R = sum_k beta_k f_k (beta = softmax), f_k linear, fitted by MaxEnt IRL per gameweek
                (-E_expert[R] + log E_{contrast + experts}[exp R]) on the gameweeks before the one decided, L2-penalized
  decision      the candidate with the highest learned reward among: holding; every single transfer; a beam of double
                transfers; the MIQP's base and MVT squads (h2h.py) at the free transfers and with one hit; each with the
                rule XI and its three best captains. A hit costs 4 points in the actual score
  season        rolled like h2h.py (h2h.run with this decision), scored on the same real H2H fixtures

The HGAT / PPO policy of irl.py is not used: in 2023-24 it optimized its learned reward worse than a search did, and a
15-player squad with transfers has a far larger action space. The reward has no opponent term: the experts' own H2H
opponents are not in the data.

Usage (from src/; after h2h_data.py):
  python irl_h2h.py                 # features (cached), then the rolling season from GW6
"""

import argparse
import math
import pickle
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
import h2h

FEATURES = ["xi_mean", "xi_sd", "bench_mean", "own", "cap_own", "captain_gap", "n_transfers", "hits",
            "transfer_gain", "club_entropy", "r_pos", "r_neg"]
MODALITIES = {"base": [0, 1, 2, 3, 4, 5], "transfers": [6, 7, 8], "ind": [9], "pos": [10], "neg": [11]}
ZSCORED = ["xi_mean", "xi_sd", "bench_mean"]
HIT = 4.0


@dataclass
class Settings:
    expert_leagues: tuple = (1, 2, 3)
    contrast_leagues: tuple = (7, 8)
    n_contrast: int = 280
    first_demo_gw: int = 3
    momentum_window: int = 3
    l2: float = 1e-3
    lr: float = 1e-2
    steps_first: int = 600
    steps_next: int = 150
    beam: int = 15  # single transfers expanded into doubles
    max_singles: int = 150  # best single transfers kept for the doubles
    n_captains: int = 3
    seed: int = 0
    threads: int = 4
    # rescale every feature by its mean and sd over the expert and contrast demonstrations of the weeks before the
    # decision (known at the deadline), so the L2 penalty treats them alike; "irl_std" rollouts
    standardize: bool = False


FEATURES_VERSION = 2  # 2: XI expected points and transfer gain net of hits


def feature_key(s):
    """The settings the demonstration features depend on (the feature cache's key)."""
    return {"version": FEATURES_VERSION, **{
        k: v for k, v in asdict(s).items() if k not in ("standardize", "l2", "lr", "steps_first", "steps_next",
                                                         "beam", "max_singles", "n_captains", "threads")}}


# ---------------------------------------------------------------------------- data
class FFS:
    """FFS picks, managers, population ownership and the expert / contrast sets."""

    def __init__(self, s: Settings, own):
        p = config.paths("24-25")
        self.picks = pd.read_csv(f"{p.ffs_dir}/picks.csv.gz")
        m = pd.read_csv(f"{p.ffs_dir}/managers.csv")
        m = m[m["has_picks"] & (m["team_id"] != own)]
        self.experts = sorted(m.loc[m["league"].isin(s.expert_leagues), "team_id"])
        pool = sorted(m.loc[m["league"].isin(s.contrast_leagues), "team_id"])
        self.contrast = sorted(np.random.default_rng(s.seed).choice(pool, s.n_contrast, replace=False).tolist())
        n = self.picks.groupby("gw")["team_id"].nunique()
        self.own = self.picks.groupby(["gw", "element"]).size() / n.reindex(
            self.picks.groupby(["gw", "element"]).size().index.get_level_values(0)).to_numpy()
        cap = self.picks[self.picks["is_captain"]]
        self.cap_own = cap.groupby(["gw", "element"]).size() / n.reindex(
            cap.groupby(["gw", "element"]).size().index.get_level_values(0)).to_numpy()
        self.by = {k: g for k, g in self.picks.groupby(["team_id", "gw"])}

    def decision(self, team_id, gw):
        """(squad, lineup, captain multiplier, bench boost) of a manager's gameweek, or None."""
        g = self.by.get((team_id, gw))
        if g is None or len(g) < 15:
            return None
        g = g.sort_values("slot")
        starters = g.loc[g["slot"] <= 11, "element"].tolist()
        bench = g.loc[g["slot"] > 11, "element"].tolist()
        cap, vice = g.loc[g["is_captain"], "element"], g.loc[g["is_vice_captain"], "element"]
        captain = int(cap.iloc[0]) if len(cap) else starters[0]
        mult = float(g.loc[g["element"] == captain, "multiplier"].iloc[0]) if len(cap) else 2.0
        return (set(g["element"]), (starters, captain, int(vice.iloc[0]) if len(vice) else starters[1], bench),
                mult, bool((g.loc[g["slot"] > 11, "multiplier"] > 0).all()))

    def free_transfers(self, team_id, cap=5, threshold=8):
        """{gw: free transfers entering gw}, FPL's accrual rule on the manager's squads (chip weeks transparent)."""
        ft, out, prev = 1, {}, None
        for gw in range(1, 39):
            d = self.decision(team_id, gw)
            out[gw] = ft if gw > 1 else None
            if d is None:
                continue
            if prev is not None:
                n = len(d[0] - prev)
                if n > threshold:
                    ft = min(cap, ft + 1)
                elif n <= ft:
                    ft = min(cap, ft - n + 1)
                else:
                    ft = 1
            prev = d[0]
        return out


# ---------------------------------------------------------------------------- features
class Week:
    """Gameweek t's mu, Sigma and everything the features need, over every player with a fixture."""

    def __init__(self, t, inp, ffs, s, hs):
        players, mu, sigma, _ = h2h.build_mu_sigma(t, inp, hs)
        self.t, self.players, self.mu, self.sigma, self.pos = t, players, mu, sigma, inp.position
        self.at = {e: i for i, e in enumerate(players.index)}
        self.mu_map = dict(zip(players.index, mu))
        sd = np.sqrt(np.diag(sigma))
        rho = sigma / np.outer(sd, sd)
        np.fill_diagonal(rho, 0.0)
        recent = inp.preds[(inp.preds["round"] < t) & (inp.preds["round"] >= t - s.momentum_window)]
        mom = recent.groupby("fpl_id")["total_points"].mean().reindex(players.index).fillna(0).to_numpy()
        high = mom >= np.median(mom[mu >= np.quantile(mu, 0.75)])  # median momentum among the top quarter by mu
        self.rho_pos_low = np.maximum(rho, 0) * (~high)[:, None]
        self.rho_neg_high = np.abs(np.minimum(rho, 0)) * high[:, None]
        club_codes, names = pd.factorize(players["team"])
        self.clubs = np.eye(len(names))[club_codes]
        prev = t - 1
        self.own = ffs.own.xs(prev, level="gw").reindex(players.index).fillna(0).to_numpy() if prev >= 1 else np.zeros(len(mu))
        self.cap_own = ffs.cap_own.xs(prev, level="gw").reindex(players.index).fillna(0).to_numpy() if prev >= 1 else np.zeros(len(mu))
        self.ref_mean = self.ref_std = None

    def vec(self, elements, weights=None):
        v = np.zeros(len(self.mu))
        for k, e in enumerate(elements):
            if e in self.at:
                v[self.at[e]] = 1.0 if weights is None else weights[k]
        return v

    def features(self, decisions):
        """phi (n, len(FEATURES)) of decisions [(held squad, ft, squad, lineup)]."""
        rows, V, Bn = [], [], []
        for held, ft, squad, lineup in decisions:
            starters, captain, _, bench = lineup
            v = self.vec(starters)
            if captain in self.at:
                v[self.at[captain]] = 2.0
            V.append(v)
            Bn.append(self.vec(bench))
            n_tr = len(set(squad) - set(held)) if held is not None else 0
            hold_v = lineup_vec(self, h2h.pick_lineup(sorted(held), self.mu_map, self.pos)) if held is not None else v
            best_starter = max(self.mu_map.get(e, 0.0) for e in starters)
            rows.append((self.mu_map.get(captain, 0.0), best_starter, n_tr, max(0, n_tr - (ft or 1)), hold_v @ self.mu))
        V, Bn = np.array(V), np.array(Bn)
        r = np.array(rows)
        total = V.sum(axis=1)
        xi_mean = V @ self.mu - HIT * r[:, 3]  # net of hits
        xi_sd = np.sqrt(np.maximum(quad(V, self.sigma), 1e-9))
        share = (V @ self.clubs) / total[:, None]
        phi = np.column_stack([
            xi_mean, xi_sd, Bn @ self.mu,
            ((V > 0) @ self.own) / (V > 0).sum(axis=1), self.cap_own[V.argmax(axis=1)], r[:, 1] - r[:, 0],
            r[:, 2], r[:, 3], xi_mean - r[:, 4],
            -(share * np.log(np.where(share > 0, share, 1))).sum(axis=1),
            -quad(V, self.rho_pos_low) / total ** 2,
            quad(V, self.rho_neg_high) / total ** 2])
        return phi

    def z(self, phi):
        out = phi.copy()
        cols = [FEATURES.index(f) for f in ZSCORED]
        out[:, cols] = (phi[:, cols] - self.ref_mean) / self.ref_std
        return out


def quad(V, M):
    """v' M v for every row v of V, through BLAS (einsum's three-operand form does not use it)."""
    return ((V @ M) * V).sum(axis=1)


def lineup_vec(week, lineup):
    starters, captain, _, _ = lineup
    v = week.vec(starters)
    if captain in week.at:
        v[week.at[captain]] = 2.0
    return v


def week_reference(wk, ffs):
    """z-scoring of a Week: mean and sd of the ZSCORED features over every FFS manager's held squad (rule line-up)."""
    held = []
    for (team, gw), g in ffs.by.items():
        if gw == wk.t - 1 and len(g) >= 15:
            sq = set(g["element"])
            held.append((sq, 1, sq, h2h.pick_lineup(sorted(sq), wk.mu_map, wk.pos)))
    ref = wk.features(held)
    cols = [FEATURES.index(f) for f in ZSCORED]
    return ref[:, cols].mean(0), np.where(ref[:, cols].std(0) > 1e-9, ref[:, cols].std(0), 1.0)


def build_week(t, inp, ffs, s, hs, managers_ft):
    """A Week with its z-scoring and the experts' and contrast's demonstrations {"expert": phi, "contrast": phi}."""
    wk = Week(t, inp, ffs, s, hs)
    wk.ref_mean, wk.ref_std = week_reference(wk, ffs)
    demos = {}
    for label, team_ids in [("expert", ffs.experts), ("contrast", ffs.contrast)]:
        decs = []
        for team in team_ids:
            prev, cur = ffs.decision(team, t - 1), ffs.decision(team, t)
            if prev is None or cur is None:
                continue
            squad, lineup, mult, bb = cur
            if len(squad - prev[0]) > 8 or bb or mult > 2:  # Wildcard / Free Hit, Bench Boost, Triple Captain
                continue
            decs.append((prev[0], managers_ft[team].get(t) or 1, squad, lineup))
        demos[label] = wk.z(wk.features(decs)) if decs else np.zeros((0, len(FEATURES)))
    return wk, demos


# ---------------------------------------------------------------------------- reward
class Reward(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleDict({k: nn.Linear(len(v), 1) for k, v in MODALITIES.items()})
        self.logit_beta = nn.Parameter(torch.zeros(len(MODALITIES)))

    def forward(self, phi):
        beta = torch.softmax(self.logit_beta, 0)
        return sum(beta[i] * self.enc[k](phi[:, c]).squeeze(-1) for i, (k, c) in enumerate(MODALITIES.items()))

    def coefficients(self):
        beta = torch.softmax(self.logit_beta, 0).detach().numpy()
        return {FEATURES[c]: float(beta[i] * w) for i, (k, cols) in enumerate(MODALITIES.items())
                for c, w in zip(cols, self.enc[k].weight.detach().numpy()[0])}


def fit_reward(reward, demos, weeks, s, steps):
    """MaxEnt IRL on the given weeks: -E_expert[R] + log E_{contrast + experts}[exp R], averaged over weeks."""
    opt = torch.optim.Adam(reward.parameters(), lr=s.lr)
    data = [(torch.tensor(demos[t]["expert"], dtype=torch.float32),
             torch.tensor(np.vstack([demos[t]["contrast"], demos[t]["expert"]]), dtype=torch.float32))
            for t in weeks if len(demos[t]["expert"]) and len(demos[t]["contrast"])]
    for _ in range(steps):
        opt.zero_grad()
        loss = sum(-reward(e).mean() + torch.logsumexp(reward(b), 0) - math.log(len(b)) for e, b in data) / len(data)
        loss = loss + s.l2 * sum((p ** 2).sum() for p in reward.parameters())
        loss.backward()
        opt.step()
    return float(loss)


# ---------------------------------------------------------------------------- the decision
def candidates(pr, inp, hs, squad, ft, s, reward, wk, scale=None):
    """Candidate decisions (squad, lineup): hold, single transfers, a beam of doubles, the MIQP's squads; each with
    the rule XI and its best captains. Returns them with their learned rewards."""
    u, pos, club, price = pr["universe"], pr["pos"], pr["club"], pr["price"]
    at, mu_map = pr["at"], pr["mu_map"]
    budget = pr["budget"]

    from collections import Counter

    def legal(sq):  # positions are kept by swapping like for like; budget and club cap
        idx = [at[e] for e in sq if e in at]
        return (len(idx) == 15 and price[idx].sum() <= budget + 1e-9
                and max(Counter(club[idx]).values()) <= h2h.MAX_PER_CLUB)

    squads = {tuple(sorted(squad))}
    singles = []
    held_idx = [at[e] for e in squad]
    cost = price[held_idx].sum()
    clubs = Counter(club[held_idx])
    for out in squad:
        o = at[out]
        for j, e in enumerate(u):
            if e in squad or pos[j] != pos[o] or cost - price[o] + price[j] > budget + 1e-9:
                continue
            if club[j] != club[o] and clubs[club[j]] >= h2h.MAX_PER_CLUB:
                continue
            sq = (set(squad) - {out}) | {e}
            singles.append((mu_map.get(e, 0) - mu_map.get(out, 0), out, e, tuple(sorted(sq))))
    singles.sort(key=lambda x: -x[0])
    singles = singles[:s.max_singles]
    squads |= {x[3] for x in singles}
    for _, out1, in1, sq1 in singles[:s.beam]:
        for _, out2, in2, _ in singles:
            if out2 == out1 or in2 == in1 or out2 not in sq1 or in2 in sq1:
                continue
            sq = (set(sq1) - {out2}) | {in2}
            if legal(sq):
                squads.add(tuple(sorted(sq)))
    for t_limit in (ft, ft + 1):  # the MIQP's squads at the free transfers and with one hit
        for lam, sense in [(0.0, 1)] + [(lam, 1) for lam in (0.05, 0.5)]:
            sol = h2h.solve(pr, t_limit, sense, lam, hs)
            if sol is not None:
                squads.add(tuple(sorted(u[i] for i in range(len(u)) if sol[0][i] > 0.5)))
    decisions = []
    for sq in squads:
        base = h2h.pick_lineup(list(sq), mu_map, inp.position)
        starters = base[0]
        for cap in sorted(starters, key=lambda e: -mu_map.get(e, 0))[:s.n_captains]:
            vice = next(e for e in sorted(starters, key=lambda e: -mu_map.get(e, 0)) if e != cap)
            decisions.append((set(squad), ft, set(sq), (starters, cap, vice, base[3])))
    phi = wk.z(wk.features(decisions))
    x = phi if scale is None else (phi - scale[0]) / scale[1]
    with torch.no_grad():
        R = reward(torch.tensor(x, dtype=torch.float32)).numpy()
    return decisions, R, phi


# ---------------------------------------------------------------------------- the season
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gws", help="e.g. 6-38 (default: the whole season from GW6)")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--standardize", action="store_true", help="every feature by the earlier weeks' demonstrations")
    parser.add_argument("--features-only", action="store_true", help="build the demonstration features and stop")
    args = parser.parse_args()
    s, hs = Settings(standardize=args.standardize), h2h.Settings()
    method = "irl_std" if s.standardize else "irl"
    torch.set_num_threads(s.threads)
    inp = h2h.Inputs(hs)
    ffs = FFS(s, inp.own)
    managers_ft = {m: ffs.free_transfers(m) for m in ffs.experts + ffs.contrast}
    feat_path = config.paths("24-25").h2h_dir + "/irl_features.pkl"
    try:
        cached = pickle.loads(open(feat_path, "rb").read())
        assert cached["settings"] == feature_key(s)
        weeks, demos = cached["weeks"], cached["demos"]
    except (FileNotFoundError, AssertionError, KeyError):
        weeks, demos = {}, {}
    for t in range(s.first_demo_gw, hs.end_gw + 1):
        if t not in weeks:  # weeks[t]: the z-scoring (ref mean, ref sd); the Week itself is rebuilt when deciding
            wk, demos[t] = build_week(t, inp, ffs, s, hs, managers_ft)
            weeks[t] = (wk.ref_mean, wk.ref_std)
            print(f"features GW{t}: {len(demos[t]['expert'])} expert, {len(demos[t]['contrast'])} contrast "
                  f"demonstrations", flush=True)
            open(feat_path, "wb").write(pickle.dumps({"settings": feature_key(s), "weeks": weeks, "demos": demos}))

    if args.features_only:
        return
    reward = Reward()
    state = {"fitted": None, "log": {}}

    def decide(gw, inp_, hs_, squad, ft, bank):
        torch.manual_seed(s.seed + gw)
        demo_weeks = [t for t in range(s.first_demo_gw, gw)]
        scale = (np.zeros(len(FEATURES)), np.ones(len(FEATURES)))
        if s.standardize:
            pooled = np.vstack([demos[t][k] for t in demo_weeks for k in ("expert", "contrast")])
            scale = (pooled.mean(0), np.where(pooled.std(0) > 1e-9, pooled.std(0), 1.0))
        scaled = {t: {k: (demos[t][k] - scale[0]) / scale[1] for k in ("expert", "contrast")} for t in demo_weeks}
        loss = fit_reward(reward, scaled, demo_weeks, s, s.steps_next if state["fitted"] else s.steps_first)
        state["fitted"] = gw
        wk = Week(gw, inp_, ffs, s, hs_)
        wk.ref_mean, wk.ref_std = weeks[gw]
        pr = h2h.gameweek_problem(gw, inp_, hs_, squad, bank, inp_.opponent_of[gw])
        decisions, R, phi = candidates(pr, inp_, hs_, squad, ft, s, reward, wk, scale)
        best = int(R.argmax())
        _, _, new_squad, lineup = decisions[best]
        v = h2h.lineup_vector(lineup, pr)
        prob = float((pr["delta"] @ v - pr["G"] > 0).mean())
        row = h2h.finish(gw, inp_, pr, squad, sorted(new_squad), lineup, ft, prob,
                         {"reward": float(R[best]), "n_candidates": len(decisions), "irl_loss": loss,
                          "coefficients": reward.coefficients(),
                          "beta": dict(zip(MODALITIES, torch.softmax(reward.logit_beta, 0).tolist())),
                          "features": dict(zip(FEATURES, phi[best].round(3)))})
        hits = max(0, row["n_transfers"] - ft)
        row["hits"] = hits
        row["points"] -= HIT * hits
        row["ft_after"] = min(h2h.FT_CAP, max(ft - row["n_transfers"], 0) + 1)
        return row

    gws = None
    if args.gws:
        lo, _, hi = args.gws.partition("-")
        gws = range(int(lo), int(hi or lo) + 1)
    rollout, _ = h2h.run(hs, method, gws, args.recompute, decide=decide)
    summary, _, _ = h2h.evaluate({method: rollout}, inp)
    print(summary.to_string())


if __name__ == "__main__":
    main()
