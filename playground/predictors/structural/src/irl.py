"""Heuristic-guided inverse RL optimizer for the 2023-24 FantasyGo contests: an alternative to mvt.py.

Adapts Zhang et al. (IJCAI-25), "Enhancing Portfolio Optimization via Heuristic-Guided Inverse Reinforcement Learning
with Multi-Objective Reward and Graph-based Policy Learning", to picking a FantasyGo XI. The MVT fixes the objective
(Prob{w'delta > G}, through a mean-variance frontier); here the objective itself is learned from what the managers who
beat the benchmark did, and a graph policy learns to pick teams that score high under it.

  stock / portfolio      player / XI with captain (x2) and vice (x1.5), under the FantasyGo rules (mvt.FORMATION,
                         BUDGET, MAX_PER_TEAM)
  sector                 club
  return, risk           mu_delta (structural pred) and Sigma_delta (mvt.build_mu_sigma), the same inputs as the MVT
  momentum               mean total_points over the last `momentum_window` gameweeks
  expert trajectories    expert="contest": the top (1 - r_pct) entries of every earlier FantasyGo contest (real
                         demonstrations of beating the benchmark); expert="greedy": the paper's Algorithm 1 (rank by
                         mu, at most 3 per club, skip a player whose mean correlation with the picks is >= greedy_gamma),
                         made feasible for the formation and budget
  multi-objective reward R(team) = sum_k beta_k f_k(phi_k(team)), beta = softmax, over four modalities:
                           base  expected points, sd, correlation with the field's cut G, mean field ownership,
                                 field captaincy of the captain, cost
                           ind   entropy of the club shares (sector diversification)
                           pos   -sum_ij w_i w_j max(0, rho_ij) 1[m_i < m_thr]   (positive correlation, low momentum)
                           neg    sum_ij w_i w_j |min(0, rho_ij)| 1[m_i >= m_thr] (negative correlation, high momentum)
                         every feature z-scored per gameweek against random feasible teams of that gameweek, so the
                         weights compare across gameweeks; f_k linear (reward="linear") or a small MLP ("mlp")
  MaxEnt IRL             L = -E_expert[R] + log E_background[exp R] per gameweek, background = the policy's samples,
                         random feasible teams and the experts (Finn et al. 2016), so a weight is fitted on how the
                         experts differ from what the policy and chance produce
  HGAT policy            per gameweek one graph over the shortlisted players with three edge types (same club,
                         rho > rho_pos, rho < rho_neg), multi-head masked attention per edge type, per-node softmax
                         fusion with the raw embedding, then a pick logit and a captain logit per player. A team is
                         drawn player by player with every rule masked (formation room, club cap, a budget lower bound),
                         then captain and vice, so every sample is a legal XI
  policy optimization    PPO (clipped) on the learned reward, one-step episodes, alternating with the reward updates

The field of gameweek t is the latest earlier contest's real entries (mvt field="previous"): its ownership, captaincy
and the cut G^(r') (by Monte Carlo, as in the MVT) are known at the deadline. Gameweek gw is trained on the contests
before it only (its own state enters the policy updates, which need no outcome), warm-started from gw - 1's networks.
The decision: the best of n_decode policy samples and the greedy decode under the learned reward, polished by swaps.

Usage (from src/; ds_env with torch):
  python irl.py                          # 2023-24, contest experts, linear reward, every contest gameweek from 6
  python irl.py --expert greedy --gws 6-10
Writes one cached result per setting in outputs/{season}/irl/.
"""

import argparse
import math
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import mvt

POS_INDEX = {p: i for i, p in enumerate(mvt.POS_ORDER)}
POS_MIN = torch.tensor([mvt.FORMATION[p][0] for p in mvt.POS_ORDER])
POS_MAX = torch.tensor([mvt.FORMATION[p][1] for p in mvt.POS_ORDER])
FEATURES = ["mean", "sd", "corr_G", "own", "cap_own", "cost", "club_entropy", "r_pos", "r_neg"]
MODALITIES = {"base": [0, 1, 2, 3, 4, 5], "ind": [6], "pos": [7], "neg": [8]}
# every split of r remaining slots over (GK, DEF, MID, FWD), r = 0..10, within the formation's maxima
ALLOCATIONS = {r: torch.tensor([(g, d, m, r - g - d - m) for g in range(2) for d in range(6) for m in range(6)
                                if 0 <= r - g - d - m <= 3]).reshape(-1, 4) for r in range(mvt.XI_SIZE)}
NODE_FEATURES = ["pred", "sd", "value", "p_play", "own", "cap_own", "momentum", "corr_G", "n_fixtures"]


@dataclass
class Settings:
    season: str = "23-24"
    history: tuple = ("22-23",)  # structural predictions trained with these seasons, as mvt.Settings
    r_pct: float = 0.8  # the benchmark: the top (1 - r_pct) of the field; also the experts' cut (expert="contest")
    expert: str = "contest"  # "contest" (top entries of earlier contests) or "greedy" (the paper's Algorithm 1)
    reward: str = "linear"  # f_k per modality: "linear" or "mlp"
    # what the contest experts are contrasted with (expert="contest"): "field", the rest of the same contest (and every
    # gameweek z-scored against the previous contest's entries, known at the deadline); "random", random legal teams
    # (z-scoring and background). Against random teams the reward learns what any real manager does (spend the budget)
    contrast: str = "field"
    policy: bool = True  # False: learn the reward only, decide by swap search from the MIQP base team (no HGAT / PPO)
    mean_floor: float = None  # lower bound on the expected points' effective weight (linear reward), None: free
    shortlist: int = 30  # candidates per position, as the MVT
    n_mc: int = 2000  # Monte Carlo draws for cov(delta, G)
    first_demo_gw: int = 3  # earliest contest gameweek used as a demonstration (needs a previous contest as field)
    first_gw: int = 6
    momentum_window: int = 3
    rho_pos: float = 0.03  # edges of the positive / negative correlation graphs (Sigma's pooled rho are within +-0.1)
    rho_neg: float = -0.01
    greedy_gamma: float = 0.05  # Algorithm 1's correlation threshold (expert="greedy")
    hidden: int = 64
    heads: int = 4
    iters_first: int = 150  # alternations of reward and policy updates for the first gameweek solved
    iters_next: int = 40  # ... and for every later one (warm-started)
    batch: int = 64  # policy samples per gameweek per iteration
    weeks_per_iter: int = 8  # demonstration weeks sampled per iteration (all of them if fewer), plus gameweek gw
    n_ref: int = 256  # random feasible teams per gameweek (z-scoring and background)
    reward_steps: int = 5
    lr_reward: float = 1e-2
    l2_reward: float = 1e-3
    ppo_epochs: int = 4
    clip: float = 0.2
    ent_coef: float = 0.01
    lr_policy: float = 3e-3
    n_decode: int = 4000
    polish: bool = True
    seed: int = 0
    threads: int = 4
    excluded_fg_gws: tuple = tuple(config.SEASONS["23-24"].get("fantasygo_excluded_gws", []))

    def mvt_settings(self):
        return mvt.Settings(season=self.season, history=self.history, field="previous", r_pct=self.r_pct,
                            n_mc=self.n_mc, shortlist=self.shortlist, seed=self.seed,
                            excluded_fg_gws=self.excluded_fg_gws)

    def cache(self):
        hist = f"_history_{'+'.join(self.history)}" if self.history else ""
        variant = (f"_{self.contrast}" if self.expert == "contest" and self.contrast != "random" else "") + \
                  ("" if self.policy else "_search") + (f"_floor{self.mean_floor:g}" if self.mean_floor is not None else "") + \
                  ("" if self.policy else "_gurobi")  # the search's base team is solved with Gurobi
        name = f"irl_{self.expert}_{self.reward}{variant}_r{round(self.r_pct * 100)}{hist}.pkl"
        return Path(config.OUTPUTS) / self.season / "irl" / name


# ---------------------------------------------------------------------------- the state of one gameweek
@dataclass
class State:
    gw: int
    players: pd.DataFrame  # every player with a fixture (mvt.build_mu_sigma's order)
    cands: pd.DataFrame  # the shortlist the policy picks from
    idx: np.ndarray  # cands' positions in players
    mu: np.ndarray
    sigma: np.ndarray
    rho_pos_low: np.ndarray  # max(0, rho) off the diagonal, rows of low-momentum players only
    rho_neg_high: np.ndarray  # |min(0, rho)| off the diagonal, rows of high-momentum players only
    cov_g: np.ndarray
    sd_g: float
    own: np.ndarray  # share of the field's teams with the player
    cap_own: np.ndarray  # share of the field's teams captaining him
    clubs: np.ndarray  # one-hot (players, clubs)
    value: np.ndarray
    x: torch.Tensor  # node features of cands
    adj: torch.Tensor  # (3, n, n) bool: same club, positive, negative correlation (with self loops)
    pos_idx: torch.Tensor
    club_idx: torch.Tensor
    cand_value: torch.Tensor
    cheap_cum: torch.Tensor  # sum of the r cheapest candidates, r = 0..11
    cheap_pos: torch.Tensor  # (4, 12): per position, sum of its u cheapest candidates (inf beyond the pool)
    ref_mean: np.ndarray = None
    ref_std: np.ndarray = None
    ref_z: torch.Tensor = None
    expert_z: torch.Tensor = None  # z-scored features of the expert teams (demonstration weeks)
    rest_z: torch.Tensor = None  # ... and of the rest of that contest (contrast="field")


def momentum(gw, preds, window):
    recent = preds[(preds["round"] < gw) & (preds["round"] >= gw - window)]
    return recent.groupby("fpl_id")["total_points"].mean()


def build_state(gw, inp, s, rng):
    """Everything known at gameweek gw's deadline: mu, Sigma, the field (latest earlier contest), graphs, features."""
    ms = s.mvt_settings()
    players, mu, sigma = mvt.build_mu_sigma(gw, inp, ms)
    prev = mvt.last_contest_before(gw, inp)
    field = mvt.entries(prev, inp)
    W_o = mvt.teams_matrix(field, players)
    _, G, cov_g = mvt.monte_carlo(mu, sigma, W_o, ms, rng)
    own = (W_o > 0).mean(axis=0)
    cap_own = (W_o == mvt.CAPTAIN).mean(axis=0)
    sd = np.sqrt(np.diag(sigma))
    rho = sigma / np.outer(sd, sd)
    np.fill_diagonal(rho, 0.0)
    mom = momentum(gw, inp.preds, s.momentum_window).reindex(players.index).fillna(0).to_numpy()
    idx = mvt.shortlist(players, s.shortlist)
    high = mom >= np.median(mom[idx])
    club_codes, club_names = pd.factorize(players["team"])
    clubs = np.eye(len(club_names))[club_codes]

    cands = players.reset_index().iloc[idx].reset_index(drop=True)
    node = pd.DataFrame({"pred": mu[idx], "sd": sd[idx], "value": cands["value"], "p_play": cands["p_play"],
                         "own": own[idx], "cap_own": cap_own[idx], "momentum": mom[idx],
                         "corr_G": cov_g[idx] / (sd[idx] * G.std()), "n_fixtures": cands["n_fixtures"]})
    node = (node - node.mean()) / node.std().replace(0, 1)
    pos_onehot = np.eye(4)[cands["pos"].map(POS_INDEX).to_numpy()]
    x = torch.tensor(np.hstack([node[NODE_FEATURES].to_numpy(), pos_onehot]), dtype=torch.float32)
    r = rho[np.ix_(idx, idx)]
    team = cands["team"].to_numpy()
    eye = np.eye(len(idx), dtype=bool)
    adj = torch.tensor(np.stack([(team[:, None] == team[None]) | eye, (r > s.rho_pos) | eye, (r < s.rho_neg) | eye]))
    cand_club = pd.factorize(cands["team"])[0]
    v = np.sort(cands["value"].to_numpy())
    cheap_pos = np.full((4, mvt.XI_SIZE + 1), np.inf)
    for p, i in POS_INDEX.items():
        vp = np.sort(cands.loc[cands["pos"] == p, "value"].to_numpy())[:mvt.XI_SIZE]
        cheap_pos[i, :len(vp) + 1] = np.concatenate([[0.0], np.cumsum(vp)])
    return State(gw=gw, players=players, cands=cands, idx=idx, mu=mu, sigma=sigma,
                 rho_pos_low=np.maximum(rho, 0) * (~high)[:, None], rho_neg_high=np.abs(np.minimum(rho, 0)) * high[:, None],
                 cov_g=cov_g, sd_g=float(G.std()), own=own, cap_own=cap_own, clubs=clubs,
                 value=players["value"].to_numpy(), x=x, adj=adj,
                 pos_idx=torch.tensor(cands["pos"].map(POS_INDEX).to_numpy()), club_idx=torch.tensor(cand_club),
                 cand_value=torch.tensor(cands["value"].to_numpy(), dtype=torch.float64),
                 cheap_cum=torch.tensor(np.concatenate([[0.0], np.cumsum(v[:mvt.XI_SIZE])]), dtype=torch.float64),
                 cheap_pos=torch.tensor(cheap_pos, dtype=torch.float64))


def team_features(st, W):
    """phi (B, len(FEATURES)) of teams given as multipliers W (B, players)."""
    W = np.atleast_2d(W)
    total = W.sum(axis=1)
    picked = W > 0
    mean = W @ st.mu
    sd = np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", W, st.sigma, W), 1e-9))
    corr_g = (W @ st.cov_g) / (sd * st.sd_g)
    own = (W @ st.own) / total
    cap_own = st.cap_own[W.argmax(axis=1)]
    cost = picked @ st.value
    share = (W @ st.clubs) / total[:, None]
    entropy = -(share * np.log(np.where(share > 0, share, 1))).sum(axis=1)
    r_pos = -np.einsum("bi,ij,bj->b", W, st.rho_pos_low, W) / total ** 2
    r_neg = np.einsum("bi,ij,bj->b", W, st.rho_neg_high, W) / total ** 2
    return np.column_stack([mean, sd, corr_g, own, cap_own, cost, entropy, r_pos, r_neg])


def zscore(st, phi):
    return torch.tensor((phi - st.ref_mean) / st.ref_std, dtype=torch.float32)


def to_multipliers(st, picks, cap, vice):
    """Multipliers over st.players of teams given as positions in st.cands."""
    W = np.zeros((len(picks), len(st.players)))
    rows = np.arange(len(picks))[:, None]
    W[rows, st.idx[picks]] = 1.0
    W[rows[:, 0], st.idx[picks[rows[:, 0], cap]]] = mvt.CAPTAIN
    W[rows[:, 0], st.idx[picks[rows[:, 0], vice]]] = mvt.VICE
    return W


# ---------------------------------------------------------------------------- experts
def contest_experts(gw, inp, st, r_pct):
    """(top, rest): the top (1 - r_pct) entries of contest gameweek gw (ties at the cut included) and the others, as
    multipliers."""
    pk = inp.picks[inp.picks["gameweek"] == gw]
    score = pk.groupby("row")["points"].sum()
    k = int(np.ceil((1 - r_pct) * len(score)))
    top = set(score[score >= score.sort_values(ascending=False).iloc[k - 1]].index)
    teams = mvt.entries(gw, inp)  # grouped by row, in row order
    rows = sorted(pk["row"].unique())
    return (mvt.teams_matrix([t for r, t in zip(rows, teams) if r in top], st.players),
            mvt.teams_matrix([t for r, t in zip(rows, teams) if r not in top], st.players))


def greedy_expert(st, gamma):
    """Algorithm 1 for an XI: candidates by mu, at most 3 per club (floor(alpha K) with alpha = 3/11), skip a player
    whose mean correlation with the picks is >= gamma, and one who would leave the formation or budget impossible;
    captain and vice the two highest mu."""
    c = st.cands
    rho = st.sigma[np.ix_(st.idx, st.idx)] / np.outer(np.sqrt(np.diag(st.sigma))[st.idx], np.sqrt(np.diag(st.sigma))[st.idx])
    order = np.argsort(-st.mu[st.idx])
    pos, club, value = c["pos"].to_numpy(), c["team"].to_numpy(), c["value"].to_numpy()
    cheap = np.sort(value)
    chosen = []
    for i in order:
        if len(chosen) == mvt.XI_SIZE:
            break
        if sum(club[j] == club[i] for j in chosen) >= mvt.MAX_PER_TEAM:
            continue
        if chosen and rho[i, chosen].mean() >= gamma:
            continue
        counts = pd.Series(pos[chosen + [i]]).value_counts()
        if counts.get(pos[i], 0) > mvt.FORMATION[pos[i]][1]:
            continue
        left = mvt.XI_SIZE - len(chosen) - 1
        unmet = sum(max(0, lo - counts.get(p, 0)) for p, (lo, _) in mvt.FORMATION.items())
        if unmet > left or value[chosen].sum() + value[i] + cheap[:left].sum() > mvt.BUDGET:
            continue
        chosen.append(i)
    picks = np.array(chosen)
    top = picks[np.argsort(-st.mu[st.idx][picks])]
    cap, vice = np.where(picks == top[0])[0][0], np.where(picks == top[1])[0][0]
    return to_multipliers(st, picks[None], np.array([cap]), np.array([vice]))


# ---------------------------------------------------------------------------- reward network
class Reward(nn.Module):
    """R(phi) = sum_k beta_k f_k(phi_k), beta = softmax over the modalities (base, ind, pos, neg)."""

    def __init__(self, kind="linear", mean_floor=None):
        super().__init__()
        self.mean_floor = mean_floor  # a fixed weight on expected points added to the learned reward (see apply_floor)
        def enc(d):
            return nn.Linear(d, 1) if kind == "linear" else nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, 1))
        self.enc = nn.ModuleDict({k: enc(len(v)) for k, v in MODALITIES.items()})
        self.logit_beta = nn.Parameter(torch.zeros(len(MODALITIES)))

    def forward(self, phi):
        beta = torch.softmax(self.logit_beta, 0)
        r = sum(beta[i] * self.enc[k](phi[:, cols]).squeeze(-1) for i, (k, cols) in enumerate(MODALITIES.items()))
        return r if self.mean_floor is None else r + self.mean_floor * phi[:, 0]

    def coefficients(self):
        """Per feature, beta_k times its linear weight (linear reward only): the reward per sd of the feature."""
        if not isinstance(self.enc["base"], nn.Linear):
            return None
        beta = torch.softmax(self.logit_beta, 0).detach().numpy()
        out = {}
        for i, (k, cols) in enumerate(MODALITIES.items()):
            for c, w in zip(cols, self.enc[k].weight.detach().numpy()[0]):
                out[FEATURES[c]] = float(beta[i] * w)
        if self.mean_floor is not None:
            out["mean"] += self.mean_floor
        return out


# ---------------------------------------------------------------------------- HGAT policy
class GraphAttention(nn.Module):
    """Multi-head attention restricted to one edge type: softmax(QK'/sqrt(d) on the edges) V, residual."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.d = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, h, adj):
        n = h.shape[0]
        q, k, v = self.qkv(h).view(n, 3, self.heads, self.d).permute(1, 2, 0, 3)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.d)
        att = torch.softmax(scores.masked_fill(~adj, float("-inf")), dim=-1)
        return h + F.elu(self.out((att @ v).transpose(0, 1).reshape(n, -1)))


class HGATPolicy(nn.Module):
    """Raw embedding and one attention block per edge type, fused per node by softmax(w_k' tanh H_k), then a pick and
    a captain logit per player."""

    def __init__(self, in_dim, hidden=64, heads=4, n_graphs=3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU())
        self.gat = nn.ModuleList([GraphAttention(hidden, heads) for _ in range(n_graphs)])
        self.fuse = nn.Linear(hidden, 1, bias=False)
        self.head = nn.Sequential(nn.Linear(hidden + in_dim, hidden), nn.ELU(), nn.Linear(hidden, 2))

    def forward(self, x, adj):
        h0 = self.inp(x)
        H = torch.stack([h0] + [g(h0, a) for g, a in zip(self.gat, adj)])  # (graphs + 1, n, hidden)
        beta = torch.softmax(self.fuse(torch.tanh(H)), dim=0)
        out = self.head(torch.cat([(beta * H).sum(0), x], dim=-1))
        return out[:, 0], out[:, 1]


def rollout(st, pick_logits, cap_logits, B, actions=None, greedy=False, gen=None):
    """B legal XIs (positions in st.cands, captain and vice as positions in the XI), drawn player by player with the
    rules masked, and their log-probabilities and entropies. actions: (picks, cap, vice) to score instead of drawing.
    After each pick the rest of the team must be completable: some split of the remaining slots over the positions
    meets the formation, and its cheapest candidates fit the budget (the exact minimum over ALLOCATIONS, ignoring the club
    cap and who is taken, so a lower bound). A draw that still runs out of options is flagged invalid."""
    n = len(st.cand_value)
    chosen = torch.zeros(B, n, dtype=torch.bool)
    pos_cnt = torch.zeros(B, 4, dtype=torch.long)
    club_cnt = torch.zeros(B, int(st.club_idx.max()) + 1, dtype=torch.long)
    cost = torch.zeros(B, dtype=torch.float64)
    valid = torch.ones(B, dtype=torch.bool)
    logp, ent = torch.zeros(B), torch.zeros(B)
    picks = torch.zeros(B, mvt.XI_SIZE, dtype=torch.long)
    rows = torch.arange(B)
    for k in range(mvt.XI_SIZE):
        left = mvt.XI_SIZE - k - 1
        ok = ~chosen & (club_cnt[:, st.club_idx] < mvt.MAX_PER_TEAM) & (pos_cnt[:, st.pos_idx] < POS_MAX[st.pos_idx])
        alloc = ALLOCATIONS[left]  # (K, 4)
        alloc_cost = st.cheap_pos[torch.arange(4), alloc].sum(1)  # (K,) each split at its cheapest
        after = pos_cnt[:, None, :] + F.one_hot(st.pos_idx, 4)[None]  # (B, n, 4) counts once j is picked
        fits = ((alloc[None, None] >= (POS_MIN - after).clamp(min=0)[:, :, None])
                & (alloc[None, None] <= (POS_MAX - after)[:, :, None])).all(-1)  # (B, n, K)
        bound = alloc_cost.expand_as(fits).masked_fill(~fits, float("inf")).min(-1).values
        ok &= cost[:, None] + st.cand_value[None] + bound <= mvt.BUDGET + 1e-9
        dead = ~ok.any(1)
        valid &= ~dead
        ok[dead] = ~chosen[dead]
        dist = torch.distributions.Categorical(logits=pick_logits.expand(B, n).masked_fill(~ok, float("-inf")))
        a = actions[0][:, k] if actions is not None else (dist.probs.argmax(1) if greedy else dist.sample())
        if actions is not None:
            valid &= ok[rows, a]
        logp, ent = logp + dist.log_prob(a), ent + dist.entropy()
        picks[:, k] = a
        chosen[rows, a] = True
        pos_cnt[rows, st.pos_idx[a]] += 1
        club_cnt[rows, st.club_idx[a]] += 1
        cost += st.cand_value[a]
    valid &= (club_cnt <= mvt.MAX_PER_TEAM).all(1) & (cost <= mvt.BUDGET + 1e-9)
    in_xi = cap_logits[picks]  # (B, 11)
    d_cap = torch.distributions.Categorical(logits=in_xi)
    cap = actions[1] if actions is not None else (in_xi.argmax(1) if greedy else d_cap.sample())
    d_vice = torch.distributions.Categorical(logits=in_xi.scatter(1, cap[:, None], float("-inf")))
    vice = actions[2] if actions is not None else (d_vice.probs.argmax(1) if greedy else d_vice.sample())
    logp = logp + d_cap.log_prob(cap) + d_vice.log_prob(vice)
    return picks, cap, vice, logp, ent, valid


# ---------------------------------------------------------------------------- training
def logmeanexp(r):
    return torch.logsumexp(r, 0) - math.log(len(r))


def prepare_state(gw, inp, s, demo, cache):
    """build_state (once per gameweek), its reference teams and z-scoring, and the experts for a demonstration week."""
    if gw not in cache:
        rng = np.random.default_rng(s.seed + gw)
        st = build_state(gw, inp, s, rng)
        zeros = torch.zeros(len(st.cands))
        with torch.no_grad():
            picks, cap, vice, _, _, ok = rollout(st, zeros, zeros, s.n_ref)
        phi = team_features(st, to_multipliers(st, picks[ok].numpy(), cap[ok].numpy(), vice[ok].numpy()))
        scale = phi
        if field_contrast(s):  # z-score against the latest earlier contest's real teams, scored on this gameweek
            prev = mvt.teams_matrix(mvt.entries(mvt.last_contest_before(gw, inp), inp), st.players)
            full = prev[(prev > 0).sum(1) == mvt.XI_SIZE]  # teams with all 11 playing
            # a blank gameweek (GW29: 12 clubs without a match) leaves almost none: then every team, its players
            # without a match scoring 0 as in the contest (an empty reference made every reward NaN)
            scale = team_features(st, full if len(full) >= 20 else prev[(prev > 0).any(1)])  # (all-blank teams: 0/0)
        st.ref_mean, st.ref_std = scale.mean(0), np.where(scale.std(0) > 1e-9, scale.std(0), 1.0)
        st.ref_z = zscore(st, phi)
        cache[gw] = st
    st = cache[gw]
    if demo and st.expert_z is None:
        if s.expert == "contest":
            top, rest = contest_experts(gw, inp, st, s.r_pct)
            st.expert_z, st.rest_z = zscore(st, team_features(st, top)), zscore(st, team_features(st, rest))
        else:
            st.expert_z = zscore(st, team_features(st, greedy_expert(st, s.greedy_gamma)))
    return st


def field_contrast(s):
    return s.expert == "contest" and s.contrast == "field"


def background(st, s, policy_z=None):
    """The MaxEnt background of a demonstration week: the policy's samples, the contrast teams and the experts."""
    parts = [] if policy_z is None else [policy_z]
    return torch.cat(parts + [st.rest_z if field_contrast(s) else st.ref_z, st.expert_z])


def apply_floor(reward, s):
    """No-op: s.mean_floor is now a fixed term mean_floor * (expected points, z) in Reward.forward, fitted around by the
    learned part. It used to clamp the learned weight at mean_floor / beta_base, which blew up (to NaN) as beta_base
    went to 0 and left the search with no team (the first floor runs)."""
    return


def train(states, demo_gws, policy, reward, opt_pi, opt_r, s, iters, log=None):
    """Alternate MaxEnt IRL steps on the reward and PPO steps on the policy over every state."""
    rng = np.random.default_rng(int(torch.randint(1 << 30, (1,))))
    target = [g for g in states if g not in demo_gws]
    all_demo = list(demo_gws)
    for it in range(iters):
        demo_gws = (list(rng.choice(all_demo, s.weeks_per_iter, replace=False)) if len(all_demo) > s.weeks_per_iter
                    else all_demo)
        batch = {}
        for gw in demo_gws + target:
            st = states[gw]
            with torch.no_grad():
                pl, cl = policy(st.x, st.adj)
                picks, cap, vice, logp, _, ok = rollout(st, pl, cl, s.batch)
            phi = zscore(st, team_features(st, to_multipliers(st, picks[ok].numpy(), cap[ok].numpy(), vice[ok].numpy())))
            batch[gw] = (picks[ok], cap[ok], vice[ok], logp[ok], phi)
        # reward: MaxEnt IRL, background = policy samples + random feasible teams + experts
        irl_loss = torch.tensor(0.0)
        if demo_gws:
            for _ in range(s.reward_steps):
                opt_r.zero_grad()
                loss = 0
                for gw in demo_gws:
                    st = states[gw]
                    bg = background(st, s, batch[gw][4])
                    loss = loss - reward(st.expert_z).mean() + logmeanexp(reward(bg))
                loss = loss / len(demo_gws) + s.l2_reward * sum((p ** 2).sum() for p in reward.parameters())
                loss.backward()
                opt_r.step()
                apply_floor(reward, s)
                irl_loss = loss.detach()
        # policy: PPO on the learned reward, advantage normalized per gameweek
        with torch.no_grad():
            adv = {}
            for gw in [g for g, b in batch.items() if len(b[0]) < 2]:  # a gameweek with < 2 legal samples: no update
                del batch[gw]
            for gw, b in batch.items():
                r = reward(b[4])
                adv[gw] = (r - r.mean()) / (r.std() + 1e-6)
        for _ in range(s.ppo_epochs):
            opt_pi.zero_grad()
            loss = 0
            for gw, (picks, cap, vice, logp_old, _) in batch.items():
                st = states[gw]
                pl, cl = policy(st.x, st.adj)
                _, _, _, logp, ent, _ = rollout(st, pl, cl, len(picks), actions=(picks, cap, vice))
                ratio = torch.exp(logp - logp_old)
                a = adv[gw]
                loss = loss - torch.min(ratio * a, ratio.clamp(1 - s.clip, 1 + s.clip) * a).mean() - s.ent_coef * ent.mean()
            (loss / len(batch)).backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_pi.step()
        if not batch:
            continue
        if log is not None and (it + 1) % 10 == 0:
            with torch.no_grad():
                gap = np.mean([(reward(states[g].expert_z).mean() - reward(batch[g][4]).mean()).item() for g in demo_gws if g in batch]) if any(g in batch for g in demo_gws) else np.nan
                pts = np.mean([b[4][:, 0].mean().item() for b in batch.values()])
            log.append({"iter": it + 1, "irl_loss": float(irl_loss), "expert_minus_policy_R": gap, "policy_mean_z": pts})


def train_reward(states, demo_gws, reward, opt_r, s, steps):
    """MaxEnt IRL without a policy (policy=False): background = the contrast teams and the experts."""
    log = []
    for step in range(steps):
        opt_r.zero_grad()
        loss = sum(-reward(states[g].expert_z).mean() + logmeanexp(reward(background(states[g], s))) for g in demo_gws)
        loss = loss / len(demo_gws) + s.l2_reward * sum((p ** 2).sum() for p in reward.parameters())
        loss.backward()
        opt_r.step()
        apply_floor(reward, s)
        if (step + 1) % 50 == 0:
            log.append({"iter": step + 1, "irl_loss": loss.item()})
    return log


def search(st, reward, s, ms, n_starts=5):
    """policy=False: swap search under the learned reward from the MIQP base team (lambda = 0) and the best random
    legal teams under the reward."""
    starts = []
    base, _ = mvt.solve_for_lambda(st.cands, st.mu[st.idx], st.sigma[np.ix_(st.idx, st.idx)], np.zeros(len(st.idx)),
                                   0.0, ms)
    if base is not None:
        w = np.zeros(len(st.idx))
        w[base.index] = (base["w"] * 2).round() / 2
        starts.append(w)
    zeros = torch.zeros(len(st.cands))
    with torch.no_grad():
        picks, cap, vice, _, _, ok = rollout(st, zeros, zeros, s.n_decode)
    W = to_multipliers(st, picks[ok].numpy(), cap[ok].numpy(), vice[ok].numpy())
    with torch.no_grad():
        R = reward(zscore(st, team_features(st, W))).numpy()
    starts += [W[i][st.idx] for i in np.argsort(-R)[:n_starts]]
    best, best_r = None, -np.inf
    for w0 in starts:
        w = polish(st, w0, reward)
        full = np.zeros((1, len(st.players)))
        full[0, st.idx] = w
        with torch.no_grad():
            r = reward(zscore(st, team_features(st, full))).item()
        if r > best_r:
            best, best_r = w, r
    return team_frame(st, best), team_frame(st, starts[0]), best_r


def decode(st, policy, reward, s):
    """The best team under the learned reward among n_decode policy samples and the greedy decode, polished by swaps."""
    with torch.no_grad():
        pl, cl = policy(st.x, st.adj)
        cands = [rollout(st, pl, cl, 1, greedy=True)]
        for _ in range(int(np.ceil(s.n_decode / 1000))):
            cands.append(rollout(st, pl, cl, 1000))
    picks = torch.cat([c[0][c[5]] for c in cands]).numpy()
    cap = torch.cat([c[1][c[5]] for c in cands]).numpy()
    vice = torch.cat([c[2][c[5]] for c in cands]).numpy()
    W = to_multipliers(st, picks, cap, vice)
    with torch.no_grad():
        R = reward(zscore(st, team_features(st, W))).numpy()
    best = int(R.argmax())
    w = W[best][st.idx]
    sampled = w.copy()
    if s.polish:
        w = polish(st, w, reward)
    return team_frame(st, w), team_frame(st, sampled), float(R.max())


def polish(st, w, reward, max_passes=20):
    """Swap-improvement under the learned reward on the shortlist: best single swap (the newcomer takes the outgoing
    player's multiplier) or best armband, while the reward rises."""
    def score(Wc):
        with torch.no_grad():
            full = np.zeros((len(Wc), len(st.players)))
            full[:, st.idx] = Wc
            return reward(zscore(st, team_features(st, full))).numpy()
    cur = score(w[None])[0]
    for _ in range(max_passes):
        picks = np.where(w > 0)[0]
        trials = []
        for i in picks:
            for j in np.setdiff1d(np.arange(len(w)), picks):
                new = picks.copy()
                new[new == i] = j
                if mvt.feasible(new, st.cands):
                    t = w.copy()
                    t[j], t[i] = w[i], 0.0
                    trials.append(t)
        for c in picks:
            for v in picks:
                if c != v:
                    t = (w > 0).astype(float)
                    t[c], t[v] = mvt.CAPTAIN, mvt.VICE
                    trials.append(t)
        trials = np.array(trials)
        sc = score(trials)
        if sc.max() <= cur + 1e-6:
            break
        w, cur = trials[sc.argmax()], sc.max()
    return w


def team_frame(st, w):
    return st.cands.assign(w=w, captain=w == mvt.CAPTAIN, vice=w == mvt.VICE)[w > 0]


# ---------------------------------------------------------------------------- walk-forward
def run(s: Settings, gws=None, recompute=False, verbose=True):
    """Every gameweek's IRL team, cached in s.cache() with the networks for a warm start."""
    torch.set_num_threads(s.threads)
    ms = s.mvt_settings()
    inp = mvt.Inputs(ms)
    gws = mvt.gameweeks(inp, ms, gws)
    path = s.cache()
    cache = pickle.loads(path.read_bytes()) if path.exists() and not recompute else {"settings": asdict(s), "results": {}}
    # settings added after a cache was written count as their current value; the SCIP version's "solver" is dropped
    cache["settings"].pop("solver", None)
    cache["settings"] = {**{k: v for k, v in asdict(s).items() if k not in cache["settings"]}, **cache["settings"]}
    if cache["settings"] != asdict(s):
        raise ValueError(f"{path} was made with other settings; delete it or pass recompute=True")
    states = {}
    in_dim = len(NODE_FEATURES) + 4
    policy, reward = HGATPolicy(in_dim, s.hidden, s.heads), Reward(s.reward, s.mean_floor)
    warm = False
    if cache.get("models"):
        policy.load_state_dict(cache["models"]["policy"])
        reward.load_state_dict(cache["models"]["reward"])
        warm = True
    opt_pi = torch.optim.Adam(policy.parameters(), lr=s.lr_policy)
    opt_r = torch.optim.Adam(reward.parameters(), lr=s.lr_reward)
    for gw in gws:
        if gw in cache["results"]:
            continue
        torch.manual_seed(s.seed + gw)
        demo = [t for t in inp.contest_gws if s.first_demo_gw <= t < gw and mvt.last_contest_before(t, inp) is not None]
        sts = {t: prepare_state(t, inp, s, True, states) for t in demo}
        sts[gw] = prepare_state(gw, inp, s, False, states)
        log = []
        if s.policy:
            train(sts, demo, policy, reward, opt_pi, opt_r, s, s.iters_next if warm else s.iters_first, log)
            team, sampled, R = decode(sts[gw], policy, reward, s)
        else:  # sampled = the MIQP base team the search starts from
            log = train_reward(sts, demo, reward, opt_r, s, (s.iters_next if warm else s.iters_first) * s.reward_steps)
            team, sampled, R = search(sts[gw], reward, s, ms)
        warm = True
        assert mvt.feasible(team.index.to_numpy(), sts[gw].cands) and sorted(team["w"]) == [1.0] * 9 + [1.5, 2.0]
        cache["results"][gw] = {"gw": gw, "team": team, "sampled": sampled, "R": R, "log": pd.DataFrame(log),
                                "coefficients": reward.coefficients(),
                                "beta": dict(zip(MODALITIES, torch.softmax(reward.logit_beta, 0).tolist()))}
        cache["models"] = {"policy": policy.state_dict(), "reward": reward.state_dict()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cache))
        if verbose:
            pts = mvt.team_points(team, gw, inp)
            mean = float((team["pred"] * team["w"]).sum())
            print(f"GW{gw}: {len(demo)} demo weeks, team mu {mean:.1f}, actual {pts}, rank "
                  f"{mvt.contest_rank(pts, gw, inp)[:2]}", flush=True)
    return {gw: cache["results"][gw] for gw in gws}, inp


# ---------------------------------------------------------------------------- evaluation
def evaluate(results, inp, s, mvt_results=None):
    """Per contest gameweek: the IRL team's predicted and actual points, rank and prize, next to the MVT (lambda*)
    and base (lambda = 0) teams when mvt_results (mvt.run's) are given."""
    rows = []
    for gw, res in results.items():
        if gw not in inp.contest_gws:
            continue
        n = inp.managers["gameweek"].eq(gw).sum()
        row = {"round": gw, "entries": n, "target_rank": int(np.ceil((1 - s.r_pct) * n))}
        teams = {"irl": res["team"]}
        if mvt_results is not None and gw in mvt_results:
            m = mvt_results[gw]
            teams |= {"mvt": m["teams"][m["lambda_star"]], "base": m["teams"][0.0]}
        for label, team in teams.items():
            pts = mvt.team_points(team, gw, inp)
            rank, _, prize = mvt.contest_rank(pts, gw, inp)
            row |= {f"{label}_mean": float((team["pred"] * (team["w"] * 2).round() / 2).sum()),
                    f"{label}_points": pts, f"{label}_rank": rank, f"{label}_prize": prize}
        rows.append(row)
    return pd.DataFrame(rows).set_index("round")


def real_field(inp, gws, r_pct=0.8):
    """Per contest gameweek, the real FantasyGo entries: winner, top-(1 - r_pct) cut, median and mean points."""
    m = inp.managers[inp.managers["gameweek"].isin(gws)]
    g = m.groupby("gameweek")["points"]
    return pd.DataFrame({"real_winner": g.max(), "real_cut": g.quantile(r_pct), "real_median": g.median(),
                         "real_mean": g.mean()}).rename_axis("round")


def against_regulars(totals, inp, gws):
    """Season totals over gws against the real managers who entered every one of them: for each team (name ->
    total), the share of those managers it beats, and their median and best totals."""
    m = inp.managers[inp.managers["gameweek"].isin(gws)]
    m = m.sort_values("points", ascending=False).drop_duplicates(["gameweek", "manager"])  # a manager's best entry
    n = m.groupby("manager")["gameweek"].nunique()
    reg = m[m["manager"].isin(n[n == len(gws)].index)].groupby("manager")["points"].sum()
    out = {"regulars": len(reg), "regular_median": reg.median() if len(reg) else np.nan,
           "regular_best": reg.max() if len(reg) else np.nan}
    for name, total in totals.items():
        out[f"{name}_beats_pct"] = float((reg < total).mean()) if len(reg) else np.nan
    return out


def summary(e, s):
    out = {}
    for label in [c[:-7] for c in e.columns if c.endswith("_points")]:
        out[label] = {"points": e[f"{label}_points"].sum(), "mean_pred": e[f"{label}_mean"].sum(),
                      "median_rank_pct": (e[f"{label}_rank"] / e["entries"]).median(),
                      f"weeks_in_top_{round((1 - s.r_pct) * 100)}pct": int((e[f"{label}_rank"] <= e["target_rank"]).sum()),
                      "prizes": e[f"{label}_prize"].sum()}
    return pd.DataFrame(out).T


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--season", default="23-24")
    parser.add_argument("--history", nargs="*", default=["22-23"])
    parser.add_argument("--expert", default="contest", choices=["contest", "greedy"])
    parser.add_argument("--reward", default="linear", choices=["linear", "mlp"])
    parser.add_argument("--r-pct", type=float, default=0.8)
    parser.add_argument("--contrast", default="field", choices=["field", "random"])
    parser.add_argument("--no-policy", action="store_true", help="reward only, swap search from the MIQP base team")
    parser.add_argument("--mean-floor", type=float, default=None)
    parser.add_argument("--gws", help="e.g. 6-38 or 20 (default: every contest gameweek from 6)")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    s = Settings(season=args.season, history=tuple(args.history), expert=args.expert, reward=args.reward,
                 r_pct=args.r_pct, contrast=args.contrast, policy=not args.no_policy, mean_floor=args.mean_floor)
    gws = None
    if args.gws:
        lo, _, hi = args.gws.partition("-")
        gws = range(int(lo), int(hi or lo) + 1)
    results, inp = run(s, gws, args.recompute)
    ms = mvt.Settings(season=s.season, history=s.history, r_pct=s.r_pct)
    mvt_res = pickle.loads(ms.cache().read_bytes())["results"] if ms.cache().exists() else None
    e = evaluate(results, inp, s, mvt_res)
    print(f"\nWrote {s.cache()}\n")
    print(summary(e, s).round(3).to_string())


if __name__ == "__main__":
    main()
