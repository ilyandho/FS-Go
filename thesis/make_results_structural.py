"""Tables, figures and numbers for Chapter 4 (structural pipeline: predictions, Haugh & Singal on FantasyGo, the H2H
league), from the saved results of playground/predictors/structural. Run from that folder's src/:

    cd playground/predictors/structural/src
    python ../../../../thesis/make_results_structural.py [predictions] [stage1] [stage2]

Figures go to thesis/full text/figures/ch4_*.pdf, tables and numbers to thesis/results_structural/. Nothing is
refitted except where a section says so (the worked 2024-25 gameweek re-solves one week's frontier).
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "full text" / "figures"
RES = ROOT / "results_structural"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
OUT = Path("../outputs")
SEASONS = [("23-24", "22-23"), ("24-25", "23-24")]
POS = ["GK", "DEF", "MID", "FWD"]
NUMBERS = {}

# one style for every figure: greyscale-safe (each series also has its own line style / marker)
BLUE, ORANGE, AQUA, YELLOW, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8f98", "#22252b"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5b6068", "axes.grid": True, "grid.color": "#e3e5e8", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def num(key, value):
    NUMBERS[key] = value if not isinstance(value, (np.floating, np.integer)) else value.item()
    return value


def metrics(y, p):
    e = y - p
    return {"rows": len(y), "rmse": float(np.sqrt((e ** 2).mean())),
            "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), "rho": float(spearmanr(p, y)[0])}


# ============================================================================ predictions
def load_preds(season, hist):
    d = pd.read_csv(OUT / season / f"structural_predictions_history_{hist}.csv")
    return d


def baselines(d):
    """Walk-forward baselines per player-fixture: the position's mean points in earlier gameweeks of the season and
    the player's own mean points per fixture so far in the season (0 if none)."""
    d = d.sort_values(["round", "fpl_id", "fixture_no"]).copy()
    by_round = d.groupby(["round", "pos"])["total_points"].agg(["sum", "size"]).reset_index()
    by_round[["csum", "cn"]] = by_round.groupby("pos")[["sum", "size"]].cumsum() - by_round[["sum", "size"]].values
    d = d.merge(by_round[["round", "pos", "csum", "cn"]], on=["round", "pos"], how="left")
    d["base_pos"] = (d["csum"] / d["cn"]).fillna(d["total_points"].mean())
    pr = d.groupby(["round", "fpl_id"])["total_points"].agg(["sum", "size"]).reset_index().sort_values("round")
    pr[["psum", "pn"]] = pr.groupby("fpl_id")[["sum", "size"]].cumsum() - pr[["sum", "size"]].values
    d = d.merge(pr[["round", "fpl_id", "psum", "pn"]], on=["round", "fpl_id"], how="left")
    d["base_player"] = (d["psum"] / d["pn"].replace(0, np.nan)).fillna(0.0)
    return d


def predictions():
    acc_rows, base_rows, comp_rows, cal = [], [], [], {}
    fig_gw, axes_gw = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for k, (season, hist) in enumerate(SEASONS):
        d = baselines(load_preds(season, hist))
        d = d[d["round"] >= 5]
        num(f"pred_{season}_rows", len(d))
        num(f"pred_{season}_players_per_gw", round(d.groupby("round")["fpl_id"].nunique().mean()))
        num(f"pred_{season}_share_played", round(d["played"].mean(), 3))
        for pos in POS + ["All"]:
            x = d if pos == "All" else d[d["pos"] == pos]
            a = metrics(x["total_points"], x["pred"])
            pl = x[x["played"]]
            b = metrics(pl["total_points"], pl["pred_if_plays"])
            acc_rows.append({"season": season, "pos": pos, **{f"all_{m}": v for m, v in a.items()},
                             **{f"played_{m}": v for m, v in b.items()}})
        for name, col in [("Structural model", "pred"), ("Player's season mean", "base_player"),
                          ("Position mean", "base_pos")]:
            base_rows.append({"season": season, "prediction": name, **metrics(d["total_points"], d[col])})
        # RMSE by gameweek
        g = d.groupby("round").apply(lambda x: pd.Series({
            "model": np.sqrt(((x.total_points - x.pred) ** 2).mean()),
            "season_mean": np.sqrt(((x.total_points - x.base_player) ** 2).mean())}))
        ax = axes_gw[k]
        ax.plot(g.index, g["season_mean"], color=GREY, ls="--", marker="s", ms=2.5, label="Player's season mean")
        ax.plot(g.index, g["model"], color=BLUE, marker="o", ms=2.5, label="Structural model")
        ax.set_title(f"20{season}")
        ax.set_xlabel("Gameweek")
        num(f"pred_{season}_rmse_gw_range", [round(g["model"].min(), 2), round(g["model"].max(), 2)])
        num(f"pred_{season}_model_beats_baseline_weeks", int((g["model"] < g["season_mean"]).sum()))
        num(f"pred_{season}_weeks", len(g))
        # components: mean predicted and realised points per player-fixture
        comp = component_table(d, season)
        comp_rows += comp
        # calibration
        bins = pd.cut(d["p_play"], [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0], include_lowest=True)
        cal[season] = {
            "play": d.groupby(bins, observed=True).agg(pred=("p_play", "mean"), obs=("played", "mean"), n=("played", "size")),
            "points": d.assign(b=pd.qcut(d["pred"].rank(method="first"), 20, labels=False)).groupby("b")
                       .agg(pred=("pred", "mean"), obs=("total_points", "mean"))}
        num(f"pred_{season}_mean_pplay", [round(d["p_play"].mean(), 3), round(d["played"].mean(), 3)])
        p60obs = (d["minutes"] >= 60).mean()
        num(f"pred_{season}_mean_p60", [round(d["p60"].mean(), 3), round(p60obs, 3)])
        top = d[d.groupby("round")["pred"].rank(ascending=False, pct=True) <= 0.10]
        num(f"pred_{season}_top_decile", [round(top["pred"].mean(), 2), round(top["total_points"].mean(), 2),
                                          int(round(top.groupby("round").size().mean()))])
        players_figure(d, season)
    axes_gw[0].set_ylabel("RMSE (points)")
    h, l = axes_gw[0].get_legend_handles_labels()
    fig_gw.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    save(fig_gw, "ch4_pred_rmse_gw")
    acc, base, comp = pd.DataFrame(acc_rows), pd.DataFrame(base_rows), pd.DataFrame(comp_rows)
    acc.to_csv(RES / "pred_accuracy.csv", index=False)
    base.to_csv(RES / "pred_baselines.csv", index=False)
    comp.to_csv(RES / "pred_components.csv", index=False)
    print(acc.round(3).to_string(), "\n", base.round(3).to_string(), "\n", comp.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for season, mk, col, ls in [("23-24", "o", BLUE, "-"), ("24-25", "s", ORANGE, "--")]:
        c = cal[season]
        axes[0].plot(c["play"]["pred"], c["play"]["obs"], marker=mk, color=col, ls=ls, ms=4, label=f"20{season}")
        axes[1].plot(c["points"]["pred"], c["points"]["obs"], marker=mk, color=col, ls=ls, ms=3.5, label=f"20{season}")
    for ax, lab in [(axes[0], "probability of playing"), (axes[1], "points")]:
        lim = [0, 1] if ax is axes[0] else [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, ls=":", color=INK, lw=1)
        ax.set_xlabel(f"Predicted {lab}")
        ax.set_ylabel(f"Observed {lab}" if ax is axes[0] else "Mean realised points")
    axes[0].legend(loc="upper left")
    save(fig, "ch4_pred_calibration")


GOAL_PTS = {"GK": 6, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}


def realised_components(season):
    """Per player and gameweek, the realised points of each component from vaastav's merged_gw.csv."""
    sys.path.insert(0, ".")
    import config
    m = pd.read_csv(f"{config.paths(season).vaastav_cache}/merged_gw.csv",
                    usecols=["element", "GW", "goals_scored", "assists", "clean_sheets", "bonus"])
    return m.groupby(["GW", "element"]).sum().rename_axis(["round", "fpl_id"])


def component_table(d, season):
    """Mean predicted (e_*) and realised points per player-fixture by component and position (realised components
    rebuilt from the FPL scoring rules where the raw counts are not in the file: appearance and total only)."""
    rows = []
    real = realised_components(season)
    pg = d.groupby(["round", "fpl_id", "pos"]).agg(
        e_app=("e_app", "sum"), e_cs=("e_cs", "sum"), e_goals=("e_goals", "sum"), e_assists=("e_assists", "sum"),
        e_bonus=("e_bonus", "sum"), pred=("pred", "sum"), pts=("total_points", "sum"), n=("fixture_no", "size"),
        app=("minutes", lambda m: sum(2 if v >= 60 else (1 if v > 0 else 0) for v in m))).reset_index()
    pg = pg.join(real, on=["round", "fpl_id"])
    for pos in POS:
        x = pg[pg["pos"] == pos]
        n = x["n"].sum()  # per player-fixture, as the accuracy tables
        rows.append({"season": season, "pos": pos,
                     "app_pred": x["e_app"].sum() / n, "app_real": x["app"].sum() / n,
                     "cs_pred": x["e_cs"].sum() / n, "cs_real": (x["clean_sheets"] * CS_PTS[pos]).sum() / n,
                     "goals_pred": x["e_goals"].sum() / n, "goals_real": (x["goals_scored"] * GOAL_PTS[pos]).sum() / n,
                     "assists_pred": x["e_assists"].sum() / n, "assists_real": (x["assists"] * 3).sum() / n,
                     "bonus_pred": x["e_bonus"].sum() / n, "bonus_real": x["bonus"].sum() / n,
                     "total_pred": x["pred"].sum() / n, "total_real": x["pts"].sum() / n})
    return rows


def players_figure(d, season, min_weeks=28, seed=7):
    """One player per position, drawn with a fixed seed from those who played in at least min_weeks gameweeks."""
    rng = np.random.default_rng(seed)
    pg = d.groupby(["round", "fpl_id", "pos", "name"]).agg(pred=("pred", "sum"), pts=("total_points", "sum"),
                                                          played=("played", "any")).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True)
    chosen = {}
    for ax, pos in zip(axes.ravel(), POS):
        weeks = pg[pg["pos"] == pos].groupby("fpl_id")["played"].sum()
        cand = sorted(weeks[weeks >= min_weeks].index)
        e = cand[rng.integers(len(cand))]
        x = pg[pg["fpl_id"] == e].sort_values("round")
        chosen[pos] = x["name"].iloc[0]
        ax.bar(x["round"], x["pts"], color="#c9ccd1", width=0.8, label="Realised points")
        ax.plot(x["round"], x["pred"], color=BLUE, marker="o", ms=2.5, label=r"Predicted $\mu_{\delta,i}$")
        ax.set_title(f"{pos}: {x['name'].iloc[0]}")
    for ax in axes[1]:
        ax.set_xlabel("Gameweek")
    for ax in axes[:, 0]:
        ax.set_ylabel("Points")
    axes[0, 0].legend(loc="upper left")
    save(fig, f"ch4_pred_players_{season.replace('-', '')}")
    num(f"pred_{season}_players_shown", chosen)


def sigma_illustration():
    """The correlation structure of Sigma_delta at gameweek 20 of each season: 2023-24's table of rho per
    (relationship, position pair), 2024-25's team factor a_p a_q; and the players' error sd by position."""
    sys.path.insert(0, ".")
    import h2h
    import mvt
    s1 = mvt.Settings()
    inp1 = mvt.Inputs(s1)
    hist = inp1.preds[inp1.preds["round"] < 20]
    tab = mvt.correlation_table(hist, inp1.opponents, s1.min_history)
    tab.reset_index().to_csv(RES / "sigma_rho_2324_gw20.csv", index=False)
    s2 = h2h.Settings()
    inp2 = h2h.Inputs(s2)
    hist2 = inp2.preds[inp2.preds["round"] < 20]
    tab2 = mvt.correlation_table(hist2, inp2.opponents, s2.min_history)
    a = h2h.team_loadings(tab2)
    num("sigma_2425_gw20_loadings", {k: round(v, 3) for k, v in a.items()})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), layout="constrained")
    for ax, (title, mat) in zip(axes, [
        ("2023-24 teammates", lambda p, q: tab["rho"].get(("same", mvt.pos_pair(p, q)), np.nan)),
        ("2023-24 opponents", lambda p, q: tab["rho"].get(("opp", mvt.pos_pair(p, q)), np.nan)),
        ("2024-25 teammates ($a_pa_q$)", lambda p, q: a[p] * a[q] if p != q or True else np.nan)]):
        M = np.array([[mat(p, q) for q in POS] for p in POS])
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.15, vmax=0.15)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j]) > 0.1 else INK)
        ax.set_xticks(range(4), POS)
        ax.set_yticks(range(4), POS)
        ax.set_title(title)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.75, label=r"$\rho$", pad=0.02)
    save(fig, "ch4_sigma_corr")
    num("sigma_2324_gw20_rho", {f"{r}:{p}-{q}": round(v, 3) for (r, (p, q)), v in tab["rho"].items()})
    num("sigma_2324_gw20_pairs", int(tab["n_pairs"].sum()))
    # error sd by position (players with >= 3 gameweeks of errors before GW20)
    sd_rows = []
    for season, inp in [("23-24", inp1), ("24-25", inp2)]:
        h = inp.preds[inp.preds["round"] < 20]
        h = h[h["played"]]  # players with at least 3 appearances: a non-playing reserve's error is 0
        e = mvt.match_errors(h)
        v = e.groupby(h["fpl_id"]).agg(["std", "size"])
        v = v[v["size"] >= 3]
        posmap = h.drop_duplicates("fpl_id").set_index("fpl_id")["pos"]
        for p, s in v["std"].groupby(posmap.reindex(v.index)):
            sd_rows.append({"season": season, "pos": p, "median_sd": s.median(), "q10": s.quantile(0.1),
                            "q90": s.quantile(0.9), "players": len(s)})
    pd.DataFrame(sd_rows).to_csv(RES / "sigma_sd_gw20.csv", index=False)
    print(pd.DataFrame(sd_rows).round(2).to_string())


# ============================================================================ stage 1: Haugh & Singal on FantasyGo
S1_R = [0.5, 0.8, 0.9, 0.99, 1.0]


def s1_load(r):
    sys.path.insert(0, ".")
    import mvt
    from dataclasses import replace
    s = replace(mvt.Settings(), r_pct=r)
    path = s.cache()
    if not path.exists():
        return None, s
    res = pickle.loads(path.read_bytes())["results"]
    if len(res) < 29:
        print(f"stage 1 r={r}: only {len(res)} gameweeks, skipped")
        return None, s
    return res, s


def stage1():
    sys.path.insert(0, ".")
    import mvt
    inp = mvt.Inputs(mvt.Settings())
    summ, per_gw, frontiers = [], {}, {}
    for r in S1_R:
        res, s = s1_load(r)
        if res is None:
            continue
        ev = mvt.evaluate(res, inp, s)
        ev["mvt_win"], ev["base_win"] = ev["mvt_rank"] == 1, ev["base_rank"] == 1
        ev["hit_mvt"] = ev["mvt_rank"] <= ev["target_rank"]
        ev["hit_base"] = ev["base_rank"] <= ev["target_rank"]
        ev["lam"] = ev["lambda_star"].astype(float)
        per_gw[r] = ev
        frontiers[r] = {gw: x["frontier"] for gw, x in res.items()}
        for lab in ("mvt", "base"):
            summ.append({"r": r, "model": "MVT" if lab == "mvt" else "Baseline",
                         "points": ev[f"{lab}_points"].sum(), "mean_points": ev[f"{lab}_points"].mean(),
                         "wins": int((ev[f"{lab}_rank"] == 1).sum()), "top3": int((ev[f"{lab}_rank"] <= 3).sum()),
                         "top1pct": int((ev[f"{lab}_rank"] <= np.maximum(1, np.ceil(0.01 * ev["entries"]))).sum()),
                         "top_target": int((ev[f"{lab}_rank"] <= ev["target_rank"]).sum()),
                         "median_rank_pct": (ev[f"{lab}_rank"] / ev["entries"]).median(),
                         "prizes": ev[f"{lab}_prize"].sum(), "mean_pred": ev[f"{lab}_mean"].mean(),
                         "mean_sd": ev[f"{lab}_sd"].mean(), "mean_prob": ev[f"{lab}_prob"].mean(),
                         "lam_pos_weeks": int((ev["lam"] > 0).sum()) if lab == "mvt" else 0,
                         "mean_lam": ev["lam"].mean() if lab == "mvt" else 0.0,
                         "brier": float(((ev[f"{lab}_prob"] - ev[f"hit_{lab}"]) ** 2).mean()),
                         "same_team_weeks": int((ev["lam"] == 0).sum()) if lab == "mvt" else 0})
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "s1_summary.csv", index=False)
    print(summ.round(3).to_string())
    pd.concat({r: e for r, e in per_gw.items()}, names=["r"]).to_csv(RES / "s1_by_gw.csv")
    rs = sorted(per_gw)
    num("s1_r_available", rs)
    e0 = per_gw[rs[0]]
    num("s1_weeks", len(e0))
    num("s1_entries_range", [int(e0["entries"].min()), int(e0["entries"].max()), float(e0["entries"].median())])

    # G against the real cut, per gameweek (g_gaps: real cut, mean and sd of the uncorrected simulated G)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    gap_stats = {}
    for ax, r in zip(axes, [0.8, 0.99]):
        g = pickle.loads((OUT / "23-24" / "mvt" / f"g_gaps_r{round(r * 100)}_nfix_gurobi.pkl").read_bytes())
        gaps = pd.DataFrame(g["gaps"], index=["cut", "G", "sd"]).T.sort_index()
        gaps = gaps[gaps.index.isin(e0.index)]
        ax.fill_between(gaps.index, gaps["G"] - gaps["sd"], gaps["G"] + gaps["sd"], color=BLUE, alpha=0.18, lw=0,
                        label=r"simulated $G^{(r')}$, mean $\pm$ sd")
        ax.plot(gaps.index, gaps["G"], color=BLUE, marker="o", ms=2.5)
        ax.plot(gaps.index, gaps["cut"], color=INK, ls="--", marker="s", ms=2.5, label="real contest cut")
        ax.set_title(f"$r$ = {r:g} ({'top 20%' if r == 0.8 else 'about 3rd place'})")
        ax.set_xlabel("Gameweek")
        d = gaps["cut"] - gaps["G"]
        gap_stats[r] = {"mean_gap": round(d.mean(), 1), "sd_gap": round(d.std(), 1),
                        "mean_sd_G": round(gaps["sd"].mean(), 1), "weeks_cut_above": int((d > 0).sum()), "n": len(d)}
    axes[0].set_ylabel("Points")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    save(fig, "ch4_s1_field_gap")
    num("s1_gap_stats", gap_stats)

    # worked gameweek: the frontier at r = 0.8 and r = 0.99 in the same gameweek
    wk = 10
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for r, col, mk, ls in [(0.8, BLUE, "o", "-"), (0.99, ORANGE, "s", "--")]:
        if r not in frontiers:
            continue
        f = frontiers[r][wk]
        f = f[f["lambda"] != "saa"].astype({"lambda": float})
        axes[0].plot(f["sd"], f["mean"], color=col, marker=mk, ls=ls, ms=4, label=f"$r$ = {r:g}")
        star = per_gw[r].loc[wk, "lam"]
        fs = f[f["lambda"] == star].iloc[0]
        axes[0].scatter([fs["sd"]], [fs["mean"]], s=90, facecolors="none", edgecolors=col, lw=1.4)
        xl = np.arange(len(f))
        axes[1].plot(xl, f["prob_beat"], color=col, marker=mk, ls=ls, ms=4, label=f"$r$ = {r:g}")
        axes[1].set_xticks(xl, [f"{v:g}" for v in f["lambda"]], rotation=45)
        f.assign(r=r).to_csv(RES / f"s1_frontier_gw{wk}_r{round(r * 100)}.csv", index=False)
        num(f"s1_gw{wk}_r{round(r * 100)}", {"lambda_star": star, "frontier": f.round(4).to_dict("records")})
    axes[0].set_xlabel(r"sd of team points $\sqrt{w^\top\Sigma_\delta w}$")
    axes[0].set_ylabel(r"expected points $w^\top\mu_\delta$")
    axes[1].set_xlabel(r"$\lambda$")
    axes[1].set_ylabel(r"$P(w(\lambda)^\top\delta > G^{(r')})$")
    axes[0].legend(loc="lower right")
    save(fig, "ch4_s1_frontier")

    # season: points and rank per gameweek, baseline against MVT at two values of r
    show = [r for r in (0.8, 1.0) if r in per_gw]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    base = per_gw[show[0]]
    x = np.arange(len(base))
    axes[0].plot(x, base["base_points"], color=INK, ls="--", marker="s", ms=3, label="Baseline")
    axes[1].plot(x, base["base_rank"] / base["entries"] * 100, color=INK, ls="--", marker="s", ms=3, label="Baseline")
    for r, col, mk in zip(show, [BLUE, ORANGE], ["o", "^"]):
        e = per_gw[r]
        axes[0].plot(x, e["mvt_points"], color=col, marker=mk, ms=3, label=f"MVT, $r$ = {r:g}")
        axes[1].plot(x, e["mvt_rank"] / e["entries"] * 100, color=col, marker=mk, ms=3, label=f"MVT, $r$ = {r:g}")
    axes[0].set_ylabel("Points")
    axes[1].set_ylabel("Rank (% of entries)")
    axes[1].invert_yaxis()
    axes[1].set_xticks(x, base.index, rotation=90)
    axes[1].set_xlabel("Gameweek")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    save(fig, "ch4_s1_season")

    # the effect of r
    m = summ[summ["model"] == "MVT"].set_index("r")
    b = summ[summ["model"] == "Baseline"].iloc[0]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.3))
    xr = np.arange(len(m))
    labels = [f"{r:g}" for r in m.index]
    axes[0].bar(xr, m["lam_pos_weeks"], color=BLUE, width=0.6)
    axes[0].set_title(r"weeks with $\lambda^*>0$")
    axes[1].plot(xr, m["mean_sd"], color=BLUE, marker="o")
    axes[1].axhline(b["mean_sd"], color=INK, ls="--", lw=1)
    axes[1].set_title("mean sd of the team")
    axes[2].plot(xr, m["points"], color=BLUE, marker="o")
    axes[2].axhline(b["points"], color=INK, ls="--", lw=1)
    axes[2].set_title("season points")
    axes[3].plot(xr, m["median_rank_pct"] * 100, color=BLUE, marker="o")
    axes[3].axhline(b["median_rank_pct"] * 100, color=INK, ls="--", lw=1)
    axes[3].set_title("median rank (%)")
    for ax in axes:
        ax.set_xticks(xr, labels)
        ax.set_xlabel("$r$")
    save(fig, "ch4_s1_r_effect")

    # calibration of the MVT's estimated P(beat), pooled over r
    pool = pd.concat([per_gw[r][["mvt_prob", "hit_mvt"]] for r in rs])
    bins = pd.cut(pool["mvt_prob"], [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    c = pool.groupby(bins, observed=True).agg(pred=("mvt_prob", "mean"), obs=("hit_mvt", "mean"), n=("hit_mvt", "size"))
    c.to_csv(RES / "s1_calibration.csv")
    num("s1_calibration_pooled", {"mean_pred": round(pool["mvt_prob"].mean(), 3), "obs": round(pool["hit_mvt"].mean(), 3),
                                  "n": len(pool)})
    # solver status over the frontier, per r
    num("s1_solver_status", {f"{r:g}": pd.concat(frontiers[r].values())["status"].value_counts().to_dict() for r in rs})
    s1_field_model(inp)
    s1_portfolio()


def s1_field_model(inp):
    """The selection model's expected pick shares against the real FantasyGo shares, and the tilts (gamma, kappa)."""
    sys.path.insert(0, ".")
    import mvt
    sp = pd.read_csv(OUT / "23-24" / "selection" / "league_select_probs.csv")
    sp = sp[sp["round"].isin(inp.contest_gws) & (sp["round"] >= 6)]
    rho = sp.groupby(["round", "position"]).apply(lambda x: spearmanr(x["pred_share"], x["fg_share"])[0])
    num("s1_selection_spearman", {p: round(rho.xs(p, level="position").median(), 3) for p in POS})
    top = sp.sort_values("pred_share", ascending=False).groupby(["round", "position"]).head(5)
    num("s1_selection_top5_share", {"pred": round(top.groupby(["round", "position"])["pred_share"].sum().mean(), 3),
                                    "real": round(top.groupby(["round", "position"])["fg_share"].sum().mean(), 3)})
    tilts = pd.DataFrame({gw: mvt.fit_tilts(gw, inp) for gw in inp.contest_gws if gw >= 6}, index=["gamma", "kappa"]).T
    tilts.to_csv(RES / "s1_tilts.csv")
    num("s1_tilts_last", tilts.iloc[-1].round(2).to_dict())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for pos, col, mk in zip(POS, [INK, BLUE, ORANGE, AQUA], ["s", "o", "^", "d"]):
        x = sp[sp["position"] == pos]
        axes[0].scatter(x["pred_share"], x["fg_share"], s=5, color=col, alpha=0.35, marker=mk, label=pos, lw=0)
    axes[0].plot([0, 1], [0, 1], ls=":", color=INK, lw=1)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("expected pick share (selection model)")
    axes[0].set_ylabel("real FantasyGo pick share")
    axes[0].legend(loc="upper left", markerscale=2.5)
    axes[1].plot(tilts.index, tilts["gamma"], color=BLUE, marker="o", ms=3, label=r"$\gamma$ (on $p_{\mathrm{play}}$)")
    axes[1].plot(tilts.index, tilts["kappa"], color=ORANGE, marker="^", ms=3, ls="--", label=r"$\kappa$ (on fixtures)")
    axes[1].set_xlabel("Gameweek")
    axes[1].set_ylabel("fitted exponent")
    axes[1].legend(loc="upper left")
    save(fig, "ch4_s1_field_model")


def s1_portfolio():
    """Haugh & Singal's Algorithm 7 (mvt_portfolio.py): N entries, gamma = 8, scored at the R20 fee and on the
    top-10 payout."""
    d = OUT / "23-24" / "mvt" / "portfolio" / "N40_g8_r99"
    e = pd.read_csv(d / "evaluation.csv")
    t = e.groupby(["chain", "N"]).agg(wins=("win", "sum"), top3=("top3", "sum"), median_best=("best_rank", "median"),
                                      prize=("prize", "sum"), prize10=("prize_top10", "sum"), cost=("cost", "sum"),
                                      avg=("stake_at_pool_rate", "sum"), mean_pts=("mean_pts", "mean"),
                                      unique=("unique", "mean")).reset_index()
    t["ret"], t["ret10"], t["vs_avg"] = t["prize"] / t["cost"], t["prize10"] / t["cost"], t["prize"] / t["avg"]
    x9 = e[e["gw"] != 9].groupby(["chain", "N"]).agg(p=("prize", "sum"), p10=("prize_top10", "sum"),
                                                      c=("cost", "sum")).reset_index()
    t["ret_ex9"], t["ret10_ex9"] = (x9["p"] / x9["c"]).values, (x9["p10"] / x9["c"]).values
    t.to_csv(RES / "s1_portfolio.csv", index=False)
    one = t[(t["chain"] == "benchmark") & (t["N"] == 1)].iloc[0]
    num("s1_avg_entrant_return", round(one["avg"] / one["cost"], 2))  # pool / (entries x R20), averaged
    print(t.round(2).to_string())
    # lambda* chosen per entry
    lams = []
    for f in sorted(d.glob("gw*.pkl")):
        r = pickle.loads(f.read_bytes())
        lg = r["strategic"]["log"]
        lams.append(lg["lambda"].value_counts())
    lam = pd.concat(lams, axis=1).fillna(0).sum(axis=1)
    num("s1_portfolio_lambda_counts", {f"{k:g}": int(v) for k, v in lam.items()})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for chain, col, mk, ls, lab in [("strategic", BLUE, "o", "-", "Strategic (MVT)"),
                                    ("benchmark", INK, "s", "--", r"Benchmark ($\lambda = 0$)")]:
        x = t[t["chain"] == chain]
        axes[0].plot(x["N"], x["top3"], color=col, marker=mk, ls=ls, label=lab)
        axes[1].plot(x["N"], x["median_best"], color=col, marker=mk, ls=ls, label=lab)
        axes[2].plot(x["N"], x["ret10"], color=col, marker=mk, ls=ls, label=lab)
        axes[2].plot(x["N"], x["ret10_ex9"], color=col, marker=mk, ls=":", alpha=0.6, mfc="white")
    axes[2].axhline(1, color=GREY, lw=1)
    axes[2].set_yscale("log")
    axes[0].set_title("weeks with a top-3 entry")
    axes[1].set_title("median best rank")
    axes[1].invert_yaxis()
    axes[2].set_title("prizes / entry fees")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 40], ["1", "5", "10", "20", "40"])
        ax.set_xlabel("entries $N$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    save(fig, "ch4_s1_portfolio")


# ============================================================================ stage 2: the H2H league
S2_R = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def s2_rows(path):
    return pd.DataFrame(pickle.loads(Path(path).read_bytes())["rows"]).T.sort_index()


def team_sd(rows, inp, s, cache={}):
    """sd of each week's chosen XI (captain x2) under that week's Sigma_delta."""
    sys.path.insert(0, ".")
    import h2h
    out = []
    for gw, row in rows.iterrows():
        if gw not in cache:
            players, mu, sigma, diag = h2h.build_mu_sigma(gw, inp, s)
            cache[gw] = (list(players.index), sigma)
        idx, sigma = cache[gw]
        at = {e: i for i, e in enumerate(idx)}
        v = np.zeros(len(idx))
        for e, wt in h2h.lineup_weights(row["lineup"]).items():
            if e in at:
                v[at[e]] = wt
        out.append(float(np.sqrt(v @ sigma @ v)))
    return np.array(out)


def stage2():
    sys.path.insert(0, ".")
    import h2h
    s = h2h.Settings()
    inp = h2h.Inputs(s)
    H = OUT / "24-25" / "h2h"
    base = s2_rows(H / "h2h_base_r50_history_23-24_gurobi.pkl")
    runs = {r: s2_rows(H / f"h2h_mvt_r{round(r * 100)}_history_23-24_gurobi.pkl") for r in S2_R}
    summary, table, gws = h2h.evaluate({"base": base, **{f"mvt_r{round(r * 100)}": x for r, x in runs.items()}}, inp)
    summary.to_csv(RES / "s2_summary.csv")
    print(summary.to_string())
    num("s2_weeks", len(gws))
    opp = base["opponent_points"].astype(float)
    rows = []
    base_sd = team_sd(base, inp, s)
    for name, x in [("Baseline", base)] + [(f"MVT r={r:g}", runs[r]) for r in S2_R]:
        p = x["points"].astype(float)
        lam = x["lambda_star"]
        sd = base_sd if name == "Baseline" else team_sd(x, inp, s)
        rows.append({"model": name, "points": p.sum(), "wins": int((p > opp).sum()), "draws": int((p == opp).sum()),
                     "losses": int((p < opp).sum()), "h2h": int(((p > opp) * 3 + (p == opp)).sum()),
                     "mean_pred": x["pred"].astype(float).mean(), "mean_sd": sd.mean(),
                     "transfers": int(x["n_transfers"].sum()),
                     "held": int((~x["made_transfer"].astype(bool)).sum()),
                     "lam_pos": int((lam.dropna().astype(float) > 0).sum()) if name != "Baseline" else 0,
                     "risk_seeking": int((x["sense"] == -1).sum()) if name != "Baseline" else 0,
                     "mean_prob": x["prob_beat"].astype(float).mean() if name != "Baseline" else np.nan,
                     "brier": float(((x["prob_beat"].astype(float) - (p > opp)) ** 2).mean()) if name != "Baseline" else np.nan})
    rt = pd.DataFrame(rows)
    real = base["real_points"].astype(float)
    rt = pd.concat([pd.DataFrame([{"model": "Real manager 205", "points": real.sum(), "wins": int((real > opp).sum()),
                                   "draws": int((real == opp).sum()), "losses": int((real < opp).sum()),
                                   "h2h": int(((real > opp) * 3 + (real == opp)).sum())}]), rt], ignore_index=True)
    rt.to_csv(RES / "s2_r_table.csv", index=False)
    print(rt.round(3).to_string())

    # W_o and the opponent model
    m50 = runs[0.5]
    num("s2_Wo_size", {"median": float(m50["n_opp_squads"].astype(float).median()),
                       "min": int(m50["n_opp_squads"].min()), "max": int(m50["n_opp_squads"].max()),
                       "fallback_weeks": int(m50["fallback_benchmark"].astype(bool).sum())})
    num("s2_lambda_r50", m50["lambda_star"].astype(str).value_counts().to_dict())

    # paired comparison over gameweeks, MVT r = 0.5 against the baseline
    from scipy.stats import wilcoxon, binomtest
    for r in S2_R:
        d = runs[r]["points"].astype(float) - base["points"].astype(float)
        nz = d[d != 0]
        boot = np.random.default_rng(0).choice(d.values, size=(10000, len(d))).sum(1)
        win_m = (runs[r]["points"].astype(float) > opp).astype(int)
        win_b = (base["points"].astype(float) > opp).astype(int)
        disc = win_m - win_b
        num(f"s2_paired_r{round(r * 100)}", {
            "n": len(d), "diff_total": float(d.sum()), "weeks_better": int((d > 0).sum()), "weeks_worse": int((d < 0).sum()),
            "weeks_equal": int((d == 0).sum()), "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) else None,
            "boot_ci_total": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "wins_only_mvt": int((disc > 0).sum()), "wins_only_base": int((disc < 0).sum()),
            "sign_test_wins_p": float(binomtest(int((disc > 0).sum()), int((disc != 0).sum())).pvalue) if (disc != 0).any() else None})

    # the season: cumulative points over the opponents' and H2H points
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    x = base.index.astype(int)
    for lab, pts, col, ls, mk in [("Baseline", base["points"], INK, "--", "s"),
                                  ("MVT, $r$ = 0.5", runs[0.5]["points"], BLUE, "-", "o"),
                                  ("MVT, $r$ = 0.8", runs[0.8]["points"], ORANGE, "-.", "^"),
                                  ("Real manager", real, GREY, ":", "d")]:
        pts = pts.astype(float)
        axes[0].plot(x, (pts - opp).cumsum(), color=col, ls=ls, marker=mk, ms=2.5, label=lab)
        axes[1].plot(x, ((pts > opp) * 3 + (pts == opp)).cumsum(), color=col, ls=ls, marker=mk, ms=2.5, label=lab)
    axes[0].axhline(0, color=GREY, lw=0.8)
    axes[0].set_ylabel("cumulative points minus opponent's")
    axes[1].set_ylabel("cumulative H2H points")
    for ax in axes:
        ax.set_xlabel("Gameweek")
    axes[1].legend(loc="upper left")
    save(fig, "ch4_s2_season")

    # the effect of r
    mv = rt[rt["model"].str.startswith("MVT")].reset_index(drop=True)
    bl = rt[rt["model"] == "Baseline"].iloc[0]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.3))
    xr = np.arange(len(mv))
    lab = [f"{r:g}" for r in S2_R]
    axes[0].bar(xr, mv["risk_seeking"], color=BLUE, width=0.6)
    axes[0].set_title(r"weeks with $\mu_{Y_w}<0$")
    axes[1].plot(xr, mv["mean_sd"], color=BLUE, marker="o")
    axes[1].axhline(bl["mean_sd"], color=INK, ls="--", lw=1)
    axes[1].set_title("mean sd of the team")
    axes[2].plot(xr, mv["points"], color=BLUE, marker="o")
    axes[2].axhline(bl["points"], color=INK, ls="--", lw=1)
    axes[2].set_title("season points")
    axes[3].plot(xr, mv["h2h"], color=BLUE, marker="o")
    axes[3].axhline(bl["h2h"], color=INK, ls="--", lw=1)
    axes[3].set_title("H2H points")
    for ax in axes:
        ax.set_xticks(xr, lab)
        ax.set_xlabel("$r$")
    save(fig, "ch4_s2_r_effect")

    # calibration of P(beat) (pooled over r)
    pool = pd.concat([pd.DataFrame({"p": runs[r]["prob_beat"].astype(float),
                                    "w": (runs[r]["points"].astype(float) > opp).astype(int)}) for r in S2_R])
    bins = pd.cut(pool["p"], [0, 0.2, 0.35, 0.5, 0.65, 1.0], include_lowest=True)
    c = pool.groupby(bins, observed=True).agg(pred=("p", "mean"), obs=("w", "mean"), n=("w", "size"))
    c.to_csv(RES / "s2_calibration.csv")
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.plot(c["pred"], c["obs"], color=BLUE, marker="o")
    for _, rr in c.iterrows():
        ax.annotate(f"{int(rr['n'])}", (rr["pred"], rr["obs"]), textcoords="offset points", xytext=(4, -9), fontsize=7,
                    color="#5b6068")
    ax.plot([0, 1], [0, 1], ls=":", color=INK, lw=1)
    ax.set_xlabel("estimated $P(Y_w>0)$")
    ax.set_ylabel("share of matches won")
    save(fig, "ch4_s2_calibration")

    # six managers (league-average opponent fits): baseline against MVT r = 0.5
    six = []
    for t in [205, 38351, 69718, 593532, 696127, 749244]:
        b6 = s2_rows(H / f"h2h_base_r50_history_23-24_avgfit_team{t}_gurobi.pkl")
        m6 = s2_rows(H / f"h2h_mvt_r50_history_23-24_avgfit_team{t}_gurobi.pkl")
        o6 = b6["opponent_points"].astype(float)
        for lab_, pts in [("Real", b6["real_points"]), ("Baseline", b6["points"]), ("MVT", m6["points"])]:
            pts = pts.astype(float)
            six.append({"team": t, "model": lab_, "points": pts.sum(), "wins": int((pts > o6).sum()),
                        "draws": int((pts == o6).sum()), "losses": int((pts < o6).sum()),
                        "h2h": int(((pts > o6) * 3 + (pts == o6)).sum())})
    six = pd.DataFrame(six)
    six.to_csv(RES / "s2_six_managers.csv", index=False)
    print(six.pivot(index="team", columns="model", values=["points", "h2h"]))
    s2_worked_week(inp, s, runs[0.5])


def s2_worked_week(inp, s, run, gw=16):
    """The frontier of one gameweek, re-solved from the MVT (r = 0.5) run's squad, free transfers and bank."""
    sys.path.insert(0, ".")
    import h2h
    row = run.loc[gw]
    prev = run.loc[gw - 1]
    pr = h2h.gameweek_problem(gw, inp, s, set(row["squad_before"]), float(prev["bank_after"]), inp.opponent_of[gw])
    hold = h2h.lineup_vector(h2h.pick_lineup(sorted(row["squad_before"]), pr["mu_map"], inp.position), pr)
    sense = 1 if pr["mu"] @ hold - pr["G"].mean() >= 0 else -1
    out = [{"lambda": "hold", "prob": float((pr["delta"] @ hold - pr["G"] > 0).mean()), "mean": float(pr["mu"] @ hold),
            "sd": float(np.sqrt(hold @ pr["sigma"] @ hold)), "sd_Y": float((pr["delta"] @ hold - pr["G"]).std())}]
    for lam in s.lambda_grid:
        sol = h2h.solve(pr, int(row["ft_before"]), sense, lam, s)
        if sol is None:
            continue
        v = sol[1]
        out.append({"lambda": lam, "prob": float((pr["delta"] @ v - pr["G"] > 0).mean()), "mean": float(pr["mu"] @ v),
                    "sd": float(np.sqrt(v @ pr["sigma"] @ v)), "sd_Y": float((pr["delta"] @ v - pr["G"]).std()),
                    "mu_Y": float(pr["mu"] @ v - pr["G"].mean())})
    f = pd.DataFrame(out)
    f.to_csv(RES / f"s2_frontier_gw{gw}.csv", index=False)
    num(f"s2_gw{gw}", {"opponent": int(pr["opponent"]), "Wo": int(pr["n_opp_squads"]), "G_mean": round(float(pr["G"].mean()), 2),
                       "G_sd": round(float(pr["G"].std()), 2), "sense": sense, "lambda_star_run": row["lambda_star"],
                       "frontier": f.round(4).to_dict("records"), "points": row["points"],
                       "opponent_points": row["opponent_points"]})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    g = pr["G"]
    axes[0].hist(g, bins=40, color="#c9ccd1", edgecolor="white")
    axes[0].axvline(f.iloc[0]["mean"], color=INK, ls="--", lw=1.2, label="held XI, mean")
    best = f.iloc[1:].loc[f.iloc[1:]["prob"].idxmax()]
    axes[0].axvline(best["mean"], color=BLUE, lw=1.4, label=r"$w(\lambda^*)$, mean")
    axes[0].set_xlabel(r"$G^{(r')}$ (points)")
    axes[0].set_ylabel("Monte Carlo draws")
    axes[0].legend(loc="upper right")
    ff = f.iloc[1:].astype({"lambda": float})
    ff = ff.drop_duplicates(["mean", "sd_Y"])
    axes[1].plot(ff["sd_Y"], ff["mean"], color=BLUE, marker="o", ms=4)
    for _, rr in ff.iterrows():
        axes[1].annotate(f"$\\lambda$={rr['lambda']:.3g}: P={rr['prob']:.2f}", (rr["sd_Y"], rr["mean"]),
                         textcoords="offset points", xytext=(5, -2), fontsize=6.5, color="#5b6068")
    axes[1].scatter([f.iloc[0]["sd_Y"]], [f.iloc[0]["mean"]], marker="s", color=INK, zorder=3, label="held XI")
    axes[1].set_xlabel(r"$\sigma_{Y_w}$, sd of $v^\top\delta - G^{(r')}$")
    axes[1].set_ylabel(r"mean $\mu_\delta^\top v$")
    axes[1].margins(x=0.35)
    axes[1].legend(loc="upper right")
    save(fig, "ch4_s2_worked_week")


# ============================================================================ LaTeX tables
TAB = ROOT / "full text" / "tables_ch4"


def f3(x):
    return f"{x:.3f}"


def fmt_int(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def write_table(name, body):
    TAB.mkdir(exist_ok=True)
    (TAB / f"{name}.tex").write_text(body)


def tables():
    acc = pd.read_csv(RES / "pred_accuracy.csv")
    lines = []
    for season in ["23-24", "24-25"]:
        x = acc[acc["season"] == season]
        for i, r in enumerate(x.itertuples()):
            lab = f"20{season}" if i == 0 else ""
            lines.append(f"{lab} & {r.pos} & {fmt_int(r.all_rows)} & {f3(r.all_rmse)} & {f3(r.all_r2)} & {f3(r.all_rho)} & "
                         f"{fmt_int(r.played_rows)} & {f3(r.played_rmse)} & {f3(r.played_r2)} & {f3(r.played_rho)} \\\\")
        lines.append("\\midrule")
    write_table("pred_accuracy", "\n".join(lines[:-1]))
    b = pd.read_csv(RES / "pred_baselines.csv")
    lines = []
    for name in b["prediction"].unique():
        x = b[b["prediction"] == name].set_index("season")
        lines.append(f"{name} & " + " & ".join(f"{f3(x.loc[s, 'rmse'])} & {f3(x.loc[s, 'r2'])} & {f3(x.loc[s, 'rho'])}"
                                                for s in ["23-24", "24-25"]) + " \\\\")
    write_table("pred_baselines", "\n".join(lines))
    c = pd.read_csv(RES / "pred_components.csv")
    lines = []
    for season in ["23-24", "24-25"]:
        x = c[c["season"] == season]
        for i, r in enumerate(x.itertuples()):
            lab = f"20{season}" if i == 0 else ""
            cs = "---" if r.pos == "FWD" else f"{f3(r.cs_pred)} & {f3(r.cs_real)}"
            cs = "--- & ---" if r.pos == "FWD" else cs
            lines.append(f"{lab} & {r.pos} & {f3(r.app_pred)} & {f3(r.app_real)} & {cs} & {f3(r.goals_pred)} & "
                         f"{f3(r.goals_real)} & {f3(r.assists_pred)} & {f3(r.assists_real)} & {f3(r.bonus_pred)} & "
                         f"{f3(r.bonus_real)} & {f3(r.total_pred)} & {f3(r.total_real)} \\\\")
        lines.append("\\midrule")
    write_table("pred_components", "\n".join(lines[:-1]))
    # stage 1
    s = pd.read_csv(RES / "s1_summary.csv")
    base = s[s["model"] == "Baseline"].iloc[0]
    lines = [f"Baseline ($\\lambda=0$) & --- & {base.points:.1f} & {int(base.wins)} & {int(base.top3)} & "
             f"{100 * base.median_rank_pct:.1f} & {fmt_int(base.prizes)} & {base.mean_sd:.2f} & --- \\\\", "\\midrule"]
    for r in s[s["model"] == "MVT"].itertuples():
        lines.append(f"MVT & {r.r:g} & {r.points:.1f} & {int(r.wins)} & {int(r.top3)} & {100 * r.median_rank_pct:.1f} & "
                     f"{fmt_int(r.prizes)} & {r.mean_sd:.2f} & {int(r.lam_pos_weeks)} \\\\")
    write_table("s1_r", "\n".join(lines))
    lines = []
    for r in s[s["model"] == "MVT"].itertuples():
        bb = s[(s["model"] == "Baseline") & (s["r"] == r.r)].iloc[0]
        lines.append(f"{r.r:g} & {int(r.top_target)} & {int(bb.top_target)} & {r.mean_prob:.3f} & {bb.mean_prob:.3f} & "
                     f"{r.brier:.3f} & {bb.brier:.3f} \\\\")
    write_table("s1_target", "\n".join(lines))
    pf = pd.read_csv(RES / "s1_portfolio.csv")
    lines = []
    for chain, lab in [("benchmark", "Benchmark"), ("strategic", "Strategic")]:
        for i, r in enumerate(pf[pf["chain"] == chain].itertuples()):
            lines.append(f"{lab if i == 0 else ''} & {int(r.N)} & {int(r.wins)} & {int(r.top3)} & {r.median_best:.0f} & "
                         f"{fmt_int(r.prize10)} & {fmt_int(r.cost)} & {r.ret10:.2f} & {r.ret10_ex9:.2f} \\\\")
        lines.append("\\midrule")
    write_table("s1_portfolio", "\n".join(lines[:-1]))
    # stage 2
    rt = pd.read_csv(RES / "s2_r_table.csv")
    lines = []
    for r in rt.itertuples():
        name = {"Real manager 205": "Real manager (205)"}.get(r.model, r.model.replace("MVT r=", "MVT, $r=").replace("MVT, $r=", "MVT, $r=") )
        if r.model.startswith("MVT"):
            name = f"MVT, $r={r.model.split('=')[1]}$"
        extra = (" & ".join(["---"] * 5) if r.model.startswith("Real") else
                 f"{r.mean_pred:.1f} & {r.mean_sd:.2f} & {int(r.held)} & "
                 + ("---" if r.model == "Baseline" else f"{int(r.risk_seeking)}") + " & "
                 + ("---" if r.model == "Baseline" else f"{r.mean_prob:.3f}"))
        brier = "---" if not r.model.startswith("MVT") else f"{r.brier:.3f}"
        lines.append(f"{name} & {r.points:.0f} & {int(r.wins)}--{int(r.draws)}--{int(r.losses)} & {int(r.h2h)} & {extra} & {brier} \\\\")
        if r.model in ("Real manager 205", "Baseline"):
            lines.append("\\midrule")
    write_table("s2_r", "\n".join(lines))
    six = pd.read_csv(RES / "s2_six_managers.csv")
    lines = []
    for t_, x in six.groupby("team", sort=False):
        x = x.set_index("model")
        lines.append(f"{t_} & " + " & ".join(f"{x.loc[m, 'points']:.0f} & {int(x.loc[m, 'wins'])}--{int(x.loc[m, 'draws'])}--{int(x.loc[m, 'losses'])} & {int(x.loc[m, 'h2h'])}"
                                             for m in ["Real", "Baseline", "MVT"]) + " \\\\")
    avg = six.groupby("model")[["points", "h2h"]].mean()
    tot = six.groupby("model")[["wins", "draws", "losses"]].sum()
    lines.append("\\midrule")
    lines.append("Mean / total & " + " & ".join(f"{avg.loc[m, 'points']:.0f} & {int(tot.loc[m, 'wins'])}--{int(tot.loc[m, 'draws'])}--{int(tot.loc[m, 'losses'])} & {avg.loc[m, 'h2h']:.1f}"
                                             for m in ["Real", "Baseline", "MVT"]) + " \\\\")
    write_table("s2_six", "\n".join(lines))


if __name__ == "__main__":
    parts = sys.argv[1:] or ["predictions", "stage1", "stage2"]
    if "predictions" in parts:
        predictions()
        sigma_illustration()
    if "stage1" in parts:
        stage1()
    if "stage2" in parts:
        stage2()
    tables()
    nf = RES / "numbers.json"
    old = json.loads(nf.read_text()) if nf.exists() else {}
    nf.write_text(json.dumps({**old, **NUMBERS}, indent=1, default=str))
    print(json.dumps(NUMBERS, indent=1, default=str))
