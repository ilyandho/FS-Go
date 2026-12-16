"""The automated managers against the top, middle and bottom real managers of the 2024-25 H2H league.

The league's final table (GW1-38) is rebuilt from the 20 managers' real scores, each match decided on points net of
hits, as FPL's H2H; the three are its 1st, 10th and 20th. Each automated manager was run (baseline.py --league) from
that manager's own GW5 squad against his fixtures, so for GW6-38 the two had the same starting squad and the same
opponents. Per team: points, margin over the opponents, W-D-L, H2H points, hits and win rate, without the gameweeks
in which the real manager or his opponent played a chip (the models play none).

The picks do not record hits, so the real managers' are inferred from their squads with FPL's free-transfer rule (1 a
week, banked up to 5, a hit resets the bank to 1; Wildcard and Free Hit weeks, and the week a Free Hit squad reverts,
cost nothing). They decide the final table; the team tables use the cache's points, as baseline.py: the real
managers' without hits, the models' net of theirs.

Usage (ds_env):  python manager_tiers.py   -> prints the tables and writes outputs/manager_tiers.txt
"""

import contextlib
import io
import pickle

import numpy as np
import pandas as pd

import baseline as B  # sets sys.path and the working directory for h2h
import h2h
import h2h_chips
import h2h_opponents as ho

GWS = list(range(6, 39))
HIT = 4.0
MODELS = {  # cache name -> thesis name
    "blind": "Baseline", "blind_h1": "Baseline, <=1 hit", "blind_h2": "Baseline, <=2 hits",
    "mvt_mix_r50": "MVT", "mvt_mix_h1_r50": "MVT, <=1 hit", "mvt_mix_h2_r50": "MVT, <=2 hits",
    "mvt_cal_r50": "Calibrated MVT", "mvt_cal_h1_r50": "Calibrated MVT, <=1 hit",
    "mvt_cal_h2_r50": "Calibrated MVT, <=2 hits",
}


def inferred_hits(picks, chips):
    """{(team, gw): hits} from the week-to-week squad changes and FPL's free-transfer rule."""
    free_weeks = set()  # Wildcard, Free Hit and the Free Hit's reverting week
    for r in chips.itertuples():
        if r.chip in ("wc", "fh"):
            free_weeks.add((r.team_id, r.gw))
        if r.chip == "fh":
            free_weeks.add((r.team_id, r.gw + 1))
    squads = picks.groupby(["team_id", "gw"])["element"].apply(frozenset)
    out = {}
    for team, s in squads.groupby(level=0):
        s = s.droplevel(0)
        ft = 1
        for gw in range(2, 39):
            if gw not in s.index or gw - 1 not in s.index:
                continue
            n = len(s[gw] - s[gw - 1])
            if (team, gw) in free_weeks:
                ft, hits = min(5, ft + 1), 0
            else:
                hits = max(n - ft, 0)
                ft = 1 if hits else min(5, ft - n + 1)
            out[(team, gw)] = hits
    return out


def season_points(inp, hits):
    """Per league manager and gameweek: gross points (auto-subs, captain, chips) and points net of hits."""
    rows = []
    for t in B.LEAGUE:
        for gw in range(1, 39):
            gross = h2h.real_points(t, gw, inp)
            if gross is not None:
                h = hits.get((t, gw), 0)
                rows.append({"team": t, "gw": gw, "gross": gross, "hits": h, "net": gross - HIT * h})
    return pd.DataFrame(rows).set_index(["team", "gw"])


def wdl(own, opp):
    own, opp = np.asarray(own, float), np.asarray(opp, float)
    return int((own > opp).sum()), int((own == opp).sum()), int((own < opp).sum())


def league_table(inp, pts):
    """The final league table, GW1-38: each match won on points net of hits (as FPL's H2H), 3 for a win, 1 a draw."""
    rows = []
    for t in B.LEAGUE:
        opp = ho.opponents_by_round(inp.league_season, t)
        w = d = l = 0
        for g in range(1, 39):
            o = opp.get(g)
            if o is None or (t, g) not in pts.index or (o, g) not in pts.index:
                continue
            a, b = pts.at[(t, g), "net"], pts.at[(o, g), "net"]
            w, d, l = w + (a > b), d + (a == b), l + (a < b)
        rows.append({"team": t, "W": w, "D": d, "L": l, "H2H points": 3 * w + d,
                     "FPL points": pts.loc[t, "net"].sum()})
    tab = pd.DataFrame(rows).sort_values(["H2H points", "FPL points"], ascending=False).set_index("team")
    tab.insert(0, "position", range(1, len(tab) + 1))
    return tab


def team_table(team, chip_of):
    """As baseline.py's per-team table: the real manager and each model, GW6-38 without the gameweeks in which the
    real manager or his opponent played a chip, against the same opponents' real points (all as in the cache: the
    real managers' without hits, the models' net of theirs). The models play every gameweek; only the scoring skips
    the chip weeks."""
    cache = pickle.loads(B.cache_path(team).read_bytes())
    runs = {m: pd.DataFrame(cache[m].values()).set_index("gw").sort_index().loc[GWS]
            for m in MODELS if m in cache and set(GWS) <= set(cache[m])}
    opp_team = runs["blind"]["opponent"]
    weeks = [g for g in GWS if (team, g) not in chip_of and (opp_team[g], g) not in chip_of]
    runs = {m: r.loc[weeks] for m, r in runs.items()}
    opp = runs["blind"]["opponent_points"].astype(float)
    rows = {}
    for name, own, hits in ([(f"real ({team})", runs["blind"]["real_points"], None)]
                            + [(MODELS[m], r["points"], r.get("hits", pd.Series(0, index=r.index)).fillna(0))
                               for m, r in runs.items()]):
        own = own.astype(float)
        w, d, l = wdl(own, opp)
        rows[name] = {"points": own.sum(), "margin": own.sum() - opp.sum(), "W-D-L": f"{w}-{d}-{l}",
                      "H2H points": 3 * w + d, "hits": "" if hits is None else int(hits.sum()),
                      "win rate": w / len(own)}
    return opp.sum(), len(weeks), pd.DataFrame(rows).T


def main():
    inp = h2h.Inputs(h2h.Settings())
    chips = h2h_chips.chip_histories(inp.picks)
    pts = season_points(inp, inferred_hits(inp.picks, chips))
    tab = league_table(inp, pts)
    n = len(tab)
    chip_of = {(r.team_id, r.gw): r.chip for r in chips.itertuples()}
    picks = {"Top": tab.index[0], "Middle": tab.index[n // 2 - 1], "Bottom": tab.index[-1]}

    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p("Final league table, GW1-38 (matches decided on points net of inferred hits):")
    p(tab.to_string(float_format=lambda v: f"{v:.0f}"))
    for label, team in picks.items():
        opp_total, n_wk, t = team_table(team, chip_of)
        p(f"\n{label}: team {team}, position {tab.at[team, 'position']} "
          f"(opponents' real points {opp_total:.0f}), GW6-38 without chip weeks ({n_wk} gameweeks):")
        t["points"] = t["points"].map(lambda v: f"{v:.0f}")
        t["margin"] = t["margin"].map(lambda v: f"{v:+.0f}")
        t["win rate"] = t["win rate"].map(lambda v: f"{v:.2f}")
        p(t.to_string())
    text = out.getvalue()
    print(text)
    (B.OUT / "manager_tiers.txt").write_text(text)


if __name__ == "__main__":
    main()
