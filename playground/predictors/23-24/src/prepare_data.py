"""Build one data file per position from the full player data.

Reads config.FULL_DATA: every player with a fixture each gameweek, also those who did not play, one
row per player and gameweek, with the xP features rebuilt without the gameweeks that have no xP.
Keeps each position's rows and the columns its models use (model_dispatcher), plus the identifiers,
the target and what happened in the gameweek (xP, minutes), with the identifiers renamed to the
predictor's (fpl_id, GK/DEF/MID/FWD).

FULL_DATA has one row per player and gameweek, and in a double gameweek its total_points and minutes
are the first fixture's. They are replaced by the gameweek totals from vaastav's merged_gw.csv (one
row per fixture, config.MERGED_GW), which also give n_fixtures, the number of fixtures the player's
team has that gameweek: a model input, so a double gameweek can be predicted as two matches.

Every player is kept, not only those who played: whether a player plays is only known after the
gameweek, so filtering on it would choose the rows to predict by the outcome.

Writes ../inputs/fg_data_{pos}.csv (read by create_folds.py)

Usage: python prepare_data.py
"""

import os
import subprocess
import sys

import pandas as pd

import config
import model_dispatcher

ID_COLS = ["fpl_id", "round", "position", config.TARGET, "xP", "minutes"]
# Only for choosing training rows (data.training_rows), never a model input
FILTER_COLS = ["minutes_rolling_1"]
NUM_COLS = {
    "GK": model_dispatcher.num_cols_gk,
    "DEF": model_dispatcher.num_cols_def,
    "MID": model_dispatcher.num_cols_mid,
    "FWD": model_dispatcher.num_cols_fwd,
}


def columns(pos):
    """Identifiers, target and model features of a position, without duplicates."""
    cols = ID_COLS + FILTER_COLS + model_dispatcher.cat_cols + NUM_COLS[pos]
    return list(dict.fromkeys(cols))


def gameweek_totals():
    """Points and minutes per player and gameweek, summed over fixtures, and the number of fixtures."""
    if not os.path.exists(config.MERGED_GW):
        os.makedirs(os.path.dirname(config.MERGED_GW), exist_ok=True)
        print(f"Downloading {config.MERGED_GW_URL}")
        pd.read_csv(config.MERGED_GW_URL, low_memory=False).to_csv(config.MERGED_GW, index=False)
    gw = pd.read_csv(config.MERGED_GW, usecols=["element", "round", "fixture", "total_points", "minutes"])
    return (
        gw.groupby(["element", "round"])
        .agg(gw_points=("total_points", "sum"), gw_minutes=("minutes", "sum"), n_fixtures=("fixture", "nunique"))
        .reset_index()
        .rename(columns={"element": "fpl_id"})
    )


def build():
    if not os.path.exists(config.FULL_DATA):
        sys.exit(f"No {config.FULL_DATA}: build the season's data first (see README.md)")
    raw = pd.read_csv(config.FULL_DATA, low_memory=False).rename(columns={config.FULL_DATA_ID: "fpl_id"})
    raw["position"] = raw["position"].map(config.FULL_DATA_POSITIONS)
    gw = gameweek_totals()
    raw = raw.merge(gw, on=["fpl_id", "round"], how="left", validate="one_to_one")
    missing = raw["gw_points"].isna()
    if missing.any():
        sys.exit(f"{missing.sum()} player-gameweeks of FULL_DATA have no row in {config.MERGED_GW}")
    single = raw["n_fixtures"] == 1
    agree = (raw.loc[single, "total_points"] == raw.loc[single, "gw_points"]).mean()
    print(f"merged_gw agrees with FULL_DATA's total_points on {agree:.4%} of single-fixture rows")
    print(f"double-gameweek rows: {(~single).sum()}")
    raw[config.TARGET] = raw["gw_points"]
    raw["minutes"] = raw["gw_minutes"]
    for pos in config.POSITIONS:
        df = raw.loc[raw["position"] == pos, columns(pos)]
        path = f"../inputs/fg_data_{pos.lower()}.csv"
        df.to_csv(path, index=False)
        print(f"{pos}: {len(df)} rows, {df.shape[1]} columns -> {path}")


if __name__ == "__main__":
    if config.SEASON == "24-25" and not os.path.exists(config.FULL_DATA):
        builder = os.path.join("..", "..", "optimizer", "prepare_data.py")
        subprocess.run([sys.executable, builder], check=True)
    build()
