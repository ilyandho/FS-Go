"""Paths and fold settings shared by every script. Paths are relative to src/."""

POSITIONS = ["GK", "DEF", "MID", "FWD"]

# Season of the raw data: "23-24" (built by build_rolled_data.py) or "24-25" (downloaded).
SEASON = "23-24"

# What the models predict: a player's FPL points for the gameweek, summed over every fixture in a
# double gameweek (prepare_data.py takes it from vaastav's merged_gw.csv, one row per fixture).
TARGET = "total_points"

# Folds are gameweeks. Each fold trains on every gameweek before it and validates on that gameweek.
# VALID_FOLDS are the model selection points: at gameweek 21, train on gameweeks 1-20, validate on 21,
# and use the selected model up to and including the next selection point (22-26). The first point,
# 5, makes gameweeks 6-38 all predicted out of sample. After the last point the model is used for
# HORIZON gameweeks, cut short by the end of the season (36-38 for 2023-24).
# The points sit one gameweek earlier than 2024-25's because the xP version of this pipeline had no
# target in gameweek 26; they are kept so the two versions stay comparable.
VALID_FOLDS = {
    "23-24": [5, 10, 15, 20, 25, 30, 35],
    "24-25": [5, 10, 15, 21, 26, 31, 36],
}[SEASON]
HORIZON = 5

# Gameweeks with no target (TARGET empty or 0 for every player). Every gameweek has points; xP is
# missing in gameweek 26, but xP is not the target. They are left out of training and of every
# score (data.load). predictor.py still predicts them.
MISSING_TARGET_GWS = {"23-24": [], "24-25": []}[SEASON]
assert not set(MISSING_TARGET_GWS) & set(VALID_FOLDS), "a selection point has no target"

# Gameweeks where the source data has no xP (0 for every player). fix_missing_xp.py blanks xP there and
# rebuilds the lagged xP features without them.
MISSING_XP_GWS = {"23-24": [26], "24-25": [22, 32, 34]}[SEASON]

GK_TRAINING_FILE = "../inputs/gk_train_folds.csv"
DEF_TRAINING_FILE = "../inputs/def_train_folds.csv"
MID_TRAINING_FILE = "../inputs/mid_train_folds.csv"
FWD_TRAINING_FILE = "../inputs/fwd_train_folds.csv"

MODEL_OUTPUT = "../models/"

# Raw data in the 2024-25 column format, and the copy fix_missing_xp.py writes from it with the xP
# features rebuilt: only players who played (build_rolled_data.py).
RAW_DATA = f"../inputs/rolled_player_data_{SEASON}.csv"
RAW_DATA_XP_FIXED = f"../inputs/rolled_player_data_{SEASON}_xp_fixed.csv"
# The same for every player with a fixture, also those who did not play (build_rolled_data.py).
ALL_PLAYERS_DATA = f"../inputs/rolled_player_data_{SEASON}_all_players.csv"
ALL_PLAYERS_DATA_XP_FIXED = (
    f"../inputs/rolled_player_data_{SEASON}_all_players_xp_fixed.csv"
)

# The models are built from FULL_DATA (prepare_data.py): every player with a fixture each gameweek,
# also those who did not play. Players who did not play must be in the data, or each gameweek's rows
# (and so its predictions) would be chosen by the outcome being predicted. One row per player and
# gameweek; in a double gameweek its features describe the first fixture.
FULL_DATA = ALL_PLAYERS_DATA_XP_FIXED
FULL_DATA_ID = "fpl_id"  # player id column of FULL_DATA
FULL_DATA_POSITIONS = {p: p for p in POSITIONS}  # FULL_DATA's position names -> GK/DEF/MID/FWD

# Per-fixture points and minutes (vaastav), summed to the gameweek for TARGET, minutes and n_fixtures.
# Downloaded by prepare_data.py if missing (build_rolled_data.py caches the same file).
MERGED_GW = f"../inputs/sources/vaastav_{SEASON}/merged_gw.csv"
MERGED_GW_URL = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"
    f"20{SEASON[:2]}-{SEASON[3:]}/gws/merged_gw.csv"
)

# Training uses only players with minutes in the previous 3 gameweeks (data.training_rows), so long
# absentees don't dilute the fit; validation and prediction rows keep every player.
ACTIVE_COL = "minutes_rolling_3"
