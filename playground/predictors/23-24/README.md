# FS-Go: per-position points models (direct predictor)

Predicts a Fantasy Premier League player's points (`total_points`, `config.TARGET`) for the next gameweek,
summed over both fixtures in a double gameweek, for every player with a fixture, with a separate
model for each position (GK, DEF, MID, FWD). This is the direct predictor that
`working/predictor_comparison.ipynb` compares with the structural model; the repo-root `23-24/` holds the
earlier version that predicts FPL's `xP` from players who played only. Nine base models and two ensembles compete at seven
model selection points in one season (`config.SEASON`, now 2023-24), and each selected model is scored on the gameweeks it
would have been used for.

## Layout

```
inputs/                     data
  sources/                               downloads cached by src/build_rolled_data.py (not committed)
  rolled_player_data_23-24.csv           2023-24 data in the 2024-25 column format (src/build_rolled_data.py)
  rolled_player_data_23-24_xp_fixed.csv  same, with the xP features rebuilt (src/fix_missing_xp.py)
  rolled_player_data_23-24_all_players[_xp_fixed].csv  the same for every player with a fixture (config.FULL_DATA)
  fg_data_{pos}.csv              columns kept per position, every player with a fixture (src/prepare_data.py)
  {pos}_train_folds.csv          same, plus the kfold column (src/create_folds.py)
models/                     everything the pipeline writes (see "Outputs")
notebooks/
  get data.ipynb            superseded by src/prepare_data.py (wrote fg_data_{pos}.csv from players who played)
  model_comparison.ipynb    charts and tests comparing the models (written for the MAE version; its MAE columns are still reported)
src/
  config.py                 season, positions, selection points, gameweeks without a target, paths
  build_rolled_data.py      builds the 2023-24 raw data from vaastav, football-data and Understat
  data.py                   loads a position's fold file, without the gameweeks that have no target
  fix_missing_xp.py         writes a copy of the raw data with the xP rolling features rebuilt without them
  prepare_data.py           fg_data_{pos}.csv: every player with a fixture, gameweek points as the target
  model_dispatcher.py       features and the nine base models per position
  create_folds.py           adds the fold column
  train.py                  trains one base model at one selection point
  folds.sh                  runs train.py for every model, selection point and position
  ensemble.py               builds one ensemble at one selection point
  ensemble.sh               runs ensemble.py for every position and selection point
  deploy.py                 scores every saved model on the gameweeks after its selection point
  compare.py                prints the comparison table per position
  predictor.py              predicts every player for gameweeks 5 to 38 with the selected models
  performance.py            scores those predictions per gameweek and position
  run.sh                    runs prepare_data.py and steps 2 to 7
  rank_features.py          optional: ranks candidate features (writes features.py; not used by the models yet)
```

## Setup

Python 3.11. All scripts run from `src/` and use paths relative to it.

```
pip install -r requirements.txt
```

## Run

```
# 1. Data: build the raw data the first time (about a minute), then the per-position files
cd src
python build_rolled_data.py && python fix_missing_xp.py   # first time only
python prepare_data.py

# 2. Base models: create the folds and train every model at every selection point and position
bash folds.sh

# 3. Ensembles
bash ensemble.sh

# 4. Score the saved models on the gameweeks after each selection point
python deploy.py

# 5. Comparison table per position
python compare.py
python compare.py --pos GK --folds     # one position, with each selection point and window

# 6. Predictions for gameweeks 5 to 38 with the selected model of each window
python predictor.py

# 7. Performance of those predictions per gameweek and position
python performance.py
python performance.py --pos GK
```

`bash run.sh` runs steps 1 (prepare_data.py) to 7. `folds.sh ridge svr` trains only the named models. `bash ensemble.sh mean stack top` runs more ensemble
methods, and `TOP_K=4 BASE_MODELS="ridge svr cat" bash ensemble.sh` changes the model sets. Rerun
`deploy.py` after either script.

## How models are evaluated

A fold is a gameweek. Models are chosen at seven **selection points: gameweeks 5, 10, 15, 20, 25, 30 and
35** (2023-24; the xP version of this pipeline had no target in gameweek 26, so the later points sit one
gameweek earlier than 2024-25's; they are kept so the versions stay comparable).

1. At gameweek 5, every model trains on gameweeks 1 to 4 and is validated on gameweek 5. Training uses
   the players with minutes in the previous 3 gameweeks (`data.training_rows`); validation and
   prediction use every player with a fixture.
2. The model with the lowest validation RMSE is selected. The dummy baseline is never selected.
3. The selected model is used, unchanged, up to and including the next selection point: 6 to 10.
4. The same is repeated at every later point. The last model (35) is used for 36 to 38, the end of
   the season.

`predictor.py` also predicts gameweek 5 with the model selected at 5. Those predictions were used to
select that model, so they are marked `in_selection` and left out of the scores.

The selection points and the 5-gameweek horizon are set in `src/config.py`. Models are chosen and
scored by root mean squared error (RMSE, lower is better); MAE and R² are also reported. RMSE because the
optimiser needs expected points: squared error is minimised by the mean, absolute error by the median, which
for points (mostly 0, a few hauls) is well below the mean. Every model except svr (epsilon-insensitive loss)
is also trained on squared error. The score that matters is the RMSE on the gameweeks after each
selection point, 22 to 38, because those gameweeks played no part in choosing the model.

Two ensembles compete with the base models at each selection point:

* `ens_mean_base`: the mean of ridge, hgb, lgbm, xgb and svr, the same for every position.
* `ens_top3`: the mean of the three base models with the lowest RMSE on the three gameweeks before the
  selection point. It only uses information available at that point.

`ensemble.py` also supports `median` and `stack` (non-negative weights fitted on the three gameweeks
before the selection point).

## Results

RMSE on the gameweeks after each selection point (6 to 38, 33 gameweeks), every player with a fixture, from
`python compare.py` (mean of the per-gameweek RMSE).

| Position | Selection procedure | Best fixed model | Its RMSE | Picks at gameweeks 5, 10, 15, 20, 25, 30, 35 |
|---|---|---|---|---|
| GK | 1.566 | svr | 1.577 | svr, svr, ens_top3, svr, ens_top3, svr, rf |
| DEF | 2.068 | rf | 2.024 | lgbm, ens_mean_base, rf, svr, ens_mean_base, svr, rf |
| MID | 2.033 | rf | 2.015 | svr, rf, rf, rf, rf, xgb, cat |
| FWD | 2.197 | rf | 2.178 | svr, ens_mean_base, svr, rf, xgb, lgbm, rf |

* **rf is the best fixed model for DEF, MID and FWD**, 0.02-0.04 ahead of the procedure; the procedure beats every
  fixed model for GK. A single validation gameweek is too noisy to pick between close models, so the pick changes at
  almost every selection point.
* **Chosen by MAE, svr won almost every time** (20 of 28 picks): MAE is minimised by the median, and its predictions
  were shrunk, under-predicting the top decile by 0.6-1.1 points. Chosen by RMSE, it is picked 8 times and the
  predictions are unbiased overall (bias +0.06 to +0.14 per player-gameweek by position, `performance.py`).
* The best fixed model is only known in hindsight, so its RMSE is a little optimistic.

## Outputs

All written to `models/`. The results files of steps 2 and 3 are appended to, and `compare.py` keeps the
latest run per model and fold. `deploy.py` and `predictor.py`
rewrite their files.

| File | Written by | Contents |
|---|---|---|
| `{POS}_results.csv` | train.py | RMSE, MAE and R² per model and fold |
| `ensemble_results.csv` | ensemble.py | RMSE, MAE and R² per ensemble and fold, its weights, and each base model's RMSE on the same fold |
| `deploy_results.csv` | deploy.py | RMSE, MAE and R² of every model on every gameweek after its selection point |
| `predictions.csv` | predictor.py | predicted and actual points per player and gameweek (gameweek totals, also minutes, `played`, `n_fixtures` and FPL's `xP`), with the model and selection point used |
| `performance.csv` | performance.py | RMSE, MAE, R², bias, rank correlation and dummy-baseline RMSE per position and gameweek |
| `oof_{model}_{POS}_{fold}.csv` | both | validation predictions (`row` is the row number in `{pos}_train_folds.csv`) |
| `{model}_{POS}_{fold}.pkl` | both | fitted model, loadable with `joblib.load` (run from `src/`, or add it to `sys.path`) |
| `feature_ranking.csv` | rank_features.py | feature scores per position |

The `.pkl` and `oof_*.csv` files are not committed. Rebuild them with steps 2 to 4.

## Known issues

* Python sometimes crashes with a segmentation fault (exit code 139) after training lightgbm or xgboost.
  The crash is random and the same run passes when repeated, so `folds.sh` and `ensemble.sh` retry it up to
  three times.
* In `model_dispatcher.py`, the MID and FWD feature lists contain `threat_rolling_3` twice, so that feature is
  fed to the models twice. It was left as is so that results stay comparable with earlier runs.
* The raw data has one row per player and gameweek, and in a double gameweek its `total_points` and
  `minutes` are the first fixture's and its features describe the first fixture. `prepare_data.py`
  replaces the points and minutes with the gameweek totals from vaastav's `merged_gw.csv` and adds
  `n_fixtures` as a model input; the features still describe the first fixture.
* The source data has no xP in gameweek 26 (`config.MISSING_XP_GWS`): every player's xP is 0 there.
  `python fix_missing_xp.py` writes `config.RAW_DATA_XP_FIXED` (and the all-players copy), where xP is
  empty in that gameweek and the lagged xP features skip it. It first checks that its rebuild reproduces
  the source features exactly. xP is not the target, so every gameweek is trained on and scored.
* FPL-Optimal-Transfer's `rolled_data_23_24.csv` is a copy of the 2024-25 data, so
  `build_rolled_data.py` rebuilds 2023-24 from public sources in the same format. Differences from 2024-25:
  * no tackles or other defensive actions (FPL started publishing them in 2025-26), so `tackles_rolling_3`
    and `cbitr_ewm_probability` are not in the feature lists;
  * Elo is computed from the Premier League results of the five seasons before (ClubElo's API was
    unavailable), so it is on a different scale from the 2024-25 Elo;
  * `selected_by_percent` is estimated from `selected` (each manager owns 15 players);
  * Understat players are matched to FPL players with FPL-Optimal-Transfer's id_dict, and the rest on
    their appearances (same match, minutes within 15), ties broken by name.
* `features.py` (from `rank_features.py`) holds a ranked feature list per position, but `model_dispatcher.py`
  does not use it yet.
