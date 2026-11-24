# FS-Go 2024-25: per-position points models (direct predictor)

Predicts a Fantasy Premier League player's points (`total_points`, `config.TARGET`) for the next gameweek,
summed over both fixtures in a double gameweek, for every player in the FPL pool, with a separate model for
each position (GK, DEF, MID, FWD). Nine base models and two ensembles compete at seven model selection
points in the 2024-25 season, and each selected model is scored on the gameweeks it would have been used
for. This is the direct predictor that `working/predictor_comparison.ipynb` compares with the structural
model; the repo-root `24-25/predictor/` holds the earlier version that predicts FPL's `xP`.

## Layout

```
../optimizer/inputs/
  rolled_data_24-25_xp_fixed.csv         every player in the pool each gameweek, xP features rebuilt
                                         (config.FULL_DATA, ../optimizer/prepare_data.py, not committed)
inputs/                     data
  sources/vaastav_24-25/merged_gw.csv    per-fixture points (downloaded by src/prepare_data.py, not committed)
  fg_data_{pos}.csv                      columns the models use, per position (src/prepare_data.py)
  {pos}_train_folds.csv                  same, plus the kfold column (src/create_folds.py)
models/                     everything the pipeline writes (see "Outputs")
notebooks/
  model_comparison.ipynb    charts and tests comparing the models (written for the MAE version; its MAE columns are still reported)
src/
  config.py                 target, positions, selection points, gameweeks without a target or xP, paths
  run.sh                    runs every step below in order
  prepare_data.py           writes fg_data_{pos}.csv: every player, gameweek points as the target
  fix_missing_xp.py         rebuilds the xP rolling features without the gameweeks with no xP (used by
                            ../optimizer/prepare_data.py)
  model_dispatcher.py       features and the nine base models per position
  data.py                   loads a position's fold file, without the gameweeks that have no target
  create_folds.py           adds the fold column
  train.py                  trains one base model at one selection point
  folds.sh                  runs create_folds.py, then train.py for every model, selection point and position
  ensemble.py               builds one ensemble at one selection point
  ensemble.sh               runs ensemble.py for every position and selection point
  deploy.py                 scores every saved model on the gameweeks after its selection point
  compare.py                prints the comparison table per position
  predictor.py              predicts every player for gameweeks 5 to 38 with the selected models
  performance.py            scores those predictions per gameweek and position
```

## Setup

Python 3.11. All scripts run from `src/` and use paths relative to it.

```
pip install -r requirements.txt
```

## Run

Everything at once:

```
bash src/run.sh
```

Or step by step:

```
cd src

# 1. Data: write fg_data_{pos}.csv (runs ../../optimizer/prepare_data.py first if its file is missing,
#    and downloads vaastav's merged_gw.csv the first time)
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

`folds.sh ridge svr` trains only the named models. `bash ensemble.sh mean stack top` runs more ensemble
methods, and `TOP_K=4 BASE_MODELS="ridge svr cat" bash ensemble.sh` changes the model sets. Rerun
`deploy.py` after either script.

To change the features, edit the lists in `model_dispatcher.py` and rerun from step 1: `prepare_data.py`
takes each position's columns from those lists.

## How models are evaluated

A fold is a gameweek. Models are chosen at seven **selection points: gameweeks 5, 10, 15, 21, 26, 31 and 36**.

1. At gameweek 5, every model trains on gameweeks 1 to 4 and is validated on gameweek 5. Training uses
   the players with minutes in the previous 3 gameweeks (`data.training_rows`); validation and
   prediction use every player.
2. The model with the lowest validation RMSE is selected. The dummy baseline is never selected.
3. The selected model is used, unchanged, up to and including the next selection point: 6 to 10.
4. The same is repeated at every later point. The last model (36) is used for 37 and 38, the end of
   the season.

`predictor.py` also predicts gameweek 5 with the model selected at 5. Those predictions were used to
select that model, so they are marked `in_selection` and left out of the scores.

The selection points and the 5-gameweek horizon are set in `src/config.py`. Models are chosen and
scored by root mean squared error (RMSE, lower is better); MAE and R² are also reported. RMSE because the
optimiser needs expected points: squared error is minimised by the mean, absolute error by the median, which
for points (mostly 0, a few hauls) is well below the mean. Every model except svr (epsilon-insensitive loss)
is also trained on squared error. The score that matters is the RMSE on the gameweeks after each
selection point, 6 to 38, because those gameweeks played no part in choosing the model.

Two ensembles compete with the base models at each selection point:

* `ens_mean_base`: the mean of ridge, hgb, lgbm, xgb and svr, the same for every position.
* `ens_top3`: the mean of the three base models with the lowest RMSE on the three gameweeks before the
  selection point. It only uses information available at that point.

`ensemble.py` also supports `median` and `stack` (non-negative weights fitted on the three gameweeks
before the selection point).

## Results

RMSE on the gameweeks after each selection point (6 to 38, 33 gameweeks), every player, from `python compare.py`
(mean of the per-gameweek RMSE).

| Position | Selection procedure | Best fixed model | Its RMSE | Picks at gameweeks 5, 10, 15, 21, 26, 31, 36 |
|---|---|---|---|---|
| GK | 1.674 | rf | 1.718 | dt, svr, svr, rf, cat, lgbm, dt |
| DEF | 1.897 | rf | 1.885 | svr, xgb, ens_mean_base, rf, xgb, ens_mean_base, xgb |
| MID | 2.032 | rf | 2.009 | rf, rf, hgb, rf, rf, rf, hgb |
| FWD | 2.300 | rf | 2.282 | rf, lgbm, lgbm, lgbm, rf, rf, svr |

* **rf is the best fixed model for every position**, 0.01-0.02 ahead of the procedure for DEF, MID and FWD; the
  procedure beats it for GK. A single validation gameweek is too noisy to pick between close models, so the pick
  changes at almost every selection point.
* **Chosen by MAE, svr won almost every time** (24 of 28 picks): MAE is minimised by the median, and its predictions
  were shrunk, under-predicting the top decile by 0.6-1.1 points. Chosen by RMSE, it is picked 4 times and the
  predictions are unbiased overall except FWD (bias -0.00 to +0.08 per player-gameweek, FWD +0.26, `performance.py`).
* The best fixed model is only known in hindsight, so its RMSE is a little optimistic.

## Outputs

All written to `models/`. The results files of steps 2 and 3 are appended to, and `compare.py` keeps the
latest run per model and fold. `deploy.py` and `predictor.py` rewrite their files.

| File | Written by | Contents |
|---|---|---|
| `{POS}_results.csv` | train.py | RMSE, MAE and R² per model and fold |
| `ensemble_results.csv` | ensemble.py | RMSE, MAE and R² per ensemble and fold, its weights, and each base model's RMSE on the same fold |
| `deploy_results.csv` | deploy.py | RMSE, MAE and R² of every model on every gameweek after its selection point |
| `predictions.csv` | predictor.py | predicted and actual points per player and gameweek (gameweek totals, also minutes, `played`, `n_fixtures` and FPL's `xP`), with the model and selection point used |
| `performance.csv` | performance.py | RMSE, MAE, R², bias, rank correlation and dummy-baseline RMSE per position and gameweek |
| `oof_{model}_{POS}_{fold}.csv` | both | validation predictions (`row` is the row number in `{pos}_train_folds.csv`) |
| `{model}_{POS}_{fold}.pkl` | both | fitted model, loadable with `joblib.load` (run from `src/`, or add it to `sys.path`) |

The `.pkl` and `oof_*.csv` files are not committed. Rebuild them with steps 2 to 4.

## Known issues

* Python sometimes crashes with a segmentation fault (exit code 139) after training lightgbm or xgboost.
  The crash is random and the same run passes when repeated, so `folds.sh` and `ensemble.sh` retry it up to
  three times.
* In `model_dispatcher.py`, the MID and FWD feature lists contain `threat_rolling_3` twice, so that feature is
  fed to the models twice. It was left as is so that results stay comparable with earlier runs.
* The source data has one row per player and gameweek, and in a double gameweek its `total_points` and
  `minutes` are the first fixture's and its features describe the first fixture. `prepare_data.py`
  replaces the points and minutes with the gameweek totals from vaastav's `merged_gw.csv` and adds
  `n_fixtures` as a model input; the features still describe the first fixture.
* The source data has no xP in gameweeks 22, 32 and 34 (`config.MISSING_XP_GWS`): every player's xP is 0
  there, and its rolling xP features count those zeros. `fix_missing_xp.py` (run by
  `../optimizer/prepare_data.py`) blanks xP there and rebuilds the lagged xP features without them, after
  checking that its rebuild reproduces the source features exactly. xP is not the target, so every
  gameweek is trained on and scored.
