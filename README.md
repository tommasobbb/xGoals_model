# Expected Goals (xG) from StatsBomb Open Data

How likely is a shot to become a goal? This project estimates that probability from 72,703 shots in 2,924 matches, and compares the result with StatsBomb's own xG model on the same shots.

**Main finding:** a plain logistic regression on well-chosen features gets within about 1% of StatsBomb's Brier score, and matches or beats the tuned, calibrated tree and neural-network models.

## Results

Test set: 14,541 held-out shots (penalties excluded). Lower Brier score is better.

| Model | Brier score | ROC-AUC | Brier vs StatsBomb |
|---|---|---|---|
| StatsBomb xG (reference) | 0.0740 | 0.814 | – |
| Logistic regression | 0.0748 | 0.811 | +1.0% |
| MLP + isotonic | 0.0752 | 0.806 | +1.6% |
| XGBoost + isotonic | 0.0752 | 0.802 | +1.6% |
| Random forest + isotonic | 0.0772 | 0.787 | +4.3% |
| Always predict the average | 0.0908 | 0.500 | +22.6% |

For the random forest, only the most promising part of the grid was run (`max_depth: 20`, `min_samples_leaf: 1`, `min_samples_split: 2`). The other models used the full grid.

![Calibration curve](docs/calibration.png)

Each point is a tenth of the test shots, sorted by predicted probability. When the model says 20%, about 20% of those shots are scored.

**Does it hold on unseen matches?** The split above is by shot, so two shots from the same match can end up on both sides. Scoring every match with a model that never saw it (5-fold, grouped by match) gives the same picture:

| Model | Brier score | vs StatsBomb |
|---|---|---|
| StatsBomb xG | 0.0736 | – |
| XGBoost, no class weights | 0.0742 | +0.8% |
| Logistic regression | 0.0747 | +1.5% |

XGBoost edges ahead here because it runs without class weights. The grid in `config.yaml` only tries weighted versions, which distort the probabilities and then need calibration to fix them.

## How it works

1. **`load_shots.py`** reads the raw StatsBomb events and keeps open-play and free-kick shots that have a freeze frame, meaning the position of every visible player at the moment of the shot.
2. **`make_features.py`** builds 34 features: distance and angle to goal, goalkeeper position, defenders nearby and inside the shot cone, teammates in the box, body part, technique, pressure.
3. **`train_models.py`** tunes each model with a grid search and 5-fold cross-validation, then evaluates it once on the test set. Random forest, XGBoost and MLP are calibrated with isotonic regression on a separate part of the training data.

The metric is the Brier score because xG is used as a probability. A model that ranks shots well but says 40% when it should say 20% is not useful.

## Run it

The processed data is included, so you can go straight to training. You need [Pixi](https://pixi.sh).

```bash
pixi install

pixi run train logistic_regression    # or xgboost, mlp_classifier, random_forest
pixi run compare                      # results table and calibration plot
pixi run check-match-split            # evaluation on unseen matches
```

Logistic regression, XGBoost and MLP take minutes. The random forest grid takes much longer.

To rebuild the data from scratch, put the [StatsBomb Open Data](https://github.com/statsbomb/open-data) `competitions.json`, `matches/` and `events/` in `data/raw/`, then run:

```bash
pixi run python -m src.scripts.load_shots
pixi run python -m src.scripts.make_features
```

Splits, metrics and hyperparameter grids are set in `config.yaml`.

## Limitations and next steps

- Men's competitions only, and only the ones StatsBomb releases for free, so the sample does not represent all of football.
- The main split is by shot. Grouping by match inside the grid search would be stricter.
- The boosting grid should include an unweighted option (`scale_pos_weight: 1`).

## Data

Data provided by [StatsBomb](https://github.com/statsbomb/open-data) under its own terms of use.
