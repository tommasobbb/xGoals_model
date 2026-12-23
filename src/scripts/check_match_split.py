"""
Robustness check: does the result hold when whole matches are held out?

`train_models.py` splits by shot, so shots from the same match can land in both
train and test. Here every match is scored by a model that never saw it
(5-fold GroupKFold on `match_id`). Hyperparameters are fixed values taken from the grids
in `config.yaml`, not re-tuned. XGBoost runs without `scale_pos_weight`, so it needs no
calibration step.

Usage: python -m src.scripts.check_match_split
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ..config import FEATURES_OUT_PATH


def main() -> None:
    df = pd.read_parquet(FEATURES_OUT_PATH)
    y, groups, sb = df["is_goal"].astype(int), df["match_id"], df["shot_statsbomb_xg"]
    X = df.drop(columns=["id", "is_goal", "match_id", "shot_statsbomb_xg"]).astype(float)

    models = {
        "Logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=1, max_iter=5000)
        ),
        "XGBoost, no class weights": lambda: XGBClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }
    print(f"{len(df):,} shots, {groups.nunique():,} matches")
    print(f"StatsBomb xG: {brier_score_loss(y, sb):.4f}")
    for name, build in models.items():
        proba = np.zeros(len(df))
        for train, test in GroupKFold(n_splits=5).split(X, y, groups):
            proba[test] = build().fit(X.iloc[train], y.iloc[train]).predict_proba(X.iloc[test])[:, 1]
        brier = brier_score_loss(y, proba)
        print(f"{name}: {brier:.4f} ({(brier / brier_score_loss(y, sb) - 1) * 100:+.1f}% vs StatsBomb)")


if __name__ == "__main__":
    main()
