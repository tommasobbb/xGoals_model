"""
Compare the latest saved run of every model against StatsBomb's own xG.

Reads the `<model>_xg_comparison_*.csv` files written by `train_models.py`,
prints a Markdown table and saves a calibration plot to `docs/calibration.png`.

Usage: python -m src.scripts.compare_models
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

from ..config import RESULTS_PATH

MODELS = {
    "logistic_regression": "Logistic regression",
    "xgboost": "XGBoost + isotonic",
    "mlp_classifier": "MLP + isotonic",
    "random_forest": "Random forest + isotonic",
}
PLOT_PATH = Path("docs/calibration.png")
N_BINS = 10


def load_latest(model: str) -> pd.DataFrame | None:
    """Return the most recent test-set predictions of a model, if any."""
    files = sorted(Path(RESULTS_PATH).glob(f"{model}_xg_comparison_*.csv"))
    return pd.read_csv(files[-1]) if files else None


def main() -> None:
    runs = {name: load_latest(name) for name in MODELS}
    missing = [name for name, df in runs.items() if df is None]
    runs = {name: df for name, df in runs.items() if df is not None}
    if missing:
        print(f"No results yet for: {', '.join(missing)}\n")
    if not runs:
        raise SystemExit("Run train_models.py first.")

    # Every run uses the same seed, so the test set is the same for all models.
    reference = next(iter(runs.values()))
    for name, df in runs.items():
        if not np.array_equal(df["y_true"], reference["y_true"]):
            raise ValueError(f"{name} was evaluated on a different test set")
    y, sb = reference["y_true"], reference["statsbomb_xg"]

    rows = [("StatsBomb xG (reference)", brier_score_loss(y, sb), roc_auc_score(y, sb))]
    scores = [
        (MODELS[name], brier_score_loss(y, df["our_model_xg"]), roc_auc_score(y, df["our_model_xg"]))
        for name, df in runs.items()
    ]
    rows += sorted(scores, key=lambda row: row[1])
    base = np.full(len(y), y.mean())
    rows.append(("Always predict the average", brier_score_loss(y, base), 0.5))

    print(f"Test shots: {len(y):,}\n")
    print("| Model | Brier score | ROC-AUC | Brier vs StatsBomb |")
    print("|---|---|---|---|")
    for label, brier, auc in rows:
        gap = "–" if brier == rows[0][1] else f"{(brier / rows[0][1] - 1) * 100:+.1f}%"
        print(f"| {label} | {brier:.4f} | {auc:.3f} | {gap} |")

    # Quantile bins: most shots have a low xG, so equal-width bins would be nearly empty.
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    ax.plot([0, 0.5], [0, 0.5], color="#9aa0a6", linestyle="--", linewidth=1, label="Perfect calibration")
    ours = "logistic_regression" if "logistic_regression" in runs else next(iter(runs))
    curves = [
        (MODELS[ours], runs[ours], "our_model_xg", "#1f6fb4", "o"),
        ("StatsBomb xG", reference, "statsbomb_xg", "#d9730d", "s"),
    ]
    for label, df, column, color, marker in curves:
        observed, predicted = calibration_curve(df["y_true"], df[column], n_bins=N_BINS, strategy="quantile")
        ax.plot(predicted, observed, color=color, marker=marker, markersize=5, linewidth=1.8, label=label)
    ax.set(xlabel="Predicted probability of a goal", ylabel="Share of shots actually scored")
    ax.set_title(f"Calibration on {len(y):,} held-out shots", loc="left", fontsize=11)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    PLOT_PATH.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOT_PATH)
    print(f"\nPlot saved to {PLOT_PATH}")


if __name__ == "__main__":
    main()
