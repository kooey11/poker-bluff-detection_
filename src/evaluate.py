"""Shared metrics for every model.

Usage: python -m src.evaluate   (builds the validation comparison table)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


def compute_metrics(y_true, probabilities, threshold: float = 0.5) -> dict:
    """Score predicted bluff probabilities. Bluff (1) is the positive class.

    `pr_auc` is average precision, and a model with no skill scores about the bluff share.
    """
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_interval(y_true, scores, groups, metric=roc_auc_score, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    """95% percentile interval, resampling whole bettors.

    Bets by one player are not independent, so resampling rows would make the
    interval too narrow.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    members = np.split(order, np.cumsum(counts)[:-1])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(members), len(members))
        sample = np.concatenate([members[pick] for pick in picks])
        if len(np.unique(y_true[sample])) == 2:
            values.append(metric(y_true[sample], scores[sample]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_difference(y_true, scores_a, scores_b, groups, metric=roc_auc_score, n_boot: int = 500, seed: int = 42) -> dict:
    """Compare two models on the same rows: metric(a) minus metric(b), resampling bettors.

    Both models are scored on each resample. That cancels most of the noise from which rows
    were drawn, so this answers "is A better than B?" better than comparing two intervals.
    """
    y_true, scores_a, scores_b = np.asarray(y_true), np.asarray(scores_a), np.asarray(scores_b)
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(codes, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(members), len(members))
        sample = np.concatenate([members[pick] for pick in picks])
        if len(np.unique(y_true[sample])) == 2:
            differences.append(metric(y_true[sample], scores_a[sample]) - metric(y_true[sample], scores_b[sample]))
    return {
        "difference": float(metric(y_true, scores_a) - metric(y_true, scores_b)),
        "low": float(np.percentile(differences, 2.5)),
        "high": float(np.percentile(differences, 97.5)),
    }


def compare_validation_models(root=None) -> "pd.DataFrame":
    """Build the validation comparison table from saved predictions."""
    from pathlib import Path

    import pandas as pd

    root = Path(root) if root else Path(__file__).resolve().parents[1]
    bettors = pd.read_parquet(root / "data/interim/final_river_actions.parquet", columns=["action_id", "bettor_id"])
    predictions = {}
    for name in ("logistic", "random_forest", "neural_network"):
        path = root / f"results/predictions/{name}_validation.parquet"
        if path.exists():
            predictions[name] = pd.read_parquet(path).merge(bettors, on="action_id", validate="one_to_one").sort_values("action_id")
    reference = predictions["logistic"]
    rows = []
    for name, table in predictions.items():
        if not (table["action_id"].to_numpy() == reference["action_id"].to_numpy()).all():
            raise ValueError(f"{name} was scored on different validation rows")
        y_true, scores, groups = table["y"], table["probability"], table["bettor_id"]
        low, high = bootstrap_interval(y_true, scores, groups)
        row = {"model": name, **compute_metrics(y_true, scores), "roc_auc_low": low, "roc_auc_high": high}
        if name != "logistic":
            for metric_name, metric in (("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)):
                difference = paired_difference(y_true, scores, reference["probability"], groups, metric)
                row[f"{metric_name}_minus_logistic"] = difference["difference"]
                row[f"{metric_name}_minus_logistic_low"] = difference["low"]
                row[f"{metric_name}_minus_logistic_high"] = difference["high"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    from pathlib import Path

    comparison = compare_validation_models()
    path = Path(__file__).resolve().parents[1] / "results/tables/model_comparison_validation.csv"
    comparison.round(4).to_csv(path, index=False)
    print(comparison.round(3).T.to_string())


if __name__ == "__main__":
    main()
