"""Shuffled-label check for all three models, on validation data.

Training with shuffled labels leaves no real pattern to learn. We report two AUCs for each run:

* Against true validation labels. A model can drift from 0.5 here without any bug, because the
  score can still follow structure in the features that happens to relate to bluffing.
* Against shuffled validation labels. This removes that structure, so it should sit near 0.5.
  If it does not, training labels are reaching validation predictions through a bug.

One run can land away from 0.5 by chance, so the mean across runs is what matters.

Added beyond the planned folder structure so that this check can be reproduced.

Usage: python -m src.check_shuffled_labels
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.feature_engineering import ALL_FEATURES, build_preprocessor
from src.load_data import load_split
from src.train_logistic import make_model
from src.train_neural_network import NetConfig, predict_probability, train_network
from src.train_random_forest import make_forest

ROOT = Path(__file__).resolve().parents[1]
N_RUNS = 20
SEED = 2026  # separate from the project seed, so these runs do not reuse the same shuffles
# The settings chosen in Phases 3 and 4. The forest uses fewer trees to keep this quick.
LOGISTIC = {"C": 0.01, "class_weight": None}
FOREST = {"n_estimators": 100, "max_depth": 24, "min_samples_leaf": 5, "class_weight": "balanced_subsample"}
NETWORK = NetConfig(128, 64, 3e-4)


def summarize(name: str, runs: list[np.ndarray], y_valid: np.ndarray, permuted_y: np.ndarray) -> dict:
    true_labels = [roc_auc_score(y_valid, scores) for scores in runs]
    shuffled_labels = [roc_auc_score(permuted_y, scores) for scores in runs]
    return {
        "model": name, "n_runs": len(runs),
        "auc_true_labels_mean": np.mean(true_labels),
        "auc_true_labels_se": np.std(true_labels, ddof=1) / np.sqrt(len(runs)),
        "auc_true_labels_min": min(true_labels), "auc_true_labels_max": max(true_labels),
        "auc_shuffled_labels_mean": np.mean(shuffled_labels),
    }


def main() -> None:
    tables = ROOT / "results/tables"
    torch.set_num_threads(4)
    train, valid = load_split("train"), load_split("validation")
    y_train, y_valid = train.y.to_numpy(), valid.y.to_numpy()
    rng = np.random.default_rng(SEED)
    permuted_y = rng.permutation(y_valid)

    forest_runs = [
        make_forest(ALL_FEATURES, seed=SEED + run, **FOREST).fit(train.X, rng.permutation(y_train)).predict_proba(valid.X)[:, 1]
        for run in range(N_RUNS)
    ]

    logistic_runs = [
        make_model(ALL_FEATURES, **LOGISTIC).fit(train.X, rng.permutation(y_train)).predict_proba(valid.X)[:, 1]
        for _ in range(N_RUNS)
    ]

    preprocessor = build_preprocessor(ALL_FEATURES).fit(train.X)
    X_train, X_valid = preprocessor.transform(train.X), preprocessor.transform(valid.X)
    network_runs = []
    for run in range(N_RUNS):
        # Early stopping sees shuffled labels too, so true validation labels cannot steer training.
        network, _ = train_network(X_train, rng.permutation(y_train), X_valid, rng.permutation(y_valid), NETWORK, SEED + run)
        network_runs.append(predict_probability(network, X_valid))

    summary = pd.DataFrame([
        summarize("logistic", logistic_runs, y_valid, permuted_y),
        summarize("random_forest", forest_runs, y_valid, permuted_y),
        summarize("neural_network", network_runs, y_valid, permuted_y),
    ])
    summary.round(4).to_csv(tables / "shuffled_label_check.csv", index=False)
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
