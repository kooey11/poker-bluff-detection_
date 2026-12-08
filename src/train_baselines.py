"""Baselines that any useful model must beat. Evaluated on validation data only.

Majority: always predicts the most common class in training (value).
Stratified random: guesses bluff at the training bluff rate, ignoring the features.

Usage: python -m src.train_baselines
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier

from src.evaluate import compute_metrics
from src.feature_engineering import GROUP_A
from src.load_data import load_split

ROOT = Path(__file__).resolve().parents[1]


def run_baselines(train, valid, seed: int) -> pd.DataFrame:
    rows = []
    for name, strategy in [("majority", "prior"), ("stratified_random", "stratified")]:
        model = DummyClassifier(strategy=strategy, random_state=seed).fit(train.X, train.y)
        probabilities = model.predict_proba(valid.X)[:, 1]
        rows.append({"model": name, **compute_metrics(valid.y, probabilities)})
    return pd.DataFrame(rows)


def main() -> None:
    seed = yaml.safe_load((ROOT / "config.yaml").read_text())["seed"]
    # Baselines ignore features, so the smallest feature set is enough.
    train, valid = load_split("train", GROUP_A), load_split("validation", GROUP_A)
    table = run_baselines(train, valid, seed)
    table.round(4).to_csv(ROOT / "results/tables/baselines_validation.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
