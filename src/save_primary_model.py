"""Train and save the frozen primary model for the demo.

Added beyond the planned folder structure because the experiment runner keeps its models in
memory. Uses the frozen settings, then confirms the model matches the frozen validation
predictions before saving, so the demo uses the model that was evaluated.

Usage: python -m src.save_primary_model
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from src.feature_engineering import FEATURE_SETS, build_preprocessor
from src.load_data import load_split
from src.train_neural_network import NetConfig, predict_probability, train_network

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-5


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    frozen = json.loads((ROOT / "results/frozen_choices.json").read_text())
    if frozen["primary_model"] != "neural_network":
        raise ValueError(f"This script saves networks, but the primary model is {frozen['primary_model']}")
    torch.set_num_threads(4)
    features = FEATURE_SETS[frozen["primary_feature_set"]]
    key = f"neural_network|{frozen['primary_feature_set']}|{frozen['primary_label_scheme']}"
    train, valid = load_split("train", features), load_split("validation", features)
    preprocessor = build_preprocessor(features).fit(train.X)
    settings = cfg["models"]["neural_network"]
    model, _ = train_network(
        preprocessor.transform(train.X), train.y, preprocessor.transform(valid.X), valid.y, NetConfig(**settings), cfg["seed"]
    )
    scores = predict_probability(model, preprocessor.transform(valid.X))
    saved = pd.read_parquet(ROOT / "results/predictions/experiments_validation.parquet")
    expected = saved.loc[saved["run"] == key, "probability"].to_numpy()
    difference = np.abs(scores - expected).max()
    if difference > TOLERANCE:
        raise RuntimeError(f"Model does not match the frozen predictions (max difference {difference})")

    folder = ROOT / "models/primary"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "network.pt")
    joblib.dump(preprocessor, folder / "preprocessor.joblib")
    n_inputs = preprocessor.transform(train.X.head(1)).shape[1]
    (folder / "config.json").write_text(json.dumps({
        **settings, "n_inputs": n_inputs, "features": features, "threshold": frozen["thresholds"][key], "run": key,
    }, indent=2))
    print(f"Saved the primary model to {folder.relative_to(ROOT)} (largest prediction difference {difference:.1e})")


if __name__ == "__main__":
    main()
