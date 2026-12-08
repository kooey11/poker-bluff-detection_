"""Control: how much of a board feature's signal is built into the label?

Hand strength is calculated from the board, so board features can predict our label
without learning anything about how people bet. For example, if some boards make
middling hand-strength scores more common, a model could exploit that.

To measure this, we keep each real board and bet, but replace the bettor's cards with
random cards from the unseen deck. Those random cards have no connection to the
decision to bet, so:

* Board features predicting this control label show the built-in artifact.
* Features unrelated to the board, such as bet size, should NOT predict it. If they
  do, either the experiment has a bug or those features are linked to the board.

Uses training and validation data only. The test set is never read.

Added beyond the planned folder structure because this directly addresses Professor
Cleary's concern about how features and labels interact.

Usage: python -m src.label_control
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from src.evaluate import bootstrap_interval
from src.feature_engineering import ALL_FEATURES, GROUP_A, GROUP_B, GROUP_C, GROUP_D, build_preprocessor
from src.label_bluffs import DECK, apply_scheme, score_strength, split_board

ROOT = Path(__file__).resolve().parents[1]
CONTROL_FEATURE_SETS = {
    "bet_to_pot": GROUP_A,
    "river_situation_only": GROUP_B,
    "betting_history_only": GROUP_C,
    "board_only": GROUP_D,
    "bet_situation_history": GROUP_A + GROUP_B + GROUP_C,
    "all_features": ALL_FEATURES,
}


def random_hole_cards(boards: list[list[str]], seed: int) -> list[str]:
    """Deal two random unseen cards for each board, reproducibly."""
    rng = np.random.default_rng(seed)
    dealt = []
    for board in boards:
        remaining = [card for card in DECK if card not in board]
        first, second = rng.choice(len(remaining), size=2, replace=False)
        dealt.append(remaining[first] + remaining[second])
    return dealt


def make_models(seed: int) -> dict:
    return {
        "logistic": lambda columns: make_pipeline(
            build_preprocessor(columns), LogisticRegression(max_iter=2000)
        ),
        "random_forest": lambda columns: make_pipeline(
            build_preprocessor(columns, scale=False),
            RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    seed = cfg["seed"]
    scheme = cfg["labels"]["schemes"][cfg["labels"]["primary"]]

    splits = pd.read_parquet(ROOT / "data/processed/final_splits.parquet", columns=["action_id", "split"])
    splits = splits[splits["split"].isin(["train", "validation"])]  # the test set stays closed
    features = pd.read_parquet(ROOT / "data/processed/final_features.parquet")
    labels = pd.read_parquet(ROOT / "data/interim/final_labels.parquet", columns=["action_id", "y"])
    boards = pd.read_parquet(ROOT / "data/interim/final_river_actions.parquet", columns=["action_id", "flop", "turn", "river", "bettor_id"])
    frame = splits.merge(features, on="action_id").merge(labels, on="action_id").merge(boards, on="action_id")
    assert "test" not in set(frame["split"])

    board_lists = [split_board(*cards) for cards in zip(frame["flop"], frame["turn"], frame["river"])]
    holes = random_hole_cards(board_lists, seed)
    strength = score_strength(holes, board_lists, cfg["labels"]["chen_share"], args.workers)
    strength.index = frame.index
    frame["y_control"] = apply_scheme(
        strength[f"label__hs_{scheme['range']}"], scheme["bluff_max"], scheme["value_min"]
    )

    rows = []
    for target, label in [("y", "real labels"), ("y_control", "random hole cards")]:
        data = frame[frame[target].notna()]
        train, valid = data[data["split"] == "train"], data[data["split"] == "validation"]
        for feature_name, columns in CONTROL_FEATURE_SETS.items():
            for model_name, factory in make_models(seed).items():
                model = factory(columns).fit(train[columns], train[target].astype(int))
                scores = model.predict_proba(valid[columns])[:, 1]
                low, high = bootstrap_interval(valid[target].astype(int), scores, valid["bettor_id"], seed=seed)
                rows.append({
                    "labels": label, "features": feature_name, "model": model_name,
                    "n_train": len(train), "n_validation": len(valid),
                    "bluff_share_train": round(train[target].mean(), 3),
                    "validation_auc": round(roc_auc_score(valid[target].astype(int), scores), 3),
                    "auc_ci_low": round(low, 3), "auc_ci_high": round(high, 3),
                })
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results/tables/label_control.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
