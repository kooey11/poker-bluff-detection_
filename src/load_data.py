"""Load model inputs and labels for one split. All training code goes through here.

Added beyond the planned folder structure so that two rules live in one place:
* X contains only approved features, checked by `assert_no_leakage`.
* Test rows are refused unless the caller passes allow_test=True, which only the
  final evaluation in Phase 5 should do.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.feature_engineering import ALL_FEATURES, assert_no_leakage

ROOT = Path(__file__).resolve().parents[1]
SPLIT_COLUMNS = ("split", "split_hand_only")


@dataclass
class SplitData:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series  # bettor IDs: for bootstrap resampling only, never a model input
    action_ids: pd.Series


def select_split(table: pd.DataFrame, split: str, split_column: str, allow_test: bool) -> pd.DataFrame:
    """Return one split's rows, refusing test rows unless explicitly allowed."""
    if split_column not in SPLIT_COLUMNS:
        raise ValueError(f"Unknown split column: {split_column}")
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split: {split}")
    if split == "test" and not allow_test:
        raise PermissionError("The test set stays closed until models and thresholds are final.")
    return table[table[split_column] == split]


def load_split(
    split: str,
    features: list[str] | None = None,
    label_column: str = "y",
    split_column: str = "split",
    allow_test: bool = False,
    root: Path = ROOT,
) -> SplitData:
    """Load labeled rows of one split. Rows ambiguous under `label_column` are dropped."""
    features = list(features or ALL_FEATURES)
    assert_no_leakage(features)
    splits = pd.read_parquet(root / "data/processed/final_splits.parquet")
    chosen = select_split(splits, split, split_column, allow_test)[["action_id"]]
    labels = pd.read_parquet(root / "data/interim/final_labels.parquet", columns=["action_id", label_column])
    feature_table = pd.read_parquet(root / "data/processed/final_features.parquet", columns=["action_id", *features])
    bettors = pd.read_parquet(root / "data/interim/final_river_actions.parquet", columns=["action_id", "bettor_id"])
    merged = chosen.merge(labels, on="action_id", validate="one_to_one")
    merged = merged[merged[label_column].notna()]
    merged = merged.merge(feature_table, on="action_id", validate="one_to_one")
    merged = merged.merge(bettors, on="action_id", validate="one_to_one").reset_index(drop=True)
    return SplitData(
        X=merged[features],
        y=merged[label_column].astype(int),
        groups=merged["bettor_id"],
        action_ids=merged["action_id"],
    )


def load_pluribus(features: list[str] | None = None, label_column: str = "y", root: Path = ROOT) -> tuple[SplitData, pd.DataFrame]:
    """Load labeled Pluribus rows, plus analysis columns kept apart from the model inputs."""
    features = list(features or ALL_FEATURES)
    assert_no_leakage(features)
    labels = pd.read_parquet(root / "data/interim/pluribus_labels.parquet", columns=["action_id", label_column])
    feature_table = pd.read_parquet(root / "data/processed/pluribus_features.parquet", columns=["action_id", *features])
    actions = pd.read_parquet(
        root / "data/interim/pluribus_river_actions.parquet",
        columns=["action_id", "bettor_id", "post__bettor_reached_showdown"],
    )
    merged = labels[labels[label_column].notna()].merge(feature_table, on="action_id", validate="one_to_one")
    merged = merged.merge(actions, on="action_id", validate="one_to_one").reset_index(drop=True)
    data = SplitData(X=merged[features], y=merged[label_column].astype(int), groups=merged["bettor_id"], action_ids=merged["action_id"])
    return data, merged[["bettor_id", "post__bettor_reached_showdown"]]
