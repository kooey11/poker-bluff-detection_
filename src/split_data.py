"""Assign river actions to train, validation and test splits (70/15/15, seed 42).

Grouping rules for the primary split:
* All actions from one hand stay together, as the project requires.
* All actions by one bettor stay together. This tests whether a model works on
  players it has never seen, and blocks it from memorizing a player's habits.

Linking hands and bettors can chain records together, so groups are the connected
components of the hand-bettor graph. A hand-only split is saved too, so that its
overlap with training bettors can be measured and compared.

Rows that are ambiguous under the primary scheme are split as well, because they can
be labeled under the alternative schemes in Experiment D. Each action therefore has
one split under every labeling scheme.

Usage: python -m src.split_data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 20  # 14 train + 3 validation + 3 test = 70/15/15


def linked_groups(hand_ids: pd.Series, bettor_ids: pd.Series) -> np.ndarray:
    """Give records the same group if they share a hand or a bettor, even indirectly."""
    hand_codes, _ = pd.factorize(hand_ids)
    bettor_codes, _ = pd.factorize(bettor_ids)
    n_hands = hand_codes.max() + 1
    n_nodes = n_hands + bettor_codes.max() + 1
    graph = coo_matrix(
        (np.ones(len(hand_codes)), (hand_codes, bettor_codes + n_hands)), shape=(n_nodes, n_nodes)
    )
    _, components = connected_components(graph, directed=False)
    return components[hand_codes]


def assign_splits(strata: pd.Series, groups: np.ndarray, seed: int) -> pd.Series:
    """Build 20 stratified group folds, then combine them into 70/15/15."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = np.zeros(len(strata), dtype=int)
    for index, (_, held_out) in enumerate(splitter.split(np.zeros(len(strata)), strata, groups)):
        fold[held_out] = index
    names = np.select([fold < 14, fold < 17], ["train", "validation"], default="test")
    return pd.Series(names, index=strata.index)


def overlap_report(frame: pd.DataFrame, split_column: str) -> dict:
    """Share of non-training rows that share a bettor, hand or table with training."""
    train = frame[frame[split_column] == "train"]
    rest = frame[frame[split_column] != "train"]
    return {
        "split": split_column,
        "share_bettor_seen_in_train": rest["bettor_id"].isin(train["bettor_id"]).mean(),
        "share_hand_seen_in_train": rest["hand_id"].isin(train["hand_id"]).mean(),
        "share_table_seen_in_train": rest["table"].isin(train["table"]).mean(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    seed = cfg["seed"]
    interim = ROOT / "data" / "interim"
    actions = pd.read_parquet(interim / "final_river_actions.parquet", columns=["action_id", "hand_id", "bettor_id", "table"])
    labels = pd.read_parquet(interim / "final_labels.parquet", columns=["action_id", "y", "label__hs_chen"])
    frame = actions.merge(labels, on="action_id", validate="one_to_one")
    frame = frame[frame["label__hs_chen"].notna()].reset_index(drop=True)

    # Three strata: bluff, value, and ambiguous under the primary scheme.
    strata = frame["y"].fillna(2).astype(int)
    groups = linked_groups(frame["hand_id"], frame["bettor_id"])
    print(f"{len(frame)} actions in {len(np.unique(groups))} groups; largest group has {np.bincount(groups).max()} actions")

    frame["split"] = assign_splits(strata, groups, seed)
    hand_groups, _ = pd.factorize(frame["hand_id"])
    frame["split_hand_only"] = assign_splits(strata, hand_groups, seed)

    # These must hold before anything is saved.
    for key in ("hand_id", "bettor_id"):
        if frame.groupby(key)["split"].nunique().max() != 1:
            raise AssertionError(f"{key} appears in more than one split")
    if frame.groupby("hand_id")["split_hand_only"].nunique().max() != 1:
        raise AssertionError("A hand appears in more than one hand-only split")

    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame[["action_id", "split", "split_hand_only"]].to_parquet(processed / "final_splits.parquet", index=False)

    tables = ROOT / "results" / "tables"
    labeled = frame[frame["y"].notna()]
    distribution = labeled.groupby("split")["y"].agg(n_labeled="size", n_bluff="sum", bluff_share="mean").round(4)
    distribution["share_of_labeled"] = (distribution["n_labeled"] / len(labeled)).round(4)
    distribution["n_bettors"] = labeled.groupby("split")["bettor_id"].nunique()
    distribution["n_hands"] = labeled.groupby("split")["hand_id"].nunique()
    distribution.to_csv(tables / "split_distribution.csv")
    overlap = pd.DataFrame([overlap_report(labeled, "split"), overlap_report(labeled, "split_hand_only")]).round(4)
    overlap.to_csv(tables / "split_overlap.csv", index=False)
    print(distribution.to_string())
    print(overlap.to_string(index=False))


if __name__ == "__main__":
    main()
