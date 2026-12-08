"""Leakage tests. Hidden cards and future events must not reach the features.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    ALL_FEATURES, OBSERVABLE_COLUMNS, assert_no_leakage, build_features, build_preprocessor,
)
from src.split_data import assign_splits, linked_groups
from tests.test_features import base_row

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", [
    "label__hole_cards", "label__hs_chen", "label__category", "post__next_actions",
    "post__bettor_reached_showdown", "y", "y_chen_35_85", "hole_cards", "hand_strength",
    "equity", "showdown_winner", "label__exclusion_reason", "winnings", "bettor_id", "hand_id",
    "check_chips_conserved",
])
def test_forbidden_names_are_rejected(name):
    with pytest.raises(ValueError):
        assert_no_leakage([name])


def test_unlisted_names_are_rejected():
    with pytest.raises(ValueError, match="not in the approved"):
        assert_no_leakage(["some_new_column"])


def test_approved_features_pass():
    assert_no_leakage(ALL_FEATURES)


def test_preprocessor_refuses_forbidden_columns():
    with pytest.raises(ValueError):
        build_preprocessor(["bet_to_pot", "label__hs_chen"])


def test_observable_allowlist_has_no_hidden_columns():
    assert not [c for c in OBSERVABLE_COLUMNS if c.startswith(("label__", "post__", "y"))]
    for hidden in ("bettor_id", "hand_id", "source", "stake", "table", "action_sequence"):
        assert hidden not in OBSERVABLE_COLUMNS


def test_changing_hidden_values_cannot_change_features():
    row = base_row()
    a = pd.DataFrame([{**row, "label__hole_cards": "AsAd", "post__next_actions": "cc", "post__bettor_reached_showdown": True}])
    b = pd.DataFrame([{**row, "label__hole_cards": "7h2d", "post__next_actions": "f", "post__bettor_reached_showdown": False}])
    pd.testing.assert_frame_equal(build_features(a), build_features(b))


def test_features_work_without_hidden_columns_present():
    frame = pd.DataFrame([base_row()])
    assert not [c for c in frame.columns if c.startswith(("label__", "post__"))]
    assert list(build_features(frame).columns) == ["action_id", *ALL_FEATURES]


def test_linked_groups_chain_hands_and_bettors():
    hands = pd.Series(["h1", "h1", "h2", "h3"])
    bettors = pd.Series(["a", "b", "b", "c"])
    groups = linked_groups(hands, bettors)
    assert groups[0] == groups[1] == groups[2]  # h1 and h2 are linked through bettor b
    assert groups[3] != groups[0]


def test_splits_keep_groups_whole_and_near_requested_sizes():
    rng = np.random.default_rng(0)
    n = 4000
    hands = pd.Series([f"h{i // 2}" for i in range(n)])
    bettors = pd.Series([f"p{value}" for value in rng.integers(0, 900, n)])
    strata = pd.Series(rng.integers(0, 2, n))
    groups = linked_groups(hands, bettors)
    if len(np.unique(groups)) < 40:  # random links can merge nearly everything
        groups, _ = pd.factorize(hands)
        bettors = hands
    splits = assign_splits(strata, groups, seed=42)
    assert pd.DataFrame({"g": groups, "s": splits}).groupby("g")["s"].nunique().max() == 1
    shares = splits.value_counts(normalize=True)
    assert abs(shares["train"] - 0.70) < 0.03
    assert abs(shares["validation"] - 0.15) < 0.03
    assert abs(shares["test"] - 0.15) < 0.03


def test_splits_are_reproducible():
    n = 1000
    strata = pd.Series(np.arange(n) % 2)
    groups = np.arange(n) // 2
    pd.testing.assert_series_equal(assign_splits(strata, groups, 42), assign_splits(strata, groups, 42))


@pytest.mark.skipif(not (ROOT / "data/processed/final_splits.parquet").exists(), reason="dataset not built")
def test_real_splits_have_no_shared_hands_or_bettors():
    splits = pd.read_parquet(ROOT / "data/processed/final_splits.parquet")
    actions = pd.read_parquet(ROOT / "data/interim/final_river_actions.parquet", columns=["action_id", "hand_id", "bettor_id"])
    merged = splits.merge(actions, on="action_id")
    assert merged.groupby("hand_id")["split"].nunique().max() == 1
    assert merged.groupby("bettor_id")["split"].nunique().max() == 1


@pytest.mark.skipif(not (ROOT / "data/processed/final_features.parquet").exists(), reason="dataset not built")
def test_real_feature_file_contains_only_approved_columns():
    features = pd.read_parquet(ROOT / "data/processed/final_features.parquet")
    assert_no_leakage(features.columns.drop("action_id"))


@pytest.mark.skipif(not (ROOT / "data/raw/final/manifest.csv").exists(), reason="final sample not downloaded")
def test_no_pilot_file_is_in_the_final_sample():
    pilot = set(pd.read_csv(ROOT / "docs/pilot_files.csv")["member"])
    final = set(pd.read_csv(ROOT / "data/raw/final/manifest.csv")["member"])
    assert not pilot & final
