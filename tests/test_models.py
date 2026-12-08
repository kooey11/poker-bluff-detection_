"""Tests for the loader guard, metrics and model code. Data here is synthetic.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

from src.evaluate import bootstrap_interval, compute_metrics, paired_difference
from src.feature_engineering import assert_no_leakage
from src.load_data import load_split, select_split
from src.train_baselines import run_baselines
from src.train_logistic import coefficients, fit_strict, make_model
from src.train_neural_network import BluffNet, NetConfig, predict_probability, train_network
from src.train_random_forest import group_permutation_importance, make_forest

ROOT = Path(__file__).resolve().parents[1]
TABLE = pd.DataFrame({"action_id": ["a", "b", "c"], "split": ["train", "validation", "test"],
                      "split_hand_only": ["test", "train", "validation"]})


def test_test_split_is_refused_by_default():
    with pytest.raises(PermissionError):
        select_split(TABLE, "test", "split", allow_test=False)


def test_test_split_needs_explicit_permission():
    assert select_split(TABLE, "test", "split", allow_test=True)["action_id"].tolist() == ["c"]


def test_unknown_split_names_are_rejected():
    with pytest.raises(ValueError):
        select_split(TABLE, "tset", "split", allow_test=False)
    with pytest.raises(ValueError):
        select_split(TABLE, "train", "not_a_column", allow_test=False)


def test_loader_refuses_forbidden_feature():
    with pytest.raises(ValueError):
        load_split("train", ["bet_to_pot", "label__hs_chen"])


def test_metrics_match_a_hand_worked_example():
    y_true = [1, 1, 1, 0, 0, 0, 0, 0]
    probabilities = [0.9, 0.8, 0.3, 0.7, 0.2, 0.2, 0.1, 0.1]
    metrics = compute_metrics(y_true, probabilities)
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (2, 1, 1, 4)
    assert metrics["accuracy"] == 6 / 8
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 2 / 3


def test_threshold_changes_predictions():
    y_true, probabilities = [1, 0], [0.6, 0.4]
    assert compute_metrics(y_true, probabilities, 0.5)["tp"] == 1
    assert compute_metrics(y_true, probabilities, 0.7)["tp"] == 0
    assert compute_metrics(y_true, probabilities, 0.3)["fp"] == 1


def test_all_negative_prediction_does_not_crash():
    metrics = compute_metrics([1, 0, 0], [0.1, 0.1, 0.1])
    assert metrics["precision"] == 0 and metrics["recall"] == 0 and metrics["accuracy"] == 2 / 3


def synthetic(n=2000, seed=0):
    from tests.test_features import make_frame
    frame = make_frame(n, seed).drop(columns="action_id")
    rng = np.random.default_rng(seed)
    y = (frame["bet_to_pot"] + rng.normal(0, 0.3, n) > frame["bet_to_pot"].median()).astype(int)
    return frame, y


def test_baselines_behave_as_defined():
    frame, y = synthetic(600)
    y = pd.Series((np.arange(600) % 4 == 0).astype(int))  # 25% positive
    data = SimpleNamespace(X=frame[["bet_to_pot"]], y=y)
    table = run_baselines(data, data, seed=42).set_index("model")
    assert table.loc["majority", "recall"] == 0
    assert table.loc["majority", "accuracy"] == 0.75
    assert table.loc["majority", "roc_auc"] == 0.5
    assert abs(table.loc["stratified_random", "roc_auc"] - 0.5) < 0.1


def test_logistic_learns_a_real_signal_and_not_a_shuffled_one():
    frame, y = synthetic()
    columns = ["bet_to_pot", "position"]
    train, valid = frame.iloc[:1500], frame.iloc[1500:]
    y_train, y_valid = y.iloc[:1500], y.iloc[1500:]
    real = fit_strict(make_model(columns, 1.0, None), train[columns], y_train)
    assert roc_auc_score(y_valid, real.predict_proba(valid[columns])[:, 1]) > 0.75
    # One shuffle can land far from 0.5 by chance, so the average is what must be near it.
    rng = np.random.default_rng(1)
    null_aucs = []
    for _ in range(30):
        null = fit_strict(make_model(columns, 1.0, None), train[columns], rng.permutation(y_train.to_numpy()))
        null_aucs.append(roc_auc_score(y_valid, null.predict_proba(valid[columns])[:, 1]))
    assert abs(np.mean(null_aucs) - 0.5) < 0.1


def test_model_outputs_a_probability_not_a_sigmoid_trick():
    frame, y = synthetic(300)
    model = fit_strict(make_model(["bet_to_pot"], 1.0, "balanced"), frame[["bet_to_pot"]], y)
    scores = model.predict_proba(frame[["bet_to_pot"]])[:, 1]
    assert ((scores >= 0) & (scores <= 1)).all()


def test_coefficients_cover_every_expanded_feature():
    frame, y = synthetic(300)
    columns = ["bet_to_pot", "position", "turn_last_bet_to_pot"]
    model = fit_strict(make_model(columns, 1.0, None), frame[columns], y)
    table = coefficients(model)
    assert any("position_" in name for name in table["feature"])
    assert any("missingindicator" in name for name in table["feature"])


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    scores = y_true + rng.normal(0, 1, 500)
    groups = rng.integers(0, 100, 500)
    first = bootstrap_interval(y_true, scores, groups, n_boot=100, seed=1)
    assert first == bootstrap_interval(y_true, scores, groups, n_boot=100, seed=1)
    assert first[0] <= roc_auc_score(y_true, scores) <= first[1]


def test_clustered_bootstrap_is_wider_when_rows_repeat_within_a_bettor():
    # Copying each bettor's row 20 times adds no real information, so resampling
    # bettors must not produce the narrow interval that resampling rows would.
    rng = np.random.default_rng(0)
    y_base, s_base = rng.integers(0, 2, 100), rng.normal(0, 1, 100)
    y_true, scores = np.repeat(y_base, 20), np.repeat(s_base, 20)
    clustered = bootstrap_interval(y_true, scores, np.repeat(np.arange(100), 20), n_boot=200, seed=1)
    by_row = bootstrap_interval(y_true, scores, np.arange(2000), n_boot=200, seed=1)
    assert clustered[1] - clustered[0] > 2 * (by_row[1] - by_row[0])


@pytest.mark.skipif(not (ROOT / "data/processed/final_features.parquet").exists(), reason="dataset not built")
def test_real_loader_has_labels_and_approved_columns_only():
    data = load_split("validation", ["bet_to_pot", "position"])
    assert_no_leakage(data.X.columns)
    assert set(data.y.unique()) == {0, 1}
    assert list(data.X.columns) == ["bet_to_pot", "position"]


def small_net_config(**overrides):
    return NetConfig(**{"hidden_1": 16, "hidden_2": 8, "learning_rate": 1e-2, "batch_size": 64,
                        "max_epochs": 60, "patience": 8, **overrides})


def xor_data(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 2)).astype(np.float32)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y


def test_default_network_matches_the_specified_architecture():
    layers = list(BluffNet(10).layers)
    linear = [layer for layer in layers if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == [(10, 64), (64, 32), (32, 1)]
    assert sum(isinstance(layer, nn.ReLU) for layer in layers) == 2


def test_network_outputs_logits_with_no_sigmoid_layer():
    model = BluffNet(3)
    assert not any(isinstance(module, nn.Sigmoid) for module in model.modules())
    with torch.no_grad():
        outputs = model(torch.full((50, 3), 1000.0))
    assert (outputs.abs() > 1).any()  # a sigmoid output could never exceed 1


def test_predicted_probabilities_are_valid():
    probabilities = predict_probability(BluffNet(3), np.random.default_rng(0).normal(0, 5, (50, 3)))
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_training_is_reproducible_with_a_fixed_seed():
    X, y = xor_data(300)
    config = small_net_config(max_epochs=5)
    first, _ = train_network(X[:200], y[:200], X[200:], y[200:], config, seed=1)
    second, _ = train_network(X[:200], y[:200], X[200:], y[200:], config, seed=1)
    np.testing.assert_array_equal(predict_probability(first, X), predict_probability(second, X))


def test_network_learns_a_pattern_logistic_regression_cannot():
    X, y = xor_data()
    model, _ = train_network(X[:900], y[:900], X[900:], y[900:], small_net_config(), seed=1)
    assert roc_auc_score(y[900:], predict_probability(model, X[900:])) > 0.9
    linear = LogisticRegression().fit(X[:900], y[:900])
    assert roc_auc_score(y[900:], linear.predict_proba(X[900:])[:, 1]) < 0.65


def test_early_stopping_stops_and_restores_best_epoch():
    # Pure noise labels: validation loss stops improving quickly.
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (400, 5)).astype(np.float32)
    y = rng.integers(0, 2, 400)
    config = small_net_config(max_epochs=200, patience=5, learning_rate=5e-3)
    model, history = train_network(X[:300], y[:300], X[300:], y[300:], config, seed=1)
    assert len(history) < 200
    losses = [row["valid_loss"] for row in history]
    assert len(history) - (int(np.argmin(losses)) + 1) == config.patience
    with torch.no_grad():
        restored = nn.BCEWithLogitsLoss()(model(torch.tensor(X[300:])), torch.tensor(y[300:], dtype=torch.float32)).item()
    assert restored == pytest.approx(min(losses), abs=1e-5)


def test_forest_trains_on_mixed_columns_and_group_importance_finds_the_signal():
    frame, y = synthetic(800)
    columns = ["bet_to_pot", "position", "highest_board_rank"]
    forest = make_forest(columns, 50, 6, 5, None, seed=1).fit(frame[columns], y)
    table = group_permutation_importance(
        forest, frame[columns], y, {"signal": ["bet_to_pot"], "noise": ["position", "highest_board_rank"]}, seed=1, repeats=3,
    ).set_index("group")
    assert table.loc["signal", "pr_auc_drop"] > 0.1
    assert abs(table.loc["noise", "pr_auc_drop"]) < 0.05


def test_paired_difference_is_zero_for_identical_models_and_positive_for_a_better_one():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 2000)
    good = y_true + rng.normal(0, 1, 2000)
    bad = rng.normal(0, 1, 2000)
    groups = np.arange(2000) // 4
    same = paired_difference(y_true, good, good, groups, n_boot=50)
    assert same == {"difference": 0.0, "low": 0.0, "high": 0.0}
    better = paired_difference(y_true, good, bad, groups, n_boot=50)
    assert better["low"] > 0


@pytest.mark.skipif(not (ROOT / "results/predictions/neural_network_validation.parquet").exists(), reason="models not trained")
def test_real_comparison_uses_the_same_validation_rows_for_every_model():
    ids = [set(pd.read_parquet(ROOT / f"results/predictions/{name}_validation.parquet")["action_id"])
           for name in ("logistic", "random_forest", "neural_network")]
    assert ids[0] == ids[1] == ids[2]
    splits = pd.read_parquet(ROOT / "data/processed/final_splits.parquet")
    assert ids[0] <= set(splits.loc[splits["split"] == "validation", "action_id"])
