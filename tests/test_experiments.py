"""Tests for experiment rules and test-set guards. Data here is synthetic.
"""
import json

import numpy as np
import pandas as pd
import pytest

import src.run_experiments as runner
from src.feature_engineering import FEATURE_SETS


def config():
    return {
        "labels": {"primary": "main", "schemes": {"main": {}, "other": {}}},
        "experiments": {"label_sensitivity_feature_sets": ["3_add_betting_history", "4_add_board"],
                        "thresholds": [0.3, 0.5, 0.7], "primary_feature_set": "3_add_betting_history"},
    }


def test_threshold_rule_picks_highest_f1():
    y_true = [1, 1, 0, 0, 0, 0]
    scores = [0.8, 0.6, 0.4, 0.2, 0.2, 0.1]
    assert runner.choose_threshold(y_true, scores, [0.3, 0.5, 0.7]) == 0.5


def test_threshold_tie_goes_to_the_lowest():
    assert runner.choose_threshold([1, 0], [0.9, 0.1], [0.3, 0.5, 0.7]) == 0.3


def test_threshold_rule_uses_only_the_scores_given():
    y_true, scores = [1, 0, 0], [0.45, 0.2, 0.1]
    assert runner.choose_threshold(y_true, scores, [0.3, 0.7]) == 0.3


def test_primary_model_comes_from_the_named_feature_set_only():
    table = pd.DataFrame({
        "model": ["logistic", "random_forest", "neural_network"],
        "feature_set": ["3_add_betting_history", "3_add_betting_history", "4_add_board"],
        "pr_auc": [0.4, 0.45, 0.9],
    })
    assert runner.choose_primary(table, "3_add_betting_history") == "random_forest"


def test_plan_covers_all_experiment_runs_without_repeats():
    runs = runner.plan_runs(config())
    # Three models: four feature sets for the main labels, two for the other scheme.
    assert len(runs) == 3 * len(FEATURE_SETS) + 3 * 2
    assert len(set(runs)) == len(runs)


@pytest.fixture
def isolated_paths(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    for name in runner.FROZEN_FILES:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("original")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "FROZEN_PATH", tmp_path / "frozen.json")
    monkeypatch.setattr(runner, "OPENED_PATH", tmp_path / "opened.json")
    return tmp_path


def freeze(path):
    (path / "frozen.json").write_text(json.dumps({"file_hashes": runner.file_hashes()}))


def test_test_stage_requires_frozen_choices(isolated_paths):
    with pytest.raises(PermissionError, match="no frozen choices"):
        runner.check_guards(allow_rerun=False)


def test_test_stage_passes_when_frozen_and_unopened(isolated_paths):
    freeze(isolated_paths)
    assert "file_hashes" in runner.check_guards(allow_rerun=False)


def test_test_stage_refuses_changed_code_even_with_rerun_flag(isolated_paths):
    freeze(isolated_paths)
    (isolated_paths / "config.yaml").write_text("changed threshold")
    with pytest.raises(PermissionError, match="changed after freezing"):
        runner.check_guards(allow_rerun=True)


def test_test_stage_refuses_a_second_opening(isolated_paths):
    freeze(isolated_paths)
    (isolated_paths / "opened.json").write_text('{"opened_at": "earlier"}')
    with pytest.raises(PermissionError, match="already opened"):
        runner.check_guards(allow_rerun=False)
    assert runner.check_guards(allow_rerun=True)


def test_data_cache_refuses_test_rows_by_default():
    cache = runner.DataCache({"labels": {"primary": "main"}}, allow_test=False)
    with pytest.raises(PermissionError):
        cache.get("test", "main")


def test_demo_describes_only_observable_information():
    from src.demo import OBSERVABLE_COLUMNS, describe_situation, predicted_class
    from src.feature_engineering import build_features
    from tests.test_features import base_row

    row = pd.DataFrame([base_row()])
    lines = "\n".join(describe_situation(row.iloc[0], build_features(row).iloc[0]))
    assert "2c 7d 9h Js Kd" in lines
    assert "hole" not in lines.lower()
    assert not [column for column in OBSERVABLE_COLUMNS if column.startswith(("label__", "post__"))]
    assert predicted_class(0.31, 0.30) == "Bluff"
    assert predicted_class(0.29, 0.30) == "Value"
