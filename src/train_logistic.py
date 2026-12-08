"""Logistic regression: search, sanity checks and split comparison on validation data.

Selection rule, fixed before results were seen: highest validation PR-AUC. PR-AUC suits a
minority class because it focuses on finding bluffs. The search is small on purpose.

The classification threshold stays at 0.5 here. Choosing a threshold is Experiment C.

Usage: python -m src.train_logistic
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.evaluate import bootstrap_interval, compute_metrics
from src.feature_engineering import ALL_FEATURES, FEATURE_SETS, build_preprocessor
from src.load_data import load_split

ROOT = Path(__file__).resolve().parents[1]
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
CLASS_WEIGHTS = (None, "balanced")


def make_model(features: list[str], C: float, class_weight) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(features)),
        ("classifier", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000)),
    ])


def fit_strict(model: Pipeline, X, y) -> Pipeline:
    """Fit, treating a failure to converge as an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(X, y)


def search(train, valid, features: list[str]) -> pd.DataFrame:
    rows = []
    for class_weight in CLASS_WEIGHTS:
        for C in C_VALUES:
            model = fit_strict(make_model(features, C, class_weight), train.X, train.y)
            metrics = compute_metrics(valid.y, model.predict_proba(valid.X)[:, 1])
            rows.append({"C": C, "class_weight": class_weight or "none", **metrics})
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


def coefficients(model: Pipeline) -> pd.DataFrame:
    names = model.named_steps["preprocess"].get_feature_names_out()
    values = model.named_steps["classifier"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": values})
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    seed = cfg["seed"]
    tables = ROOT / "results/tables"
    train, valid = load_split("train"), load_split("validation")

    # 1. Search with all features.
    results = search(train, valid, ALL_FEATURES)
    results.round(4).to_csv(tables / "logistic_search.csv", index=False)
    print("SEARCH\n", results.round(4)[["C", "class_weight", "pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1"]].to_string(index=False))
    best = results.iloc[0]
    best_C, best_weight = float(best["C"]), None if best["class_weight"] == "none" else best["class_weight"]

    # 2. Refit, save and score the chosen model.
    model = fit_strict(make_model(ALL_FEATURES, best_C, best_weight), train.X, train.y)
    scores = model.predict_proba(valid.X)[:, 1]
    low, high = bootstrap_interval(valid.y, scores, valid.groups, seed=seed)
    print(f"\nCHOSEN C={best_C} class_weight={best_weight}; ROC-AUC {roc_auc_score(valid.y, scores):.3f} (95% CI {low:.3f}-{high:.3f}, resampling bettors)")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models/logistic.joblib")
    pd.DataFrame({"action_id": valid.action_ids, "y": valid.y, "probability": scores}).to_parquet(
        ROOT / "results/predictions/logistic_validation.parquet", index=False
    )
    coefficient_table = coefficients(model)
    coefficient_table.round(4).to_csv(tables / "logistic_coefficients.csv", index=False)
    print("\nLARGEST COEFFICIENTS (standardized inputs; positive = more bluff-like)\n", coefficient_table.head(15).round(3).to_string(index=False))

    # 3. Pipeline check over all four feature sets. Experiment B is the formal comparison.
    rows = []
    for name, columns in FEATURE_SETS.items():
        train_set, valid_set = load_split("train", columns), load_split("validation", columns)
        fitted = fit_strict(make_model(columns, best_C, best_weight), train_set.X, train_set.y)
        set_scores = fitted.predict_proba(valid_set.X)[:, 1]
        set_low, set_high = bootstrap_interval(valid_set.y, set_scores, valid_set.groups, seed=seed)
        rows.append({"feature_set": name, "n_features": len(columns), **compute_metrics(valid_set.y, set_scores),
                     "roc_auc_low": set_low, "roc_auc_high": set_high})
    feature_sets = pd.DataFrame(rows)
    feature_sets.round(4).to_csv(tables / "logistic_feature_sets_preliminary.csv", index=False)
    print("\nFEATURE SETS (preliminary)\n", feature_sets.round(3)[["feature_set", "n_features", "roc_auc", "roc_auc_low", "roc_auc_high", "pr_auc"]].to_string(index=False))

    # 4. Does splitting by player matter? Same model settings under both splits, then the
    # hand-only validation rows split into bettors seen and unseen in training.
    rows = []
    hand_train = load_split("train", split_column="split_hand_only")
    hand_valid = load_split("validation", split_column="split_hand_only")
    hand_model = fit_strict(make_model(ALL_FEATURES, best_C, best_weight), hand_train.X, hand_train.y)
    hand_scores = hand_model.predict_proba(hand_valid.X)[:, 1]
    seen = hand_valid.groups.isin(hand_train.groups).to_numpy()
    evaluations = [
        ("player-disjoint split: all validation", valid.y, scores, valid.groups),
        ("hand-only split: all validation", hand_valid.y, hand_scores, hand_valid.groups),
        ("hand-only split: bettors seen in training", hand_valid.y[seen], hand_scores[seen], hand_valid.groups[seen]),
        ("hand-only split: bettors unseen in training", hand_valid.y[~seen], hand_scores[~seen], hand_valid.groups[~seen]),
    ]
    for name, y_true, values, groups in evaluations:
        low, high = bootstrap_interval(y_true, values, groups, seed=seed)
        rows.append({"evaluation": name, "n": len(y_true), "bluff_share": np.mean(y_true),
                     "roc_auc": roc_auc_score(y_true, values), "roc_auc_low": low, "roc_auc_high": high})
    comparison = pd.DataFrame(rows)
    comparison.round(4).to_csv(tables / "split_comparison.csv", index=False)
    print("\nSPLIT COMPARISON\n", comparison.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
