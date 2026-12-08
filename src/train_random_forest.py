"""Random Forest: small search and permutation importance, on validation data.

Selection rule, fixed before results were seen: highest validation PR-AUC, as for logistic
regression. The threshold stays at 0.5 here; choosing one is Experiment C.

Permutation importance shuffles one input on held-out validation data and measures how much
PR-AUC falls. It understates correlated features, because a model can lean on a correlated
partner when one is shuffled. So we also shuffle whole feature groups together.

Usage: python -m src.train_random_forest
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.evaluate import bootstrap_interval, compute_metrics
from src.feature_engineering import ALL_FEATURES, GROUP_A, GROUP_B, GROUP_C, GROUP_D, build_preprocessor
from src.load_data import load_split

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = (6, 10, 16, 24)
MIN_LEAVES = (2, 5, 20, 50)
CLASS_WEIGHTS = (None, "balanced_subsample")
SEARCH_TREES = 300
TREE_COUNTS = (100, 300, 600)
FEATURE_GROUPS = {"A_bet_size": GROUP_A, "B_river_situation": GROUP_B, "C_betting_history": GROUP_C, "D_board": GROUP_D}


def make_forest(features: list[str], n_estimators: int, max_depth: int, min_samples_leaf: int, class_weight, seed: int) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(features, scale=False)),  # trees do not need scaling
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            class_weight=class_weight, n_jobs=-1, random_state=seed,
        )),
    ])


def group_permutation_importance(model, X: pd.DataFrame, y, groups: dict, seed: int, repeats: int = 10) -> pd.DataFrame:
    """Fall in PR-AUC when all of a group's columns are shuffled together, by row."""
    rng = np.random.default_rng(seed)
    baseline = average_precision_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for name, columns in groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            for column in columns:  # same order for the whole group, keeping each column's type
                shuffled[column] = X[column].to_numpy()[order]
            drops.append(baseline - average_precision_score(y, model.predict_proba(shuffled)[:, 1]))
        rows.append({"group": name, "pr_auc_drop": np.mean(drops), "std": np.std(drops)})
    return pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False).reset_index(drop=True)


def main() -> None:
    seed = yaml.safe_load((ROOT / "config.yaml").read_text())["seed"]
    tables = ROOT / "results/tables"
    train, valid = load_split("train"), load_split("validation")

    rows = []
    for class_weight in CLASS_WEIGHTS:
        for depth in DEPTHS:
            for leaf in MIN_LEAVES:
                model = make_forest(ALL_FEATURES, SEARCH_TREES, depth, leaf, class_weight, seed).fit(train.X, train.y)
                metrics = compute_metrics(valid.y, model.predict_proba(valid.X)[:, 1])
                rows.append({"n_estimators": SEARCH_TREES, "max_depth": depth, "min_samples_leaf": leaf,
                             "class_weight": class_weight or "none", **metrics})
    search = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    print("SEARCH (top 8 of 32)\n", search.round(4)[["max_depth", "min_samples_leaf", "class_weight", "pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1"]].head(8).to_string(index=False))
    best = search.iloc[0]
    depth, leaf = int(best["max_depth"]), int(best["min_samples_leaf"])
    weight = None if best["class_weight"] == "none" else best["class_weight"]

    # Tree count usually matters little, so it is checked only at the chosen settings.
    tree_rows = []
    for trees in TREE_COUNTS:
        model = make_forest(ALL_FEATURES, trees, depth, leaf, weight, seed).fit(train.X, train.y)
        tree_rows.append({"n_estimators": trees, "max_depth": depth, "min_samples_leaf": leaf,
                          "class_weight": weight or "none",
                          **compute_metrics(valid.y, model.predict_proba(valid.X)[:, 1])})
    tree_table = pd.DataFrame(tree_rows)
    print("\nTREE COUNT\n", tree_table.round(4)[["n_estimators", "pr_auc", "roc_auc"]].to_string(index=False))
    pd.concat([search, tree_table], ignore_index=True).round(4).to_csv(tables / "random_forest_search.csv", index=False)
    trees = int(tree_table.sort_values("pr_auc", ascending=False).iloc[0]["n_estimators"])

    model = make_forest(ALL_FEATURES, trees, depth, leaf, weight, seed).fit(train.X, train.y)
    scores = model.predict_proba(valid.X)[:, 1]
    low, high = bootstrap_interval(valid.y, scores, valid.groups, seed=seed)
    print(f"\nCHOSEN trees={trees} depth={depth} leaf={leaf} class_weight={weight}; ROC-AUC {roc_auc_score(valid.y, scores):.3f} (95% CI {low:.3f}-{high:.3f})")
    joblib.dump(model, ROOT / "models/random_forest.joblib")
    pd.DataFrame({"action_id": valid.action_ids, "y": valid.y, "probability": scores}).to_parquet(
        ROOT / "results/predictions/random_forest_validation.parquet", index=False
    )

    # Importance on held-out validation data.
    result = permutation_importance(
        model, valid.X, valid.y, scoring="average_precision", n_repeats=10, random_state=seed, n_jobs=1
    )
    importance = pd.DataFrame({
        "feature": ALL_FEATURES, "pr_auc_drop": result.importances_mean, "std": result.importances_std,
    }).sort_values("pr_auc_drop", ascending=False)
    importance.round(5).to_csv(tables / "random_forest_permutation_importance.csv", index=False)
    print("\nPERMUTATION IMPORTANCE (top 12)\n", importance.head(12).round(4).to_string(index=False))
    groups = group_permutation_importance(model, valid.X, valid.y, FEATURE_GROUPS, seed)
    groups.round(5).to_csv(tables / "random_forest_group_importance.csv", index=False)
    print("\nGROUP IMPORTANCE\n", groups.round(4).to_string(index=False))

    # A forest could learn player habits through feature combinations, so test seen vs unseen bettors.
    hand_train = load_split("train", split_column="split_hand_only")
    hand_valid = load_split("validation", split_column="split_hand_only")
    hand_model = make_forest(ALL_FEATURES, trees, depth, leaf, weight, seed).fit(hand_train.X, hand_train.y)
    hand_scores = hand_model.predict_proba(hand_valid.X)[:, 1]
    seen = hand_valid.groups.isin(hand_train.groups).to_numpy()
    rows = []
    for name, y_true, values, bettors in [
        ("player-disjoint split: all validation", valid.y, scores, valid.groups),
        ("hand-only split: all validation", hand_valid.y, hand_scores, hand_valid.groups),
        ("hand-only split: bettors seen in training", hand_valid.y[seen], hand_scores[seen], hand_valid.groups[seen]),
        ("hand-only split: bettors unseen in training", hand_valid.y[~seen], hand_scores[~seen], hand_valid.groups[~seen]),
    ]:
        low, high = bootstrap_interval(y_true, values, bettors, seed=seed)
        rows.append({"evaluation": name, "n": len(y_true), "roc_auc": roc_auc_score(y_true, values), "roc_auc_low": low, "roc_auc_high": high})
    comparison = pd.DataFrame(rows)
    comparison.round(4).to_csv(tables / "split_comparison_random_forest.csv", index=False)
    print("\nSPLIT COMPARISON\n", comparison.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
