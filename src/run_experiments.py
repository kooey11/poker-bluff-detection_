"""Run Experiments A to D, freeze every choice, then evaluate the test set once.

Stages:
    python -m src.run_experiments --stage validation
    python -m src.run_experiments --stage test

The validation stage runs every experiment on validation data and writes
results/frozen_choices.json. Rules fixed before any result was seen:
* Threshold: highest validation F1 among config thresholds, separately for each run.
* Primary model: highest validation PR-AUC among models without board features.

The test stage cannot change a choice, and has three guards:
1. It refuses to run without the frozen file, or if config or model code has changed.
2. It retrains every model and confirms validation predictions match before reading test rows.
3. It records that the test set was opened, and refuses to run again unless --allow-rerun is
   given. That flag exists only to reproduce results, never to try something new.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluate import bootstrap_interval, compute_metrics, paired_difference
from src.feature_engineering import ALL_FEATURES, FEATURE_SETS, build_preprocessor
from src.load_data import SplitData, load_pluribus, load_split
from src.train_logistic import fit_strict, make_model
from src.train_neural_network import NetConfig, predict_probability, train_network
from src.train_random_forest import make_forest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
PREDICTIONS = ROOT / "results/predictions"
FROZEN_PATH = ROOT / "results/frozen_choices.json"
OPENED_PATH = ROOT / "results/test_set_opened.json"
KINDS = ("logistic", "random_forest", "neural_network")
FROZEN_FILES = (
    "config.yaml", "src/run_experiments.py", "src/feature_engineering.py", "src/load_data.py",
    "src/train_logistic.py", "src/train_random_forest.py", "src/train_neural_network.py", "src/evaluate.py",
)
MATCH_TOLERANCE = 1e-5


def run_id(kind: str, feature_set: str, scheme: str) -> str:
    return f"{kind}|{feature_set}|{scheme}"


def choose_threshold(y_true, scores, thresholds) -> float:
    """Highest F1 among the candidates. On a tie, the lowest threshold wins."""
    results = [(compute_metrics(y_true, scores, threshold)["f1"], -threshold) for threshold in thresholds]
    return -max(results)[1]


def choose_primary(table: pd.DataFrame, feature_set: str) -> str:
    """Highest validation PR-AUC within one feature set."""
    candidates = table[table["feature_set"] == feature_set]
    return candidates.sort_values("pr_auc", ascending=False).iloc[0]["model"]


def plan_runs(cfg: dict) -> list[tuple[str, str, str]]:
    """Every (model, feature set, label scheme) trained in Experiments A, B and D."""
    primary = cfg["labels"]["primary"]
    runs = [(kind, name, primary) for kind in KINDS for name in FEATURE_SETS]
    for scheme in cfg["labels"]["schemes"]:
        if scheme != primary:
            for name in cfg["experiments"]["label_sensitivity_feature_sets"]:
                runs.extend((kind, name, scheme) for kind in KINDS)
    return runs


def fit_scorer(kind: str, features: list[str], train: SplitData, valid: SplitData, cfg: dict):
    """Train one model on training data and return a function that scores new rows."""
    seed, settings = cfg["seed"], cfg["models"][kind]
    X_train, y_train = train.X[features], train.y
    if kind == "logistic":
        model = fit_strict(make_model(features, settings["C"], settings["class_weight"]), X_train, y_train)
        return lambda X: model.predict_proba(X[features])[:, 1]
    if kind == "random_forest":
        model = make_forest(features, seed=seed, **settings).fit(X_train, y_train)
        return lambda X: model.predict_proba(X[features])[:, 1]
    preprocessor = build_preprocessor(features).fit(X_train)
    network, _ = train_network(
        preprocessor.transform(X_train), y_train, preprocessor.transform(valid.X[features]), valid.y,
        NetConfig(**settings), seed,
    )
    return lambda X: predict_probability(network, preprocessor.transform(X[features]))


def score_row(y_true, scores, groups, threshold: float, seed: int) -> dict:
    """All metrics plus intervals that resample whole bettors."""
    metrics = compute_metrics(y_true, scores, threshold)
    roc_low, roc_high = bootstrap_interval(y_true, scores, groups, roc_auc_score, seed=seed)
    pr_low, pr_high = bootstrap_interval(y_true, scores, groups, average_precision_score, seed=seed)
    return {**metrics, "roc_auc_low": roc_low, "roc_auc_high": roc_high, "pr_auc_low": pr_low, "pr_auc_high": pr_high}


def baseline_rows(train: SplitData, evaluated: SplitData, seed: int) -> list[dict]:
    rows = []
    for name, strategy in (("majority", "prior"), ("stratified_random", "stratified")):
        model = DummyClassifier(strategy=strategy, random_state=seed).fit(train.X[["bet_to_pot"]], train.y)
        scores = model.predict_proba(evaluated.X[["bet_to_pot"]])[:, 1]
        rows.append({"model": name, "feature_set": "none", **compute_metrics(evaluated.y, scores)})
    return rows


class DataCache:
    """Load each label scheme and split once."""

    def __init__(self, cfg: dict, allow_test: bool = False):
        self.cfg, self.allow_test, self.store = cfg, allow_test, {}

    def get(self, split: str, scheme: str) -> SplitData:
        key = (split, scheme)
        if key not in self.store:
            column = "y" if scheme == self.cfg["labels"]["primary"] else f"y_{scheme}"
            self.store[key] = load_split(split, ALL_FEATURES, column, allow_test=self.allow_test and split == "test")
        return self.store[key]


def experiment_tables(scores: dict, data: DataCache, thresholds: dict, cfg: dict, split: str) -> dict[str, pd.DataFrame]:
    """Build tables A, B, C and D from scores on one split. Works the same for validation and test."""
    seed, primary = cfg["seed"], cfg["labels"]["primary"]
    evaluated = data.get(split, primary)

    def row_for(kind, name, scheme):
        target = data.get(split, scheme)
        values = scores[run_id(kind, name, scheme)]
        row = score_row(target.y, values, target.groups, thresholds[run_id(kind, name, scheme)], seed)
        return {"model": kind, "feature_set": name, "label_scheme": scheme, "n": len(target.y), "bluff_share": target.y.mean(), **row}

    # B: four growing feature sets, plus the gain from each step on the same rows.
    b_rows, gain_rows = [], []
    names = list(FEATURE_SETS)
    for kind in KINDS:
        for position, name in enumerate(names):
            b_rows.append(row_for(kind, name, primary))
            if position:
                current = scores[run_id(kind, name, primary)]
                previous = scores[run_id(kind, names[position - 1], primary)]
                for metric_name, metric in (("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)):
                    gain = paired_difference(evaluated.y, current, previous, evaluated.groups, metric, seed=seed)
                    gain_rows.append({"model": kind, "step": f"{names[position - 1]} -> {name}", "metric": metric_name, **gain})
    table_b = pd.DataFrame(b_rows)

    # A: every model on the same rows, with and without board features, against logistic regression.
    a_rows = baseline_rows(data.get("train", primary), evaluated, seed)
    for name in (cfg["experiments"]["primary_feature_set"], "4_add_board"):
        for kind in KINDS:
            row = table_b[(table_b["model"] == kind) & (table_b["feature_set"] == name)].iloc[0].to_dict()
            if kind != "logistic":
                reference = scores[run_id("logistic", name, primary)]
                current = scores[run_id(kind, name, primary)]
                for metric_name, metric in (("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)):
                    gain = paired_difference(evaluated.y, current, reference, evaluated.groups, metric, seed=seed)
                    row[f"{metric_name}_minus_logistic"] = gain["difference"]
                    row[f"{metric_name}_minus_logistic_low"] = gain["low"]
                    row[f"{metric_name}_minus_logistic_high"] = gain["high"]
            a_rows.append(row)

    # C: precision and recall at each threshold. `chosen` marks the threshold fixed on validation.
    c_rows = []
    for kind in KINDS:
        for name in (cfg["experiments"]["primary_feature_set"], "4_add_board"):
            key = run_id(kind, name, primary)
            for threshold in cfg["experiments"]["thresholds"]:
                metrics = compute_metrics(evaluated.y, scores[key], threshold)
                c_rows.append({"model": kind, "feature_set": name, **metrics, "chosen": threshold == thresholds[key]})

    # D: the same models and settings under alternative label definitions.
    d_rows = []
    for scheme in cfg["labels"]["schemes"]:
        for name in cfg["experiments"]["label_sensitivity_feature_sets"]:
            d_rows.extend(row_for(kind, name, scheme) for kind in KINDS)

    return {"a": pd.DataFrame(a_rows), "b": table_b, "b_gains": pd.DataFrame(gain_rows), "c": pd.DataFrame(c_rows), "d": pd.DataFrame(d_rows)}


def save_tables(tables: dict[str, pd.DataFrame], split: str) -> None:
    for name, table in tables.items():
        table.round(4).to_csv(TABLES / f"experiment_{name}_{split}.csv", index=False)


def save_predictions(scores: dict, data: DataCache, split: str, cfg: dict) -> None:
    frames = []
    for key, values in scores.items():
        scheme = key.split("|")[2]
        target = data.get(split, scheme)
        frames.append(pd.DataFrame({"run": key, "action_id": target.action_ids, "y": target.y, "probability": values}))
    pd.concat(frames, ignore_index=True).to_parquet(PREDICTIONS / f"experiments_{split}.parquet", index=False)


def file_hashes() -> dict[str, str]:
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FROZEN_FILES}


def stage_validation(cfg: dict) -> None:
    data = DataCache(cfg)
    primary = cfg["labels"]["primary"]
    scores, thresholds = {}, {}
    runs = plan_runs(cfg)
    for index, (kind, name, scheme) in enumerate(runs, 1):
        train, valid = data.get("train", scheme), data.get("validation", scheme)
        scorer = fit_scorer(kind, FEATURE_SETS[name], train, valid, cfg)
        key = run_id(kind, name, scheme)
        scores[key] = scorer(valid.X)
        thresholds[key] = choose_threshold(valid.y, scores[key], cfg["experiments"]["thresholds"])
        print(f"[{index}/{len(runs)}] {key}", flush=True)
    tables = experiment_tables(scores, data, thresholds, cfg, "validation")
    save_tables(tables, "validation")
    save_predictions(scores, data, "validation", cfg)
    primary_set = cfg["experiments"]["primary_feature_set"]
    primary_model = choose_primary(tables["b"], primary_set)
    frozen = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "primary_model": primary_model,
        "primary_feature_set": primary_set,
        "comparison_feature_set": "4_add_board",
        "primary_label_scheme": primary,
        "thresholds": thresholds,
        "file_hashes": file_hashes(),
    }
    FROZEN_PATH.write_text(json.dumps(frozen, indent=2))
    print(f"\nPrimary model: {primary_model} on {primary_set}")
    print(f"Wrote {FROZEN_PATH.relative_to(ROOT)}. Results are in results/tables/experiment_*_validation.csv")


def check_guards(allow_rerun: bool) -> dict:
    """Stop before any test row is read if the test stage is not allowed to run."""
    if not FROZEN_PATH.exists():
        raise PermissionError("Run the validation stage first. There are no frozen choices yet.")
    frozen = json.loads(FROZEN_PATH.read_text())
    changed = [name for name, value in file_hashes().items() if frozen["file_hashes"][name] != value]
    if changed:
        raise PermissionError(f"Files changed after freezing: {changed}. Re-run the validation stage.")
    if OPENED_PATH.exists() and not allow_rerun:
        raise PermissionError(f"The test set was already opened: {OPENED_PATH.read_text()}")
    return frozen


def pluribus_tables(scorers: dict, frozen: dict, cfg: dict) -> pd.DataFrame:
    """Score frozen models on Pluribus, which also reveals bets that never reached showdown."""
    seed = cfg["seed"]
    data, analysis = load_pluribus()
    reached = analysis["post__bettor_reached_showdown"].to_numpy()
    human = (analysis["bettor_id"] != "Pluribus").to_numpy()
    subsets = {
        "all labeled bets": np.ones(len(data.y), dtype=bool),
        "reached showdown": reached,
        "no showdown": ~reached,
        "human bettors, reached showdown": human & reached,
        "human bettors, no showdown": human & ~reached,
        "Pluribus bot": ~human,
    }
    rows = []
    for key, scorer in scorers.items():
        kind, name, _ = key.split("|")
        values = scorer(data.X)
        for subset_name, mask in subsets.items():
            metrics = compute_metrics(data.y[mask], values[mask], frozen["thresholds"][key])
            low, high = bootstrap_interval(data.y[mask], values[mask], data.groups[mask], seed=seed)
            rows.append({"model": kind, "feature_set": name, "subset": subset_name, "n": int(mask.sum()),
                         "bluff_share": data.y[mask].mean(), "mean_predicted": values[mask].mean(),
                         **metrics, "roc_auc_low": low, "roc_auc_high": high})
    return pd.DataFrame(rows)


def stage_test(cfg: dict, allow_rerun: bool) -> None:
    frozen = check_guards(allow_rerun)
    primary = cfg["labels"]["primary"]
    data = DataCache(cfg, allow_test=True)
    saved = pd.read_parquet(PREDICTIONS / "experiments_validation.parquet")
    saved_scores = {key: group["probability"].to_numpy() for key, group in saved.groupby("run", sort=False)}
    scores, scorers = {}, {}
    runs = plan_runs(cfg)

    # Guard 2: retrain everything and confirm validation predictions match, before touching test rows.
    fitted = {}
    for index, (kind, name, scheme) in enumerate(runs, 1):
        key = run_id(kind, name, scheme)
        train, valid = data.get("train", scheme), data.get("validation", scheme)
        scorer = fit_scorer(kind, FEATURE_SETS[name], train, valid, cfg)
        difference = np.abs(scorer(valid.X) - saved_scores[key]).max()
        if difference > MATCH_TOLERANCE:
            raise RuntimeError(f"{key} no longer matches its frozen validation predictions (max difference {difference})")
        fitted[key] = scorer
        print(f"[{index}/{len(runs)}] verified {key}", flush=True)

    # Guard 3: record the opening before reading any test row.
    if not OPENED_PATH.exists():
        OPENED_PATH.write_text(json.dumps({"opened_at": datetime.now(timezone.utc).isoformat()}))
    for key, scorer in fitted.items():
        scheme = key.split("|")[2]
        scores[key] = scorer(data.get("test", scheme).X)

    tables = experiment_tables(scores, data, frozen["thresholds"], cfg, "test")
    save_tables(tables, "test")
    save_predictions(scores, data, "test", cfg)

    # By site, on the test set, for the primary model with and without board features.
    actions = pd.read_parquet(ROOT / "data/interim/final_river_actions.parquet", columns=["action_id", "source"])
    evaluated = data.get("test", primary)
    sources = evaluated.action_ids.to_frame().merge(actions, on="action_id", validate="one_to_one")["source"].to_numpy()
    site_rows = []
    for name in (frozen["primary_feature_set"], frozen["comparison_feature_set"]):
        key = run_id(frozen["primary_model"], name, primary)
        for site in sorted(set(sources)):
            mask = sources == site
            low, high = bootstrap_interval(evaluated.y[mask], scores[key][mask], evaluated.groups[mask], seed=cfg["seed"])
            site_rows.append({"model": frozen["primary_model"], "feature_set": name, "site": site, "n": int(mask.sum()),
                              "bluff_share": evaluated.y[mask].mean(),
                              "roc_auc": roc_auc_score(evaluated.y[mask], scores[key][mask]), "roc_auc_low": low, "roc_auc_high": high})
    pd.DataFrame(site_rows).round(4).to_csv(TABLES / "test_by_site.csv", index=False)

    # External check on Pluribus, using the primary scheme's models for both feature sets.
    chosen = {
        run_id(kind, name, primary): fitted[run_id(kind, name, primary)]
        for kind in KINDS for name in (frozen["primary_feature_set"], frozen["comparison_feature_set"])
    }
    pluribus_tables(chosen, frozen, cfg).round(4).to_csv(TABLES / "pluribus_external.csv", index=False)
    print("Test evaluation complete. Results are in results/tables/experiment_*_test.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["validation", "test"], required=True)
    parser.add_argument("--allow-rerun", action="store_true", help="Reproduce test results only. Never use this to try a change.")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    torch.set_num_threads(4)
    if args.stage == "validation":
        stage_validation(cfg)
    else:
        stage_test(cfg, args.allow_rerun)


if __name__ == "__main__":
    main()
