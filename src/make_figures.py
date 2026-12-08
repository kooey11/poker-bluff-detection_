"""Generate every figure from saved results. No number here is typed by hand.

Figures 1 to 8 are the project's required charts. Figures 9 and 10 add the label control and
label sensitivity. Results come from the test set unless a caption says otherwise.

Usage: python -m src.make_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.evaluate import bootstrap_interval
from src.feature_engineering import GROUP_D

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"
SCHEME = "chen_35_85"
NO_BOARD, WITH_BOARD = "3_add_betting_history", "4_add_board"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
MODEL_COLORS = {"logistic": "#2a78d6", "random_forest": "#eb6834", "neural_network": "#1baf7a"}
MODEL_NAMES = {"logistic": "Logistic regression", "random_forest": "Random Forest", "neural_network": "Neural network"}
CLASS_COLORS = {"Value": "#eda100", "Bluff": "#e87ba4"}
METRIC_COLORS = {"precision": "#6250d6", "recall": "#008300"}
SET_NAMES = {"1_bet_to_pot": "Bet-to-pot", "2_add_river_situation": "+ River situation",
             "3_add_betting_history": "+ Betting history", "4_add_board": "+ Board"}
SCHEME_NAMES = {"chen_strict_25_90": "Strict (0.25 / 0.90)", "chen_35_85": "Primary (0.35 / 0.85)",
                "chen_loose_50_80": "Loose (0.50 / 0.80)", "uniform_35_85": "Uniform range (0.35 / 0.85)"}


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
        "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titlesize": 11, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })


def save(figure, name: str) -> None:
    figure.savefig(FIGURES / f"{name}.png")
    plt.close(figure)


def load_scores() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "results/predictions/experiments_test.parquet")


def run_scores(scores: pd.DataFrame, kind: str, feature_set: str):
    rows = scores[scores["run"] == f"{kind}|{feature_set}|{SCHEME}"]
    return rows["y"].to_numpy(), rows["probability"].to_numpy()


def exact_test_metrics(scores: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Experiment A's table with AUCs recomputed from predictions.

    Saved tables hold 4 decimals, and rounding those again to 3 can be off by 0.001, so
    anything displayed at 3 decimals is computed from the full-precision predictions.
    """
    table = pd.read_csv(TABLES / "experiment_a_test.csv")
    bettors = pd.read_parquet(ROOT / "data/interim/final_river_actions.parquet", columns=["action_id", "bettor_id"])
    for index, row in table.iterrows():
        if row["feature_set"] == "none":
            continue
        rows = scores[scores["run"] == f"{row['model']}|{row['feature_set']}|{SCHEME}"].merge(bettors, on="action_id", validate="one_to_one")
        y_true, values, groups = rows["y"], rows["probability"], rows["bettor_id"]
        table.loc[index, ["roc_auc", "pr_auc"]] = [roc_auc_score(y_true, values), average_precision_score(y_true, values)]
        table.loc[index, ["roc_auc_low", "roc_auc_high"]] = bootstrap_interval(y_true, values, groups, roc_auc_score, seed=seed)
        table.loc[index, ["pr_auc_low", "pr_auc_high"]] = bootstrap_interval(y_true, values, groups, average_precision_score, seed=seed)
    return table


def model_comparison_table(table: pd.DataFrame) -> pd.DataFrame:
    """The required model comparison table, as CSV and Markdown."""
    names = {**MODEL_NAMES, "majority": "Majority class", "stratified_random": "Stratified random"}
    rows = []
    for row in table.itertuples():
        board = {"none": "-", NO_BOARD: "No", WITH_BOARD: "Yes"}[row.feature_set]
        interval = "" if pd.isna(row.roc_auc_low) else f" ({row.roc_auc_low:.3f}-{row.roc_auc_high:.3f})"
        pr_interval = "" if pd.isna(row.pr_auc_low) else f" ({row.pr_auc_low:.3f}-{row.pr_auc_high:.3f})"
        rows.append({
            "Model": names[row.model], "Board features": board, "Threshold": f"{row.threshold:.2f}",
            "Accuracy": f"{row.accuracy:.3f}", "Precision": f"{row.precision:.3f}", "Recall": f"{row.recall:.3f}",
            "F1": f"{row.f1:.3f}", "ROC-AUC (95% CI)": f"{row.roc_auc:.3f}{interval}", "PR-AUC (95% CI)": f"{row.pr_auc:.3f}{pr_interval}",
        })
    output = pd.DataFrame(rows)
    output.to_csv(TABLES / "final_model_comparison.csv", index=False)
    header = "| " + " | ".join(output.columns) + " |\n|" + "---|" * len(output.columns) + "\n"
    body = "".join("| " + " | ".join(row) + " |\n" for row in output.astype(str).values)
    (TABLES / "final_model_comparison.md").write_text(header + body)
    return output


def fig_model_comparison(table: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    majority = table[table["model"] == "majority"].iloc[0]
    for axis, metric, title, baseline in [
        (axes[0], "roc_auc", "ROC-AUC", majority["roc_auc"]), (axes[1], "pr_auc", "PR-AUC", majority["pr_auc"]),
    ]:
        for row_index, kind in enumerate(MODEL_COLORS):
            for name, offset, filled, label in [(NO_BOARD, 0.14, True, "No board features"), (WITH_BOARD, -0.14, False, "With board features")]:
                row = table[(table["model"] == kind) & (table["feature_set"] == name)].iloc[0]
                y = len(MODEL_COLORS) - 1 - row_index + offset
                axis.plot([row[f"{metric}_low"], row[f"{metric}_high"]], [y, y], color=MODEL_COLORS[kind], linewidth=2)
                axis.plot(row[metric], y, "o", markersize=8, color=MODEL_COLORS[kind],
                          markerfacecolor=MODEL_COLORS[kind] if filled else SURFACE, markeredgewidth=2)
                axis.text(row[f"{metric}_high"] + 0.006, y, f"{row[metric]:.3f}", va="center", fontsize=8.5)
        axis.axvline(baseline, color=INK, linewidth=1.2, linestyle="--")
        axis.text(baseline + 0.004, 2.45, f"Majority baseline {baseline:.3f}", fontsize=8.5)
        axis.set_title(f"{title}, test set")
        axis.set_ylim(-0.5, 2.7)
        axis.grid(axis="y", visible=False)
    axes[0].set_xlim(0.48, 0.78)
    axes[1].set_xlim(0.25, 0.55)
    axes[0].set_yticks(range(3), labels=list(MODEL_NAMES.values())[::-1])
    handles = [plt.Line2D([], [], marker="o", color=MUTED, markersize=8, linestyle="", label="No board features"),
               plt.Line2D([], [], marker="o", color=MUTED, markerfacecolor=SURFACE, markeredgewidth=2, markersize=8, linestyle="", label="With board features")]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    save(figure, "fig1_model_comparison")


def fig_confusion_matrices(frozen: dict) -> None:
    table = pd.read_csv(TABLES / "experiment_a_test.csv")
    colormap = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#1c5ba8"])
    figure, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    for row_index, (name, label) in enumerate([(NO_BOARD, "no board features"), (WITH_BOARD, "with board features")]):
        for column, kind in enumerate(MODEL_COLORS):
            row = table[(table["model"] == kind) & (table["feature_set"] == name)].iloc[0]
            counts = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=float)
            shares = counts / counts.sum(axis=1, keepdims=True)
            axis = axes[row_index, column]
            axis.imshow(shares, cmap=colormap, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    color = "white" if shares[i, j] > 0.55 else INK
                    axis.text(j, i, f"{int(counts[i, j]):,}\n{shares[i, j]:.0%} of row", ha="center", va="center", color=color, fontsize=9.5)
            axis.set_xticks([0, 1], labels=["Value", "Bluff"])
            axis.set_yticks([0, 1], labels=["Value", "Bluff"])
            axis.set_xlabel("Predicted")
            axis.set_ylabel("Actual proxy label")
            axis.grid(False)
            axis.set_title(f"{MODEL_NAMES[kind]}, {label}\nthreshold {row['threshold']:.2f}", fontsize=9.5)
    figure.tight_layout()
    save(figure, "fig2_confusion_matrices")


def fig_roc(scores: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for axis, name, title in [(axes[0], NO_BOARD, "No board features"), (axes[1], WITH_BOARD, "With board features")]:
        for kind in MODEL_COLORS:
            y_true, values = run_scores(scores, kind, name)
            fpr, tpr, _ = roc_curve(y_true, values)
            axis.plot(fpr, tpr, color=MODEL_COLORS[kind], linewidth=2, label=f"{MODEL_NAMES[kind]} ({roc_auc_score(y_true, values):.3f})")
        axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle="--", label="Chance (0.500)")
        axis.set(title=f"ROC curves, test set: {title.lower()}", xlabel="False positive rate", xlim=(0, 1), ylim=(0, 1))
        axis.legend(frameon=False, loc="lower right", fontsize=9)
    axes[0].set_ylabel("True positive rate (recall)")
    save(figure, "fig3_roc_curves")


def fig_pr(scores: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for axis, name, title in [(axes[0], NO_BOARD, "No board features"), (axes[1], WITH_BOARD, "With board features")]:
        for kind in MODEL_COLORS:
            y_true, values = run_scores(scores, kind, name)
            precision, recall, _ = precision_recall_curve(y_true, values)
            axis.plot(recall, precision, color=MODEL_COLORS[kind], linewidth=2, label=f"{MODEL_NAMES[kind]} ({average_precision_score(y_true, values):.3f})")
        axis.axhline(y_true.mean(), color=MUTED, linewidth=1.2, linestyle="--", label=f"Bluff share ({y_true.mean():.3f})")
        axis.set(title=f"Precision-recall curves, test set: {title.lower()}", xlabel="Recall", xlim=(0, 1), ylim=(0, 1))
        axis.legend(frameon=False, loc="upper right", fontsize=9)
    axes[0].set_ylabel("Precision")
    save(figure, "fig4_pr_curves")


def fig_class_distribution() -> None:
    table = pd.read_csv(TABLES / "split_distribution.csv").set_index("split").loc[["train", "validation", "test"]]
    figure, axis = plt.subplots(figsize=(7.5, 3.4))
    positions = np.arange(3)
    width = 0.36
    value = table["n_labeled"] - table["n_bluff"]
    for offset, counts, name in [(-width / 2 - 0.01, value, "Value"), (width / 2 + 0.01, table["n_bluff"], "Bluff")]:
        axis.bar(positions + offset, counts, width, color=CLASS_COLORS[name], label=name)
        for x, count, total in zip(positions + offset, counts, table["n_labeled"]):
            axis.text(x, count + 400, f"{int(count):,}\n{count / total:.1%}", ha="center", fontsize=8.5)
    axis.set_xticks(positions, labels=["Train", "Validation", "Test"])
    axis.set(title="Labeled bets by class and split", ylabel="River bets", ylim=(0, value.max() * 1.2))
    axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda number, _: f"{int(number):,}"))
    axis.grid(axis="x", visible=False)
    axis.legend(frameon=False)
    save(figure, "fig5_class_distribution")


def fig_feature_importance() -> None:
    table = pd.read_csv(TABLES / "random_forest_permutation_importance.csv").head(15).iloc[::-1]
    figure, axis = plt.subplots(figsize=(7.5, 5))
    board = table["feature"].isin(GROUP_D)
    color = MODEL_COLORS["random_forest"]
    bars = axis.barh(table["feature"], table["pr_auc_drop"], xerr=table["std"], height=0.7, color=color,
                     error_kw={"ecolor": MUTED, "linewidth": 1})
    for bar, is_board in zip(bars, board):
        if is_board:
            bar.set_facecolor(SURFACE)
            bar.set_edgecolor(color)
            bar.set_hatch("////")
    axis.set(title="Random Forest permutation importance, validation data (all features)", xlabel="Fall in PR-AUC when the feature is shuffled")
    axis.grid(axis="y", visible=False)
    axis.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color, label="Not from the board"),
                         plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=color, hatch="////", label="Board feature (includes label artifact)")],
                frameon=False, loc="lower right", fontsize=9)
    save(figure, "fig6_feature_importance")


def fig_feature_groups() -> None:
    table = pd.read_csv(TABLES / "experiment_b_test.csv")
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    names = list(SET_NAMES)
    axis.axvspan(2.5, 3.5, color=GRID, alpha=0.6, linewidth=0)
    axis.text(3, 0.565, "Gain here is\nnot evidence\nabout behavior", ha="center", fontsize=8.5, color=MUTED)
    for shift, kind in zip((-0.06, 0, 0.06), MODEL_COLORS):
        rows = table[table["model"] == kind].set_index("feature_set").loc[names]
        x = np.arange(4) + shift
        axis.errorbar(x, rows["roc_auc"], yerr=[rows["roc_auc"] - rows["roc_auc_low"], rows["roc_auc_high"] - rows["roc_auc"]],
                      color=MODEL_COLORS[kind], linewidth=2, marker="o", markersize=7, capsize=0, label=MODEL_NAMES[kind])
    axis.set_xticks(range(4), labels=list(SET_NAMES.values()))
    axis.set(title="ROC-AUC as feature groups are added, test set", ylabel="ROC-AUC (95% CI)", ylim=(0.55, 0.75), xlim=(-0.3, 3.5))
    axis.grid(axis="x", visible=False)
    axis.legend(frameon=False, loc="upper left")
    save(figure, "fig7_feature_groups")


def fig_thresholds() -> None:
    table = pd.read_csv(TABLES / "experiment_c_test.csv")
    table = table[table["feature_set"] == NO_BOARD]
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    for axis, kind in zip(axes, MODEL_COLORS):
        rows = table[table["model"] == kind]
        # With no predicted bluffs, precision is undefined. It is left out rather than drawn as 0.
        precision = rows["precision"].where(rows["tp"] + rows["fp"] > 0)
        for values, metric, name in ((precision, "precision", "Precision"), (rows["recall"], "recall", "Recall")):
            axis.plot(rows["threshold"], values, color=METRIC_COLORS[metric], linewidth=2, marker="o", markersize=7, label=name)
        chosen = rows.loc[rows["chosen"], "threshold"].iloc[0]
        axis.axvline(chosen, color=INK, linewidth=1.2, linestyle="--")
        axis.text(chosen + 0.006, 1.03, f"Chosen {chosen:.2f}", fontsize=8.5)
        axis.set(title=MODEL_NAMES[kind], xlabel="Classification threshold", ylim=(0, 1.1))
    axes[0].set_ylabel("Test set value")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.15))
    figure.suptitle("Precision and recall by threshold, no board features", x=0.07, ha="left", fontsize=11, y=1.03)
    save(figure, "fig8_thresholds")


def fig_label_control() -> None:
    table = pd.read_csv(TABLES / "label_control.csv")
    groups = {"bet_to_pot": "Bet-to-pot", "river_situation_only": "River situation", "betting_history_only": "Betting history",
              "board_only": "Board only", "bet_situation_history": "Bet + situation + history", "all_features": "All features"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for axis, kind in zip(axes, ("logistic", "random_forest")):
        for index, (key, _) in enumerate(reversed(list(groups.items()))):
            rows = table[(table["features"] == key) & (table["model"] == kind)].set_index("labels")
            real, control = rows.loc["real labels"], rows.loc["random hole cards"]
            axis.plot([control["validation_auc"], real["validation_auc"]], [index, index], color=GRID, linewidth=2, zorder=1)
            axis.plot([real["auc_ci_low"], real["auc_ci_high"]], [index, index], color=METRIC_COLORS["precision"], linewidth=2)
            axis.plot([control["auc_ci_low"], control["auc_ci_high"]], [index, index], color=METRIC_COLORS["recall"], linewidth=2)
            axis.plot(real["validation_auc"], index, "o", color=METRIC_COLORS["precision"], markersize=8, label="Real labels" if index == 0 else None)
            axis.plot(control["validation_auc"], index, "s", color=METRIC_COLORS["recall"], markersize=8, label="Random hole cards" if index == 0 else None)
        axis.axvline(0.5, color=INK, linewidth=1.2, linestyle="--")
        axis.set(title=f"{MODEL_NAMES[kind]}: label control, validation data", xlabel="ROC-AUC (95% CI)", xlim=(0.47, 0.75))
        axis.grid(axis="y", visible=False)
    axes[0].set_yticks(range(6), labels=list(groups.values())[::-1])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    save(figure, "fig9_label_control")


def fig_label_sensitivity(primary_model: str, scores: pd.DataFrame) -> None:
    table = pd.read_csv(TABLES / "experiment_d_test.csv")
    table = table[table["model"] == primary_model]
    figure, axis = plt.subplots(figsize=(7.5, 3))
    color = MODEL_COLORS[primary_model]
    for index, scheme in enumerate(reversed(list(SCHEME_NAMES))):
        for name, offset, filled in [(NO_BOARD, 0.14, True), (WITH_BOARD, -0.14, False)]:
            row = table[(table["label_scheme"] == scheme) & (table["feature_set"] == name)].iloc[0]
            y = index + offset
            axis.plot([row["roc_auc_low"], row["roc_auc_high"]], [y, y], color=color, linewidth=2)
            axis.plot(row["roc_auc"], y, "o", markersize=8, color=color, markerfacecolor=color if filled else SURFACE, markeredgewidth=2)
            rows = scores[scores["run"] == f"{primary_model}|{name}|{scheme}"]
            axis.text(row["roc_auc_high"] + 0.002, y, f"{roc_auc_score(rows['y'], rows['probability']):.3f}", va="center", fontsize=8.5)
    axis.set_yticks(range(4), labels=list(SCHEME_NAMES.values())[::-1])
    axis.set(title=f"{MODEL_NAMES[primary_model]} under alternative labels, test set", xlabel="ROC-AUC (95% CI)", xlim=(0.65, 0.78))
    axis.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", color=color, markersize=8, linestyle="", label="No board features"),
               plt.Line2D([], [], marker="o", color=color, markerfacecolor=SURFACE, markeredgewidth=2, markersize=8, linestyle="", label="With board features")]
    figure.legend(handles=handles, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.2), fontsize=9)
    save(figure, "fig10_label_sensitivity")


def exact_label_sensitivity(primary_model: str, scores: pd.DataFrame) -> pd.DataFrame:
    """Primary model's ROC-AUC and PR-AUC under each label scheme, from full-precision predictions."""
    rows = []
    for scheme, display in SCHEME_NAMES.items():
        row = {"labels": display}
        for name, suffix in ((NO_BOARD, "no_board"), (WITH_BOARD, "with_board")):
            part = scores[scores["run"] == f"{primary_model}|{name}|{scheme}"]
            row.update({"n": len(part), "bluff_share": round(part["y"].mean(), 3),
                        f"roc_auc_{suffix}": round(roc_auc_score(part["y"], part["probability"]), 3),
                        f"pr_auc_{suffix}": round(average_precision_score(part["y"], part["probability"]), 3)})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "final_label_sensitivity.csv", index=False)
    return table


def main() -> None:
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / "results/frozen_choices.json").read_text())
    scores = load_scores()
    exact = exact_test_metrics(scores)
    print(model_comparison_table(exact).to_string(index=False))
    fig_model_comparison(exact)
    fig_confusion_matrices(frozen)
    fig_roc(scores)
    fig_pr(scores)
    fig_class_distribution()
    fig_feature_importance()
    fig_feature_groups()
    fig_thresholds()
    fig_label_control()
    fig_label_sensitivity(frozen["primary_model"], scores)
    print(exact_label_sensitivity(frozen["primary_model"], scores).to_string(index=False))
    print(f"Wrote {len(list(FIGURES.glob('*.png')))} figures to {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
