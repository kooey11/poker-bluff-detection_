"""Check the dataset before training and write the data quality report.

Hard failures stop the pipeline because results would be untrustworthy. Softer issues
are counted in the report for a person to review.

Usage: python -m src.data_validation --sample final
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from src.feature_engineering import ALL_FEATURES, CATEGORICAL, assert_no_leakage

ROOT = Path(__file__).resolve().parents[1]
CARD_RE = r"([2-9TJQKA][cdhs])"
CRITICAL = ["action_id", "hand_id", "bettor_id", "flop", "turn", "river", "pot_before", "chips_added", "big_blind"]
# A single observable feature this predictive would suggest leakage or a label artifact.
SUSPICIOUS_AUC = 0.95
# Counted in the report without stopping the pipeline. Chip conservation has its own limit below.
REPORT_ONLY = {"chips_not_conserved", "hands_without_hand_number"}


def check_actions(actions: pd.DataFrame) -> dict:
    """Return a count of problems for each check on parsed river actions."""
    hands = actions.drop_duplicates("hand_id")
    numbered = hands[hands["hand_number"] != ""]
    results = {
        "duplicate_action_ids": int(actions["action_id"].duplicated().sum()),
        # Pluribus numbers restart in each session folder, so this applies to HandHQ only.
        "duplicate_site_hand_numbers": int(
            numbered[numbered["source"] != "pluribus"].duplicated(["source", "hand_number"]).sum()
        ),
        # Reported only. Our hand IDs come from file paths, so these hands stay usable.
        "hands_without_hand_number": int((hands["hand_number"] == "").sum()),
        # The same hand stored twice, under any ID.
        "duplicate_hand_contents": int(
            hands.duplicated(["source", "flop", "turn", "river", "action_sequence", "player_ids"]).sum()
        ),
        "missing_critical_values": int(actions[CRITICAL].isna().any(axis=1).sum()),
        "invalid_flop_strings": int((~actions["flop"].str.fullmatch(CARD_RE + "{3}")).sum()),
        "invalid_turn_strings": int((~actions["turn"].str.fullmatch(CARD_RE)).sum()),
        "invalid_river_strings": int((~actions["river"].str.fullmatch(CARD_RE)).sum()),
        "invalid_hole_card_strings": int(
            (~actions["label__hole_cards"].dropna().str.fullmatch(CARD_RE + "{2}")).sum()
        ),
        "non_positive_pots": int((actions["pot_before"] <= 0).sum()),
        "non_positive_bets": int((actions["chips_added"] <= 0).sum()),
        "bets_above_stack": int((actions["chips_added"] > actions["stack_before"].astype(float) + 1e-6).sum()),
        "chips_not_conserved": int((actions["check_chips_conserved"] == False).sum()),  # noqa: E712
    }
    results["cards_repeated_within_hand"] = int(sum(
        _repeats_card(*values)
        for values in zip(actions["flop"], actions["turn"], actions["river"], actions["label__hole_cards"])
    ))
    return results


def _repeats_card(flop: str, turn: str, river: str, hole) -> bool:
    # A missing hole-card value arrives from pandas as NaN or None, not as a string.
    text = flop + turn + river + (hole if isinstance(hole, str) else "")
    cards = re.findall(CARD_RE, text)
    return len(cards) != len(set(cards))


def check_feature_matrix(features: pd.DataFrame) -> list[str]:
    """Return the names of constant features. Raises if the columns are not approved."""
    model_columns = features.columns.drop("action_id")
    assert_no_leakage(model_columns)
    return [name for name in model_columns if features[name].nunique(dropna=True) <= 1]


def single_feature_auc(features: pd.DataFrame, target: pd.Series) -> pd.Series:
    """Rank-based AUC of each numeric feature on its own, folded to be at least 0.5."""
    results = {}
    positives, negatives = (target == 1).sum(), (target == 0).sum()
    for name in features.columns:
        if name in CATEGORICAL or name == "action_id":
            continue
        filled = features[name].fillna(features[name].median())
        rank_sum = filled.rank()[target == 1].sum()
        auc = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
        results[name] = max(auc, 1 - auc)
    return pd.Series(results).sort_values(ascending=False)


def build_report(sample: str, actions, labels, features, funnel, excluded_hands) -> str:
    hard = check_actions(actions)
    failed = {name: count for name, count in hard.items() if count and name not in REPORT_ONLY}
    if failed:
        raise AssertionError(f"Data validation failed: {failed}")
    conserved_failures = hard["chips_not_conserved"]
    if conserved_failures > 0.005 * len(actions):
        raise AssertionError(f"Too many chip-conservation failures: {conserved_failures}")

    constant = check_feature_matrix(features)
    merged = labels[["action_id", "y"]].merge(features, on="action_id", validate="one_to_one")
    has_label = merged["y"].notna()
    # Checked on the training split only, so that this report does not look at test labels.
    splits_path = ROOT / "data" / "processed" / f"{sample}_splits.parquet"
    auc_scope = "all labeled rows; no splits exist for this sample"
    if splits_path.exists():
        auc_scope = "training split only"
        splits = pd.read_parquet(splits_path)
        train_ids = set(splits.loc[splits["split"] == "train", "action_id"])
        has_label &= merged["action_id"].isin(train_ids)
    auc = single_feature_auc(merged.loc[has_label, ALL_FEATURES], merged.loc[has_label, "y"])
    suspicious = auc[auc >= SUSPICIOUS_AUC]

    counts = funnel.groupby("stage")["count"].sum()
    y = labels["y"]
    reasons = labels["label__exclusion_reason"].value_counts()
    has_cards = int(labels["label__hole_cards"].notna().sum())
    missing = features[ALL_FEATURES].isna().mean().round(4)

    lines = [
        f"# Data Quality Report: `{sample}` sample",
        "",
        "Generated by `src/data_validation.py`. Do not edit by hand.",
        "",
        "## Funnel",
        "",
        "| Stage | Count |",
        "|---|---:|",
        f"| Original hands | {counts.get('01_hands_total', 0):,} |",
        f"| Hands reaching the river | {counts.get('02_hands_reaching_river', 0):,} |",
        f"| Hands with a river bet or raise | {counts.get('03_hands_with_river_bet', 0):,} |",
        f"| Eligible river actions (parsed) | {len(actions):,} |",
        f"| Actions with revealed hole cards | {has_cards:,} |",
        f"| Excluded as ambiguous | {int(reasons.get('ambiguous_hand_strength', 0)):,} |",
        f"| Actions successfully labeled | {int(y.notna().sum()):,} |",
        f"| **Bluff** | **{int((y == 1).sum()):,}** ({y.mean():.1%} of labeled) |",
        f"| **Value** | **{int((y == 0).sum()):,}** ({1 - y.mean():.1%} of labeled) |",
        "",
        *(
            ["Every hand in this sample reveals all cards, so bets that won uncontested are included.",
             "This class balance still depends on our thresholds, and it covers one small format."]
            if sample == "pluribus" else
            ["This class balance depends on reaching showdown and on our thresholds. It is not",
             "an estimate of how often players bluff."]
        ),
        "",
        "## Why actions were excluded",
        "",
        "| Reason | Actions |",
        "|---|---:|",
        *[f"| `{name}` | {count:,} |" for name, count in reasons.items()],
        *[f"| `{row.reason}` (whole hand, before labeling) | {row.n_river_actions:,} |"
          for row in excluded_hands.groupby("reason", as_index=False)["n_river_actions"].sum().itertuples()],
        "",
        "Per-action reasons are in `data/interim/" + sample + "_excluded_actions.csv`.",
        "",
        "## Automated checks",
        "",
        "| Check | Problems |",
        "|---|---:|",
        *[f"| {name.replace('_', ' ')} | {count:,} |" for name, count in hard.items()],
        f"| constant features | {len(constant)}{': ' + ', '.join(constant) if constant else ''} |",
        f"| forbidden columns in feature matrix | 0 (enforced by assertion) |",
        f"| features with single-feature AUC >= {SUSPICIOUS_AUC} | {len(suspicious)} |",
        "",
        f"## Strongest single features ({auc_scope})",
        "",
        "AUC is folded to be at least 0.5, so it shows strength but not direction.",
        "",
        "| Feature | AUC |",
        "|---|---:|",
        *[f"| `{name}` | {value:.3f} |" for name, value in auc.head(10).items()],
        "",
        "## Missingness by feature",
        "",
        "| Feature | Share missing | Meaning |",
        "|---|---:|---|",
    ]
    for name, share in missing[missing > 0].items():
        lines.append(f"| `{name}` | {share:.1%} | Nobody bet on that street |")
    lines.append(f"\nThe other {int((missing == 0).sum())} features have no missing values.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=["pilot", "final", "pluribus"], default="final")
    args = parser.parse_args()
    interim = ROOT / "data" / "interim"
    actions = pd.read_parquet(interim / f"{args.sample}_river_actions.parquet")
    labels = pd.read_parquet(interim / f"{args.sample}_labels.parquet")
    features = pd.read_parquet(ROOT / "data" / "processed" / f"{args.sample}_features.parquet")
    funnel = pd.read_csv(interim / f"{args.sample}_parse_funnel.csv")
    excluded = pd.read_csv(interim / f"{args.sample}_excluded_hands.csv")
    report = build_report(args.sample, actions, labels, features, funnel, excluded)
    path = ROOT / "results" / "tables" / f"data_quality_report_{args.sample}.md"
    path.write_text(report)
    features[ALL_FEATURES].isna().mean().round(4).rename("share_missing").to_csv(
        ROOT / "results" / "tables" / f"missingness_{args.sample}.csv"
    )
    print(report)


if __name__ == "__main__":
    main()
