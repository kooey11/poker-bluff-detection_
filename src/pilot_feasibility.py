"""Phase 1: can real hands give enough credible labels? Trains no models.

Added beyond the planned folder structure because the feasibility evidence should
be reproducible. It uses only the pilot sample, whose files are kept out of the
final dataset, so anything learned here cannot contaminate the test set.

Pluribus is read only with --pluribus, after thresholds are fixed, because it is
the one source that reveals cards for bets that were never called.

Usage: python -m src.pilot_feasibility [--pluribus]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.label_bluffs import chen_range, hand_category, hand_strength
from src.parse_hands import parse_all

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
CHEN_SHARE = 0.30
BLUFF_CUTS = (0.25, 0.35, 0.50)
VALUE_CUTS = (0.80, 0.85, 0.90)


def add_strength(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[frame["label__hole_cards"].notna()].copy()
    boards = (frame["flop"] + frame["turn"] + frame["river"]).map(lambda s: [s[i:i + 2] for i in range(0, 10, 2)])
    chen = chen_range(CHEN_SHARE)
    holes = frame["label__hole_cards"]
    frame["label__hs_uniform"] = [hand_strength(h, b) for h, b in zip(holes, boards)]
    frame["label__hs_chen"] = [hand_strength(h, b, chen) for h, b in zip(holes, boards)]
    frame["label__category"] = [hand_category(h, b) for h, b in zip(holes, boards)]
    frame["bet_to_pot"] = frame["chips_added"] / frame["pot_before"]
    return frame


def pilot() -> None:
    frame, funnel, _ = parse_all(ROOT / "data" / "raw" / "pilot")
    table = funnel.pivot(index="stage", columns="source", values="count").fillna(0).astype(int)
    table["ALL"] = table.sum(axis=1)
    table.to_csv(TABLES / "pilot_funnel.csv")
    print("FUNNEL\n", table.to_string())

    print("\nREVEAL BY SOURCE (share of river bets with cards known)")
    print(frame.groupby("source")["label__hole_cards"].agg(lambda s: round(s.notna().mean(), 3)).to_string())
    at_showdown = frame[frame["post__bettor_reached_showdown"]]
    print("\nOf bets whose bettor reached showdown, share with cards known:")
    print(at_showdown.groupby("source")["label__hole_cards"].agg(lambda s: round(s.notna().mean(), 3)).to_string())
    print("\nBets where cards are unknown despite showdown, by bet vs raise:")
    print(at_showdown.assign(known=at_showdown["label__hole_cards"].notna()).groupby(["action_type", "known"]).size().to_string())

    scored = add_strength(frame[frame["source"] != "IPN"])
    print(f"\nScored {len(scored)} bets with known cards (IPN excluded: no stack data)")
    by_cat = scored.groupby("label__category").agg(
        n=("label__hs_uniform", "size"),
        hs_uniform_p10=("label__hs_uniform", lambda s: s.quantile(0.1)),
        hs_uniform_median=("label__hs_uniform", "median"),
        hs_uniform_p90=("label__hs_uniform", lambda s: s.quantile(0.9)),
        hs_chen_median=("label__hs_chen", "median"),
    ).sort_values("hs_uniform_median").round(3)
    by_cat.to_csv(TABLES / "pilot_strength_by_category.csv")
    print(by_cat.to_string())
    print("\nHS deciles\n", scored[["label__hs_uniform", "label__hs_chen"]].quantile([i / 10 for i in range(11)]).round(3).to_string())

    rows = []
    for column in ("label__hs_uniform", "label__hs_chen"):
        for bluff_cut in BLUFF_CUTS:
            for value_cut in VALUE_CUTS:
                bluff = int((scored[column] <= bluff_cut).sum())
                value = int((scored[column] >= value_cut).sum())
                rows.append({
                    "range": column.split("_")[-1], "bluff_if_hs_at_most": bluff_cut,
                    "value_if_hs_at_least": value_cut, "n_bluff": bluff, "n_value": value,
                    "n_ambiguous": len(scored) - bluff - value,
                    "bluff_share": round(bluff / max(bluff + value, 1), 3),
                    "kept_share": round((bluff + value) / len(scored), 3),
                })
    grid = pd.DataFrame(rows)
    grid.to_csv(TABLES / "pilot_threshold_grid.csv", index=False)
    print("\nTHRESHOLD GRID\n", grid.to_string(index=False))

    print("\nWHO: labeled bets per bettor")
    per_bettor = scored["bettor_id"].value_counts()
    print(f"bets={len(scored)} bettors={per_bettor.size} max={per_bettor.max()} top10_share={per_bettor.head(10).sum() / len(scored):.3f}")
    print("stake mix\n", scored["stake"].value_counts().to_string())
    print("players dealt\n", scored["n_players_dealt"].value_counts().sort_index().to_string())
    scored.drop(columns=["player_ids"]).to_parquet(ROOT / "data" / "interim" / "pilot_scored.parquet", index=False)


def pluribus(bluff_cut: float, value_cut: float) -> None:
    frame, _, _ = parse_all(ROOT / "data" / "raw" / "pluribus")
    scored = add_strength(frame)
    print(f"Pluribus river bets scored: {len(scored)}")
    print(scored.groupby("post__bettor_reached_showdown").size().to_string())
    for column in ("label__hs_uniform", "label__hs_chen"):
        print(f"\n{column}: bluff <= {bluff_cut}, value >= {value_cut}")
        rows = []
        for name, group in [("all", scored), ("human bettors", scored[scored["bettor_id"] != "Pluribus"]), ("Pluribus bot", scored[scored["bettor_id"] == "Pluribus"])]:
            for seen, part in group.groupby("post__bettor_reached_showdown"):
                bluff, value = (part[column] <= bluff_cut).sum(), (part[column] >= value_cut).sum()
                rows.append({"who": name, "reached_showdown": seen, "n_bets": len(part), "n_bluff": bluff, "n_value": value,
                             "bluff_share_of_labeled": round(bluff / max(bluff + value, 1), 3),
                             "mean_bet_to_pot": round(part["bet_to_pot"].mean(), 3)})
        out = pd.DataFrame(rows)
        out.to_csv(TABLES / f"pluribus_selection_bias_{column.split('_')[-1]}.csv", index=False)
        print(out.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pluribus", action="store_true")
    parser.add_argument("--bluff-cut", type=float)
    parser.add_argument("--value-cut", type=float)
    args = parser.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    if args.pluribus:
        pluribus(args.bluff_cut, args.value_cut)
    else:
        pilot()


if __name__ == "__main__":
    main()
