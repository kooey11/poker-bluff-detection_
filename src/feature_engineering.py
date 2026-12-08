"""Build model features using only information an opponent could see.

Leakage protection works in layers:
1. `build_features` first selects OBSERVABLE_COLUMNS, an explicit allowlist. Hidden
   cards and future events are never passed to the feature calculations.
2. Models may only use names in ALL_FEATURES, and `assert_no_leakage` rejects any
   name that looks like a label, hidden card or post-decision column.
3. tests/test_leakage.py changes hidden values and confirms features do not move.

Amounts are converted to big blinds so that stake level cannot act as a hidden input.

Usage: python -m src.feature_engineering --sample {pilot,final,pluribus}
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RANKS = "23456789TJQKA"

# The only parsed columns that feature code can read.
OBSERVABLE_COLUMNS = [
    "action_id", "n_players_dealt", "n_active_players", "bettor_in_position", "position",
    "big_blind", "flop", "turn", "river", "action_type", "raise_to", "chips_added",
    "amount_to_call", "pot_before", "stack_before", "is_all_in", "river_n_aggressive",
    "preflop_n_aggressive", "flop_n_aggressive", "turn_n_aggressive",
    "preflop_bettor_n_aggressive", "flop_bettor_n_aggressive", "turn_bettor_n_aggressive",
    "bettor_was_last_aggressor", "bettor_was_preflop_aggressor", "no_aggression_before_river",
    "flop_last_bet_to_pot", "turn_last_bet_to_pot",
]

GROUP_A = ["bet_to_pot"]
GROUP_B = [
    "river_bet_bb", "pot_before_bb", "position", "action_type", "n_active_players",
    "n_players_dealt", "bettor_in_position", "is_all_in", "stack_before_bb",
    "stack_to_pot", "amount_to_call_bb",
]
GROUP_C = [
    "n_prev_bets", "n_prev_raises", "flop_aggression", "turn_aggression",
    "bettor_flop_aggression", "bettor_turn_aggression", "bettor_preflop_aggression",
    "bettor_was_last_aggressor", "bettor_was_preflop_aggressor",
    "no_aggression_before_river", "betting_line", "flop_last_bet_to_pot", "turn_last_bet_to_pot",
]
GROUP_D = [
    "n_paired_ranks", "n_distinct_suits", "flush_possible", "four_flush", "straight_possible",
    "max_cards_in_straight_window", "board_paired", "board_trips", "highest_board_rank",
    "n_broadway_cards", "river_pairs_board", "river_is_overcard", "river_completes_flush",
    "river_completes_straight",
]
ALL_FEATURES = GROUP_A + GROUP_B + GROUP_C + GROUP_D
FEATURE_SETS = {
    "1_bet_to_pot": GROUP_A,
    "2_add_river_situation": GROUP_A + GROUP_B,
    "3_add_betting_history": GROUP_A + GROUP_B + GROUP_C,
    "4_add_board": ALL_FEATURES,
}
CATEGORICAL = ["position", "action_type", "betting_line"]
# Heavy right tails: logged before scaling so a few huge pots do not dominate.
SKEWED = {"bet_to_pot", "river_bet_bb", "pot_before_bb", "stack_before_bb", "stack_to_pot",
          "amount_to_call_bb", "flop_last_bet_to_pot", "turn_last_bet_to_pot"}
FORBIDDEN = re.compile(
    r"^(label__|post__|y$|y_|check_)|hole|hand_strength|hs_|equity|showdown|exclusion|category|winning|bettor_id|hand_id|action_id",
    re.IGNORECASE,
)


def assert_no_leakage(columns) -> None:
    """Fail loudly if a column could reveal hidden cards, labels or the future."""
    columns = list(columns)
    bad = [name for name in columns if FORBIDDEN.search(name)]
    if bad:
        raise ValueError(f"Forbidden columns in model input: {bad}")
    unknown = [name for name in columns if name not in ALL_FEATURES]
    if unknown:
        raise ValueError(f"Columns not in the approved feature list: {unknown}")


def card_ranks(cards: str) -> list[int]:
    return [RANKS.index(cards[index]) + 2 for index in range(0, len(cards), 2)]


def max_in_straight_window(ranks: list[int]) -> int:
    """Largest number of distinct board ranks inside any five-rank straight window."""
    distinct = set(ranks)
    if 14 in distinct:
        distinct.add(1)  # an ace also plays low
    return max(len(distinct & set(range(low, low + 5))) for low in range(1, 11))


def board_features(flop: str, turn: str, river: str) -> dict:
    """Describe the five community cards. No player's cards are involved."""
    board = flop + turn + river
    ranks = card_ranks(board)
    suits = [board[index] for index in range(1, 10, 2)]
    rank_counts = pd.Series(ranks).value_counts()
    max_suit = max(suits.count(suit) for suit in set(suits))
    before_ranks, river_rank = ranks[:4], ranks[4]
    before_suits, river_suit = suits[:4], suits[4]
    window, window_before = max_in_straight_window(ranks), max_in_straight_window(before_ranks)
    return {
        "n_paired_ranks": int((rank_counts >= 2).sum()),
        "n_distinct_suits": len(set(suits)),
        "flush_possible": int(max_suit >= 3),
        "four_flush": int(max_suit >= 4),
        "straight_possible": int(window >= 3),
        "max_cards_in_straight_window": window,
        "board_paired": int(rank_counts.max() >= 2),
        "board_trips": int(rank_counts.max() >= 3),
        "highest_board_rank": max(ranks),
        "n_broadway_cards": sum(rank >= 10 for rank in ranks),
        "river_pairs_board": int(river_rank in before_ranks),
        "river_is_overcard": int(river_rank > max(before_ranks)),
        "river_completes_flush": int(before_suits.count(river_suit) == 2),
        "river_completes_straight": int(window >= 3 and window_before < 3),
    }


def betting_line(flop_table: int, flop_bettor: int, turn_table: int, turn_bettor: int) -> str:
    """Two letters, flop then turn: A = bettor aggressed, P = someone else did, C = checked through."""
    def letter(table: int, bettor: int) -> str:
        return "A" if bettor else ("P" if table else "C")
    return letter(flop_table, flop_bettor) + letter(turn_table, turn_bettor)


def build_features(actions: pd.DataFrame) -> pd.DataFrame:
    """Return action_id plus ALL_FEATURES, one row per river action."""
    df = actions[OBSERVABLE_COLUMNS].copy()
    bb = df["big_blind"]
    out = pd.DataFrame({"action_id": df["action_id"]})

    out["bet_to_pot"] = df["chips_added"] / df["pot_before"]

    out["river_bet_bb"] = df["chips_added"] / bb
    out["pot_before_bb"] = df["pot_before"] / bb
    out["position"] = df["position"]
    out["action_type"] = df["action_type"]
    out["n_active_players"] = df["n_active_players"]
    out["n_players_dealt"] = df["n_players_dealt"]
    out["bettor_in_position"] = df["bettor_in_position"].astype(int)
    out["is_all_in"] = df["is_all_in"].astype(float)
    out["stack_before_bb"] = df["stack_before"].astype(float) / bb
    out["stack_to_pot"] = df["stack_before"].astype(float) / df["pot_before"]
    out["amount_to_call_bb"] = df["amount_to_call"] / bb

    # In PHH, every preflop cbr is a raise. After the flop, a street's first cbr is a
    # bet and any later cbr on that street is a raise.
    flop, turn = df["flop_n_aggressive"], df["turn_n_aggressive"]
    out["n_prev_bets"] = (flop > 0).astype(int) + (turn > 0).astype(int)
    out["n_prev_raises"] = df["preflop_n_aggressive"] + (flop - 1).clip(lower=0) + (turn - 1).clip(lower=0)
    out["flop_aggression"] = flop
    out["turn_aggression"] = turn
    out["bettor_flop_aggression"] = df["flop_bettor_n_aggressive"]
    out["bettor_turn_aggression"] = df["turn_bettor_n_aggressive"]
    out["bettor_preflop_aggression"] = df["preflop_bettor_n_aggressive"]
    for name in ("bettor_was_last_aggressor", "bettor_was_preflop_aggressor", "no_aggression_before_river"):
        out[name] = df[name].astype(int)
    out["betting_line"] = [
        betting_line(*values)
        for values in zip(flop, df["flop_bettor_n_aggressive"], turn, df["turn_bettor_n_aggressive"])
    ]
    # Missing means nobody bet that street. The preprocessor adds an indicator for this.
    out["flop_last_bet_to_pot"] = df["flop_last_bet_to_pot"].astype(float)
    out["turn_last_bet_to_pot"] = df["turn_last_bet_to_pot"].astype(float)

    # Boards repeat rarely, so a plain per-row calculation is clear and fast enough.
    board = pd.DataFrame(
        [board_features(*cards) for cards in zip(df["flop"], df["turn"], df["river"])],
        index=df.index,
    )
    out = pd.concat([out, board], axis=1)
    assert_no_leakage(out.columns.drop("action_id"))
    return out[["action_id", *ALL_FEATURES]]


def build_preprocessor(features: list[str], scale: bool = True) -> ColumnTransformer:
    """Make the preprocessing step. Fit it on training data only, inside a Pipeline.

    Numeric: log1p for skewed columns, median imputation with a missing-value indicator,
    then optional standardization. Categorical: one-hot, ignoring unseen categories.
    """
    assert_no_leakage(features)
    categorical = [name for name in features if name in CATEGORICAL]
    skewed = [name for name in features if name in SKEWED]
    plain = [name for name in features if name not in CATEGORICAL and name not in SKEWED]

    def numeric_steps(log: bool) -> Pipeline:
        steps = []
        if log:
            steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    transformers = []
    if skewed:
        transformers.append(("skewed", numeric_steps(log=True), skewed))
    if plain:
        transformers.append(("plain", numeric_steps(log=False), plain))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    return ColumnTransformer(transformers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=["pilot", "final", "pluribus"], default="final")
    args = parser.parse_args()
    actions = pd.read_parquet(ROOT / "data" / "interim" / f"{args.sample}_river_actions.parquet")
    features = build_features(actions)
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    features.to_parquet(processed / f"{args.sample}_features.parquet", index=False)
    print(f"Wrote {features.shape[1] - 1} features for {len(features)} actions")


if __name__ == "__main__":
    main()
