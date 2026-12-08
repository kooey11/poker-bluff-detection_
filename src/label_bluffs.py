"""Measure river hand strength for the bettor. Used for building labels only.

Hand strength (HS) is the share of possible opponent holdings that the bettor's
hand beats on this exact board, counting ties as half a win:

    HS = (wins + 0.5 * ties) / number of opponent holdings considered

The river is complete, so this is exact enumeration with no sampling. Using HS
instead of absolute hand rank matters: a pair of aces is strong on a dry board
and close to worthless on a four-flush board.

Two opponent ranges are implemented:
* "uniform": every two-card holding not blocked by known cards.
* "chen_top": only holdings in the top share of starting hands by Chen score,
  a rough stand-in for the hands opponents actually take to the river.

Thresholds live in config.yaml and were fixed before any model was trained.

Usage: python -m src.label_bluffs --sample {pilot,final,pluribus}
"""
from __future__ import annotations

import argparse
import itertools
import math
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from phevaluator import evaluate_cards

ROOT = Path(__file__).resolve().parents[1]

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = tuple(rank + suit for rank in RANKS for suit in SUITS)
# Upper rank bounds for each category in phevaluator (lower rank = stronger hand).
CATEGORY_BOUNDS = (
    (10, "straight_flush"), (166, "quads"), (322, "full_house"), (1599, "flush"),
    (1609, "straight"), (2467, "trips"), (3325, "two_pair"), (6185, "pair"), (7462, "high_card"),
)


def split_two(cards: str) -> tuple[str, str]:
    return cards[:2], cards[2:4]


def hand_category(hole: str, board: list[str]) -> str:
    """Name the made-hand category of the best five cards."""
    rank = evaluate_cards(*board, *split_two(hole))
    return next(name for bound, name in CATEGORY_BOUNDS if rank <= bound)


def chen_score(card_a: str, card_b: str) -> float:
    """Chen formula: a published rule of thumb for scoring starting hands."""
    high_values = {"A": 10.0, "K": 8.0, "Q": 7.0, "J": 6.0, "T": 5.0}
    rank_a, rank_b = RANKS.index(card_a[0]), RANKS.index(card_b[0])
    high, low = max(rank_a, rank_b), min(rank_a, rank_b)
    high_char = RANKS[high]
    score = high_values.get(high_char, (high + 2) / 2)
    if rank_a == rank_b:
        return max(score * 2, 5.0) + (1.0 if high_char == "5" else 0.0)
    if card_a[1] == card_b[1]:
        score += 2
    gap = high - low - 1
    score -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if gap <= 1 and high < RANKS.index("Q"):
        score += 1
    return math.ceil(score)


@lru_cache(maxsize=None)
def chen_range(top_share: float) -> frozenset[tuple[str, str]]:
    """Holdings at or above the Chen score reached at `top_share` of 1326 hands.

    Chen scores are coarse and ties stay together, so the true share is larger
    than `top_share`. For example, 0.30 includes 574 holdings (43%). Reports must
    state the true share.
    """
    combos = list(itertools.combinations(DECK, 2))
    scored = sorted(combos, key=lambda combo: (-chen_score(*combo), combo))
    cut_score = chen_score(*scored[int(top_share * len(scored)) - 1])
    return frozenset(combo for combo in combos if chen_score(*combo) >= cut_score)


def hand_strength(hole: str, board: list[str], opponent_range: frozenset | None = None) -> float:
    """Exact share of opponent holdings beaten, with ties counted as half."""
    my_cards = split_two(hole)
    known = set(my_cards) | set(board)
    my_rank = evaluate_cards(*board, *my_cards)
    wins = ties = total = 0
    remaining = [card for card in DECK if card not in known]
    for combo in itertools.combinations(remaining, 2):
        # `remaining` keeps deck order, so these tuples match those in the range.
        if opponent_range is not None and combo not in opponent_range:
            continue
        their_rank = evaluate_cards(*board, *combo)
        total += 1
        if my_rank < their_rank:
            wins += 1
        elif my_rank == their_rank:
            ties += 1
    return (wins + 0.5 * ties) / total


def split_board(flop: str, turn: str, river: str) -> list[str]:
    text = flop + turn + river
    return [text[index:index + 2] for index in range(0, 10, 2)]


def _score_one(job: tuple[str, list[str], float]) -> tuple[float, float, str]:
    hole, board, chen_share = job
    return (
        hand_strength(hole, board, chen_range(chen_share)),
        hand_strength(hole, board),
        hand_category(hole, board),
    )


def score_strength(hole_cards: list[str], boards: list[list[str]], chen_share: float, workers: int = 1) -> pd.DataFrame:
    """Compute hand strength under both ranges for each hand."""
    jobs = [(hole, board, chen_share) for hole, board in zip(hole_cards, boards)]
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(_score_one, jobs, chunksize=256)
    else:
        results = [_score_one(job) for job in jobs]
    return pd.DataFrame(results, columns=["label__hs_chen", "label__hs_uniform", "label__category"])


def apply_scheme(strength: pd.Series, bluff_max: float, value_min: float) -> pd.Series:
    """Return 1 for bluff, 0 for value, NaN for ambiguous or unknown strength."""
    return pd.Series(
        np.select([strength <= bluff_max, strength >= value_min], [1.0, 0.0], default=np.nan),
        index=strength.index,
    ).where(strength.notna())


def exclusion_reason(row_has_cards: pd.Series, reached_showdown: pd.Series, labeled: pd.Series) -> pd.Series:
    """Give the reason each action is not in the main experiment, or None if it is."""
    return pd.Series(
        np.select(
            [labeled, row_has_cards, reached_showdown],
            ["", "ambiguous_hand_strength", "cards_not_shown_at_showdown"],
            default="no_showdown_cards_never_revealed",
        ),
        index=labeled.index,
    ).replace("", None)


def build_labels(actions: pd.DataFrame, labels_cfg: dict, workers: int = 1) -> pd.DataFrame:
    """Create one label row per river action. Only hidden columns are used here."""
    has_cards = actions["label__hole_cards"].notna()
    known = actions[has_cards]
    boards = [split_board(*cards) for cards in zip(known["flop"], known["turn"], known["river"])]
    scores = score_strength(known["label__hole_cards"].tolist(), boards, labels_cfg["chen_share"], workers)
    scores.index = known.index

    out = actions[["action_id", "label__hole_cards", "post__bettor_reached_showdown"]].join(scores)
    for name, scheme in labels_cfg["schemes"].items():
        out[f"y_{name}"] = apply_scheme(out[f"label__hs_{scheme['range']}"], scheme["bluff_max"], scheme["value_min"])
    primary = out[f"y_{labels_cfg['primary']}"]
    out["y"] = primary
    out["label__exclusion_reason"] = exclusion_reason(has_cards, actions["post__bettor_reached_showdown"], primary.notna())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--sample", choices=["pilot", "final", "pluribus"], default="final")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    interim = ROOT / "data" / "interim"
    actions = pd.read_parquet(interim / f"{args.sample}_river_actions.parquet")
    labels = build_labels(actions, cfg["labels"], args.workers)
    labels.to_parquet(interim / f"{args.sample}_labels.parquet", index=False)
    labels.loc[labels["label__exclusion_reason"].notna(), ["action_id", "label__exclusion_reason"]].to_csv(
        interim / f"{args.sample}_excluded_actions.csv", index=False
    )
    print("Exclusions:\n", labels["label__exclusion_reason"].value_counts().to_string())
    for name in cfg["labels"]["schemes"]:
        column = labels[f"y_{name}"]
        print(f"{name}: bluff={int((column == 1).sum())} value={int((column == 0).sum())} bluff_share={column.mean():.3f}")


if __name__ == "__main__":
    main()
