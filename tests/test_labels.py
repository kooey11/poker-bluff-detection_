"""Tests for hand strength. Hands are synthetic, with results checkable by hand.
"""
import random

import numpy as np
import pandas as pd
import pytest
from phevaluator import evaluate_cards
from pokerkit import StandardHighHand

from src.label_control import random_hole_cards
from src.label_bluffs import (
    DECK, apply_scheme, build_labels, chen_range, chen_score, exclusion_reason, hand_category, hand_strength,
)


def test_nut_hand_beats_everything():
    # Royal flush: nothing can beat or tie it. 45 unseen cards give 990 holdings.
    assert hand_strength("AsKs", ["Qs", "Js", "Ts", "2d", "3c"]) == 1.0


def test_board_plays_for_everyone_is_all_ties():
    # A royal flush on the board means every holding ties.
    assert hand_strength("2c3d", ["As", "Ks", "Qs", "Js", "Ts"]) == 0.5


def test_worst_hand_on_dry_board_is_near_zero():
    assert hand_strength("3c2d", ["As", "Kd", "9h", "7c", "5s"]) < 0.02


def test_same_rank_differs_by_board():
    # A pair of aces is strong on a dry board but weak on a four-flush board.
    dry = hand_strength("AcTd", ["As", "9d", "6h", "4c", "2s"])
    four_flush = hand_strength("AcTd", ["As", "9h", "6h", "4h", "2h"])
    assert dry > 0.85 and four_flush < dry - 0.1


def test_tighter_range_lowers_strength_of_a_medium_hand():
    board = ["Kd", "9h", "6c", "4s", "2d"]
    uniform = hand_strength("6d5d", board)
    tight = hand_strength("6d5d", board, chen_range(0.3))
    assert tight < uniform


def test_chen_published_examples():
    assert chen_score("As", "Ah") == 20        # pair of aces: 10 * 2
    assert chen_score("As", "Ks") == 12        # 10 + 2 suited
    assert chen_score("Ts", "Th") == 10        # pair of tens: 5 * 2
    assert chen_score("5s", "5h") == 6         # 2.5 * 2 + the extra point for fives
    assert chen_score("7s", "2h") == -1        # 3.5 - 5 for gap, rounded up


def test_chen_range_keeps_tied_hands_together():
    # Ties push the true share above the requested share, by a bounded amount.
    assert 0.30 <= len(chen_range(0.3)) / 1326 <= 0.45


@pytest.mark.parametrize("hole,board,category", [
    ("AsKs", ["Qs", "Js", "Ts", "2d", "3c"], "straight_flush"),
    ("AsAd", ["Ah", "Ac", "2s", "3d", "4c"], "quads"),
    ("7c2d", ["As", "Kd", "9h", "5c", "3s"], "high_card"),
    ("AcTd", ["As", "9d", "6h", "4c", "2s"], "pair"),
])
def test_hand_categories(hole, board, category):
    assert hand_category(hole, board) == category


def test_evaluators_agree_on_random_showdowns():
    # phevaluator (fast) must order hands exactly as PokerKit (the course-cited library) does.
    rng = random.Random(42)
    for _ in range(1000):
        cards = rng.sample(DECK, 9)
        board, a, b = cards[:5], cards[5:7], cards[7:9]
        ph_a, ph_b = evaluate_cards(*board, *a), evaluate_cards(*board, *b)
        pk_a = StandardHighHand.from_game("".join(a), "".join(board))
        pk_b = StandardHighHand.from_game("".join(b), "".join(board))
        assert (ph_a < ph_b) == (pk_a > pk_b)
        assert (ph_a == ph_b) == (pk_a == pk_b)


def test_scheme_assigns_bluff_value_and_ambiguous():
    strength = pd.Series([0.10, 0.35, 0.36, 0.84, 0.85, 0.99, np.nan])
    labels = apply_scheme(strength, bluff_max=0.35, value_min=0.85)
    assert labels.iloc[:2].tolist() == [1.0, 1.0]
    assert labels.iloc[2:4].isna().all()
    assert labels.iloc[4:6].tolist() == [0.0, 0.0]
    assert np.isnan(labels.iloc[6])


def test_exclusion_reasons_cover_every_case():
    has_cards = pd.Series([True, True, False, False])
    showdown = pd.Series([True, True, True, False])
    labeled = pd.Series([True, False, False, False])
    reasons = exclusion_reason(has_cards, showdown, labeled)
    assert reasons.iloc[0] is None or pd.isna(reasons.iloc[0])
    assert reasons.iloc[1:].tolist() == [
        "ambiguous_hand_strength", "cards_not_shown_at_showdown", "no_showdown_cards_never_revealed",
    ]


def test_build_labels_uses_config_thresholds():
    actions = pd.DataFrame({
        "action_id": ["strong", "weak", "unknown"],
        "label__hole_cards": ["AsKs", "3c2d", None],
        "post__bettor_reached_showdown": [True, True, False],
        "flop": ["QsJsTs", "AsKd9h", "AsKd9h"],
        "turn": ["2d", "7c", "7c"],
        "river": ["3c", "5s", "5s"],
    })
    config = {
        "primary": "main", "chen_share": 0.30,
        "schemes": {"main": {"range": "chen", "bluff_max": 0.35, "value_min": 0.85}},
    }
    out = build_labels(actions, config).set_index("action_id")
    assert out.loc["strong", "y"] == 0
    assert out.loc["weak", "y"] == 1
    assert np.isnan(out.loc["unknown", "y"])
    assert out.loc["unknown", "label__exclusion_reason"] == "no_showdown_cards_never_revealed"
    assert out.loc["strong", "y_main"] == 0


def test_control_deals_valid_unseen_cards_reproducibly():
    board = ["As", "Kd", "9h", "7c", "5s"]
    first = random_hole_cards([board] * 200, seed=42)
    assert first == random_hole_cards([board] * 200, seed=42)
    assert len(set(first)) > 100
    for hole in first:
        cards = {hole[:2], hole[2:]}
        assert len(cards) == 2 and cards <= set(DECK) and not cards & set(board)
