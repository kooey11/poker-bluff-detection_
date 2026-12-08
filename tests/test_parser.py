"""Parser tests. The hands here are synthetic, with values worked out by hand.

They test code only and are never used as evaluation data. A final test checks
accounting identities on real files when the raw sample is present.
"""
from pathlib import Path

import pytest

from src.parse_hands import ParseStats, known_hole_cards, parse_all, parse_hand, position_label, split_cards

ROOT = Path(__file__).resolve().parents[1]


def make_hand(actions, stacks=None, blinds=None, antes=None, players=None):
    n = len(players or stacks or blinds or [0, 0, 0])
    blinds = blinds or [1, 2] + [0] * (n - 2)
    return {
        "variant": "NT",
        "ante_trimming_status": False,
        "antes": antes or [0] * n,
        "blinds_or_straddles": blinds,
        "min_bet": 2,
        "starting_stacks": stacks or [100] * n,
        "actions": actions,
        "players": players or [f"player{i}" for i in range(n)],
        "hand": 1,
    }


def parse(hand, source="TEST"):
    stats = ParseStats()
    return parse_hand(hand, "h1", source, "test", stats), stats


DEAL3 = ["d dh p1 ????", "d dh p2 ????", "d dh p3 ????"]
TO_RIVER_3WAY = DEAL3 + [
    "p3 cc", "p1 cc", "p2 cc",           # preflop: everyone in for 2, pot 6
    "d db 2c7d9h", "p1 cc", "p2 cc", "p3 cc",
    "d db Js", "p1 cc", "p2 cc", "p3 cc",
    "d db Kd",
]


def test_simple_river_bet_pot_and_amounts():
    rows, _ = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 f"]))
    assert len(rows) == 1
    row = rows[0]
    assert row["pot_before"] == 6
    assert row["raise_to"] == 4
    assert row["chips_added"] == 4
    assert row["action_type"] == "bet"
    assert row["n_active_players"] == 3
    assert row["flop"] == "2c7d9h" and row["turn"] == "Js" and row["river"] == "Kd"


def test_raise_to_semantics_and_pot_includes_street_bets():
    rows, _ = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 4", "p2 cbr 12", "p3 f", "p1 f"]))
    assert len(rows) == 2
    bet, raised = rows
    assert (bet["action_type"], raised["action_type"]) == ("bet", "raise")
    assert raised["pot_before"] == 10           # 6 + the 4 bet
    assert raised["amount_to_call"] == 4
    assert raised["chips_added"] == 12          # "raise to 12", from 0 this street
    assert raised["river_action_order"] == 1


def test_reraiser_chips_added_nets_out_earlier_bet():
    rows, _ = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 4", "p2 cbr 12", "p3 f", "p1 cbr 30", "p2 f"]))
    reraise = rows[2]
    assert reraise["pot_before"] == 22          # 6 + 4 + 12
    assert reraise["chips_added"] == 26         # raises to 30, already had 4 in
    assert reraise["amount_to_call"] == 8


def test_antes_count_toward_pot():
    rows, _ = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 f"], antes=[1, 1, 1]))
    assert rows[0]["pot_before"] == 9


def test_heads_up_big_blind_is_p1_and_acts_first_after_flop():
    actions = ["d dh p1 ????", "d dh p2 ????", "p2 cc", "p1 cc",
               "d db 2c7d9h", "p1 cc", "p2 cc", "d db Js", "p1 cc", "p2 cc", "d db Kd",
               "p1 cbr 2", "p2 f"]
    rows, _ = parse(make_hand(actions, blinds=[1, 2], stacks=[100, 100], players=["bb", "btn"]))
    assert rows[0]["position"] == "BB"
    assert rows[0]["bettor_id"] == "bb"
    assert rows[0]["pot_before"] == 4


def test_all_in_flag_and_stack_before_bet():
    rows, _ = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 48", "p2 f", "p3 f"], stacks=[50, 100, 100]))
    assert rows[0]["is_all_in"] == True  # noqa: E712
    assert rows[0]["stack_before"] == 48


def test_bet_larger_than_stack_is_rejected_and_counted():
    # 2 chips went in preflop, so a 50-chip stack cannot bet 50 on the river.
    rows, stats = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 50", "p2 f", "p3 f"], stacks=[50, 100, 100]))
    assert rows == []
    assert stats.counts[("TEST", "x_actions_replay_failed")] == 1


def test_short_call_cap_lowers_pot():
    # p3 has only 4 chips, so calling a raise to 10 costs 4, not 10.
    actions = DEAL3 + ["p3 cc", "p1 cbr 10", "p2 cc", "p3 cc",
                       "d db 2c7d9h", "p1 cc", "p2 cc",
                       "d db Js", "p1 cc", "p2 cc",
                       "d db Kd", "p1 cbr 5", "p2 f"]
    rows, _ = parse(make_hand(actions, stacks=[100, 100, 4]))
    assert rows[0]["pot_before"] == 24          # 10 + 10 + 4, not 30


def test_future_actions_never_reach_history_columns():
    base = TO_RIVER_3WAY + ["p1 cbr 4"]
    fold, _ = parse(make_hand(base + ["p2 f", "p3 f"]))
    call, _ = parse(make_hand(base + ["p2 cc", "p3 cc", "p1 sm AsAd", "p2 sm", "p3 sm"]))
    observable = [c for c in fold[0] if not c.startswith(("label__", "post__"))]
    for column in observable:
        assert fold[0][column] == call[0][column], column


def test_history_counts_only_prior_streets_and_actions():
    actions = DEAL3 + ["p3 cbr 6", "p1 f", "p2 cc",
                       "d db 2c7d9h", "p2 cc", "p3 cbr 8", "p2 cc",
                       "d db Js", "p2 cc", "p3 cc",
                       "d db Kd", "p2 cbr 20", "p3 cbr 60", "p2 f"]
    first, second = parse(make_hand(actions))[0]
    assert first["bettor_id"] == "player1"
    assert first["preflop_n_aggressive"] == 1
    assert first["flop_n_aggressive"] == 1
    assert first["turn_n_aggressive"] == 0
    assert first["river_n_aggressive"] == 0
    assert first["bettor_was_last_aggressor"] is False
    assert second["bettor_was_last_aggressor"] is True
    assert second["bettor_was_preflop_aggressor"] is True
    assert second["river_n_aggressive"] == 1
    assert second["n_active_players"] == 2


def test_showdown_reveal_goes_to_label_column():
    actions = TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 cc", "p1 sm AsKs", "p3 sm"]
    row = parse(make_hand(actions))[0][0]
    assert row["label__hole_cards"] == "AsKs"
    assert row["label__reveal_kind"] == "showdown_line"
    assert row["post__bettor_reached_showdown"] is True


def test_bet_that_wins_uncontested_has_no_cards():
    row = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 f"]))[0][0]
    assert row["label__hole_cards"] is None
    assert row["post__bettor_reached_showdown"] is False


def test_mucked_hand_has_no_cards():
    actions = TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 cc", "p1 sm", "p3 sm QhQd"]
    assert parse(make_hand(actions))[0][0]["label__hole_cards"] is None


def test_deal_line_reveal_used_by_ipn_and_pluribus():
    cards, how = known_hole_cards(["d dh p1 AsKs", "d dh p2 ????", "p1 sm ????"])
    assert cards == {0: ["As", "Ks"]}
    assert how == {0: "deal_line"}


def test_duplicate_cards_are_excluded_and_counted():
    actions = TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 cc", "p1 sm KdAs", "p3 sm"]  # Kd is on the board
    rows, stats = parse(make_hand(actions))
    assert rows == []
    assert stats.counts[("TEST", "x_actions_invalid_or_duplicate_cards")] == 1


def test_hands_not_reaching_river_yield_nothing():
    rows, stats = parse(make_hand(DEAL3 + ["p3 f", "p1 f"]))
    assert rows == []
    assert stats.counts[("TEST", "02_hands_reaching_river")] == 0


def test_river_check_only_yields_nothing():
    rows, stats = parse(make_hand(TO_RIVER_3WAY + ["p1 cc", "p2 cc", "p3 cc"]))
    assert rows == []
    assert stats.counts[("TEST", "02_hands_reaching_river")] == 1


def test_split_cards_rejects_garbage():
    assert split_cards("3sAd4d") == ["3s", "Ad", "4d"]
    assert split_cards("????") == []
    assert split_cards("3sXd") == []


@pytest.mark.parametrize(
    "seat,n,expected",
    [(0, 6, "SB"), (1, 6, "BB"), (2, 6, "EP"), (3, 6, "MP"), (4, 6, "CO"), (5, 6, "BTN"),
     (2, 9, "EP"), (8, 9, "BTN"), (0, 2, "BB"), (1, 2, "BTN"), (2, 3, "BTN")],
)
def test_position_labels(seat, n, expected):
    assert position_label(seat, n) == expected


def test_prior_street_sizes_use_pot_at_that_moment():
    actions = DEAL3 + ["p3 cc", "p1 cc", "p2 cc",            # pot 6
                       "d db 2c7d9h", "p1 cbr 3", "p2 cbr 9", "p3 f", "p1 cc",   # last raise: 9 into 9
                       "d db Js", "p1 cc", "p2 cc",
                       "d db Kd", "p1 cbr 10", "p2 f"]
    row = parse(make_hand(actions))[0][0]
    assert row["flop_last_bet_to_pot"] == 1.0
    assert row["turn_last_bet_to_pot"] is None


def test_chips_are_conserved_on_valid_hands():
    row = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 f"], antes=[1, 1, 1]))[0][0]
    assert row["check_chips_conserved"] == True  # noqa: E712


def test_excluded_hand_is_logged_with_reason():
    actions = TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 cc", "p1 sm KdAs", "p3 sm"]
    _, stats = parse(make_hand(actions))
    assert stats.excluded_hands == [{"hand_id": "h1", "reason": "invalid_or_duplicate_cards", "n_river_actions": 1}]


def test_in_position_means_last_active_seat():
    fold_btn = DEAL3 + ["p3 f", "p1 cc", "p2 cc",
                        "d db 2c7d9h", "p1 cc", "p2 cc", "d db Js", "p1 cc", "p2 cc",
                        "d db Kd", "p1 cc", "p2 cbr 4", "p1 f"]
    row = parse(make_hand(fold_btn))[0][0]
    assert row["bettor_in_position"] == True  # noqa: E712
    first = parse(make_hand(TO_RIVER_3WAY + ["p1 cbr 4", "p2 f", "p3 f"]))[0][0]
    assert first["bettor_in_position"] == False  # noqa: E712


@pytest.mark.skipif(not (ROOT / "data/raw/pilot/handhq").exists(), reason="raw sample not downloaded")
def test_real_data_accounting_identities():
    frame, _, _ = parse_all(ROOT / "data/raw/pilot", exclude_sources=("IPN",))
    assert len(frame) > 1000
    assert frame["action_id"].is_unique
    assert (frame["pot_before"] > 0).all()
    assert (frame["chips_added"] > 0).all()
    assert (frame["raise_to"] > frame["amount_to_call"]).all()
    # A bettor cannot put in more chips than they hold.
    known = frame[frame["stacks_known"]]
    assert (known["chips_added"] <= known["stack_before"] + 1e-6).all()
    assert known["check_chips_conserved"].mean() > 0.99
    # Hole cards must be 4 characters when present.
    assert frame["label__hole_cards"].dropna().str.fullmatch(r"([2-9TJQKA][cdhs]){2}").all()
    # Bets that won uncontested on a showdown-only site must have no cards.
    humans = frame
    assert humans.loc[~humans["post__bettor_reached_showdown"], "label__hole_cards"].isna().all()
