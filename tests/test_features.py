"""Feature tests on hand-checked synthetic values.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.feature_engineering import (
    ALL_FEATURES, FEATURE_SETS, GROUP_A, GROUP_B, GROUP_C, GROUP_D, OBSERVABLE_COLUMNS,
    betting_line, board_features, build_features, build_preprocessor, max_in_straight_window,
)


def base_row(**overrides):
    row = {
        "action_id": "a1", "n_players_dealt": 6, "n_active_players": 2, "bettor_in_position": True,
        "position": "BTN", "big_blind": 2.0, "flop": "2c7d9h", "turn": "Js", "river": "Kd",
        "action_type": "bet", "raise_to": 20.0, "chips_added": 20.0, "amount_to_call": 0.0,
        "pot_before": 40.0, "stack_before": 100.0, "is_all_in": False, "river_n_aggressive": 0,
        "preflop_n_aggressive": 2, "flop_n_aggressive": 3, "turn_n_aggressive": 0,
        "preflop_bettor_n_aggressive": 1, "flop_bettor_n_aggressive": 1, "turn_bettor_n_aggressive": 0,
        "bettor_was_last_aggressor": True, "bettor_was_preflop_aggressor": False,
        "no_aggression_before_river": False, "flop_last_bet_to_pot": 0.5, "turn_last_bet_to_pot": None,
    }
    row.update(overrides)
    return row


def test_amounts_are_ratios_and_big_blinds():
    out = build_features(pd.DataFrame([base_row()])).iloc[0]
    assert out["bet_to_pot"] == 0.5
    assert out["river_bet_bb"] == 10
    assert out["pot_before_bb"] == 20
    assert out["stack_before_bb"] == 50
    assert out["stack_to_pot"] == 2.5


def test_stake_invariance():
    small = build_features(pd.DataFrame([base_row()]))
    scaled = base_row(big_blind=20.0, raise_to=200.0, chips_added=200.0, pot_before=400.0, stack_before=1000.0)
    big = build_features(pd.DataFrame([scaled]))
    pd.testing.assert_frame_equal(small, big)


def test_prior_bets_and_raises_counted_by_street():
    out = build_features(pd.DataFrame([base_row()])).iloc[0]
    assert out["n_prev_bets"] == 1           # flop bet; the turn was checked
    assert out["n_prev_raises"] == 4         # 2 preflop, 2 more on the flop


def test_missing_prior_bet_stays_missing_rather_than_zero():
    out = build_features(pd.DataFrame([base_row()])).iloc[0]
    assert np.isnan(out["turn_last_bet_to_pot"])


@pytest.mark.parametrize("args,expected", [((3, 1, 0, 0), "AC"), ((1, 0, 2, 1), "PA"), ((0, 0, 0, 0), "CC")])
def test_betting_line(args, expected):
    assert betting_line(*args) == expected


def test_rainbow_unpaired_board():
    out = board_features("2c7d9h", "Js", "Kd")
    assert out["board_paired"] == 0 and out["n_paired_ranks"] == 0
    assert out["flush_possible"] == 0
    assert out["highest_board_rank"] == 13
    assert out["n_distinct_suits"] == 4


def test_two_paired_ranks():
    out = board_features("2c2d9h", "9s", "Kd")
    assert out["n_paired_ranks"] == 2
    assert out["board_paired"] == 1
    assert out["board_trips"] == 0
    assert out["river_pairs_board"] == 0


def test_river_pairs_board_and_trips():
    out = board_features("2c2d9h", "4s", "2h")
    assert out["river_pairs_board"] == 1
    assert out["board_trips"] == 1


def test_river_completes_three_flush():
    out = board_features("2c7c9h", "Js", "Kc")
    assert out["flush_possible"] == 1 and out["four_flush"] == 0
    assert out["river_completes_flush"] == 1


def test_four_flush_is_not_a_new_flush_from_river():
    out = board_features("2c7c9c", "Js", "Kc")
    assert out["four_flush"] == 1
    assert out["river_completes_flush"] == 0


def test_straight_windows_including_wheel():
    assert max_in_straight_window([14, 2, 3, 9, 12]) == 3   # A-2-3 plays low
    assert max_in_straight_window([10, 11, 12, 13, 14]) == 5
    assert max_in_straight_window([2, 7, 12, 2, 7]) == 1
    assert board_features("2c7dQh", "2s", "7h")["straight_possible"] == 0


def test_river_completes_straight():
    # Before the river, no five-rank window holds three cards. Jack makes 9-J-K.
    out = board_features("2c9dKh", "4s", "Jd")
    assert out["straight_possible"] == 1
    assert out["river_completes_straight"] == 1
    # 9-T-K already fills a window on the turn, so the river adds nothing new.
    assert board_features("2c9dKh", "Ts", "Jd")["river_completes_straight"] == 0


def test_river_overcard():
    assert board_features("2c7d9h", "4s", "Kd")["river_is_overcard"] == 1
    assert board_features("Ac7d9h", "4s", "Kd")["river_is_overcard"] == 0


def test_feature_sets_grow_as_specified():
    assert FEATURE_SETS["1_bet_to_pot"] == GROUP_A
    assert FEATURE_SETS["2_add_river_situation"] == GROUP_A + GROUP_B
    assert FEATURE_SETS["3_add_betting_history"] == GROUP_A + GROUP_B + GROUP_C
    assert FEATURE_SETS["4_add_board"] == ALL_FEATURES == GROUP_A + GROUP_B + GROUP_C + GROUP_D
    assert len(set(ALL_FEATURES)) == len(ALL_FEATURES)


def make_frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n):
        rows.append(base_row(
            action_id=f"a{index}", chips_added=float(rng.integers(5, 80)),
            position=rng.choice(["BTN", "SB", "BB"]),
            turn_last_bet_to_pot=None if index % 2 else float(rng.random()),
        ))
    return build_features(pd.DataFrame(rows))


@pytest.mark.parametrize("name", list(FEATURE_SETS))
def test_every_feature_set_runs_through_a_model_pipeline(name):
    frame = make_frame()
    y = (frame["bet_to_pot"] > frame["bet_to_pot"].median()).astype(int)
    columns = FEATURE_SETS[name]
    model = make_pipeline(build_preprocessor(columns), LogisticRegression(max_iter=200))
    model.fit(frame[columns], y)
    assert np.isfinite(model.predict_proba(frame[columns])).all()


def test_transforming_other_data_does_not_change_the_fit():
    frame = make_frame()
    columns = FEATURE_SETS["4_add_board"]
    train, other = frame.iloc[:30], frame.iloc[30:].copy()
    fitted = build_preprocessor(columns).fit(train[columns])
    before = np.asarray(fitted.transform(train[columns]), dtype=float)
    other["river_bet_bb"] = 1e9
    fitted.transform(other[columns])
    np.testing.assert_array_equal(before, np.asarray(fitted.transform(train[columns]), dtype=float))


def test_unseen_category_does_not_crash():
    frame = make_frame()
    columns = FEATURE_SETS["2_add_river_situation"]
    fitted = build_preprocessor(columns).fit(frame[columns])
    changed = frame[columns].copy()
    changed["position"] = "NEVER_SEEN"
    assert np.isfinite(np.asarray(fitted.transform(changed), dtype=float)).all()
