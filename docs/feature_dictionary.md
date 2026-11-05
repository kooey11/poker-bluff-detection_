# Feature Dictionary

Every feature is computed by `src/feature_engineering.py`, which can only read an explicit
allowlist of observable columns. "Why it might help" is a hypothesis, not a finding.

Amounts are in big blinds (BB) so that stake level does not act as a hidden input.

**Dataset support:** every feature is supported on the non-IPN HandHQ sites and on Pluribus.
Stack-based features cannot be computed for IPN, which records stacks as `inf`. That is one
reason IPN is excluded. See `docs/data_source.md`.

## Group A: Bet size

| Feature | Definition | Calculation | Why it might help |
|---|---|---|---|
| `bet_to_pot` | Bet size relative to the pot | Chips this action adds ÷ pot before the action, including chips already bet on the river | Players may size bluffs and value bets differently |

## Group B: River situation

| Feature | Definition | Calculation | Why it might help |
|---|---|---|---|
| `river_bet_bb` | Bet amount | Chips this action adds ÷ big blind | Absolute size may signal commitment |
| `pot_before_bb` | Pot before the action | Replayed pot ÷ big blind | Larger pots tend to mean stronger ranges |
| `position` | Seat at the table | SB, BB, EP, MP, CO or BTN, from PHH seat order | Late position may make bluffing more attractive |
| `action_type` | Bet or raise | Raise if anyone already bet on the river | River raises may be rarely bluffs |
| `n_active_players` | Players still in the hand | Not folded at the decision, counting all-in players | Bluffing several opponents is harder |
| `n_players_dealt` | Players at the start of the hand | Length of the player list | Full tables and short tables play differently |
| `bettor_in_position` | Bettor is the last active seat | Seat is the highest active seat | Acting last gives extra information |
| `is_all_in` | The bet uses the whole stack | Stack after the action is 0 | Stack limits can distort bet size |
| `stack_before_bb` | Bettor's remaining stack | Replayed stack ÷ big blind | Limits the possible bet |
| `stack_to_pot` | Stack compared with the pot | Stack ÷ pot before the action | Low values leave little room to apply pressure |
| `amount_to_call_bb` | Chips needed just to call | Highest river bet minus bettor's river chips, ÷ big blind | Separates large re-raises from small ones |

## Group C: Previous betting behavior

Counts cover only actions before the river. A preflop `cbr` is a raise. After the flop, a
street's first `cbr` is a bet and any later one is a raise.

| Feature | Definition | Calculation | Why it might help |
|---|---|---|---|
| `n_prev_bets` | Streets opened with a bet | Flop had any aggression + turn had any aggression | Measures how contested the hand was |
| `n_prev_raises` | Raises before the river | Preflop raises + later aggression on the flop and turn | Heavily raised pots usually hold stronger hands |
| `flop_aggression` | Bets and raises on the flop by anyone | Count | Table-wide flop pressure |
| `turn_aggression` | Bets and raises on the turn by anyone | Count | Table-wide turn pressure |
| `bettor_flop_aggression` | Bettor's own flop bets and raises | Count | Continued aggression tells a consistent story |
| `bettor_turn_aggression` | Bettor's own turn bets and raises | Count | Same |
| `bettor_preflop_aggression` | Bettor's own preflop raises | Count | Hints at preflop strength |
| `bettor_was_last_aggressor` | Bettor made the last pre-river aggressive action | Compare the last `cbr` before the river with the bettor | Following through vs newly leading |
| `bettor_was_preflop_aggressor` | Bettor made the last preflop raise | Same, preflop only | Preflop raisers keep a stronger perceived range |
| `no_aggression_before_river` | Nobody bet or raised before the river | True if no pre-river `cbr` | Limped, checked-down pots |
| `betting_line` | Compact betting sequence | Two letters for flop and turn. A: bettor aggressive; P: only others aggressive; C: checked through | A readable version of the sequence, with 9 possible values |
| `flop_last_bet_to_pot` | Last flop bet or raise size | Chips added ÷ pot at that moment. **Missing if no flop bet** | Earlier sizing may reveal a plan |
| `turn_last_bet_to_pot` | Last turn bet or raise size | Same, **missing if no turn bet** | Same |

## Group D: Community cards

These use only the five public cards. `src/label_control.py` measures how much of their
signal is built into the labels, because hand strength is also calculated from the board.

| Feature | Definition | Calculation | Why it might help |
|---|---|---|---|
| `n_paired_ranks` | Ranks appearing at least twice | Count | Paired boards change which hands are possible |
| `n_distinct_suits` | Suits on the board | Count, 1–4 | Flush potential |
| `flush_possible` | A flush can be made | Any suit appears at least 3 times | Good cards to represent as a bluff |
| `four_flush` | Four or more of a suit | Any suit appears at least 4 times | One card can make a flush |
| `straight_possible` | A straight can be made | Any five-rank window has at least 3 board ranks, with the ace also low | Good cards to represent as a bluff |
| `max_cards_in_straight_window` | How connected the board is | Largest number of board ranks in any five-rank window | Finer version of the above |
| `board_paired` | Any rank repeats | True or false | Full houses are possible |
| `board_trips` | A rank appears 3 or more times | True or false | Rare, unusual boards |
| `highest_board_rank` | Highest card | 2–14, where ace = 14 | High cards connect with more starting hands |
| `n_broadway_cards` | Cards ten or higher | Count | Same |
| `river_pairs_board` | The river matches an earlier card | True or false | Late changes to what beats what |
| `river_is_overcard` | The river is the new highest card | Above all four earlier cards | A scare card |
| `river_completes_flush` | The river makes exactly a three-flush | Turn had two of the river's suit | A scare card |
| `river_completes_straight` | The river first makes a straight possible | Window reaches 3 only on the river | A scare card |

## Missing values and encoding

| Case | Handling | Why |
|---|---|---|
| `flop_last_bet_to_pot`, `turn_last_bet_to_pot` | Median fill plus an "is missing" indicator | No bet happened. Zero would falsely imply a real zero-sized bet |
| Skewed amounts | `log1p`, then scaling | A few huge pots would otherwise dominate |
| `position`, `action_type`, `betting_line` | One-hot encoding, ignoring unseen values | Categories have no numeric order |

All of this happens in `build_preprocessor`, which goes inside a scikit-learn Pipeline so that
it is fitted on training data only.

## Deliberately not features

| Column | Why not |
|---|---|
| Hole cards, hand strength, made-hand category | Hidden information used to build labels |
| Reached showdown, later actions | Happen after the decision |
| `bettor_id`, `table`, `hand_id` | Identity would let a model memorize rather than generalize |
| `source`, `stake` | Site and stake effects would not transfer to other games |
| `winnings` | Happens after the decision, and unreliable |
| Full `action_sequence` text | Too many unique values. `betting_line` summarizes it |
