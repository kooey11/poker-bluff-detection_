# Labeling Method

**Status:** final for this project. These rules are in `config.yaml` and were fixed on
2026-11-05, from poker reasoning and a separate pilot sample, before any model was trained.
They must not be changed based on model or test results.

Labels are **proxies** based on hand strength. They do not record what a player intended.
A weak hand may be a misjudged value bet, and a strong hand may have been bet for other reasons.

## Which actions can be labeled

The unit is one river bet or raise. Labeling needs the bettor's cards, so it uses bets where:

1. The hand reached the river with five valid board cards.
2. PokerKit could replay the hand as legal.
3. The bettor's hole cards were revealed.

## Hand strength

For the bettor's hole cards on the final board, we enumerate every opponent holding in a range:

    HS = (holdings beaten + 0.5 × holdings tied) / holdings considered

This is exact, with no sampling. Using HS instead of absolute hand rank matters. For example,
on the board `2s6sTs8s9s` a bettor holding `JcQd` technically has a flush, because the board
itself is one, yet it scores only 0.35.

## Opponent range

* **Primary, Chen range:** starting hands at or above a Chen score cut-off. This keeps 574 of
  1,326 holdings (43%) before removing blocked cards. It is a rough stand-in for hands that
  reach the river, since opponents are not holding random cards.
* **Sensitivity, uniform range:** all unblocked holdings.

Simplifications: the range ignores how the betting narrows it, and it assumes one opponent
even in multiway pots.

## Rules

Primary scheme, `chen_35_85`:

| Label | Rule |
|---|---|
| Bluff (1) | HS ≤ 0.35: loses to about two-thirds of plausible hands, so it can rarely expect a call from worse |
| Value (0) | HS ≥ 0.85: beats the large majority of plausible hands |
| Excluded | 0.35 < HS < 0.85: ambiguous |

## Alternative schemes for Experiment D

Defined before any model was trained. Counts are from the final HandHQ sample.

| Scheme | Range | Bluff if HS ≤ | Value if HS ≥ | Bluff | Value | Bluff share |
|---|---|---:|---:|---:|---:|---:|
| `chen_35_85` (primary) | Chen | 0.35 | 0.85 | 13,831 | 37,931 | 26.7% |
| `chen_strict_25_90` | Chen | 0.25 | 0.90 | 10,826 | 28,468 | 27.6% |
| `chen_loose_50_80` | Chen | 0.50 | 0.80 | 19,684 | 45,148 | 30.4% |
| `uniform_35_85` | Uniform | 0.35 | 0.85 | 10,665 | 43,450 | 19.7% |

## Exclusions in the final sample

From 200,171 river actions (`results/tables/data_quality_report_final.md`). The reason for each
excluded action is in `data/interim/final_excluded_actions.csv`, and each excluded hand is in
`data/interim/final_excluded_hands.csv`.

| Reason | Actions |
|---|---:|
| Cards never revealed: no showdown | 108,811 |
| Ambiguous hand strength | 33,767 |
| Reached showdown but cards not shown | 5,831 |
| **Labeled** | **51,762** |

A further 7 actions in 6 hands failed PokerKit replay and never reached this stage.

## Checks on the labels

**Made hands.** In labeled training bets, all high-card hands are bluffs and nearly all straights
and better are value bets. A pair can be either, depending on the board:

| Made hand | Bluff | Value |
|---|---:|---:|
| High card | 3,757 | 0 |
| Pair | 4,990 | 812 |
| Two pair | 726 | 4,156 |
| Trips | 261 | 5,487 |
| Straight | 9 | 6,037 |
| Flush | 7 | 4,869 |
| Full house | 0 | 4,831 |
| Quads | 4 | 514 |
| Straight flush | 0 | 90 |

We inspected examples of strong made hands labeled as bluffs, such as quads and flushes. Those
we read were cases where the board itself made the hand, so the label was reasonable.

**Label control.** Hand strength is partly determined by the board, so the label has a built-in
link to board features. See `docs/limitations.md`.

**Class balance.** This depends on reaching showdown and on the thresholds. It is not an
estimate of how often players bluff.
