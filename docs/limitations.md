# Limitations

This is a working document. Later phases will add to it.

## Showdown selection bias (measured)

We can only see a HandHQ bettor's cards if the hand reaches showdown. In the pilot,
just 43% of river bets had known cards. Most of the rest won uncontested, so their
cards were never shown.

A bluff that works is never shown, so we expected showdown data to undercount bluffs.
Pluribus lets us test this, because it reveals every hand.

Thresholds were fixed before this analysis: Chen range, bluff at HS ≤ 0.35, value at
HS ≥ 0.85. Values come from `results/tables/pluribus_selection_bias_chen.csv`.

| Bettor | Reached showdown | Bluffs / labeled | Bluff share |
|---|---|---:|---:|
| Human | Yes | 115 / 342 | **33.6%** |
| Human | No | 279 / 645 | **43.3%** |
| Pluribus AI | Yes | 30 / 68 | 44.1% |
| Pluribus AI | No | 48 / 108 | 44.4% |

For humans the gap is 9.6 percentage points (95% CI 3.3 to 15.9, two-proportion
z-test p = 0.003). The uniform range shows a similar gap (8.9 points, p = 0.004).
There is no visible gap for the AI, though with so few bets the interval is wide
(0.3 points, 95% CI −14.7 to 15.4).

**What this means for our claims:**

* The HandHQ model learns P(bluff | bet, **reached showdown**), not P(bluff | bet).
* An opponent deciding whether to call wants the second quantity.
* HandHQ class balance must not be reported as how often players bluff.
* Pluribus is a small sample of elite players and an AI. It shows that the bias
  exists and its direction. It does not give the size of the bias for 2009 online play.

## Board features are partly built into the label (measured)

Hand strength is calculated from the board, so board features can predict the label without
learning anything about how people bet. `src/label_control.py` tests this by keeping each real
board and bet but replacing the bettor's cards with random unseen cards. Those cards have no
connection to the decision to bet.

Validation AUC, training and validation data only (`results/tables/label_control.csv`). Intervals
are bootstrap 95% intervals that resample whole bettors.

| Features | Logistic: real labels | Logistic: random cards | Forest: real labels | Forest: random cards |
|---|---:|---:|---:|---:|
| Bet-to-pot | 0.572 | 0.503 (0.488–0.518) | 0.596 | 0.513 (0.497–0.530) |
| River situation (Group B) | 0.685 | 0.502 (0.488–0.517) | 0.696 | 0.499 (0.484–0.514) |
| Betting history (Group C) | 0.624 | 0.510 (0.495–0.526) | 0.627 | 0.508 (0.493–0.525) |
| **Board only (Group D)** | 0.564 | **0.590 (0.577–0.605)** | 0.569 | **0.603 (0.590–0.618)** |
| Bet + situation + history | 0.704 | 0.509 (0.495–0.525) | 0.712 | 0.508 (0.494–0.524) |
| **All features** | 0.714 | **0.590 (0.576–0.604)** | 0.717 | **0.600 (0.587–0.613)** |

* **Non-board features pass.** They score near 0.5 on random cards, as they should, and clearly
  higher on real labels. Their signal does not come from how the label is built.
* **Board features do not.** They predict labels from random cards at least as well as real labels.
* The forest settings here are fixed for this control. They are not the tuned Phase 4 model.

**What this means for our claims:** a performance gain from adding board features in Experiment B
cannot be read as the model learning about bluffing behavior. It may only reflect how the label
is built. The two label sets have different class balances (about 77% vs 27% bluffs), so these
AUCs show that the artifact is large. They do not measure exactly how much of the real-label
signal it explains.

Passing this control does not make non-board signal a measure of intent. Those features still
predict a proxy label, among bets that reached showdown.

## Comparing models

The test results in `results/tables/experiment_*_test.csv` give the fair estimates.
Everything below on validation choices explains how those models were selected.

Validation values come from `results/tables/model_comparison_validation.csv`.

* **Thresholded metrics are not directly comparable.** The chosen forest uses class weighting and the
  other two models do not, so its probabilities are not on the same scale. ROC-AUC and PR-AUC are the
  fair comparison. The chosen thresholds also trade accuracy for recall: the primary model's test
  accuracy is 66.3%, below the 73.2% from always predicting value, and it finds 59.3% of bluffs.
* **Validation scores were slightly optimistic.** Settings were chosen on validation data, and the
  network also stops early on it. Primary model ROC-AUC was 0.714 on validation and 0.702 on test.
* **Differences in the search are small.** The forest's top two settings differ by 0.0001 PR-AUC.
  The network's settings differ by less than its spread across random seeds, and the chosen
  network's seed 42 was the best of five seeds (PR-AUC 0.4795 to 0.4878).

## Feature importance

Permutation importance measures what one model relies on, not what causes bluffing. It understates
correlated features, because the model can fall back on a partner when one is shuffled. For example,
`river_bet_bb`, `bet_to_pot` and `pot_before_bb` are closely related. Group importance reduces this
problem but does not remove it. Importance for board features also includes the artifact above.

## Shuffled-label check

Training on shuffled labels should leave nothing to learn (`results/tables/shuffled_label_check.csv`,
20 runs per model). Logistic regression (mean AUC 0.499) and the network (0.490) sit near 0.5. The
forest does not (0.527, standard error 0.002). Scored against shuffled validation labels, all three
are near 0.5 (0.501, 0.493, 0.498), which points to structure in the features and not a bug passing
training labels through. We did not establish the exact cause. An initial explanation based on leaf
sizes did not hold up when repeated with a different forest.

## External check on Pluribus

Frozen models were scored on 1,163 labeled Pluribus bets (`results/tables/pluribus_external.csv`).

* **Scores do not fully transfer.** Primary model ROC-AUC is 0.702 on the HandHQ test set and 0.632 on
  Pluribus. Pluribus differs in player skill, era and format, so this cannot separate those causes.
* **The showdown bias appears in the predictions.** For human bettors with no showdown, the primary
  model's mean predicted bluff probability is 0.279, against an actual labeled share of 0.433. At
  showdown, it is 0.293 against 0.336. Scores are lower on bets with no showdown (0.616 vs 0.667).
* **Intervals on this table are not trustworthy.** They resample bettors, and Pluribus has only six.
  The interval for the single Pluribus bot is meaningless (it shows one value). Treat the point
  estimates as descriptive.
* **Pluribus could not be used to compare models here.** Logistic regression scores higher than the
  network on Pluribus (0.662 vs 0.632), but no paired test was planned or run.

## Other known exclusions

About 6% of bets whose bettor reached showdown have no cards shown (5,831 of 91,360 in the
final sample). These bets are excluded because we cannot label them. They are
probably not random, since a player who has lost may choose not to show.

## Data notes

* The sample takes equal file counts from each site and stake folder. It is balanced across
  folders, not proportional to real traffic.
* Bluff share differs by stake (21.8% to 29.7% in training), and stake is deliberately not a feature.
* A few bets are tiny all-ins with almost no chips left: 39 training rows are under 1 big blind.
  These are not real sizing choices. They are kept because they are too few to affect results.
* Six hands have no recorded hand number. They are kept because their contents are unique and our
  IDs come from file paths.

## Labels are proxies

Labels describe hand strength, not intent. A weak hand may be a misjudged value bet,
and a strong hand may have been bet for other reasons.

The hand strength measure also assumes a single opponent with a fixed range. It ignores
how the betting narrows that range, and it ignores multiway pots.
