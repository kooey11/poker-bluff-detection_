# Paper Materials

Prepared by Claude Code for Aidan Koo and William Kim. **This is fact-checked material and an outline
for you to write from, not the paper.** Numbers come from `results/tables/`. Disclose how you use this
in `docs/ai_usage.md`. "Why" statements marked as interpretation are not established by these results.

## 1. Introduction and research question

**Question:** how accurately can machine learning distinguish river bluffs from value bets in No-Limit
Hold'em, using only information observable to an opposing player?

**Answer in one sentence:** among river bets that reached showdown, the primary model separates proxy
bluffs from value bets with test ROC-AUC 0.702 (95% CI 0.687–0.715). That is well above chance but far
from reliable.

Points to make:
* Why the river: all five community cards are known, so hand strength is exact.
* The label does not exist in the data, and building it is the main work of the project.
* Professor Cleary's feedback that results would hinge on label and feature quality shaped the design.

## 2. Background and related work

* **Ranca (2013)** studied bluff detection on computer agents from the 2012 competition. It looked at
  flop raises on three-suited flops, where all cards were available and bots were the players. AUC
  varied widely by agent. **How this project differs:** human players, the river, and cards that are
  only visible at showdown, which creates the selection problem Ranca's setting avoids.
* **Brown & Sandholm (2019)** introduced Pluribus. Its hands are our external sample.
* **Kim's PokerKit and the PHH dataset** made it possible to replay hands and validate pots.

You may want more related work than this. We only read the sources listed in the references.

## 3. Dataset and data preparation

| Stage (final sample) | Count |
|---|---:|
| Hands | 1,695,140 |
| Reached the river | 365,235 |
| Had a river bet or raise | 181,207 |
| River bets and raises | 200,171 |
| Bettor's cards revealed | 85,529 |
| Excluded as ambiguous | 33,767 |
| **Labeled** | **51,762** (13,831 bluffs, 37,931 value) |

* **Source:** HandHQ, real online hands, July 1–23, 2009, five sites, stakes $25NL–$1000NL.
* **Sampling:** 80 random files per site and stake folder, excluding pilot files.
* **IPN excluded:** stack sizes are recorded as infinity.
* **Pots:** from PokerKit replay, because simple arithmetic mishandles all-in calls.
* **Quality checks:** no duplicates, invalid cards, illegal bets or chip-accounting errors. 7 actions in
  6 hands failed replay. Full report: `results/tables/data_quality_report_final.md`.

Figure: `fig5_class_distribution.png`.

## 4. Bluff labeling methodology

Details are in `docs/labeling_method.md`.

* **Hand strength:** exact share of opponent holdings beaten, with ties counted as half.
* **Opponent range:** top Chen-score hands, 574 of 1,326 holdings (43%).
* **Rule:** bluff at HS ≤ 0.35, value at HS ≥ 0.85, and the middle excluded.
* **Thresholds were fixed** on a separate pilot sample before any model was trained.
* **Example worth including:** on `2s6sTs8s9s`, `JcQd` technically has a flush, because the board itself
  is one, yet scores only 0.35. Absolute hand rank would get this wrong.

**Proxy labels, not intent.** State this clearly.

### Finding: showdown selection bias

43% of river bets have known cards, because bluffs that work are never shown. Pluribus reveals every
hand, so it can test this. Thresholds were fixed before this analysis.

| Pluribus bettor | Bluff share at showdown | Bluff share, no showdown | Gap (95% CI) |
|---|---:|---:|---|
| Human | 33.6% (115/342) | 43.3% (279/645) | 9.6 points (3.3 to 15.9), p = 0.003 |
| Pluribus AI | 44.1% (30/68) | 44.4% (48/108) | 0.3 points (−14.7 to 15.4) |

This shows the bias exists and its direction for these elite players. It does not give the size of the
bias for 2009 online play. These intervals treat bets as independent, and they come from a few players.

### Finding: board features are partly built into the label

Hand strength is calculated from the board. A control replaces the bettor's cards with random cards,
which have no connection to the decision to bet. Validation data, logistic regression:

| Features | ROC-AUC, real labels | ROC-AUC, random cards |
|---|---:|---:|
| Bet-to-pot | 0.572 | 0.503 |
| River situation only | 0.685 | 0.502 |
| Betting history only | 0.624 | 0.510 |
| **Board only** | **0.564** | **0.590** |

Figure: `fig9_label_control.png`. The two label sets have different class balances, so this shows the
artifact is large but does not measure how much of the real-label signal it explains.

## 5. Feature engineering

Four groups, 39 features, in `docs/feature_dictionary.md`.

* Amounts are in big blinds, so stake cannot act as a hidden input.
* Feature code reads only an allowlist of observable columns.
* A test changes hidden values and confirms features do not move.
* Missing earlier-street bet sizes mean nobody bet, so they get an indicator and are not treated as zero.

## 6. Models and training

| Model | Frozen settings | Selection |
|---|---|---|
| Majority, stratified random | None | Baselines |
| Logistic regression | C = 0.01, no class weights | 10 settings |
| Random Forest | 300 trees, depth 24, leaf 5, balanced subsample weights | 32 settings, then tree count |
| Neural network | 128-64 hidden, ReLU, BCEWithLogitsLoss, Adam, learning rate 0.0003, early stopping | 6 settings |

* All settings were chosen by highest validation PR-AUC, a rule fixed before results were seen.
* The search barely mattered. PR-AUC ranged 0.468–0.472 for logistic regression.
* The network was chosen over your suggested 64-32 by less than its spread across random seeds.

## 7. Experimental setup

* 70/15/15 split with seed 42. Labeled-bet counts: 36,550 / 7,606 / 7,606.
* **Hands and bettors stay together.** With a hand-only split, 64% of held-out rows would come from
  bettors seen in training. Seen and unseen bettors scored about the same on validation, so we found
  no sign of models memorizing players. The stricter split remains primary.
* The **test set was opened once**, with code guards. `docs/methodology.md` was written first.
* Intervals resample whole bettors, because one player's bets are not independent.

## 8. Results

All on the test set unless stated. Full table: `results/tables/final_model_comparison.md`.

### Experiment A: models

| Model | Board | ROC-AUC (95% CI) | PR-AUC (95% CI) |
|---|---|---:|---:|
| Majority class | | 0.500 | 0.268 |
| Stratified random | | 0.493 | 0.265 |
| Logistic regression | No | 0.688 (0.673–0.701) | 0.443 (0.420–0.465) |
| Random Forest | No | 0.704 (0.690–0.717) | 0.458 (0.434–0.481) |
| **Neural network (primary)** | **No** | **0.702 (0.687–0.715)** | **0.462 (0.438–0.486)** |
| Logistic regression | Yes | 0.702 (0.687–0.714) | 0.453 (0.429–0.477) |
| Random Forest | Yes | 0.715 (0.701–0.727) | 0.483 (0.459–0.506) |
| Neural network | Yes | 0.722 (0.707–0.734) | 0.484 (0.458–0.509) |

Forest and network beat logistic regression in every paired comparison, by 0.014–0.020 ROC-AUC. Those
gains are small. The forest and network are effectively tied.

Figures: `fig1_model_comparison.png`, `fig2_confusion_matrices.png`, `fig3_roc_curves.png`, `fig4_pr_curves.png`.

### Experiment B: feature groups

ROC-AUC gain at each step, paired on the same rows (`results/tables/experiment_b_gains_test.csv`):

| Added | Logistic | Forest | Network |
|---|---:|---:|---:|
| Bet-to-pot alone (starting score) | 0.582 | 0.600 | 0.588 |
| + River situation | +0.088 | +0.079 | +0.094 |
| + Betting history | +0.018 | +0.026 | +0.020 |
| + Board (see the control above) | +0.014 | +0.011 | +0.020 |

All these gains have intervals that exclude zero. Figures: `fig7_feature_groups.png`, `fig6_feature_importance.png`.

Feature importance (validation, forest with all features): `river_bet_bb`, `action_type` and `bet_to_pot`
rank highest. Group importance: river situation 0.150, betting history 0.075, board 0.030, bet-to-pot
alone 0.020. Importance understates correlated features, and it shows reliance, not cause.

### Experiment C: thresholds (primary model)

| Threshold | Precision | Recall | F1 | Accuracy |
|---:|---:|---:|---:|---:|
| **0.30 (chosen on validation)** | 0.411 | 0.593 | 0.485 | 66.3% |
| 0.40 | 0.487 | 0.328 | 0.392 | 72.7% |
| 0.50 | 0.584 | 0.167 | 0.260 | 74.5% |
| 0.60 | 0.670 | 0.076 | 0.137 | 74.2% |
| 0.70 | 0.849 | 0.022 | 0.043 | 73.7% |

**Why accuracy misleads:** always predicting value scores 73.2% and finds no bluffs. The chosen threshold
scores lower on accuracy but finds 59.3% of bluffs. Figure: `fig8_thresholds.png`. 0.30 was also the lowest
threshold tried, so a lower one could have scored higher on F1.

### Experiment D: label sensitivity (primary model)

Values are in `results/tables/final_label_sensitivity.csv`. Row sets differ, so this is descriptive.

| Labels | ROC-AUC, no board | ROC-AUC, with board |
|---|---:|---:|
| Strict (0.25 / 0.90) | 0.723 | 0.740 |
| Primary (0.35 / 0.85) | 0.702 | 0.722 |
| Loose (0.50 / 0.80) | 0.693 | 0.711 |
| Uniform range (0.35 / 0.85) | 0.683 | 0.720 |

Figure: `fig10_label_sensitivity.png`.

### External check on Pluribus (primary model)

| Pluribus subset | Bets | ROC-AUC | Mean predicted bluff | Actual bluff share |
|---|---:|---:|---:|---:|
| All labeled | 1,163 | 0.632 | 0.284 | 0.406 |
| Human, reached showdown | 342 | 0.667 | 0.293 | 0.336 |
| Human, no showdown | 645 | 0.616 | 0.279 | 0.433 |

Report these as descriptive only. There are just six players, so the saved intervals are not reliable.

## 9. Discussion

Supported by results:
* Observable betting carries real information about this proxy label, but not enough for confident calls.
* Most of the signal is in the river situation. Bet-to-pot alone is weak.
* Added complexity gives small gains. Label and feature choices had larger effects than model choice.
  For example, moving from bet-to-pot alone to the river situation adds about 0.09, while the best model
  choice adds about 0.02.
* The label control and selection-bias test show why data checks mattered here.

Interpretation, not established:
* River raises and large bets may rarely be bluffs because players are cautious with weak hands.
* The drop on Pluribus may reflect elite players being harder to read, but era and format also differ.

## 10. Limitations

Use `docs/limitations.md`. Most important:

1. Models learn from bets that **reached showdown**, while a player deciding to call wants the odds before knowing that.
2. Labels are proxies, based on one opponent with a fixed range.
3. Board features are partly built into the label.
4. Data covers three weeks of 2009 online play, sampled evenly across folders.
5. About 6% of bets reaching showdown have no cards shown, and they are probably not random.
6. An unexplained result: a forest trained on shuffled labels scores 0.527, not 0.5. Evidence points to
   structure in the features and not a bug, but the cause is unknown.

## 11. Conclusion

Keep it to what was found. Do not claim that results generalize to all bluffs, or that the model detects intent.

## 12. References

Check each one before submitting. Items marked **verify** could not be fully confirmed.

* Brown, N., & Sandholm, T. (2019). Superhuman AI for multiplayer poker. *Science*, 365(6456), 885–890.
* Chen, B. The Chen formula. Reported as published in Krieger, L. *Hold'em Excellence*. **Verify:** confirmed
  only from secondary sources, and the rules used here were not checked against the book.
* Kim, J. (2025 or 2023). PokerKit: A comprehensive Python library for fine-grained multivariant poker game
  simulations. *IEEE Transactions on Games*. DOI 10.1109/TG.2023.3325637. **Verify:** one catalog lists 17(1),
  32–39, March 2025. Check IEEE Xplore.
* Kim, J. A Dataset of Poker Hand Histories, version 3. Zenodo, record 17136841. CC BY 4.0. **Verify** the preferred form on the record page.
* Ranca, R. (2013). Identifying features for bluff detection in No-Limit Texas Hold'em. *AAAI Workshop on Computer Poker and Imperfect Information*.
* scikit-learn and PyTorch: use the citations each project recommends.
* `phevaluator` (HenryRLee/PokerHandEvaluator): cite as software.

## 13. AI usage disclosure

Start from `docs/ai_usage.md`. Your proposal said AI might help explain, debug and review, while the actual
use was far larger, so describe what actually happened. Say who wrote the final paper text.
