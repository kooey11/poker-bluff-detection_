# Presentation Outline

Follows the required outline. Figures are in `results/figures/`. Check your time limit: the syllabus lists
these as lightning talks, so the notes are short. All results are from the test set unless a slide says otherwise.

## 1. Can AI Detect Poker Bluffs?

Aidan Koo and William Kim, DS340.

## 2. Why bluff detection is interesting

* You can see bets and cards on the table, but never the opponent's hand.
* A bluff is an attempt to mislead on purpose. Can patterns in betting give it away?
* The harder problem turned out to be the data: nobody labels bluffs.

## 3. Research question

How accurately can machine learning distinguish river bluffs from value bets, using only what an opponent can see?

**Short answer:** ROC-AUC about 0.70 among bets reaching showdown. Better than chance, but not reliable.

## 4. Dataset and labeling process

Figure: `fig5_class_distribution.png`

* 1.7 million real 2009 online hands, leading to 51,762 labeled river bets.
* Label from hand strength: bluff if it beats at most 35% of plausible hands, value if at least 85%.
* Thresholds fixed on separate pilot data. These are proxy labels, not intent.

**Two problems we found and measured:**

1. **Showdown bias.** Successful bluffs are never shown. In Pluribus, which reveals all hands, the labeled
   bluff share for human bettors is 33.6% at showdown and 43.3% without one.
2. **Board features leak through the label.** Figure: `fig9_label_control.png`. Board features predict labels
   made from *random* cards at about 0.59, at least as well as real labels (0.56). Other features score about 0.50.

## 5. Features and models

* Bet size, river situation, betting history, board: 39 features, all checked as observable.
* Hole cards can never reach the model, and tests enforce this.
* Logistic regression, Random Forest and a small neural network, against baselines.
* Players kept separate across train, validation and test. Test set opened once.

## 6. Results and visualizations

Figure: `fig1_model_comparison.png`

* Primary model: ROC-AUC 0.702, PR-AUC 0.462, against 0.500 and 0.268 for the baseline.
* Complex models beat logistic regression, but only by 0.014–0.020.

Figure: `fig7_feature_groups.png`

* River situation adds about 0.09. Betting history adds about 0.02.
* The board gain is shaded because it is not evidence about behavior.

Figure: `fig8_thresholds.png`

* Always guessing "value" gets 73.2% accuracy and finds no bluffs.
* At the chosen threshold, accuracy is 66.3%, and the model finds 59% of bluffs. Accuracy alone misleads.

**Live demo, optional:** `python -m src.demo --n 3`. Examples are random, and the model does get some wrong.

## 7. What we learned

* The professor was right: labels and features mattered more than the model. River situation adds about
  0.09, while the best model choice adds about 0.02.
* A good score can come from how a label is built, so test for that.
* Controls caught things that metrics alone would have hidden.

## 8. Limitations and conclusion

* The model learns from bets that reached showdown, not all bets. On Pluribus, ROC-AUC falls to 0.632.
* Labels are proxies, and the data is three weeks of 2009 online play.
* **Conclusion:** observable betting carries real but limited information about this bluff proxy.
  It is not a bluff detector you could rely on at the table.

## Likely questions

| Question | Short answer |
|---|---|
| Why not use the board if it improves the score? | It predicts labels from random cards too, so the gain can't be credited to behavior. We report both |
| Why a no-board primary model? | Fixed before opening the test set, for that reason |
| Why not use all the data? | Cards are only visible at showdown, and we sampled for balance across sites and stakes |
| Is 0.70 good? | Better than chance, but modest. Professor Cleary predicted this could be hard |
| How do you know there's no leakage? | Allowlist, leakage tests, shuffled-label checks, and a split with no shared players |
| What was AI's role? | See `docs/ai_usage.md`. State it plainly |
