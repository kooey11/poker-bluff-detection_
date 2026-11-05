# Methodology

## Population and target

Each example is one river bet or raise in No-Limit Hold'em, labeled bluff (1) or value (0) by the
rules in `docs/labeling_method.md`. Labels exist only for bets with revealed cards, so the HandHQ
models estimate the probability of a proxy bluff label **given that the bet reached showdown**.

## Data separation

| Data | Used for |
|---|---|
| Pilot files | Choosing label thresholds. Never in the final dataset |
| Training split, 70% | Fitting models and preprocessing |
| Validation split, 15% | Choosing settings and thresholds, and early stopping |
| Test split, 15% | One final evaluation |
| Pluribus | Selection-bias analysis and an external check. Never used for training |

Splits use seed 42 and keep all actions from one hand, and all actions by one bettor, together.

## Frozen before the test set was opened

Written after the validation experiments and before any test row was read. The exact values and
file hashes are in `results/frozen_choices.json`.

| Choice | Frozen value | Rule |
|---|---|---|
| Label scheme | `chen_35_85` | Fixed before any model was trained |
| Logistic regression | C = 0.01, no class weights | Highest validation PR-AUC |
| Random Forest | 300 trees, depth 24, leaf 5, balanced subsample weights | Highest validation PR-AUC |
| Neural network | 128-64 hidden units, learning rate 0.0003 | Highest validation PR-AUC |
| Thresholds | Logistic 0.30, Forest 0.40, Network 0.30 (for both feature sets) | Highest validation F1 |
| Primary model | Neural network, no board features | Highest validation PR-AUC without board features |
| Comparison | The same model with all features | Reported side by side |

Two limits of these choices are known in advance:

* The primary model won by a narrow margin (PR-AUC 0.474 vs 0.470 for the forest), which is within
  the network's spread across random seeds. The forest and network are best regarded as tied.
* The logistic regression and network thresholds sit at the lowest value tried.

## How test results will be judged

Fixed before opening the test set:

1. **Headline:** the primary model's ROC-AUC and PR-AUC with bettor-resampled 95% intervals, compared
   with the baselines.
2. **More complex models:** a model beats logistic regression only if the paired 95% interval for
   the difference excludes zero. A difference this small may still not matter in practice.
3. **Feature value:** the same paired test for each step of Experiment B.
4. **Board features:** any gain is reported beside the label control. It is not claimed as evidence
   about player behavior.
5. **Label sensitivity:** described by how much ROC-AUC moves across the four label schemes. Because
   the row sets differ, this is descriptive and has no formal test.
6. **Pluribus:** an external check of how scores transfer to a different population, including bets
   that never reached showdown. A fall in performance there will be reported as it is.
7. **No changes afterward.** Whatever the test set shows gets reported. If an error is found later,
   it gets disclosed along with the original results.

## Reproducing

See `README.md`. In a clean copy with a fresh environment, `run_pipeline.sh` rebuilt everything from the raw
hands. All generated result tables present in both matched byte for byte, and predictions matched to within
4e-16. `src/run_experiments.py` refuses to read test rows unless the frozen file exists,
the code and config are unchanged, and retrained models match their frozen validation predictions.
