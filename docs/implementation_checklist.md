# Implementation Checklist

Final project due **December 8, 2026**. Dates below are suggested targets. This checklist
was added beyond the planned folder structure at the team's request for one.

## Phase 1: Dataset feasibility (target Nov 5–6)

- [x] Read proposal and syllabus
- [x] Verify sources are accessible, and record license and size
- [x] Confirm real No-Limit Hold'em hands, and which fields can be extracted
- [x] Download a reproducible sample with checksums
- [x] Parse real hands, with pots validated by PokerKit replay
- [x] Parser tests, using hand-worked synthetic hands and real-data identities
- [x] Measure label yield on the pilot sample
- [x] Measure showdown selection bias using Pluribus
- [x] Aidan approved the showdown-only scope (Nov 5). William should confirm too

## Phase 2: Labeling and features (done Nov 5)

- [x] Download the final sample, excluding `docs/pilot_files.csv`
- [x] Finalize labeling rules and record a reason for each exclusion
- [x] Define alternative thresholds for Experiment D
- [x] Control: how well do board features predict labels on random hole cards?
- [x] `src/feature_engineering.py`: groups A–D, in big-blind units
- [x] `docs/feature_dictionary.md`
- [x] `src/data_validation.py` and data quality report
- [x] `tests/test_features.py`, `tests/test_leakage.py`
- [x] Assertion blocking `label__` and `post__` columns from model inputs
- [x] `src/split_data.py`: 70/15/15, seed 42, grouped by hand and bettor
- [x] Measure bettor overlap for hand-level and player-level grouping
- [x] `notebooks/exploratory_analysis.ipynb`, training data only

## Phase 3: Baseline models (done Nov 5)

- [x] `src/load_data.py`: test set refused unless explicitly allowed
- [x] `src/evaluate.py`: shared metrics, with intervals that resample bettors
- [x] `src/train_baselines.py`: majority and stratified random
- [x] `src/train_logistic.py`: Pipeline and ColumnTransformer, small search
- [x] Pipeline runs end to end on validation data only
- [x] Shuffled-label check
- [x] Compare validation results for the player-disjoint and hand-only splits
- [x] Extend the label control to all feature groups

## Phase 4: Advanced models (done Nov 5)

- [x] `src/train_random_forest.py`: small search, permutation importance on validation
- [x] Add PyTorch to `requirements.txt`
- [x] `src/train_neural_network.py`: BCEWithLogitsLoss, Adam, early stopping, spread across seeds
- [x] `src/evaluate.py`: paired comparison against logistic regression
- [x] `src/check_shuffled_labels.py`: shuffled-label check for all models
- [x] Seen vs unseen bettors for the forest and network
- [x] Rerun confirmed that result tables reproduce exactly

## Phase 5: Experiments (done Nov 5)

- [x] Finalize models and thresholds using validation data only (`results/frozen_choices.json`)
- [x] A: model comparison, with and without board features
- [x] B: feature ablation across four feature sets
- [x] C: classification thresholds 0.30–0.70
- [x] D: label sensitivity across four schemes
- [x] External check on Pluribus: bets with and without showdown
- [x] Open the test set once, after all choices were frozen

## Phase 6: Deliverables (done Nov 5)

- [x] All 8 required figures and tables, from computed results, plus 2 extra figures
- [x] `src/make_figures.py`, `src/save_primary_model.py`, `run_pipeline.sh`
- [x] Demo script: held-out situations, proxy label, probability, predicted class
- [x] `docs/methodology.md`, final `docs/limitations.md`, `docs/ai_usage.md`
- [x] Paper materials following the outline: `docs/paper_materials.md`
- [x] Presentation materials following the outline: `presentation/presentation_outline.md`
- [x] Reproduce in a clean copy and fresh environment, from raw hands (Nov 5)

## Still to do by the team

- [ ] William confirms the showdown-only scope
- [ ] Ask Professor Cleary how the AI policy applies to this project
- [ ] Review the code until you can explain it, and fill in `docs/ai_usage.md`
- [ ] Verify the marked references
- [ ] Write the final paper
- [ ] Build slides and practice the talk
- [ ] Submit by December 8
