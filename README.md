# Can AI Detect Poker Bluffs? (Week 3)

DS340 final project by Aidan Koo and William Kim, Boston University.

**Question:** How accurately can machine learning distinguish river bluffs from value
bets in No-Limit Texas Hold'em, using only information observable to an opposing player?

## Current Progress (Through Week 3)

- [x] **Week 1:** Downloaded HandHQ poker hand histories from Zenodo, built the `PokerKit` parser to extract hands reaching the river, and completed initial EDA (`notebooks/exploratory_analysis.ipynb`).
- [x] **Week 2:** Implemented rule-based proxy bluff/value labeling from revealed showdown hole cards (`src/label_bluffs.py`) and engineered observable table/betting features (`src/feature_engineering.py`).
- [x] **Week 3:** Built deterministic train/validation/test splits (`src/split_data.py`), data validation checks (`src/data_validation.py`), dummy/heuristic baselines (`src/train_baselines.py`), and our initial **Logistic Regression baseline** (`src/train_logistic.py`).
- [ ] **Week 4 (Next):** Train Random Forest and Neural Network models and tune hyperparameters.
- [ ] **Week 5:** Run full model/feature comparisons and generate final figures.
- [ ] **Week 6:** Final test-set evaluation, paper write-up, and presentation.

Each example is one river bet or raise, labeled `1` for bluff and `0` for value. Labels are rule-based proxies built from revealed hole cards at showdown, and those cards are strictly excluded from model features.

## Data

[Poker Hand Histories](https://zenodo.org/records/17136841) (CC BY 4.0): real 2009 online hands from HandHQ. Raw data is not committed to Git.

## Setup

Requires **Python 3.11 or later** (required by `PokerKit`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt