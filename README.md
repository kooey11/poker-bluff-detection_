# Can AI Detect Poker Bluffs?

Aidan Koo and William Kim's DS340 final project.

In poker, you can see how an opponent bets, but never their cards. We wanted to know whether a
model could spot a bluff from betting patterns alone. So we took river bets and raises from real
No-Limit Texas Hold'em hands and trained models to call each one a bluff or a value bet, using only
what the opponent at the table could have seen.

## What we found

Our main model reaches a ROC-AUC of **0.702** on the test set (95% CI 0.687 to 0.715), where 0.5 is
a coin flip. That's clearly better than guessing, but nowhere near reliable enough to use at a real
table. The full comparison is in
[results/tables/final_model_comparison.md](results/tables/final_model_comparison.md).

A few things to keep in mind:

- **Bluffs here are defined by hand strength.** Nobody records whether a bet was a bluff, so we
  labeled bets using the strength of the bettor's hand. That tells us how weak the hand was, not
  what the player intended.
- **Only bets that reached showdown are labeled.** Cards are only revealed when someone calls, so
  the results describe those bets, not every bet.
- **The model never sees the bettor's cards.** They're used to create the labels and nothing else,
  and the tests check this.

## Data

We used the [Poker Hand Histories](https://zenodo.org/records/17136841) dataset (CC BY 4.0): real
online hands from 2009, plus 10,000 hands played by the Pluribus poker bot, which we used to measure
how much the showdown-only labels skew the results. The raw data is too big for Git, so the pipeline
downloads it for you.

## Setup

You'll need **Python 3.11 or later**, because PokerKit requires it.

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Running it

Run everything from the project root. This one command downloads the data and rebuilds everything,
through to the figures and tests:

```bash
PYTHON=python ./run_pipeline.sh
```

It takes about 15 to 30 minutes, plus a download of about 1.3 GB (only the files we need from the
20 GB archive). If you already have `data/raw`, you can skip the download:

```bash
SKIP_DOWNLOAD=1 PYTHON=python ./run_pipeline.sh
```

The pipeline stops if any check fails. You can also run each step on its own:

| Step | Command |
|---|---|
| Download data | `python -m src.download_data --sample all` |
| Parse hands, label bets, build features | `python -m src.parse_hands`, `src.label_bluffs`, `src.feature_engineering` |
| Split and validate data | `python -m src.split_data`, `src.data_validation` |
| Train models | `python -m src.train_baselines`, `src.train_logistic`, `src.train_random_forest`, `src.train_neural_network` |
| Check labels | `python -m src.label_control`, `src.check_shuffled_labels` |
| Run experiments on validation data | `python -m src.run_experiments --stage validation` |
| Evaluate on the test set | `python -m src.run_experiments --stage test` |
| Make figures | `python -m src.make_figures` |
| Run tests | `python -m pytest tests -q` |

We only evaluated on the test set once, after locking in every model choice. So the test step
refuses to run if the code or config has changed since then, or if the test set has already been
used. `--allow-rerun` overrides the second check, and it's only there to reproduce our results.

Once the pipeline has saved the main model, you can try the demo, which scores a few random river
bets:

```bash
python -m src.demo --n 5
```

To reproduce the pilot analysis and the showdown-bias table:

```bash
python -m src.pilot_feasibility
```

```bash
python -m src.pilot_feasibility --pluribus --bluff-cut 0.35 --value-cut 0.85
```

Exploratory charts are in `notebooks/exploratory_analysis.ipynb`, which uses training data only.

## What's where

| Path | Contents |
|---|---|
| `src/` | Pipeline code |
| `tests/` | Automated tests, which use made-up hands only |
| `docs/pilot_files.csv` | Pilot files used to choose the bluff and value cutoffs, kept out of the final dataset |
| `data/` | Raw and processed data (not in Git) |
| `results/` | Tables, figures and predictions |
