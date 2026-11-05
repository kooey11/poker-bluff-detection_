# Can AI Detect Poker Bluffs?

DS340 final project by Aidan Koo and William Kim, Boston University.

**Question:** How accurately can machine learning distinguish river bluffs from value
bets in No-Limit Texas Hold'em, using only information observable to an opposing player?

**Result:** among river bets that reached showdown, the primary model separates proxy bluffs from
value bets with test ROC-AUC 0.702 (95% CI 0.687-0.715). That is well above chance but far from
reliable, and it is not a measure of player intent. See
[results/tables/final_model_comparison.md](results/tables/final_model_comparison.md) and
[docs/limitations.md](docs/limitations.md).

See [docs/implementation_checklist.md](docs/implementation_checklist.md).

Each example is one river bet or raise, labeled 1 for bluff and 0 for value. Labels are
rule-based proxies built from revealed hole cards, and those cards are never model inputs.

## Data

[Poker Hand Histories](https://zenodo.org/records/17136841) (CC BY 4.0): real 2009 online
hands from HandHQ, plus 10,000 Pluribus hands as a selection-bias check. See
[docs/data_source.md](docs/data_source.md). Raw data is not committed to Git.

## Setup

Requires **Python 3.11 or later**, because of PokerKit.

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Run

Run these from the project root.

Rebuild everything, from download to figures and tests. This takes about 15 to 30 minutes plus the
download of about 1.3 GB. It fetches only selected files from the 20 GB archive:

```bash
PYTHON=python ./run_pipeline.sh
```

If `data/raw` already exists, skip the download:

```bash
SKIP_DOWNLOAD=1 PYTHON=python ./run_pipeline.sh
```

The pipeline stops on any failed check. [run_pipeline.sh](run_pipeline.sh) lists each step, and each
script can also run alone with `python -m src.<name>`.

| Task | Command |
|---|---|
| Download data | `python -m src.download_data --sample all` |
| Parse, label and build features | `python -m src.parse_hands`, `src.label_bluffs`, `src.feature_engineering` |
| Split and validate data | `python -m src.split_data`, `src.data_validation` |
| Train all models | `python -m src.train_baselines`, `src.train_logistic`, `src.train_random_forest`, `src.train_neural_network` |
| Run data and label checks | `python -m src.label_control`, `src.check_shuffled_labels` |
| Run experiments on validation data | `python -m src.run_experiments --stage validation` |
| Evaluate the test set | `python -m src.run_experiments --stage test` |
| Reproduce figures | `python -m src.make_figures` |
| Run tests | `python -m pytest tests -q` |

The test stage stops if code or config changed after freezing. It also stops if the test set was already
opened, unless you add `--allow-rerun`, which exists only to reproduce results.

Show the demo, after the pipeline has saved the primary model:

```bash
python -m src.demo --n 5
```

The pilot analysis and selection-bias table are reproduced with `python -m src.pilot_feasibility` and
`python -m src.pilot_feasibility --pluribus --bluff-cut 0.35 --value-cut 0.85`. Exploratory charts are in
`notebooks/exploratory_analysis.ipynb`, which reads training data only.

## Layout

| Path | Contents |
|---|---|
| `src/` | Pipeline code |
| `tests/` | Automated tests. Synthetic hands are used here only |
| `docs/` | Data source, labeling method, features, methodology, limitations, paper materials, AI usage |
| `presentation/` | Presentation outline |
| `data/` | Raw, interim and processed data (not committed) |
| `results/` | Generated tables, figures and predictions |

## AI usage

Code and documents in this repository were generated with Claude Code. See
[docs/ai_usage.md](docs/ai_usage.md).
