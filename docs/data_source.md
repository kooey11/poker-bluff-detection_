# Data Source

## What we use

| | |
|---|---|
| **Dataset** | *A Dataset of Poker Hand Histories*, Juho Kim, University of Toronto |
| **Location** | [Zenodo record 17136841](https://zenodo.org/records/17136841), version 3, published 2025-09-16 |
| **File** | `poker-hand-histories.zip`, 20.3 GB, MD5 `5a49377ab4ea30db3aa887c8e0ce580f` |
| **License** | CC BY 4.0 on Zenodo. The [GitHub repository](https://github.com/uoftcprg/phh-dataset) is MIT |
| **Format** | Poker Hand History (PHH), which is TOML text |

The archive holds 277,237 entries. Most of its volume is computer-competition data
we do not use. Zenodo supports HTTP range requests, so `src/download_data.py`
extracts selected files without downloading the whole archive.

## Which parts of the archive, and why

| Subset | Hands | Players | Hole cards | Our use |
|---|---|---|---|---|
| **HandHQ** (excluding IPN) | about 15.6M in the archive | Anonymized humans, online, July 1–23, 2009, $25NL–$1000NL | Showdown only | **Primary dataset** |
| **HandHQ: IPN** | about 6.0M in the archive | Same | Showdown only, different encoding | **Excluded**: no stack sizes |
| **Pluribus** | 10,000 | Five professionals and one AI (Brown & Sandholm, 2019) | **All, including folded hands** | **Selection-bias check and external test only** |
| ACPC competitions | Hundreds of millions | Bots | Not inspected | Not used: the question concerns human players |
| WSOP, historical hands | A few dozen | Humans | Varies | Not used: too few |

The archive counts come from the dataset README. We downloaded only a sample.

The proposal mentioned a possible Parquet copy on Hugging Face. Searches of the
Hugging Face dataset API for "poker" and "phh" did not turn up a copy of this
dataset. These searches were not exhaustive, but we do not need one.

## Samples

Each sample has its own folder and a manifest recording the archive path, size and SHA-256 of
every file. All files matched their recorded hashes when last checked.

| Sample | Folder | Contents | Use |
|---|---|---|---|
| Final | `data/raw/final/` | 1,703 files, 1,695,140 hands, 1.26 GB | Modeling dataset |
| Pilot | `data/raw/pilot/` | 54 files, 53,616 hands | Choosing thresholds only |
| Pluribus | `data/raw/pluribus/` | 10,000 hands | Bias check and external test |

**Final sample:** 80 randomly chosen files (seed 42) from each non-IPN site and stake folder, or
every available file if a folder has fewer. Files in `docs/pilot_files.csv` are excluded, and a
test confirms this. Equal counts keep one site or stake from dominating, so the sample does not
match real traffic.

Reproduce with `python -m src.download_data --sample all`.

## What can be extracted

Measured on the pilot sample by running `src/parse_hands.py`.

| Field | Supported? | Notes |
|---|---|---|
| River actions, bet and raise amounts | Yes | `cbr X` means raise the street total **to** X |
| Pot before the action | Yes | From PokerKit replay |
| Community cards | Yes | |
| Player position | Yes | Derived from PHH seat order, verified by replay |
| Previous betting actions | Yes | |
| Stack sizes, all-in status | Yes, except IPN | IPN stacks are recorded as `inf` |
| Revealed hole cards | Partly | Only about 43% of river bets. See `docs/limitations.md` |
| Hashed player IDs | Yes | Recur across hands, so player-level grouping is possible |
| Table IDs | Except IPN | IPN uses the same value for every table |
| Dates | Yes | |
| `winnings` | **Do not use** | Unreliable. Non-zero in 84% of ABS hands, 24% of PS hands and 0% of IPN hands |

## Funnel

The final sample's funnel is in `results/tables/data_quality_report_final.md`.

## Known quirks

* **Heads-up seating.** PHH lists blinds so that p1 is the big blind and p2 is the
  button. A naive reading mislabels both positions.
* **All-in calls.** A short call adds less than the bet. Our first simple pot tracker
  disagreed with PokerKit on about 0.5% of comparisons, and the cases we read involved
  this or IPN's negative blinds. We therefore take pots from PokerKit.
* **IPN encoding.** Cards appear on the deal line and showdown lines say `sm ????`.
  IPN also has negative blinds, 434 hands with known cards but no showdown record (the
  ones we read stop right after the river card), and 9 hands where a folded player's
  cards are known.
* **All-in run-outs.** Some sites repeat `sm ????` on each street before the final reveal.
* **Duplicates.** One duplicate hand ID in the pilot, on IPN. Hand IDs are only
  unique within a site, so ours combine site, file and key.

## Limitations

* HandHQ covers three weeks of 2009 online play. Strategy has changed considerably since.
* HandHQ data is anonymized and scraped. We cannot verify every site's logging.
* Pluribus covers one format: six players, fixed stacks, elite players and an AI.
* Hole cards are usually known only at showdown. See `docs/limitations.md`.
