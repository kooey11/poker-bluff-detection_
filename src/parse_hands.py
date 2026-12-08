"""Convert raw PHH hand histories into one row per river bet or raise.

Design rules
------------
* Pots and stacks come from replaying the hand in PokerKit, not from our own
  arithmetic. A simple tracker gets all-in caps and dead blinds wrong.
* Columns are separated by prefix so that leakage can be checked mechanically:
    - no prefix : identifiers and information observable at the decision
    - label__   : hidden information, allowed only for building labels
    - post__    : things that happen after the decision, never model inputs
* Every hand or action we drop is counted under a named reason.

PHH conventions verified against PokerKit replay on real data:
* `p1` acts first after the flop, and `pN` acts last (the button when N > 2).
* Heads-up, `blinds_or_straddles` is applied reversed, so p2 is the small
  blind/button and p1 is the big blind.
* `cbr X` means "raise the player's total on this street TO X", not "by X".

Usage: python -m src.parse_hands --sample {pilot,final,pluribus}
"""
from __future__ import annotations

import argparse
import json
import re
import tomllib
import warnings
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Iterator

import pandas as pd
import yaml
from pokerkit import HandHistory

ROOT = Path(__file__).resolve().parents[1]
CARD_RE = re.compile(r"[2-9TJQKA][cdhs]")
STREETS = ("preflop", "flop", "turn", "river")
# Only these fields are needed to replay a hand. Others are metadata.
REPLAY_FIELDS = (
    "variant",
    "ante_trimming_status",
    "antes",
    "blinds_or_straddles",
    "min_bet",
    "starting_stacks",
    "actions",
)


@dataclass
class ParseStats:
    """Funnel counts for the data quality report."""

    counts: Counter = field(default_factory=Counter)
    excluded_hands: list[dict] = field(default_factory=list)

    def add(self, source: str, key: str, n: int = 1) -> None:
        self.counts[(source, key)] += n

    def exclude(self, source: str, hand_id: str, reason: str, n_actions: int) -> None:
        """Record why a hand with river bets was dropped."""
        self.add(source, f"x_hand_{reason}")
        self.add(source, f"x_actions_{reason}", n_actions)
        self.excluded_hands.append({"hand_id": hand_id, "reason": reason, "n_river_actions": n_actions})

    def to_frame(self) -> pd.DataFrame:
        rows = [{"source": s, "stage": k, "count": v} for (s, k), v in self.counts.items()]
        return pd.DataFrame(rows).sort_values(["source", "stage"]).reset_index(drop=True)


def split_cards(text: str) -> list[str]:
    """'3sAd4d' -> ['3s', 'Ad', '4d'], or [] if the text is not fully valid cards."""
    cards = CARD_RE.findall(text)
    return cards if "".join(cards) == text else []


def position_label(seat_index: int, n_players: int) -> str:
    """Name a seat. seat_index is 0-based PHH order (p1 = 0)."""
    if n_players == 2:
        return "BB" if seat_index == 0 else "BTN"
    if seat_index == 0:
        return "SB"
    if seat_index == 1:
        return "BB"
    from_button = n_players - 1 - seat_index
    if from_button == 0:
        return "BTN"
    if from_button == 1:
        return "CO"
    return "MP" if from_button == 2 else "EP"


def source_of(path: Path, raw_dir: Path) -> str:
    """Return the site code (PS, FTP, ...) or 'pluribus' for a raw file."""
    parts = path.relative_to(raw_dir).parts
    return parts[1].split("-")[0] if parts[0] == "handhq" else parts[0]


def stake_of(path: Path, raw_dir: Path) -> str:
    """Return the stake folder for HandHQ files, such as '400NL'."""
    match = re.search(r"_(\d+)NLH", str(path.relative_to(raw_dir)))
    return f"{match[1]}NL" if match else "pluribus"


def iter_file_hands(path: Path, raw_dir: Path) -> Iterator[tuple[str, str, str, dict]]:
    """Yield (source, stake, unique_key, hand) for every hand in one raw file."""
    source, stake = source_of(path, raw_dir), stake_of(path, raw_dir)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    relative = path.relative_to(raw_dir).as_posix()
    if path.suffix == ".phhs":
        for key, hand in data.items():
            yield source, stake, f"{relative}#{key}", hand
    else:
        yield source, stake, relative, data


def replay_text(hand: dict) -> str:
    """Build the minimal TOML PokerKit needs. Metadata is left out on purpose."""
    lines = []
    for name in REPLAY_FIELDS:
        value = hand[name]
        lines.append(f"{name} = {str(value).lower() if isinstance(value, bool) else repr(value)}")
    return "\n".join(lines)


def known_hole_cards(actions: list[str]) -> tuple[dict[int, list[str]], dict[int, str]]:
    """Find revealed hole cards for each seat, and how each was revealed.

    Sites differ: most put cards on the showdown line (`p1 sm AsKd`), while IPN
    and Pluribus put them on the deal line (`d dh p1 AsKd`).
    """
    cards: dict[int, list[str]] = {}
    how: dict[int, str] = {}
    for action in actions:
        tokens = action.split()
        if tokens[:2] == ["d", "dh"]:
            parsed = split_cards(tokens[3])
            if len(parsed) == 2:
                seat = int(tokens[2][1:]) - 1
                cards[seat], how[seat] = parsed, "deal_line"
        elif len(tokens) == 3 and tokens[1] == "sm":
            parsed = split_cards(tokens[2])
            if len(parsed) == 2:
                seat = int(tokens[0][1:]) - 1
                cards[seat], how[seat] = parsed, "showdown_line"
    return cards, how


def parse_hand(hand: dict, hand_id: str, source: str, stake: str, stats: ParseStats) -> list[dict]:
    """Return one row per river bet or raise in this hand."""
    actions: list[str] = hand["actions"]
    stats.add(source, "01_hands_total")
    if hand.get("variant") != "NT":
        stats.add(source, "x_hand_not_no_limit_holdem")
        return []

    # Find which street each action belongs to.
    board_groups: list[list[str]] = []
    street_of_action: list[int] = []
    street = 0
    for action in actions:
        if action.startswith("d db"):
            board_groups.append(split_cards(action.split()[2]))
            street = len(board_groups)
        street_of_action.append(street)
    if len(board_groups) < 3:
        return []
    stats.add(source, "02_hands_reaching_river")

    postflop_cbr = [
        index
        for index, action in enumerate(actions)
        if street_of_action[index] >= 1 and re.match(r"p\d+ cbr ", action)
    ]
    river_cbr = [index for index in postflop_cbr if street_of_action[index] == 3]
    if not river_cbr:
        return []
    stats.add(source, "03_hands_with_river_bet")
    stats.add(source, "04_river_bets_and_raises", len(river_cbr))

    board = [card for group in board_groups for card in group]
    hole, reveal_how = known_hole_cards(actions)
    all_cards = board + [card for cards in hole.values() for card in cards]
    if len(board) != 5 or len(set(all_cards)) != len(all_cards):
        stats.exclude(source, hand_id, "invalid_or_duplicate_cards", len(river_cbr))
        return []

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            replay = HandHistory.loads(replay_text(hand)).state_actions
            snapshots = {}
            postflop_set = set(postflop_cbr)
            index = -1
            previous = None
            for state, action in replay:
                if action is None:
                    previous = _snapshot(state)
                    continue
                index += 1
                if index in postflop_set:
                    snapshots[index] = (previous, _snapshot(state))
                previous = _snapshot(state)
    except Exception as error:  # PokerKit rejected the hand as illegal
        stats.exclude(source, hand_id, "replay_failed", len(river_cbr))
        return []

    n_players = len(hand["players"])
    showdown_seats = {
        int(action.split()[0][1:]) - 1
        for action in actions
        if len(action.split()) >= 2 and action.split()[1] == "sm"
    }
    stacks_known = all(stack != float("inf") for stack in hand["starting_stacks"])
    big_blind = max(abs(blind) for blind in hand["blinds_or_straddles"][:2])
    starting_total = sum(hand["starting_stacks"]) if stacks_known else None
    prior_sizes = _prior_street_sizes(actions, street_of_action, snapshots)

    rows = []
    for order, index in enumerate(river_cbr):
        tokens = actions[index].split()
        seat = int(tokens[0][1:]) - 1
        before, after = snapshots[index]
        raise_to = float(tokens[2])
        chips_added = raise_to - before["bets"][seat]
        current_max = max(before["bets"])
        history = _history(actions[:index], street_of_action[:index], seat)
        following = actions[index + 1 :]
        next_opp_actions = [a.split()[1] for a in following if a.split()[0] != "d" and len(a.split()) >= 2]

        row = {
            # Identifiers: for grouping and joins, never model inputs.
            "action_id": f"{hand_id}@{index}",
            "hand_id": hand_id,
            "hand_number": str(hand.get("hand", "")),
            "source": source,
            "stake": stake,
            "table": hand.get("table"),
            "bettor_id": hand["players"][seat],
            "player_ids": json.dumps(hand["players"]),
            # Observable at the moment of the decision.
            "n_players_dealt": n_players,
            "n_active_players": before["n_active"],
            "bettor_in_position": seat == max(before["active_seats"]),
            "seat_index": seat,
            "position": position_label(seat, n_players),
            "big_blind": float(big_blind),
            "flop": "".join(board[:3]),
            "turn": board[3],
            "river": board[4],
            "action_type": "raise" if current_max > 0 else "bet",
            "river_action_order": order,
            "raise_to": raise_to,
            "chips_added": chips_added,
            "amount_to_call": current_max - before["bets"][seat],
            "pot_before": before["pot"],
            "stacks_known": stacks_known,
            "stack_before": before["stacks"][seat] if stacks_known else None,
            "is_all_in": (after["stacks"][seat] == 0) if stacks_known else None,
            # Check only: a replayed pot plus remaining stacks must equal the starting total.
            "check_chips_conserved": (
                abs(before["pot"] + sum(before["stacks"]) - starting_total) < 0.01 if stacks_known else None
            ),
            **prior_sizes,
            **history,
            # Hidden information: labeling only.
            "label__hole_cards": "".join(hole[seat]) if seat in hole else None,
            "label__reveal_kind": reveal_how.get(seat),
            # After the decision: analysis of selection bias only.
            "post__bettor_reached_showdown": seat in showdown_seats,
            "post__hand_had_showdown": bool(showdown_seats),
            "post__next_actions": " ".join(next_opp_actions[:12]),
        }
        rows.append(row)
    return rows


def _snapshot(state) -> dict:
    """Copy the numbers we need out of PokerKit's mutable state object."""
    return {
        "pot": float(sum(state.bets) + sum(pot.amount for pot in state.pots)),
        "bets": [float(bet) for bet in state.bets],
        "stacks": [float(stack) for stack in state.stacks],
        "n_active": sum(1 for status in state.statuses if status),
        "active_seats": [seat for seat, status in enumerate(state.statuses) if status],
    }


def _prior_street_sizes(actions: list[str], streets: list[int], snapshots: dict) -> dict:
    """Size of the last bet or raise on the flop and turn, relative to the pot then.

    None means nobody bet on that street. That is real information rather than a
    missing record, so it stays missing instead of being recorded as zero.
    """
    sizes: dict[str, float | None] = {"flop_last_bet_to_pot": None, "turn_last_bet_to_pot": None}
    for index in sorted(snapshots):
        street = streets[index]
        if street in (1, 2):
            tokens = actions[index].split()
            before = snapshots[index][0]
            added = float(tokens[2]) - before["bets"][int(tokens[0][1:]) - 1]
            sizes[f"{STREETS[street]}_last_bet_to_pot"] = added / before["pot"]
    return sizes


def _history(prior_actions: list[str], prior_streets: list[int], seat: int) -> dict:
    """Summarize betting before the decision. Receives only earlier actions."""
    actor = f"p{seat + 1}"
    summary: dict[str, object] = {}
    last_aggressor_before_river = None
    last_aggressor_preflop = None
    sequence = []
    for street_number, name in enumerate(STREETS):
        table_aggression = 0
        bettor_aggression = 0
        for action, street in zip(prior_actions, prior_streets):
            tokens = action.split()
            if street != street_number or tokens[0] == "d" or tokens[1] != "cbr":
                continue
            table_aggression += 1
            if tokens[0] == actor:
                bettor_aggression += 1
            if street_number < 3:
                last_aggressor_before_river = tokens[0]
            if street_number == 0:
                last_aggressor_preflop = tokens[0]
        summary[f"{name}_n_aggressive"] = table_aggression
        summary[f"{name}_bettor_n_aggressive"] = bettor_aggression
    for action, street in zip(prior_actions, prior_streets):
        tokens = action.split()
        if tokens[0] == "d" or tokens[1] == "sm":
            continue
        who = "H" if tokens[0] == actor else "O"
        sequence.append(f"{STREETS[street][0]}{who}{tokens[1]}")
    summary["bettor_was_last_aggressor"] = last_aggressor_before_river == actor
    summary["bettor_was_preflop_aggressor"] = last_aggressor_preflop == actor
    summary["no_aggression_before_river"] = last_aggressor_before_river is None
    summary["action_sequence"] = " ".join(sequence)
    return summary


def _parse_file(job: tuple[Path, Path, tuple[str, ...]]) -> tuple[list[dict], ParseStats]:
    """Parse one file. Top-level so that multiprocessing can call it."""
    path, raw_dir, exclude_sources = job
    stats = ParseStats()
    rows: list[dict] = []
    for source, stake, key, hand in iter_file_hands(path, raw_dir):
        if source in exclude_sources:
            stats.add(source, "x_source_excluded_by_config")
            continue
        rows.extend(parse_hand(hand, f"{source}:{key}", source, stake, stats))
    return rows, stats


def parse_all(
    raw_dir: Path, exclude_sources: tuple[str, ...] = (), workers: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse every raw file. Returns (river action rows, funnel counts, excluded hands)."""
    jobs = [(path, raw_dir, exclude_sources) for path in sorted(raw_dir.rglob("*.phh*"))]
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(_parse_file, jobs, chunksize=16)
    else:
        results = [_parse_file(job) for job in jobs]
    merged = ParseStats()
    rows: list[dict] = []
    for file_rows, stats in results:
        rows.extend(file_rows)
        merged.counts.update(stats.counts)
        merged.excluded_hands.extend(stats.excluded_hands)
    excluded = pd.DataFrame(merged.excluded_hands, columns=["hand_id", "reason", "n_river_actions"])
    return pd.DataFrame(rows), merged.to_frame(), excluded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--sample", choices=["pilot", "final", "pluribus"], default="final")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    raw_dir = ROOT / cfg["data"]["raw_dir"] / args.sample
    interim = ROOT / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    frame, funnel, excluded = parse_all(raw_dir, tuple(cfg["data"]["exclude_sources"]), args.workers)
    frame.to_parquet(interim / f"{args.sample}_river_actions.parquet", index=False)
    funnel.to_csv(interim / f"{args.sample}_parse_funnel.csv", index=False)
    excluded.to_csv(interim / f"{args.sample}_excluded_hands.csv", index=False)
    print(funnel.pivot(index="stage", columns="source", values="count").fillna(0).astype(int).to_string())
    print(f"\nWrote {len(frame)} river actions for sample '{args.sample}'")


if __name__ == "__main__":
    main()
