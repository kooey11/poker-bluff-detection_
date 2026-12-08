"""Download reproducible samples of the PHH dataset from Zenodo.

The full archive is 20 GB, but most of it is computer-competition data we do not
use. Zenodo supports HTTP range requests, so we can open the zip remotely and
extract only the members we want. Raw files are written unmodified, and each
sample's manifest records the origin and SHA-256 of every file.

Samples are kept in separate folders:
    data/raw/pilot/     used to choose label thresholds; never in the final dataset
    data/raw/final/     the modeling dataset
    data/raw/pluribus/  all cards revealed; used for bias checks and external tests

Usage: python -m src.download_data --sample {pilot,final,pluribus,all}
Safe to re-run: files already listed in a sample's manifest are skipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLURIBUS_RE = re.compile(r"^data/pluribus/.+\.phh$")
HANDHQ_RE = re.compile(r"^data/handhq/(?P<group>(?P<site>[A-Z]+)-[^/]+_(?P<stake>\d+)NLH_OBFU)/.+\.phhs?$")
MANIFEST_FIELDS = ["member", "bytes", "sha256", "source"]
MAX_ATTEMPTS = 8


class HttpRangeFile(io.RawIOBase):
    """Minimal read-only, seekable file object backed by HTTP range requests."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0
        self.session = requests.Session()

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        """Fetch a byte range, waiting and retrying if the server is busy."""
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=300
                )
            except requests.RequestException:
                time.sleep(2**attempt)
                continue
            if response.status_code == 206:
                return response.content
            if response.status_code == 200:
                raise RuntimeError("Server ignored the range request; refusing a 20 GB download.")
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(float(response.headers.get("Retry-After", 2**attempt)))
                continue
            response.raise_for_status()
        raise RuntimeError(f"Could not fetch bytes {start}-{end} after {MAX_ATTEMPTS} attempts")

    def readinto(self, buffer) -> int:
        if self.pos >= self.size:
            return 0
        data = self._get(self.pos, min(self.pos + len(buffer), self.size) - 1)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_zip(cfg: dict, buffer_size: int) -> zipfile.ZipFile:
    data = cfg["data"]
    url = (
        f"https://zenodo.org/api/records/{data['zenodo_record']}"
        f"/files/{data['zenodo_file']}/content"
    )
    raw = HttpRangeFile(url, data["zenodo_size_bytes"])
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=buffer_size))


def choose_handhq_members(
    names: list[str],
    per_group: int,
    seed: int,
    exclude_sites: tuple[str, ...] = (),
    exclude_members: frozenset[str] = frozenset(),
) -> list[str]:
    """Pick up to `per_group` random files per site/stake folder, reproducibly."""
    groups: dict[str, list[str]] = defaultdict(list)
    for name in names:
        match = HANDHQ_RE.match(name)
        if match and match["site"] not in exclude_sites and name not in exclude_members:
            groups[match["group"]].append(name)
    rng = random.Random(seed)
    chosen: list[str] = []
    for group in sorted(groups):
        files = sorted(groups[group])
        chosen.extend(rng.sample(files, min(per_group, len(files))))
    return chosen


def read_pilot_members(cfg: dict) -> frozenset[str]:
    with (ROOT / cfg["data"]["pilot_file_list"]).open() as handle:
        return frozenset(row["member"] for row in csv.DictReader(handle))


def select_members(sample: str, names: list[str], cfg: dict) -> list[str]:
    data, seed = cfg["data"], cfg["seed"]
    if sample == "pluribus":
        return sorted(name for name in names if PLURIBUS_RE.match(name))
    pilot = read_pilot_members(cfg)
    if sample == "pilot":
        members = choose_handhq_members(names, data["pilot_files_per_group"], seed)
        if frozenset(members) != pilot:
            raise RuntimeError("Pilot selection no longer matches docs/pilot_files.csv")
        return members
    members = choose_handhq_members(
        names, data["final_files_per_group"], seed,
        exclude_sites=tuple(data["exclude_sources"]), exclude_members=pilot,
    )
    if pilot & set(members):
        raise RuntimeError("A pilot file was selected for the final dataset")
    return members


def download_sample(sample: str, cfg: dict) -> None:
    # A small buffer suits sparse files; a large one suits Pluribus's many tiny neighbors.
    buffer_size = 2**24 if sample == "pluribus" else 2**18
    archive = open_remote_zip(cfg, buffer_size)
    offsets = {info.filename: info.header_offset for info in archive.infolist()}
    members = sorted(select_members(sample, list(offsets), cfg), key=offsets.__getitem__)
    print(f"[{sample}] selected {len(members)} files", flush=True)

    sample_dir = ROOT / cfg["data"]["raw_dir"] / sample
    sample_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = sample_dir / "manifest.csv"
    done: set[str] = set()
    if manifest_path.exists():
        with manifest_path.open() as handle:
            done = {row["member"] for row in csv.DictReader(handle)}
    new_manifest = not manifest_path.exists()

    # Each row is written as its file finishes, so an interrupted run can resume.
    with manifest_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if new_manifest:
            writer.writeheader()
        for index, member in enumerate(members, 1):
            if member in done:
                continue
            target = sample_dir / member.removeprefix("data/")
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = archive.read(member)  # zipfile verifies the member's CRC-32
            target.write_bytes(payload)
            writer.writerow({
                "member": member,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "source": f"zenodo:{cfg['data']['zenodo_record']}",
            })
            handle.flush()
            if index % 100 == 0:
                print(f"[{sample}] {index}/{len(members)}", flush=True)
    print(f"[{sample}] complete: {len(members)} files in {sample_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--sample", choices=["pilot", "final", "pluribus", "all"], default="all")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    samples = ["pilot", "pluribus", "final"] if args.sample == "all" else [args.sample]
    for sample in samples:
        download_sample(sample, cfg)


if __name__ == "__main__":
    main()
