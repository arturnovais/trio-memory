"""Shared by the scripts that call models: the tables of runs, the list of finished jobs and the thread pool."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def load_runs(file: str, group: str) -> list[dict]:
    """The rows of one group in a table of runs."""
    with open(Path(__file__).parent / file, newline='') as table:
        rows = list(csv.DictReader(table))
    groups = sorted({row['group'] for row in rows})
    if group not in groups:
        raise SystemExit(f'unknown group {group!r}; groups: {", ".join(groups)}')
    return [row for row in rows if row['group'] == group]


def parse_ids(text: str) -> set[int]:
    """'0-2,5' -> {0, 1, 2, 5}"""
    ids = set()
    for part in text.split(','):
        first, _, last = part.partition('-')
        ids.update(range(int(first), int(last or first) + 1))
    return ids


def finished(path: Path, key: Callable[[dict], tuple]) -> set[tuple]:
    """The keys of the records already in a log."""
    if not path.exists():
        return set()
    with open(path) as log:
        return {key(json.loads(line)) for line in log}


def run_jobs(jobs: list[tuple], work: Callable, workers: int) -> None:
    """Run the jobs in threads. A failed job is reported and left out of the log, so the next run tries it again."""
    failed = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(work, *job): job for job in jobs}
        for count, future in enumerate(as_completed(futures), start=1):
            if error := future.exception():
                failed.append(error)
                print(f'[{count}/{len(jobs)}] failed: {error!r}', flush=True)
            else:
                print(f'[{count}/{len(jobs)}] done', flush=True)
    if failed:
        raise SystemExit(f'{len(failed)} of {len(jobs)} jobs failed; run the same command again to repeat them')
