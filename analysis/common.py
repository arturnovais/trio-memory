"""Shared by the analyses: the loaders of the logs, the statistics and the output of tables."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from trio.backends import make_backend
from trio.exam import load_items, replay, start_game
from trio.models import NAMES, spec_of
from trio.paths import EXAM_CALLS, EXAM_RESULTS, GAMES, TABLES

AGE_BINS = ['0-3', '4-7', '8-15', '16+']
OLD_FACT_TURNS = 4   # the lookup and selection tables use the items whose needed fact is at least this old
PRINTED_ROWS = 60


def save_table(table: pd.DataFrame, name: str) -> None:
    """Write a table to `results/tables` and, unless it is long, print it with one decimal."""
    TABLES.mkdir(exist_ok=True)
    table.to_csv(TABLES / f'{name}.csv', index=False)
    print(f'\n{name}.csv ({len(table)} rows)')
    if len(table) <= PRINTED_ROWS:
        print(table.to_string(index=False, float_format='{:.1f}'.format, na_rep='--'))


@lru_cache
def load_exam() -> pd.DataFrame:
    """One row per run of an item, in the order of the log. `run` numbers the runs of a cell on the same item.

    `rep` is the number given to a repetition. Runs with a probe (the agent first lists the cards it knows) share it
    with runs without one, so the first run of a cell is the first logged row with rep 0.
    """
    exam = pd.read_json(EXAM_RESULTS, lines=True)
    exam = exam[exam.llm.isin(NAMES)].copy()
    exam['set'] = exam['set'].fillna('std4')
    exam['rep'] = exam['rep'].fillna(0).astype(int)
    exam['probed'] = exam['probe'].notna()
    exam['agent'] = exam.llm.map(NAMES)
    exam['success'] = exam.success.astype(bool)
    return exam.drop_duplicates(['set', 'id', 'llm', 'cond', 'rep', 'probed']).reset_index(drop=True)


@lru_cache
def first_runs() -> pd.DataFrame:
    exam = load_exam()
    return exam[exam.rep == 0].drop_duplicates(['set', 'id', 'llm', 'cond'])


def cell(agent: str, condition: str, exam_set: str = 'std4', rep: int = 0) -> pd.Series:
    """Whether the agent completed a trio, by item, in the given run of a condition."""
    exam = load_exam()
    rows = exam[(exam.agent == agent) & (exam.cond == condition) & (exam.set == exam_set) & (exam.rep == rep)]
    return rows.drop_duplicates('id').set_index('id').success


def n_reps(agent: str, condition: str) -> int:
    """Number of runs of a condition on the main exam, trial runs left out."""
    exam = load_exam()
    rows = exam[(exam.agent == agent) & (exam.cond == condition) & (exam.set == 'std4')]
    return sum(rows[rows.rep == rep].id.nunique() > 1 for rep in rows.rep.unique())


@lru_cache
def main_items() -> dict[int, dict]:
    """The items of the main exam by number, with the hand of the player and how many numbers are in play."""
    items = {}
    for item in load_items('std4'):
        game = start_game(item)
        replay(game, item, [])
        hand = game.hands[item['seat']]
        items[item['id']] = {**item, 'hand': hand, 'in_hand': any(value in hand for value in item['guaranteed']),
                             'n_in_play': game.cfg.n_values - sum(map(len, game.trios))}
    return items


@lru_cache
def _calls_by_agent() -> dict[str, list[dict]]:
    calls: dict[str, list[dict]] = {}
    with open(EXAM_CALLS) as log:
        for line in log:
            call = json.loads(line)
            calls.setdefault(call['agent'], []).append(call)
    return calls


def attempts(agent: str, condition: str) -> dict[int, list[list[dict]]]:
    """For each item of the main exam, the logged attempts in order, each with its decisions.

    A few attempts were interrupted and repeated, so an item can have more attempts than results.
    """
    item_of = {(item['seed'], item['turn']): number for number, item in main_items().items()}
    found: dict[int, list[list[dict]]] = {}
    for call in _calls_by_agent().get(f'{make_backend(spec_of(agent)).name}|{condition}', []):
        item = item_of.get((call['seed'], call['turn']))
        if item is None:
            continue
        if call['k'] == 1:
            found.setdefault(item, []).append([])
        found[item][-1].append(call)
    return found


@lru_cache
def load_games() -> pd.DataFrame:
    games = pd.read_json(GAMES, lines=True).drop_duplicates(['llm', 'cond', 'seed'])
    games['agent'] = games.llm.map(NAMES)
    return games


def percent(successes: pd.Series) -> float:
    return 100 * successes.mean() if len(successes) else np.nan


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a share, in percent."""
    if n == 0:
        return np.nan, np.nan
    share = successes / n
    scale = 1 + z * z / n
    center = (share + z * z / (2 * n)) / scale
    half = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / scale
    return 100 * max(0.0, center - half), 100 * min(1.0, center + half)


class Paired(NamedTuple):
    """Two conditions on the same items: number of items, both scores (%), their difference and the McNemar test."""
    n: int
    first: float
    second: float
    difference: float
    p: float


def mcnemar(first: pd.Series, second: pd.Series) -> Paired:
    """Exact paired test on the items that both conditions have. The difference is second minus first."""
    common = first.index.intersection(second.index)
    a, b = first[common].astype(bool), second[common].astype(bool)
    only_first, only_second = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_first, only_first + only_second).pvalue if only_first + only_second else 1.0
    return Paired(len(common), percent(a), percent(b), percent(b) - percent(a), p)


def holm(p_values: Sequence[float]) -> list[float]:
    """Step-down adjusted p-values, in the order given."""
    adjusted = [0.0] * len(p_values)
    largest = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        largest = max(largest, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, largest)
    return adjusted


def trios_per_turn(games: pd.DataFrame) -> float:
    return 100 * games.trio_turns.sum() / games.turns.sum()


def paired_games(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    """Difference in trios per 100 turns on the deals that both have, with a bootstrap interval over deals."""
    deals = sorted(set(first.seed) & set(second.seed))
    a, b = first.set_index('seed').loc[deals], second.set_index('seed').loc[deals]
    trios_a, turns_a, trios_b, turns_b = (column.to_numpy() for column in
                                          (a.trio_turns, a.turns, b.trio_turns, b.turns))

    def difference(sample: np.ndarray) -> float:
        return 100 * (trios_b[sample].sum() / turns_b[sample].sum() - trios_a[sample].sum() / turns_a[sample].sum())

    rng = np.random.default_rng(1)
    boots = [difference(rng.choice(len(deals), len(deals))) for _ in range(4000)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return {'deals': len(deals), 'history': trios_per_turn(a), 'condition': trios_per_turn(b),
            'difference': difference(np.arange(len(deals))), 'low': low, 'high': high}
