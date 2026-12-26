"""How much the score of a cell changes when it is run again on the same items."""

from __future__ import annotations

import pandas as pd

from trio.harnesses import HARNESSES
from trio.models import STRONG

from .common import load_exam, percent, save_table

MIN_ITEMS = 40
STRONG_ON_ANY_ROUTE = [*STRONG, 'Claude Opus 5.5 (API)', 'Claude Sonnet 5.5 (API)']


def repeated_runs() -> pd.DataFrame:
    exam = load_exam()
    rows = []
    for (agent, condition), runs in exam[exam['set'] == 'std4'].groupby(['agent', 'cond']):
        first, *others = _runs_in_order(runs)
        for run in others:
            common = first.index.intersection(run.index)
            if len(common) >= MIN_ITEMS:
                rows.append({'agent': agent, 'condition': HARNESSES[condition].label, 'items': len(common),
                             'first run': percent(first[common]), 'repetition': percent(run[common]),
                             'items that changed': percent(first[common] != run[common])})
    table = pd.DataFrame(rows)
    table['change'] = table['repetition'] - table['first run']
    return table


def _runs_in_order(runs: pd.DataFrame) -> list[pd.Series]:
    """The runs of a cell: first the one that the tables use, then the others."""
    by_run = {run: rows.set_index('id').success for run, rows in runs.groupby(['rep', 'probed'])}
    first = tuple(runs[runs.rep == 0][['rep', 'probed']].iloc[0]) if (runs.rep == 0).any() else min(by_run)
    return [by_run.pop(first), *by_run.values()]


def describe(name: str, table: pd.DataFrame) -> None:
    change = table.change.abs()
    print(f'{name}: {table.groupby(["agent", "condition"]).ngroups} cells, {len(table)} repetitions, change of the '
          f'score {change.mean():.1f} points on average and at most {change.max():.1f}, '
          f'{table["items that changed"].mean():.0f}% of the items changed')


def main() -> None:
    table = repeated_runs()
    save_table(table, 'run_stability')
    print()
    describe('All cells', table)
    strong = table[table.agent.isin(STRONG_ON_ANY_ROUTE)]
    main_conditions = [HARNESSES[key].label for key in ('full', 'rag', 'toolstate')]
    describe('Strong agents with the history, hand key or lookup tool', strong[strong.condition.isin(main_conditions)])
    history = strong[strong.condition == HARNESSES['full'].label]
    print(f'Strong agents, lowest score of a repeated run with the history: {history["repetition"].min():.0f}%')


if __name__ == '__main__':
    main()
