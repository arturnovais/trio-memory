"""The agents that also run at a high reasoning setting: exam scores and first reveals at both settings."""

from __future__ import annotations

import pandas as pd

from trio.harnesses import HARNESSES
from trio.models import NAMES

from .common import cell, first_runs, load_exam, percent, save_table, wilson

MIN_ITEMS = 30


def low_effort_name(high_name: str) -> str:
    return high_name.replace(', high)', ')').replace(' (high)', '')


def _score(prefix: str, success: pd.Series) -> dict:
    low, high = wilson(int(success.sum()), len(success))
    return {f'{prefix} items': len(success), prefix: percent(success), f'{prefix} from': low, f'{prefix} to': high}


def both_settings() -> pd.DataFrame:
    """High setting on its items; low setting on the same items (first run) and in all runs of the 100 items."""
    exam = load_exam()
    main = exam[exam['set'] == 'std4']
    rows = []
    for agent in [name for name in NAMES.values() if 'high)' in name]:
        for condition in HARNESSES:
            high = cell(agent, condition)
            if len(high) < MIN_ITEMS:
                continue
            low = cell(low_effort_name(agent), condition)
            pooled = main[(main.agent == low_effort_name(agent)) & (main.cond == condition)]
            rows.append({'agent': low_effort_name(agent), 'condition': HARNESSES[condition].label,
                         **_score('high', high), **_score('low, same items', low[low.index.intersection(high.index)]),
                         'low runs': pooled.groupby(['rep', 'probed']).ngroups,
                         **_score('low, all runs', pooled.success)})
    return pd.DataFrame(rows)


def first_reveals(agent: str) -> tuple[float, float]:
    """Share of the items whose first reveal is part of a guaranteed trio, with the history: first run and all runs."""
    exam = load_exam()
    runs = exam[(exam['set'] == 'std4') & (exam.agent == agent) & (exam.cond == 'full')]
    first = first_runs().loc[lambda rows: rows.index.isin(runs.index)]
    return tuple(percent(rows.steps.map(lambda steps: steps[0]['first_in_guaranteed'])) for rows in (first, runs))


def main() -> None:
    table = both_settings()
    save_table(table, 'reasoning_effort')
    base_names = {name.split(' (')[0] for name in NAMES.values() if 'high)' in name}
    print(f'\nModels run at both settings: {len(base_names)}')
    for name, agent in (('low', 'Gemini 3.1 Flash-Lite'), ('high', 'Gemini 3.1 Flash-Lite (high)')):
        first, pooled = first_reveals(agent)
        print(f'Gemini 3.1 Flash-Lite with the history, {name} setting: first reveal in a guaranteed trio in '
              f'{first:.0f}% of the items in the first run ({pooled:.0f}% over all runs)')


if __name__ == '__main__':
    main()
