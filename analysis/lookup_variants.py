"""Whole-exam scores of the changes to the prompt, interface, budget and policy of the lookup tool."""

from __future__ import annotations

import pandas as pd

from trio.harnesses import HARNESSES
from trio.models import NAMES

from .common import cell, load_exam, mcnemar, n_reps, percent, save_table

VARIANTS = [name for name in HARNESSES if name.startswith('toolstate_')]
MIN_ITEMS = 30


def mean_of_runs(agent: str, condition: str) -> float:
    exam = load_exam()
    rows = exam[(exam.agent == agent) & (exam.cond == condition) & (exam['set'] == 'std4')]
    runs = [group.success for _, group in rows.groupby('rep') if len(group) >= MIN_ITEMS]
    return sum(map(percent, runs)) / len(runs)


def variants_table() -> pd.DataFrame:
    rows = []
    for agent in NAMES.values():
        for condition in VARIANTS:
            variant = cell(agent, condition)
            if len(variant) < MIN_ITEMS:
                continue
            against_tool = mcnemar(cell(agent, 'toolstate'), variant)
            against_history = mcnemar(cell(agent, 'full'), variant)
            rows.append({'agent': agent, 'condition': HARNESSES[condition].label, 'items': len(variant),
                         'completed': percent(variant), 'lookup tool': against_tool.first,
                         'difference': against_tool.difference, 'p': against_tool.p,
                         'history': against_history.first, 'p against history': against_history.p,
                         'runs': n_reps(agent, condition), 'runs, lookup tool': n_reps(agent, 'toolstate'),
                         'difference, mean of runs': mean_of_runs(agent, condition) - mean_of_runs(agent, 'toolstate'),
                         'key': condition})
    return pd.DataFrame(rows)


def main() -> None:
    table = variants_table()
    save_table(table, 'lookup_variants')
    shown = table[table.key.isin(['toolstate_handlast', 'toolstate_nums12'])]
    largest = shown['difference, mean of runs'].abs().max()
    print(f'\nHand shown last or list of numbers first, {shown.agent.nunique()} agents: at most {largest:.1f} points '
          f'averaged over runs, smallest p {shown.p.min():.2f}')
    budget = table[table.key == 'toolstate_12']
    print(f'Twelve calls alone, {len(budget)} agents: {budget.difference.min():+.0f} to {budget.difference.max():+.0f} '
          'points')
    sweep = table[(table.key == 'toolstate_all') & (table.agent != 'Gemini 3.8 Flash')]
    print(f'Told to ask for all twelve, {len(sweep)} other agents: {sweep.completed.min():.0f} to '
          f'{sweep.completed.max():.0f}% of {sweep["items"].min()} to {sweep["items"].max()} items')


if __name__ == '__main__':
    main()
