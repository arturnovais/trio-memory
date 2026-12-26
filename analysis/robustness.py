"""The hand key and the lookup tool in other settings: provider API, eight players, long games, high effort."""

from __future__ import annotations

import pandas as pd

from trio.harnesses import HARNESSES
from trio.models import NAMES

from .common import cell, load_exam, mcnemar, percent, save_table
from .reasoning_effort import low_effort_name

CONDITIONS = ['rag', 'toolstate', 'toolmem']
MIN_ITEMS = 30


def _rows(setting: str, agent: str, exam_set: str, low_agent: str = '') -> list[dict]:
    history = cell(agent, 'full', exam_set)
    exam = load_exam()
    rows = []
    for condition in CONDITIONS:
        score = cell(agent, condition, exam_set)
        if len(score.index.intersection(history.index)) < MIN_ITEMS:
            continue
        test = mcnemar(history, score)
        runs = exam[(exam.agent == agent) & (exam.cond == condition) & (exam['set'] == exam_set)]
        low = cell(low_agent, condition, exam_set)
        rows.append({'setting': setting, 'agent': agent, 'condition': HARNESSES[condition].label, 'items': test.n,
                     'history': test.first, 'score': test.second, 'difference': test.difference, 'p': test.p,
                     'score, all runs': percent(runs.success),
                     'low effort, same items': percent(low[low.index.intersection(score.index)])})
    return rows


def main() -> None:
    names = list(NAMES.values())
    rows = []
    for agent in (name for name in names if name.endswith('(API)')):
        rows += _rows('provider API', agent, 'std4')
    for exam_set, setting in (('p8', 'eight players, 24 numbers'), ('long', 'long games')):
        for agent in names:
            rows += _rows(setting, agent, exam_set)
    for agent in (name for name in names if 'high)' in name):
        rows += _rows('high reasoning effort', agent, 'std4', low_effort_name(agent))
    table = pd.DataFrame(rows)
    save_table(table, 'robustness')

    high = table[(table.setting == 'high reasoning effort') & (table.agent != 'Gemini 3.1 Flash-Lite (high)')]
    hand_key = -high[high.condition == 'hand key'].difference
    lookup = -high[high.condition == 'lookup tool'].set_index('agent').difference
    others = lookup.drop('Gemini 3.8 Flash (high)')
    print(f'\nHigh reasoning effort, {len(hand_key)} strong agents: loss of {hand_key.min():.0f} to '
          f'{hand_key.max():.0f} points with the hand key; with the lookup tool {others.min():.0f} to '
          f'{others.max():.0f}, and {lookup["Gemini 3.8 Flash (high)"]:.0f} for Gemini 3.8 Flash')


if __name__ == '__main__':
    main()
