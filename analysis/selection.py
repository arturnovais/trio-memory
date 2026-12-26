"""Where a selected part of the past loses trios: by the hand, by the age of the fact and in much longer games."""

from __future__ import annotations

import pandas as pd

from trio.harnesses import HARNESSES
from trio.paths import SCRIPTED_KEYS, SCRIPTED_LOOKUPS

from .common import AGE_BINS, OLD_FACT_TURNS, cell, load_exam, main_items, percent, save_table

FLASH = 'Gemini 3.8 Flash'
CONDITIONS = ['full', 'toolstate', 'toolmem', 'rag', 'rag_all', 'rag_opp']


def split_by_hand(success: pd.Series, items: pd.Series) -> dict:
    """Success on the items with an old fact: all, and with or without a guaranteed number in the hand."""
    facts = pd.DataFrame(main_items().values(), index=main_items())
    old = items.map(facts.age_turns) >= OLD_FACT_TURNS
    in_hand = items.map(facts.in_hand)
    return {'old facts': percent(success[old]), 'in hand': percent(success[old & in_hand]),
            'not in hand': percent(success[old & ~in_hand])}


def selection_table() -> pd.DataFrame:
    exam = load_exam()
    long_exam = exam[(exam['set'] == 'long') & (exam.agent == FLASH)].groupby('cond').success
    rows = []
    for condition in CONDITIONS:
        success = cell(FLASH, condition)
        rows.append({'agent': FLASH, 'condition': HARNESSES[condition].label,
                     **split_by_hand(success, success.index.to_series()),
                     'long games, all runs': percent(long_exam.get_group(condition))})
    lookups = pd.read_json(SCRIPTED_LOOKUPS, lines=True)
    three = lookups[lookups.pol == 'hand3']
    rows.append({'agent': 'scripted', 'condition': 'looks up three numbers of its hand',
                 **split_by_hand(three.success, three.id)})
    return pd.DataFrame(rows)


def by_fact_age() -> pd.DataFrame:
    exam = load_exam()
    runs = exam[(exam['set'] == 'std4') & (exam.agent == FLASH) & exam.cond.isin(CONDITIONS)]
    table = 100 * runs.pivot_table(index='cond', columns='age_bin', values='success')[AGE_BINS].loc[CONDITIONS]
    table.insert(0, 'condition', [HARNESSES[condition].label for condition in CONDITIONS])
    table.insert(1, 'runs', [runs[runs.cond == condition].groupby(['rep', 'probed']).ngroups
                             for condition in CONDITIONS])
    return table


def main() -> None:
    items = pd.DataFrame(main_items().values())
    old = items[items.age_turns >= OLD_FACT_TURNS]
    print(f'{len(old)} items need a fact of at least {OLD_FACT_TURNS} turns: a guaranteed number is in the hand in '
          f'{old.in_hand.sum()} and not in {(~old.in_hand).sum()}')
    save_table(selection_table(), 'selection')
    save_table(by_fact_age(), 'success_by_fact_age')
    for agent in (FLASH, 'Gemini 3.1 Pro'):
        history, uncapped = cell(agent, 'full'), cell(agent, 'rag_all')
        loss = percent(history[uncapped.index]) - percent(uncapped)
        print(f'Loss of {agent} with the uncapped hand key: {loss:.0f} points on {len(uncapped)} items')
    keys = pd.read_json(SCRIPTED_KEYS, lines=True).groupby('key').success.mean()
    lookups = pd.read_json(SCRIPTED_LOOKUPS, lines=True).groupby('pol').success.mean()
    by_key, by_lookups = 100 * (keys['perfect'] - keys['hand']), 100 * (keys['perfect'] - lookups['hand3'])
    print(f'Loss of the scripted agent against its perfect memory: {by_key:.0f} points with the uncapped hand key, '
          f'{by_lookups:.0f} with three lookups in its hand')


if __name__ == '__main__':
    main()
