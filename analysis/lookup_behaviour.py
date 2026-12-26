"""What the agents ask for with the lookup tool, on the items whose needed fact is at least four turns old."""

from __future__ import annotations

import re

import pandas as pd

from trio.harnesses import HARNESSES, MAX_TOOL_CALLS
from trio.models import STRONG

from .common import OLD_FACT_TURNS, attempts, cell, main_items, percent, save_table

FLASH = 'Gemini 3.8 Flash'
AGENTS = [*STRONG, 'Gemini 3.1 Flash-Lite (high)', 'Claude Opus 5.5 (API)', 'Claude Sonnet 5.5 (API)',
          'Gemini 3.8 Flash (high)', 'Gemini 3.5 Flash (high)', 'Gemini 3.1 Pro (high)']
VARIANTS = ['toolstate_handlast', 'toolstate_nums12', 'toolstate_hand', 'toolstate_no7', 'toolstate_index',
            'toolstate_fc', 'toolstate_batch', 'toolstate_all', 'toolstate_12']


def lookups(call: dict) -> list[list[int]]:
    """The numbers in each lookup of a decision."""
    found = []
    for entry in call['tools']:
        request = entry.split('\n=>')[0]
        if 'lookup_number' in request:
            args = re.search(r'"args":\s*(\{.*?\})', request)
            found.append([int(digits) for digits in re.findall(r'\d+', args.group(1))] if args else [])
    return found


def lookups_by_item(agent: str, condition: str) -> pd.DataFrame:
    """One row per item: the result of the first run, and the lookups of the first logged attempt."""
    success = cell(agent, condition)
    first_attempts = attempts(agent, condition)
    rows = []
    for number in success.index:
        item = main_items()[number]
        calls = first_attempts[number][0]
        asked = [value for call in calls for lookup in lookups(call) for value in lookup]
        rows.append({'item': number, 'success': success[number], 'old fact': item['age_turns'] >= OLD_FACT_TURNS,
                     'in hand': item['in_hand'], 'numbers': len(asked),
                     'numbers in hand': sum(value in item['hand'] for value in asked),
                     'asks': any(value in item['guaranteed'] for value in asked),
                     'budget used': any(len(call['tools']) >= MAX_TOOL_CALLS for call in calls)})
    return pd.DataFrame(rows)


def behaviour(agent: str, condition: str) -> dict:
    items = lookups_by_item(agent, condition)
    old = items[items['old fact']]
    missed = old[~old.success]
    return {'agent': agent, 'condition': HARNESSES[condition].label, 'items': len(old),
            'lookups per item': old.numbers.mean(), 'on hand': 100 * old['numbers in hand'].sum() / old.numbers.sum(),
            'asks': percent(old.asks), 'success if asks': percent(old[old.asks].success),
            'success if not': percent(old[~old.asks].success), 'success': percent(old.success),
            'missed': len(missed), 'missed without asking': percent(~missed.asks),
            'success, number in hand': percent(old[old['in hand']].success),
            'success, number not in hand': percent(old[~old['in hand']].success),
            'all items': len(items), 'all six calls used at a reveal': percent(items['budget used'])}


def main() -> None:
    agents = pd.DataFrame([behaviour(agent, 'toolstate') for agent in AGENTS])
    variants = pd.DataFrame([behaviour(FLASH, condition) for condition in VARIANTS])
    save_table(pd.concat([agents, variants]), 'lookup_behaviour')
    strong = agents[agents.agent.isin(STRONG)]
    missed = strong['missed without asking'].dropna()
    print(f'\nMissed trios whose number was never asked for, strong agents: {missed.min():.0f} to {missed.max():.0f}%')
    losing = strong[strong.missed > 0]
    print(f'Agents that lose trios: all six calls used in at most '
          f'{losing["all six calls used at a reveal"].max():.0f}% of the items')
    shares = [len(set(item['hand'])) / item['n_in_play'] for item in main_items().values()]
    print(f'The hand holds {100 * sum(shares) / len(shares):.0f}% of the numbers in play on the exam items')


if __name__ == '__main__':
    main()
