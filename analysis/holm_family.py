"""The 55 main comparisons of the exam: exact McNemar tests on the first runs, corrected together with Holm."""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd

from trio.harnesses import HARNESSES
from trio.models import STRONG

from .common import cell, holm, mcnemar, save_table

FLASH = 'Gemini 3.8 Flash'
PRO = 'Gemini 3.1 Pro'
GROK = 'Grok 4.6'
GEMMA = 'Gemma 4 31B'
LITE = 'Gemini 3.1 Flash-Lite'
LITE_HIGH = 'Gemini 3.1 Flash-Lite (high)'
FLASH_25 = 'Gemini 2.5 Flash'
FLASH_25_HIGH = 'Gemini 2.5 Flash (high)'
QWEN = 'Qwen3-Next Instruct'


class Comparison(NamedTuple):
    agent: str
    condition: str
    against: str = 'full'
    against_agent: str = ''   # when it is not the same agent
    exam_set: str = 'std4'


FAMILY = [
    *[Comparison(agent, key) for agent in [*STRONG, LITE_HIGH] for key in ('rag', 'toolstate')],
    *[Comparison(agent, 'toolmem') for agent in (FLASH, PRO, GROK, LITE_HIGH, LITE, 'Claude Haiku 4.5',
                                                 'Claude Sonnet 4.6', 'gpt-oss-120b')],
    *[Comparison(agent, 'rag_opp') for agent in (FLASH, PRO, GROK, GEMMA, LITE_HIGH)],
    Comparison(FLASH, 'window'),
    Comparison(FLASH, 'rag_all', against='rag'),
    Comparison(FLASH, 'toolstate', against='toolmem'),
    Comparison(FLASH, 'toolstate_batch', against='toolstate'),
    Comparison(FLASH, 'toolstate_index', against='toolstate'),
    Comparison(FLASH, 'toolstate_all', against='toolstate'),
    Comparison(FLASH, 'toolstate_batch'),
    Comparison(FLASH, 'toolstate_all'),
    Comparison(FLASH, 'toolstate_hand', against='toolstate'),
    Comparison(FLASH, 'toolstate', exam_set='p8'),
    Comparison(FLASH, 'rag', exam_set='p8'),
    Comparison(FLASH, 'toolstate', against='toolmem', exam_set='long'),
    Comparison(FLASH, 'rag_all', against='rag', exam_set='long'),
    Comparison(PRO, 'rag', against='toolstate', exam_set='long'),
    Comparison(LITE, 'scratch'),
    Comparison(QWEN, 'scratch'),
    Comparison(LITE, 'oracle_prob', against='oracle'),
    Comparison(QWEN, 'oracle_prob', against='oracle'),
    Comparison(LITE_HIGH, 'full', against_agent=LITE),
    Comparison(LITE_HIGH, 'oracle', against='oracle', against_agent=LITE),
    Comparison(FLASH_25_HIGH, 'oracle', against='oracle', against_agent=FLASH_25),
    Comparison(FLASH_25_HIGH, 'oracle'),
    *[Comparison(agent, 'toolstate_no7', against='toolstate') for agent in (FLASH, PRO, GEMMA, LITE_HIGH)],
]


def family_table() -> pd.DataFrame:
    rows = []
    for comparison in FAMILY:
        agent, condition, against, against_agent, exam_set = comparison
        against_agent = against_agent or agent
        test = mcnemar(cell(against_agent, against, exam_set), cell(agent, condition, exam_set))
        rows.append({'set': exam_set, 'agent': agent, 'condition': HARNESSES[condition].label,
                     'against agent': against_agent, 'against': HARNESSES[against].label, 'items': test.n,
                     'score': test.second, 'score against': test.first, 'difference': test.difference, 'p': test.p,
                     'key': condition, 'against key': against})
    table = pd.DataFrame(rows).sort_values('p', kind='stable')
    table.insert(table.columns.get_loc('p') + 1, 'p holm', holm(table.p.tolist()))
    table.insert(table.columns.get_loc('p holm') + 1, 'significant', table['p holm'] < 0.05)
    return table


def tests_against_history() -> dict[tuple[str, str], bool]:
    """For the marks of the figures: whether the test of an agent and condition against its history is significant."""
    table = family_table()
    rows = table[(table['set'] == 'std4') & (table['against key'] == 'full') & (table.agent == table['against agent'])]
    return {(row.agent, row.key): row.significant for row in rows.itertuples()}


def main() -> None:
    table = family_table()
    save_table(table, 'holm_family')
    print(f'\n{len(table)} comparisons, {table.significant.sum()} significant after Holm')
    losses = table[table.significant & (table['against key'] == 'full') & (table.difference < 0)
                   & (table['set'] == 'std4')]
    print(f'Smallest significant loss against the history: {losses.difference.abs().min():.1f} points')


if __name__ == '__main__':
    main()
