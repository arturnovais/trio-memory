"""The score of every agent under every condition of the exam, and the claims of the paper that read off this table."""

from __future__ import annotations

import pandas as pd

from trio.harnesses import HARNESSES
from trio.models import NAMES, STRONG, WEAKER

from .common import first_runs, load_exam, percent, save_table, wilson

MIN_ITEMS = 30   # cells with fewer items were trials or were stopped early
MAIN_CONDITIONS = ['none', 'full', 'scratch', 'notes', 'ledger_inc', 'mem0', 'oracle', 'window', 'rag', 'rag_all',
                   'rag_opp', 'toolmem', 'toolstate']   # those of the table of conditions of the paper


def exam_scores() -> pd.DataFrame:
    """First runs, and the mean over all runs of the same cell."""
    names, conditions = list(NAMES.values()), list(HARNESSES)
    all_runs = load_exam().groupby(['set', 'agent', 'cond'])
    rows = []
    for (exam_set, agent, condition), cell_rows in first_runs().groupby(['set', 'agent', 'cond']):
        runs = all_runs.get_group((exam_set, agent, condition))
        n = len(cell_rows)
        low, high = wilson(int(cell_rows.success.sum()), n)
        rows.append({'set': exam_set, 'agent': agent, 'condition': HARNESSES[condition].label, 'key': condition,
                     'items': n, 'completed': percent(cell_rows.success), 'low': low, 'high': high,
                     'completed, invalid as failures': percent(cell_rows.success & (cell_rows.n_invalid == 0)),
                     'runs': runs.groupby(['rep', 'probed']).ngroups, 'completed, all runs': percent(runs.success),
                     'invalid answers': 100 * runs.n_invalid.sum() / runs.n_calls.sum()})
    table = pd.DataFrame(rows)
    order = table.assign(set_order=table['set'] != 'std4', agent_order=table.agent.map(names.index),
                         key_order=table.key.map(conditions.index))
    return order.sort_values(['set_order', 'set', 'agent_order', 'key_order'])[table.columns]


def print_claims(scores: pd.DataFrame) -> None:
    main = scores[(scores['set'] == 'std4') & (scores['items'] >= MIN_ITEMS)]
    table = main.pivot(index='agent', columns='key', values='completed')
    change = table.sub(table.full, axis=0)   # points against the history score of the same agent
    strong, weaker = change.loc[STRONG], change.loc[WEAKER].dropna(subset='oracle')
    states = strong[['scratch', 'notes', 'ledger_inc']].stack()
    without_memory = table.none.dropna()
    print('\nGuaranteed trios completed (%), main conditions, first runs')
    print(table.loc[main.agent.unique(), MAIN_CONDITIONS].to_string(float_format='{:.0f}'.format, na_rep='--'))
    print(f'\nNo memory: {len(without_memory)} models, at most {without_memory.max():.1f}%')
    print(f'Oracle, strong agents: at most {strong.oracle.abs().max():.1f} points from the history')
    print(f'Own written state, strong agents: {states.min():+.1f} to {states.max():+.1f} points against the history')
    print(f'Oracle, {len(weaker)} weaker agents: at most {weaker.oracle.abs().max():.1f} points from the history; '
          f'{(table.oracle[weaker.index] < 50).sum()} complete less than half of the trios')
    for key in ('rag', 'toolstate'):
        loss = 0 - strong[key]
        others = loss.drop('Claude Sonnet 5.5')
        print(f'Loss with the {HARNESSES[key].label}, strong agents: {loss.min():.1f} to {loss.max():.1f} points, '
              f'mean {loss.mean():.1f}; without Claude Sonnet 5.5: {others.min():.1f} to {others.max():.1f}, '
              f'mean {others.mean():.1f}')
    successes = load_exam().query("set == 'std4' and success")
    other_numbers = [trio not in guaranteed for trio, guaranteed in zip(successes.trio_value, successes.guaranteed)]
    print(f'Successes with a number that was not guaranteed: {100 * sum(other_numbers) / len(successes):.1f}%')
    invalid = main.set_index(main.agent + ', ' + main.condition)['invalid answers']
    print(f'Invalid answers by cell: median {invalid.median():.1f}%; above 6%: '
          + '; '.join(f'{name} {share:.0f}%' for name, share in invalid[invalid > 6].items()))
    changed = main[main['completed, invalid as failures'] < main.completed]
    print('An invalid answer is replaced by a random legal card. Scores that fall if it counts as a failure: '
          + '; '.join(f'{row.agent}, {row.condition} {row.completed:.0f}% to {strict:.0f}%'
                      for row, strict in zip(changed.itertuples(), changed['completed, invalid as failures'])))


def main() -> None:
    scores = exam_scores()
    save_table(scores, 'exam_scores')
    print_claims(scores)


if __name__ == '__main__':
    main()
