"""What the agents write down against what the tracker knows, and how a separate LLM judge rates the same states."""

from __future__ import annotations

import pandas as pd

from trio.agent import RESPONSE_CHARS
from trio.harnesses import HARNESSES
from trio.models import NAMES, WEAKER
from trio.paths import STATE_PARSER_JUDGE
from trio.written_state import CONDITIONS, complete_numbers, needed_places, true_facts, view_before_turn, written_facts

from .common import attempts, first_runs, main_items, percent, save_table, wilson


def written_states() -> pd.DataFrame:
    """One row per item and first run in which the agent wrote a state before its first reveal."""
    views = {number: view_before_turn(item) for number, item in main_items().items()}
    runs = first_runs()
    runs = runs[(runs['set'] == 'std4') & runs.cond.isin(CONDITIONS)]
    rows = []
    for (agent, condition), cell_runs in runs.groupby(['agent', 'cond'], sort=False):
        first_calls = {number: tries[0][0] for number, tries in attempts(agent, condition).items()}
        for run in cell_runs.itertuples():
            call = first_calls[run.id]
            facts = written_facts(condition, call)
            guaranteed = main_items()[run.id]['guaranteed']
            truth = true_facts(views[run.id])
            rows.append({'agent': agent, 'condition': HARNESSES[condition].label, 'item': run.id,
                         'success': run.success, 'start of answer lost': _start_is_lost(call['response']),
                         'complete': bool(complete_numbers(facts, needed_places(views[run.id], guaranteed))),
                         'correct facts': sum(truth.get(place) == value for place, value in facts),
                         'wrong facts': sum(place in truth and truth[place] != value for place, value in facts),
                         'unknown to the tracker': sum(place not in truth for place, _ in facts),
                         'first reveal in a guaranteed trio': run.steps[0]['first_in_guaranteed']})
    return pd.DataFrame(rows)


def _start_is_lost(response: str) -> bool:
    """Whether the log, which keeps the end of an answer, has cut it above the heading of the written state."""
    return len(response) == RESPONSE_CHARS and 'MEMORY' not in response


def summary(states: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (agent, condition), items in states.groupby(['agent', 'condition'], sort=False):
        complete, failed = items[items.complete], items[~items.success]
        n_failed = int((~complete.success).sum())
        low, high = wilson(n_failed, len(complete))
        rows.append({'agent': agent, 'condition': condition, 'items': len(items),
                     'complete states': percent(items.complete), 'failure if complete': 100 - percent(complete.success),
                     'low': low, 'high': high, 'failures with a complete state': n_failed, 'failures': len(failed)})
    order = list(NAMES.values()).index
    return pd.DataFrame(rows).sort_values('agent', key=lambda agents: agents.map(order), kind='stable')


def main() -> None:
    states = written_states()
    save_table(states, 'written_states_by_item')
    save_table(summary(states), 'written_states')

    failed = states[states.agent.isin(WEAKER) & ~states.success]
    unused = failed[failed.complete]
    print(f'\nWeaker agents: {len(unused)} of {len(failed)} failures with a complete state, '
          f'{(unused["wrong facts"] == 0).sum()} of them with no wrong entry')
    outside = 100 - percent(unused['first reveal in a guaranteed trio'])
    print(f'First reveal outside every guaranteed trio in {outside:.0f}% of these failures')
    incomplete = failed[~failed.complete]
    lost = incomplete[incomplete['start of answer lost']]
    print(f'{len(incomplete)} failures with an incomplete state; {len(lost)} of these answers were logged without '
          f'their beginning ({(lost.condition == "scratch").sum()} with scratch, where the state is part of the '
          'answer; notes and ledger are also logged apart)')
    for complete, states_judged in pd.read_json(STATE_PARSER_JUDGE, lines=True).groupby('parser_complete'):
        print(f'LLM judge: {states_judged.judge_complete.sum()} of {len(states_judged)} sampled states labelled '
              f'{"complete" if complete else "incomplete"} are complete')


if __name__ == '__main__':
    main()
