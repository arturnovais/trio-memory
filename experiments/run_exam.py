"""Run an LLM agent on the exam. Finished items are skipped, so an interrupted run can be repeated.

    python -m experiments.run_exam --group main
    python -m experiments.run_exam --model gemini:gemini-3.8-flash:low --condition rag --items 0-11,25-36
"""

from __future__ import annotations

import argparse

from trio.agent import LLMAgent, append_jsonl
from trio.backends import make_backend
from trio.bots import PlayerState, player_state
from trio.engine import Action
from trio.exam import EXAM_SETS, load_items, replay, start_game
from trio.harnesses import HARNESSES
from trio.knowledge import KnowledgeTracker, View, known_value
from trio.paths import EXAM_CALLS, EXAM_RESULTS
from trio.runner import step

from .jobs import finished, load_runs, parse_ids, run_jobs


def take_exam(item: dict, exam_set: str, spec: str, condition: str, rep: int, probe: bool) -> dict:
    """Play one item and return its record. With `probe`, the agent first lists every card it knows."""
    game = start_game(item)
    seat = item['seat']
    agent = LLMAgent(make_backend(spec), condition, log_path=EXAM_CALLS, seed=item['id'])
    agent.reset(game, seat)
    tracker = KnowledgeTracker(game, seat)
    replay(game, item, [agent, tracker], at_own_turn=lambda: _update_memory(agent, player_state(game, seat)))
    record = {'set': exam_set, 'id': item['id'], 'llm': spec, 'cond': condition, 'rep': rep,
              **{key: item[key] for key in ('age_bin', 'age_turns', 'n_mem_facts', 'trios_since', 'history_reveals',
                                            'guaranteed')}}
    if probe:
        stated = agent.state_known_cards(player_state(game, seat))
        record['probe'] = score_stated_cards(stated, tracker.view())
        record['probe_raw'] = stated
    steps = []
    result = None
    while result is None:
        state, view = player_state(game, seat), tracker.view()
        action = agent.act(state)
        steps.append(_describe_step(state, view, action, game.value_of(action), item['guaranteed']))
        result = step(game, action, [agent, tracker])
    success = result == 'trio'
    return {**record, 'success': success, 'trio_value': steps[-1]['value'] if success else None, 'steps': steps,
            'cost': agent.cost, 'n_calls': agent.n_calls, 'n_invalid': agent.n_invalid,
            'n_mem0_adds': agent.mem0.n_adds if condition == 'mem0' else 0, 'tool_counts': agent.tool_counts}


def _update_memory(agent: LLMAgent, state: PlayerState) -> None:
    if agent.harness.rebuilt_in_replay:
        agent.rewrite_notes(state)
    elif agent.condition == 'mem0':
        agent.store_events_in_mem0()


def _describe_step(state: PlayerState, view: View, action: Action, value: int, guaranteed: list[int]) -> dict:
    known = known_value(view, action, state.progress)
    target = state.revealed[-1][1] if state.revealed else None
    return {'k': len(state.revealed) + 1, 'kv': known, 'target': target, 'value': value,
            'known_mismatch': target is not None and known is not None and known != target,
            'first_in_guaranteed': target is None and known in guaranteed}


def score_stated_cards(stated: dict, view: View) -> dict:
    """Compare the cards that an agent says it knows with those the tracker knows."""
    truth = {('C', pos, 0, value) for pos, value in view.center_known.items()}
    for player, hand in enumerate(view.hands):
        if player != view.me:
            truth |= _known_from_end('L', player, hand) | _known_from_end('H', player, hand[::-1])
    claimed = _claimed_cards(stated)
    correct = truth & claimed

    def n_center(cards: set[tuple]) -> int:
        return sum(card[0] == 'C' for card in cards)

    return {'n_truth': len(truth), 'n_claimed': len(claimed), 'tp': len(correct), 'n_truth_center': n_center(truth),
            'tp_center': n_center(correct), 'n_claimed_center': n_center(claimed)}


def _known_from_end(end: str, player: int, cards: list[int | None]) -> set[tuple]:
    n_known = cards.index(None) if None in cards else len(cards)
    return {(end, player, depth, value) for depth, value in enumerate(cards[:n_known])}


def _claimed_cards(stated: dict) -> set[tuple]:
    """The cards in the answer. Reading stops at the first entry that does not have the requested form."""
    claimed = set()
    try:
        for place, value in (stated.get('center') or {}).items():
            claimed.add(('C', int(str(place).upper().lstrip('C')) - 1, 0, int(value)))
        for name, ends in (stated.get('hands') or {}).items():
            player = int(str(name).upper().lstrip('P').split()[0]) - 1
            for code, end in (('L', 'lowest'), ('H', 'highest')):
                for depth, value in enumerate((ends or {}).get(end) or []):
                    claimed.add((code, player, depth, int(value)))
    except (ValueError, TypeError, AttributeError):
        return claimed
    return claimed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--group', help='run every row of this group in exam_runs.csv')
    parser.add_argument('--model', help='model spec, see trio/models.py')
    parser.add_argument('--condition', choices=HARNESSES)
    parser.add_argument('--set', default='std4', choices=EXAM_SETS)
    parser.add_argument('--items', default='all', help='item numbers, for example 0-11,25-36')
    parser.add_argument('--rep', type=int, default=0, help='number of the repetition')
    parser.add_argument('--probe', action='store_true', help='first ask the agent for every card it knows')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    runs = load_runs('exam_runs.csv', args.group) if args.group else [
        {'set': args.set, 'model': args.model, 'condition': args.condition, 'items': args.items, 'rep': args.rep,
         'probe': args.probe}]
    done = finished(EXAM_RESULTS, lambda r: (r.get('set', 'std4'), r['id'], r['llm'], r['cond'], r.get('rep', 0),
                                             'probe' in r))
    jobs = []
    for run in runs:
        rep, probe = int(run['rep']), run['probe'] in (True, 'yes')
        for item in load_items(run['set']):
            key = run['set'], item['id'], run['model'], run['condition'], rep, probe
            if (run['items'] == 'all' or item['id'] in parse_ids(run['items'])) and key not in done:
                jobs.append((item, run['set'], run['model'], run['condition'], rep, probe))
    run_jobs(jobs, lambda *job: append_jsonl(EXAM_RESULTS, take_exam(*job)), args.workers)


if __name__ == '__main__':
    main()
