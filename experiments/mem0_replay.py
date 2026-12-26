"""Rebuild the Mem0 store of every item of the main exam and record what the search returns, without the agent.

    python -m experiments.mem0_replay

This repeats the second of the two stored replays, which reads whole stores: the first one cut each store at 20
memories. The extraction calls a model, so a new replay can differ from the stored one.
"""

from __future__ import annotations

import argparse

from trio.agent import LLMAgent, append_jsonl
from trio.backends import make_backend
from trio.exam import load_items, replay, start_game
from trio.harnesses import mem0_query
from trio.paths import MEM0_REPLAY_FULL_STORE

from .jobs import finished, parse_ids, run_jobs

SPEC = 'gemini:gemini-3.8-flash:low'


def replay_item(item: dict) -> dict:
    game = start_game(item)
    agent = LLMAgent(make_backend(SPEC), 'mem0', seed=item['id'])
    agent.reset(game, item['seat'])
    replay(game, item, [agent], at_own_turn=agent.store_events_in_mem0)
    hand = sorted(set(game.hands[item['seat']]))
    store = agent.mem0.all()
    return {'id': item['id'], 'hand': hand, 'guaranteed': item['guaranteed'],
            'retrieved': agent.mem0.search(mem0_query(hand)), 'n_store': len(store), 'store': store}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--items', default='0-99', help='item numbers, for example 0-11,25-36')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    done = finished(MEM0_REPLAY_FULL_STORE, lambda record: (record['id'],))
    jobs = [(item,) for item in load_items('std4')
            if item['id'] in parse_ids(args.items) and (item['id'],) not in done]
    run_jobs(jobs, lambda item: append_jsonl(MEM0_REPLAY_FULL_STORE, replay_item(item)), args.workers)


if __name__ == '__main__':
    main()
