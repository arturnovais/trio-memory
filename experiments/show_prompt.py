"""Print the system prompt and the first prompt of an exam item under a condition.

    python -m experiments.show_prompt rag --item 37

No model is called, so the notes and the ledger, which an agent writes, are empty here, and Mem0 is not available.
"""

from __future__ import annotations

import argparse

from trio.agent import LLMAgent
from trio.backends import make_backend
from trio.bots import player_state
from trio.exam import EXAM_SETS, load_items, replay, start_game
from trio.harnesses import HARNESSES

MODEL = 'gemini:gemini-3.8-flash:low'   # the prompts are the same for all models


def first_prompt(item: dict, condition: str) -> tuple[str, str]:
    game = start_game(item)
    agent = LLMAgent(make_backend(MODEL), condition, seed=item['id'])
    agent.reset(game, item['seat'])
    replay(game, item, [agent])
    return agent.system, agent.build_prompt(player_state(game, item['seat']))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('condition', choices=[name for name in HARNESSES if name != 'mem0'])
    parser.add_argument('--set', default='std4', choices=EXAM_SETS)
    parser.add_argument('--item', type=int, default=0)
    args = parser.parse_args()
    item = next(item for item in load_items(args.set) if item['id'] == args.item)
    system, prompt = first_prompt(item, args.condition)
    print(f'SYSTEM PROMPT\n\n{system}\n\nPROMPT\n\n{prompt}')


if __name__ == '__main__':
    main()
