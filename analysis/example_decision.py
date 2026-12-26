"""The decision of the first figure of the paper: exam item 37, played by Gemini 3.1 Flash-Lite with the scratch."""

from __future__ import annotations

from trio.exam import replay, start_game
from trio.written_state import true_facts, view_before_turn

from .common import attempts, main_items

ITEM = 37


def main() -> None:
    item = main_items()[ITEM]
    game = start_game(item)
    replay(game, item, [])
    print(f'Hand of the agent: {item["hand"]}; trios taken: {sum(len(trios) for trios in game.trios)}')
    print(f'Facts known to a perfect memory: {true_facts(view_before_turn(item))}')
    print(f'Guaranteed numbers: {item["guaranteed"]}')
    decision = attempts('Gemini 3.1 Flash-Lite', 'scratch')[ITEM][0][0]
    print(f'\nAnswer of the agent:\n{decision["response"]}\n\nReveals {decision["action"]}: {decision["why"]}')


if __name__ == '__main__':
    main()
