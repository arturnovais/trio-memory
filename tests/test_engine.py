from collections import Counter

import pytest

from trio.bots import MemoryBot, RandomBot
from trio.engine import Action, Config, TrioGame
from trio.knowledge import KnowledgeTracker

from .helpers import play, play_out, small_game


def test_mismatch_ends_the_turn_and_returns_the_cards():
    game = small_game()
    assert play(game, [Action.hand(1, 'low'), Action.hand(2, 'low')], []) == 'fail'
    assert game.hands == [[2, 2, 5], [3, 8, 9], [2, 7, 12]]
    assert game.current == 1


def test_trio_leaves_the_game():
    game = small_game()
    assert play(game, [Action.center(1), Action.hand(0, 'low'), Action.hand(0, 'low')], []) == 'trio'
    assert game.trios[0] == [2]
    assert game.hands[0] == [5]
    assert game.center[1] is None


@pytest.mark.parametrize('n_players', [3, 4, 5, 6])
@pytest.mark.parametrize('seed', range(20))
def test_tracker_only_holds_true_facts_and_no_card_is_lost(n_players, seed):
    game = TrioGame(Config(n_players=n_players), seed)
    trackers = [KnowledgeTracker(game, seat) for seat in range(n_players)]

    def check() -> None:
        _check_facts(game, trackers)
        _check_cards(game)

    play_out(game, [RandomBot(seed + seat) for seat in range(n_players)], trackers, check)


def test_perfect_memories_finish_the_game():
    game = TrioGame(Config(n_players=4), seed=0)
    trackers = [KnowledgeTracker(game, seat) for seat in range(4)]
    play_out(game, [MemoryBot(seed=seat) for seat in range(4)], trackers, lambda: _check_facts(game, trackers))
    assert any(len(won) == 3 or 7 in won for won in game.trios)


def _check_facts(game: TrioGame, trackers: list[KnowledgeTracker]) -> None:
    for tracker in trackers:
        view = tracker.view()
        assert all(game.center[pos] == value for pos, value in view.center_known.items())
        for known, hand in zip(view.hands, game.hands, strict=True):
            assert all(value in (None, card) for value, card in zip(known, hand, strict=True))


def _check_cards(game: TrioGame) -> None:
    on_table = Counter(card for hand in [*game.hands, game.center] for card in hand if card is not None)
    taken = Counter(value for won in game.trios for value in won)
    assert all(on_table[value] + 3 * taken[value] == 3 for value in range(1, 13))
