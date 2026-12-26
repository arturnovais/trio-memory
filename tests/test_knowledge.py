import random
from collections import Counter

from trio.engine import Action, Config, TrioGame, TurnProgress
from trio.exam import load_items
from trio.knowledge import KnowledgeTracker, guaranteed_numbers, sample_world
from trio.written_state import complete_numbers, facts_from_text, needed_places, view_before_turn

from .helpers import play, small_game


def _guaranteed(tracker: KnowledgeTracker) -> list[int]:
    return guaranteed_numbers(tracker.view(), TurnProgress.start(3))


def test_trio_is_guaranteed_once_its_three_cards_are_known():
    game = small_game()
    tracker = KnowledgeTracker(game, 0)
    assert _guaranteed(tracker) == []
    play(game, [Action.center(1), Action.hand(1, 'low')], [tracker])
    assert _guaranteed(tracker) == [2]   # one 2 in the centre and two at the low end of the own hand


def test_facts_about_moved_cards_are_dropped():
    game = small_game()
    tracker = KnowledgeTracker(game, 1)
    play(game, [Action.hand(0, 'low'), Action.center(0)], [tracker])
    assert tracker.view().hands[0][0] == 2
    game.current = 0
    play(game, [Action.center(1), Action.hand(0, 'low'), Action.hand(0, 'low')], [tracker])
    view = tracker.view()
    assert view.hands[0] == [None]
    assert view.center_known == {0: 4}


def test_every_exam_item_has_the_guaranteed_numbers_of_the_tracker():
    for item in load_items('std4'):
        view = view_before_turn(item)
        assert guaranteed_numbers(view, TurnProgress.start(4)) == item['guaranteed']


def test_sampled_worlds_agree_with_the_known_cards():
    game = TrioGame(Config(n_players=4), seed=3)
    tracker = KnowledgeTracker(game, 0)
    play(game, [Action.center(0), Action.hand(1, 'high')], [tracker])
    hands, center = sample_world(tracker.view(), random.Random(0))
    assert hands[0] == game.hands[0]
    assert hands[1][-1] == game.hands[1][-1]
    assert center[0] == game.center[0]
    assert Counter(card for cards in [*hands, center] for card in cards) == Counter({v: 3 for v in range(1, 13)})


def test_written_state_is_complete_when_it_names_every_remembered_card():
    item = load_items('std4')[37]
    needed = needed_places(view_before_turn(item), item['guaranteed'])
    assert complete_numbers(facts_from_text('- P3: lowest is 1\n- Center: C3=1, C4=1, C5=2'), needed) == [1]
    assert complete_numbers(facts_from_text('- Center: C3=1, C5=2'), needed) == []
