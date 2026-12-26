"""The exam: single turns of scripted games in which a perfect memory guarantees a trio."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .bots import Agent, MemoryBot, player_state
from .engine import Action, Config, TrioGame
from .knowledge import KnowledgeTracker, View, guaranteed_numbers
from .paths import RESULTS
from .runner import step

CARDS_CLASSED = 3   # also in the set with four copies, where it only affects the description of the items

FACT_AGE_BINS = {'0-3': (0, 3), '4-7': (4, 7), '8-15': (8, 15), '16+': (16, float('inf'))}
GAME_LENGTH_BINS = {'20-49': (20, 49), '50-99': (50, 99), '100-199': (100, 199), '200+': (200, float('inf'))}


@dataclass(frozen=True)
class ExamSet:
    file: str
    game: dict                                          # arguments of `Config`
    items_per_bin: int
    n_games: int = 150                                  # games per memory window
    first_seed: int = 50000
    windows: tuple[int | None, ...] = (None, 8, 4)      # memory of the scripted players
    bins: tuple[str, dict] = ('age_turns', FACT_AGE_BINS)
    min_fact_age: int = 0
    max_per_game: int = 2

    @property
    def path(self) -> Path:
        return RESULTS / self.file


def _deck(players: int, numbers: int, copies: int, hand: int, center: int) -> dict:
    return {'n_players': players, 'n_values': numbers, 'copies': copies, 'hand_size': hand, 'center_size': center}


EXAM_SETS = {
    'std4': ExamSet('exam_items.json', {'n_players': 4}, items_per_bin=25),
    'long': ExamSet('exam_items_long.json', {'n_players': 4, 'max_turns': 320}, items_per_bin=15, n_games=80,
                    first_seed=70000, windows=(0,), bins=('turn', GAME_LENGTH_BINS), min_fact_age=10, max_per_game=1),
    'p8': ExamSet('exam_items_p8.json', _deck(players=8, numbers=24, copies=3, hand=8, center=8), items_per_bin=20,
                  n_games=100),
    'big30': ExamSet('exam_items_big30.json', _deck(players=4, numbers=30, copies=3, hand=10, center=50),
                     items_per_bin=20, n_games=120),
    'q12x4': ExamSet('exam_items_q12x4.json', _deck(players=4, numbers=12, copies=4, hand=8, center=16),
                     items_per_bin=20),
    'deep': ExamSet('exam_items_deep.json', _deck(players=5, numbers=30, copies=3, hand=15, center=15),
                    items_per_bin=20, n_games=100),
}


def load_items(name: str) -> list[dict]:
    return json.loads(EXAM_SETS[name].path.read_text())


def start_game(item: dict) -> TrioGame:
    return TrioGame(Config(**item['cfg']), item['seed'])


def replay(game: TrioGame, item: dict, observers: list, at_own_turn: Callable[[], None] | None = None) -> None:
    """Play the past of an item up to the turn of the exam. `at_own_turn` runs before each past turn of the seat."""
    for action in item['actions']:
        if at_own_turn and game.current == item['seat'] and not game.revealed:
            at_own_turn()
        step(game, Action(**action), observers)


def play_scripted(item: dict, agent: Agent) -> dict:
    """Let a scripted agent take the turn of an item. Returns the event that ends it."""
    game = start_game(item)
    agent.reset(game, item['seat'])
    replay(game, item, [agent])
    while game.turn == item['turn']:
        step(game, agent.act(player_state(game, item['seat'])), [agent])
    return game.events[-1]


def generate_items(name: str) -> list[dict]:
    exam = EXAM_SETS[name]
    candidates = [item for window in exam.windows
                  for seed in range(exam.first_seed, exam.first_seed + exam.n_games)
                  for item in _turns_with_guaranteed_trio(exam.game, seed, window)]
    return [{**item, 'id': index, 'set': name} for index, item in enumerate(_select(exam, candidates))]


def _turns_with_guaranteed_trio(game_args: dict, seed: int, window: int | None) -> list[dict]:
    """Every turn of a scripted game with a guaranteed trio that needs a fact from the past."""
    cfg = Config(**game_args)
    game = TrioGame(cfg, seed)
    seats = range(cfg.n_players)
    bots = [MemoryBot(window, seed=seed * 17 + seat) for seat in seats]
    for seat, bot in enumerate(bots):
        bot.reset(game, seat)
    trackers = [KnowledgeTracker(game, seat) for seat in seats]
    items, actions = [], []
    while not game.done:
        seat = game.current
        state = player_state(game, seat)
        if not state.revealed:
            facts = _describe_guaranteed_trio(game, trackers[seat])
            if facts:
                items.append({'cfg': dict(game_args), 'seed': seed, 'bot_window': window, 'seat': seat,
                              'n_actions': len(actions), 'turn': game.turn, **facts, 'actions': list(actions)})
        action = bots[seat].act(state)
        actions.append({'kind': action.kind, 'pos': action.pos, 'player': action.player, 'end': action.end})
        step(game, action, [*bots, *trackers])
    return items


def _describe_guaranteed_trio(game: TrioGame, tracker: KnowledgeTracker) -> dict | None:
    """The guaranteed numbers and what the easiest one needs: the fewest remembered facts, then the most recent."""
    view = tracker.view()
    guaranteed = guaranteed_numbers(view, tracker.progress)
    needs = []
    for value in guaranteed:
        in_hand = min(_copies_at_ends(view.hands[view.me], value), CARDS_CLASSED)
        facts = sorted(_remembered_at(tracker, view, value), reverse=True)[:CARDS_CLASSED - in_hand]
        needs.append((len(facts), min(facts, default=None), value))
    if not needs:
        return None
    n_facts, oldest, value = min(needs, key=lambda need: (need[0], -(need[1] or 0)))
    if n_facts == 0:
        return None
    turn_of_reveal = [event['t'] for event in game.events if event['type'] == 'reveal']
    seen_in_turn = turn_of_reveal[oldest]
    trios_since = sum(event['type'] == 'end' and event['result'] == 'trio' and event['t'] >= seen_in_turn
                      for event in game.events)
    return {'guaranteed': guaranteed, 'easiest_value': value, 'n_mem_facts': n_facts,
            'age_turns': game.turn - seen_in_turn, 'age_reveals': tracker.n_reveals - oldest,
            'trios_since': trios_since, 'history_reveals': tracker.n_reveals}


def _copies_at_ends(hand: list[int], value: int) -> int:
    """Copies of a number that its owner can reach from the ends of the hand."""
    low = next((index for index, card in enumerate(hand) if card != value), len(hand))
    high = next((index for index, card in enumerate(reversed(hand[low:])) if card != value), 0)
    return low + high


def _remembered_at(tracker: KnowledgeTracker, view: View, value: int) -> list[int]:
    """When each known copy of a number outside the hand was last seen."""
    seen = [seen_at for card, seen_at in tracker.center_known.values() if card == value]
    for player in range(len(view.hands)):
        if player == tracker.me:
            continue
        for end in (tracker.low_end[player], tracker.high_end[player]):
            for card, seen_at in end:
                if card != value:
                    break
                seen.append(seen_at)
    return seen


def _select(exam: ExamSet, candidates: list[dict]) -> list[dict]:
    """A random sample with the same number of items in each bin and few items from the same game."""
    rng = random.Random(0)
    field, bins = exam.bins
    selected = []
    for name, (first, last) in bins.items():
        pool = [item for item in candidates if first <= item[field] <= last and item['age_turns'] >= exam.min_fact_age]
        rng.shuffle(pool)
        per_game: Counter = Counter()
        chosen = []
        for item in pool:
            game = item['seed'], item['bot_window']
            if per_game[game] < exam.max_per_game and len(chosen) < exam.items_per_bin:
                per_game[game] += 1
                chosen.append({**item, 'age_bin': name})
        selected += chosen
    return selected
