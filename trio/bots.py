"""Scripted agents: random play, and a Monte Carlo policy with a perfect, limited or selected memory."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass

from .engine import Action, Config, TrioGame, TurnProgress
from .knowledge import KnowledgeTracker, View, certain_count, known_value, sample_world, world_value

WORLDS_PER_DECISION = 48


@dataclass
class PlayerState:
    """What a player sees on the table now, with no memory of the past."""
    me: int
    my_hand: list[int]
    sizes: list[int]
    center_present: list[bool]
    trios: list[list[int]]
    revealed: list[tuple[Action, int]]     # cards revealed in this turn
    progress: TurnProgress
    legal: list[Action]
    turn: int
    cfg: Config


def player_state(game: TrioGame, player: int) -> PlayerState:
    return PlayerState(me=player, my_hand=list(game.hands[player]), sizes=game.hand_sizes(),
                       center_present=game.center_present(), trios=[list(trios) for trios in game.trios],
                       revealed=list(game.revealed), progress=game.progress.copy(), legal=game.legal_actions(),
                       turn=game.turn, cfg=game.cfg)


class Agent:
    name = 'agent'

    def reset(self, game: TrioGame, seat: int) -> None:
        self.cfg = game.cfg
        self.seat = seat

    def observe(self, event: dict) -> None:
        pass

    def act(self, state: PlayerState) -> Action:
        raise NotImplementedError

    def choose_swap(self, state: PlayerState) -> int:
        """Team variant: the number to hand over to the partner."""
        raise NotImplementedError


class RandomBot(Agent):
    name = 'random'

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, state: PlayerState) -> Action:
        return self.rng.choice(state.legal)


SwapPolicy = Callable[[list[int], random.Random], int]


def swap_single(hand: list[int], rng: random.Random) -> int:
    """Give a number held only once, and keep the 7 if possible."""
    singles = [value for value in hand if hand.count(value) == 1]
    return rng.choice([value for value in singles if value != 7] or singles or hand)


def swap_random(hand: list[int], rng: random.Random) -> int:
    return rng.choice(hand)


def swap_mixed(give_seven: float, break_pair: float) -> SwapPolicy:
    """Give a held 7 with one probability, else break a pair with the other, else give a single card."""

    def swap(hand: list[int], rng: random.Random) -> int:
        if 7 in hand and rng.random() < give_seven:
            return 7
        paired = [value for value in hand if hand.count(value) >= 2]
        if paired and rng.random() < break_pair:
            return rng.choice(paired)
        return swap_single(hand, rng)

    return swap


def swap_seven(otherwise: SwapPolicy) -> SwapPolicy:
    """Always give a held 7."""
    return lambda hand, rng: 7 if 7 in hand else otherwise(hand, rng)


class MemoryBot(Agent):
    """Plays the reveal most likely to end in a trio, given what it remembers.

    `window` is the number of past reveals it remembers (None: all of them, 0: only the current turn).
    """

    def __init__(self, window: int | None = None, seed: int = 0, swap: SwapPolicy = swap_single):
        self.window = window
        self.rng = random.Random(seed)
        self.swap = swap
        self.name = 'perfect' if window is None else f'window{window}'

    def reset(self, game: TrioGame, seat: int) -> None:
        super().reset(game, seat)
        self.tracker = KnowledgeTracker(game, seat)

    def observe(self, event: dict) -> None:
        self.tracker.observe(event)

    def choose_swap(self, state: PlayerState) -> int:
        return self.swap(state.my_hand, self.rng)

    def remembered(self, state: PlayerState) -> View:
        return self.tracker.view(self.window)

    def act(self, state: PlayerState) -> Action:
        view = self.remembered(state)
        scores = score_actions(view, state, sample_worlds(view, self.rng, WORLDS_PER_DECISION),
                               instant_win=self.cfg.instant_win_value)
        best = max(scores.values())
        return self.rng.choice([action for action, score in scores.items() if score >= best - 1e-9])


class KeyedMemoryBot(MemoryBot):
    """A perfect memory of which the agent only sees the facts about some numbers, as with a retrieval key."""

    def __init__(self, numbers: Collection[int], seed: int = 0):
        super().__init__(seed=seed)
        self.numbers = set(numbers)

    def remembered(self, state: PlayerState) -> View:
        view = self.tracker.view()
        visible = self.numbers | {value for _, value in state.revealed}
        view.center_known = {pos: value for pos, value in view.center_known.items() if value in visible}
        for player, hand in enumerate(view.hands):
            if player != self.seat:
                view.hands[player] = _reachable([value if value in visible else None for value in hand])
        return view


def _reachable(hand: list[int | None]) -> list[int | None]:
    """Drop the known cards with an unknown card on both sides: neither end of the hand leads to them."""
    unknown = [index for index, value in enumerate(hand) if value is None]
    if not unknown:
        return hand
    return [None if unknown[0] < index < unknown[-1] else value for index, value in enumerate(hand)]


def sample_worlds(view: View, rng: random.Random, n: int) -> list[tuple[list, list]]:
    worlds = [sample_world(view, rng) for _ in range(n)]
    return [world for world in worlds if world is not None]


def score_actions(view: View, state: PlayerState, worlds: list[tuple[list, list]], instant_win: int | None,
                  explore_bonus: float = 0.01, own_penalty: float = 0.005) -> dict[Action, float]:
    """Estimated probability that each legal action ends in a trio in this turn.

    The value of the revealed card comes from the sampled worlds. The turn then goes on with the cards known for
    certain and, if they are not enough, with the most likely of the others.
    """
    legal = state.legal
    if not worlds:
        return dict.fromkeys(legal, 0.0)
    target = state.revealed[-1][1] if state.revealed else None
    needed_after = state.cfg.copies - len(state.revealed) - 1
    sources = _Sources(view, state, worlds)
    scores = {}
    for action in legal:
        progress = state.progress.after(action)
        outcomes = Counter(sources.values[action])
        score = 0.0
        for value, count in outcomes.items():
            if target is not None and value != target:
                continue
            certain = certain_count(view, value, progress) if needed_after > 0 else 0
            probability = count / len(worlds)
            if certain < needed_after:
                probability *= _chance_of_rest(sources, action, value, needed_after - certain)
            score += probability
        if action.kind == 'H' and action.player == state.me:
            score -= own_penalty
        elif len(outcomes) > 1:
            score += explore_bonus
        if target is None and list(outcomes) == [instant_win]:
            score += 0.05
        scores[action] = score
    return scores


class _Sources:
    """For each legal action, its card in every sampled world, and the card after it at the same end of the hand."""

    def __init__(self, view: View, state: PlayerState, worlds: list[tuple[list, list]]):
        self.values = {}
        self.known = {}
        self.next_values = {}
        self.next_known = {}
        for action in state.legal:
            self.values[action] = [world_value(world, action, state.progress) for world in worlds]
            self.known[action] = known_value(view, action, state.progress)
            if action.kind == 'H':
                progress = state.progress.after(action)
                if progress.low[action.player] + progress.high[action.player] < len(view.hands[action.player]):
                    self.next_values[action] = [world_value(world, action, progress) for world in worlds]
                    self.next_known[action] = known_value(view, action, progress)


def _chance_of_rest(sources: _Sources, action: Action, value: int, missing: int) -> float:
    """Probability of finding `missing` more cards of a number among the uncertain sources, after `action` shows one."""
    worlds = [index for index, seen in enumerate(sources.values[action]) if seen == value]
    chances = []
    for other in sources.values:
        values, known = ((sources.next_values, sources.next_known) if other == action
                         else (sources.values, sources.known))
        if other in values and known[other] != value:
            chances.append(sum(1 for index in worlds if values[other][index] == value) / len(worlds))
    chances.sort(reverse=True)
    result = 1.0
    for k in range(missing):
        result *= chances[k] if k < len(chances) else 0.0
    return result
