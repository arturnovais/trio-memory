"""The memory ground truth: what a player who forgets nothing knows after every public event."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from .engine import Action, Config, TrioGame, TurnProgress


@dataclass
class View:
    """The facts a player remembers at one moment. An unknown card is None."""
    me: int
    n_values: int
    copies: int
    center_present: list[bool]
    center_known: dict[int, int]            # position -> number, only for cards still on the table
    hands: list[list[int | None]]           # sorted, one list per player
    claimed: set[int]                       # numbers whose trio was taken

    def in_play(self) -> list[int]:
        return [value for value in range(1, self.n_values + 1) if value not in self.claimed]


class KnowledgeTracker:
    """Follows the public log for one player and drops the facts that stop being true.

    For each opponent, `low_end` and `high_end` hold the known cards from the lowest up and from the highest down.
    Every fact carries the number of the reveal in which it was last seen.
    """

    def __init__(self, game: TrioGame, me: int):
        self.cfg: Config = game.cfg
        self.me = me
        self.my_hand = list(game.hands[me])
        self.sizes = game.hand_sizes()
        self.center_present = [True] * len(game.center)
        self.center_known: dict[int, tuple[int, int]] = {}
        self.low_end: list[list[tuple[int, int]]] = [[] for _ in game.hands]
        self.high_end: list[list[tuple[int, int]]] = [[] for _ in game.hands]
        self.claimed: set[int] = set()
        self.n_reveals = 0
        self._start_turn()

    def _start_turn(self) -> None:
        self.first_reveal_of_turn = self.n_reveals
        self.progress = TurnProgress.start(self.cfg.n_players)

    def observe(self, event: dict) -> None:
        if event['type'] == 'swap':
            self._observe_swap(event)
        elif event['type'] == 'reveal':
            self._observe_reveal(event)
        else:
            if event['result'] == 'trio':
                self._remove_trio(event['value'])
            self._start_turn()

    def _observe_swap(self, event: dict) -> None:
        a, b = event['players']
        for player, partner in ((a, b), (b, a)):
            if player == self.me:
                self.my_hand.remove(event['give'][player])
                self.my_hand = sorted(self.my_hand + [event['give'][partner]])
            else:
                self.low_end[player] = []
                self.high_end[player] = []

    def _observe_reveal(self, event: dict) -> None:
        fact = (event['value'], self.n_reveals)
        self.n_reveals += 1
        if event['kind'] == 'C':
            self.center_known[event['pos']] = fact
            self.progress.center.add(event['pos'])
            return
        player = event['player']
        end, taken = ((self.low_end, self.progress.low) if event['end'] == 'low'
                      else (self.high_end, self.progress.high))
        end[player][event['depth']:event['depth'] + 1] = [fact]
        taken[player] += 1

    def _remove_trio(self, value: int) -> None:
        self.claimed.add(value)
        for pos in self.progress.center:
            self.center_present[pos] = False
            del self.center_known[pos]
        for player in range(self.cfg.n_players):
            low, high = self.progress.low[player], self.progress.high[player]
            self.sizes[player] -= low + high
            self.low_end[player] = self.low_end[player][low:][:self.sizes[player]]
            self.high_end[player] = self.high_end[player][high:][:self.sizes[player]]
            if player == self.me:
                self.my_hand = self.my_hand[low:len(self.my_hand) - high]

    def view(self, window: int | None = None) -> View:
        """What the player remembers: everything, or only the last `window` reveals and the current turn."""

        def remembered(seen_at: int) -> bool:
            return window is None or seen_at >= self.first_reveal_of_turn or self.n_reveals - seen_at <= window

        center = {pos: value for pos, (value, seen_at) in sorted(self.center_known.items()) if remembered(seen_at)}
        hands = []
        for player, size in enumerate(self.sizes):
            if player == self.me:
                hands.append(list(self.my_hand))
                continue
            hand: list[int | None] = [None] * size
            for end, positions in ((self.low_end[player], range(size)),
                                   (self.high_end[player], reversed(range(size)))):
                for position, (value, seen_at) in zip(positions, end):
                    if not remembered(seen_at):
                        break
                    hand[position] = value
            hands.append(hand)
        return View(self.me, self.cfg.n_values, self.cfg.copies, list(self.center_present), center, hands,
                    set(self.claimed))


def known_value(view: View, action: Action, progress: TurnProgress) -> int | None:
    """The number that the action will certainly reveal, or None if the view does not tell."""
    if action.kind == 'C':
        return view.center_known.get(action.pos)
    hand = view.hands[action.player]
    index = progress.index(action, len(hand))
    return hand[index] if 0 <= index < len(hand) else None


def certain_count(view: View, value: int, progress: TurnProgress) -> int:
    """How many cards of a number can still be revealed for certain in the current turn."""
    count = sum(1 for pos, known in view.center_known.items() if known == value and pos not in progress.center)
    for player, hand in enumerate(view.hands):
        first, last = progress.low[player], len(hand) - 1 - progress.high[player]
        low = first
        while low <= last and hand[low] == value:
            low += 1
        high = last
        while high >= low and hand[high] == value:
            high -= 1
        count += (low - first) + (last - high)
    return count


def guaranteed_numbers(view: View, progress: TurnProgress) -> list[int]:
    """Numbers whose trio the player can complete from memory alone."""
    return [value for value in view.in_play() if certain_count(view, value, progress) >= view.copies]


def unseen_cards(view: View) -> Counter:
    known = Counter(view.center_known.values())
    for hand in view.hands:
        known.update(value for value in hand if value is not None)
    return Counter({value: view.copies - known[value] for value in view.in_play() if known[value] < view.copies})


def sample_world(view: View, rng: random.Random, tries: int = 50) -> tuple[list, list] | None:
    """Draw hands and center consistent with the view, or None if no draw succeeds.

    The hands are filled in random order, each with cards that fit between its known ends, and the remaining cards go
    to the center. This is close to the exact distribution, but not equal to it.
    """
    unseen = unseen_cards(view)
    hidden_center = [pos for pos, present in enumerate(view.center_present)
                     if present and pos not in view.center_known]
    gaps = []
    for player, hand in enumerate(view.hands):
        hidden = [index for index, value in enumerate(hand) if value is None]
        if hidden:
            smallest = max((value for value in hand[:hidden[0]] if value is not None), default=1)
            largest = min((value for value in hand[hidden[-1] + 1:] if value is not None), default=view.n_values)
            gaps.append((player, hidden, smallest, largest))
    for _ in range(tries):
        world = _fill_gaps(view, list(unseen.elements()), gaps, hidden_center, rng)
        if world is not None:
            return world
    return None


def _fill_gaps(view: View, cards: list[int], gaps: list[tuple], hidden_center: list[int],
               rng: random.Random) -> tuple[list, list] | None:
    rng.shuffle(gaps)
    hands = [list(hand) for hand in view.hands]
    for player, hidden, smallest, largest in gaps:
        fitting = [index for index, value in enumerate(cards) if smallest <= value <= largest]
        if len(fitting) < len(hidden):
            return None
        drawn = set(rng.sample(fitting, len(hidden)))
        for index, value in zip(hidden, sorted(cards[k] for k in drawn)):
            hands[player][index] = value
        cards = [value for k, value in enumerate(cards) if k not in drawn]
    if len(cards) != len(hidden_center):
        return None
    rng.shuffle(cards)
    center = [view.center_known.get(pos) for pos in range(len(view.center_present))]
    for pos, value in zip(hidden_center, cards):
        center[pos] = value
    return hands, center


def world_value(world: tuple[list, list], action: Action, progress: TurnProgress) -> int:
    hands, center = world
    if action.kind == 'C':
        return center[action.pos]
    hand = hands[action.player]
    return hand[progress.index(action, len(hand))]
