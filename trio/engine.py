"""The rules of Trio. Players and center positions count from 0 here and from 1 in the text shown to the models."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

# players -> (cards per hand, cards in the center), for the standard deck of 12 numbers in 3 copies
STANDARD_DEALS = {3: (9, 9), 4: (7, 8), 5: (6, 6), 6: (5, 6)}


@dataclass(frozen=True)
class Config:
    n_players: int = 4
    n_values: int = 12
    copies: int = 3
    hand_size: int | None = None
    center_size: int | None = None
    trios_to_win: int = 3
    instant_win_value: int | None = 7
    max_turns: int = 400
    teams: bool = False

    def deal_sizes(self) -> tuple[int, int]:
        """Cards per hand and cards in the center."""
        if self.hand_size is None:
            hand, center = STANDARD_DEALS[self.n_players]
        else:
            hand, center = self.hand_size, self.center_size
        if hand * self.n_players + center != self.n_values * self.copies:
            raise ValueError(f'{hand} cards for each of {self.n_players} players and {center} in the center '
                             f'do not add up to {self.n_values * self.copies} cards')
        return hand, center

    def tag(self) -> str:
        """Name of the configuration in the logs."""
        hand, center = self.deal_sizes()
        name = f'p{self.n_players}_v{self.n_values}x{self.copies}_h{hand}_c{center}'
        return name + '_teams' if self.teams else name

    def team_of(self, player: int) -> int:
        return player % (self.n_players // 2) if self.teams else player

    def partner(self, player: int) -> int | None:
        return (player + self.n_players // 2) % self.n_players if self.teams else None


@dataclass(frozen=True)
class Action:
    """Reveal a center card (kind 'C', `pos`) or the next hidden card at one end of a hand (kind 'H')."""
    kind: str
    pos: int = -1
    player: int = -1
    end: str = ''

    @staticmethod
    def center(pos: int) -> Action:
        return Action('C', pos=pos)

    @staticmethod
    def hand(player: int, end: str) -> Action:
        return Action('H', player=player, end=end)


@dataclass
class TurnProgress:
    """Cards that are face up in the current turn: how many at each end of each hand, and which center positions."""
    low: list[int]
    high: list[int]
    center: set[int] = field(default_factory=set)

    @staticmethod
    def start(n_players: int) -> TurnProgress:
        return TurnProgress([0] * n_players, [0] * n_players)

    def copy(self) -> TurnProgress:
        return TurnProgress(list(self.low), list(self.high), set(self.center))

    def reveal(self, action: Action) -> None:
        if action.kind == 'C':
            self.center.add(action.pos)
        elif action.end == 'low':
            self.low[action.player] += 1
        else:
            self.high[action.player] += 1

    def after(self, action: Action) -> TurnProgress:
        progress = self.copy()
        progress.reveal(action)
        return progress

    def depth(self, action: Action) -> int:
        """Number of cards already face up at the end of the hand that the action reveals."""
        return self.low[action.player] if action.end == 'low' else self.high[action.player]

    def index(self, action: Action, hand_size: int) -> int:
        """Position, in the sorted hand, of the card that the action reveals."""
        depth = self.depth(action)
        return depth if action.end == 'low' else hand_size - 1 - depth


class TrioGame:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.seed = seed
        rng = random.Random(seed)
        hand_size, _ = cfg.deal_sizes()
        deck = [value for value in range(1, cfg.n_values + 1) for _ in range(cfg.copies)]
        rng.shuffle(deck)
        self.hands = [sorted(deck[p * hand_size:(p + 1) * hand_size]) for p in range(cfg.n_players)]
        self.center: list[int | None] = list(deck[hand_size * cfg.n_players:])
        self.trios: list[list[int]] = [[] for _ in range(cfg.n_players)]
        self.current = rng.randrange(cfg.n_players)
        self.turn = 0
        self.events: list[dict] = []
        self.winner: int | None = None
        self.done = False
        # Each team swaps one card in secret at the start, and again after every trio of the other team.
        self.pending_swaps = list(range(cfg.n_players // 2)) if cfg.teams else []
        self._start_turn()

    def _start_turn(self) -> None:
        self.revealed: list[tuple[Action, int]] = []
        self.progress = TurnProgress.start(self.cfg.n_players)

    def hand_sizes(self) -> list[int]:
        return [len(hand) for hand in self.hands]

    def center_present(self) -> list[bool]:
        return [value is not None for value in self.center]

    def legal_actions(self) -> list[Action]:
        actions = [Action.center(pos) for pos, value in enumerate(self.center)
                   if value is not None and pos not in self.progress.center]
        for player, hand in enumerate(self.hands):
            if self.progress.low[player] + self.progress.high[player] < len(hand):
                actions.append(Action.hand(player, 'low'))
                actions.append(Action.hand(player, 'high'))
        return actions

    def value_of(self, action: Action) -> int:
        """The card that the action would reveal."""
        if action.kind == 'C':
            return self.center[action.pos]
        hand = self.hands[action.player]
        return hand[self.progress.index(action, len(hand))]

    def step(self, action: Action) -> str | None:
        """Reveal one card. Returns 'trio' or 'fail' if that ends the turn, and None if the turn goes on."""
        if self.done or action not in self.legal_actions():
            raise ValueError(f'illegal action: {action}')
        value = self.value_of(action)
        depth = self.progress.depth(action) if action.kind == 'H' else 0
        self.progress.reveal(action)
        self.revealed.append((action, value))
        self.events.append({'type': 'reveal', 't': self.turn, 'p': self.current, 'kind': action.kind,
                            'pos': action.pos, 'player': action.player, 'end': action.end, 'depth': depth,
                            'value': value, 'k': len(self.revealed)})
        if len(self.revealed) >= 2 and value != self.revealed[-2][1]:
            return self._end_turn('fail')
        if len(self.revealed) == self.cfg.copies:
            return self._end_turn('trio')
        if not self.legal_actions():
            return self._end_turn('fail')
        return None

    def _end_turn(self, result: str) -> str:
        value = self.revealed[-1][1] if result == 'trio' else None
        if result == 'trio':
            self._take_trio(value)
        self.events.append({'type': 'end', 't': self.turn, 'p': self.current, 'result': result, 'value': value})
        self._start_turn()
        self.turn += 1
        self.current = (self.current + 1) % self.cfg.n_players
        if self.turn >= self.cfg.max_turns or not self.legal_actions():
            self.done = True
        return result

    def _take_trio(self, value: int) -> None:
        for pos in self.progress.center:
            self.center[pos] = None
        for player, hand in enumerate(self.hands):
            self.hands[player] = hand[self.progress.low[player]:len(hand) - self.progress.high[player]]
        self.trios[self.current].append(value)
        if value == self.cfg.instant_win_value or self._side_trios(self.current) >= self.cfg.trios_to_win:
            self.winner = self.current
            self.done = True
        elif self.cfg.teams:
            own_team = self.cfg.team_of(self.current)
            self.pending_swaps += [team for team in range(self.cfg.n_players // 2) if team != own_team]

    def _side_trios(self, player: int) -> int:
        """Trios of the player, or of both partners in the team variant."""
        partner = self.cfg.partner(player)
        return len(self.trios[player]) + (0 if partner is None else len(self.trios[partner]))

    def swap(self, team: int, give: dict[int, int]) -> dict:
        """Secret swap between partners: `give` maps each partner to the number handed over."""
        a, b = sorted(give)
        if self.cfg.partner(a) != b or self.cfg.team_of(a) != team:
            raise ValueError(f'players {a} and {b} are not team {team}')
        self.hands[a].remove(give[a])
        self.hands[b].remove(give[b])
        self.hands[a] = sorted(self.hands[a] + [give[b]])
        self.hands[b] = sorted(self.hands[b] + [give[a]])
        event = {'type': 'swap', 't': self.turn, 'team': team, 'players': [a, b], 'give': {a: give[a], b: give[b]}}
        self.events.append(event)
        return event
