"""Motor do jogo Trio (regras resumidas na Seç. 3.1 do artigo).

Convenções internas: jogadores e posições do centro são 0-indexados.
Textos voltados ao LLM (render.py) usam 1-indexação (P1.., C1..).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

# jogadores -> (cartas por jogador, cartas no centro), baralho padrão 12 x 3
DEAL_TABLE = {3: (9, 9), 4: (7, 8), 5: (6, 6), 6: (5, 6)}


@dataclass
class Config:
    n_players: int = 4
    n_values: int = 12
    copies: int = 3                       # tamanho do "trio" (cópias por número)
    hand_size: Optional[int] = None
    center_size: Optional[int] = None
    trios_to_win: int = 3
    instant_win_value: Optional[int] = 7  # trio de 7 vence na hora
    max_turns: int = 400
    teams: bool = False                   # variante de times (4 jogadores: P1+P3 contra P2+P4, sem centro)

    def resolved(self) -> tuple[int, int]:
        total = self.n_values * self.copies
        hs, cs = self.hand_size, self.center_size
        if hs is None and cs is None:
            if self.n_values == 12 and self.copies == 3 and self.n_players in DEAL_TABLE:
                hs, cs = DEAL_TABLE[self.n_players]
            else:
                cs = max(1, round(total / (self.n_players + 1.5)))
                hs = (total - cs) // self.n_players
                cs = total - hs * self.n_players
        elif hs is None:
            hs = (total - cs) // self.n_players
        if cs is None:
            cs = total - hs * self.n_players
        assert hs * self.n_players + cs == total, (hs, cs, total)
        return hs, cs

    def tag(self) -> str:
        hs, cs = self.resolved()
        return f"p{self.n_players}_v{self.n_values}x{self.copies}_h{hs}_c{cs}" + ('_teams' if self.teams else '')

    def team_of(self, p: int) -> int:
        return p % (self.n_players // 2) if self.teams else p

    def partner(self, p: int) -> Optional[int]:
        return (p + self.n_players // 2) % self.n_players if self.teams else None


@dataclass(frozen=True)
class Action:
    kind: str           # 'C' = carta do centro, 'H' = ponta de uma mão
    pos: int = -1       # posição no centro (kind == 'C')
    player: int = -1    # dono da mão (kind == 'H')
    end: str = ''       # 'low' | 'high' (kind == 'H')

    @staticmethod
    def center(pos: int) -> "Action":
        return Action('C', pos=pos)

    @staticmethod
    def hand(player: int, end: str) -> "Action":
        return Action('H', player=player, end=end)


class TrioGame:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.rng = random.Random(seed)
        hs, _ = cfg.resolved()
        deck = [v for v in range(1, cfg.n_values + 1) for _ in range(cfg.copies)]
        self.rng.shuffle(deck)
        P = cfg.n_players
        self.hands: list[list[int]] = [sorted(deck[i * hs:(i + 1) * hs]) for i in range(P)]
        self.center: list[Optional[int]] = list(deck[hs * P:])
        self.trios: list[list[int]] = [[] for _ in range(P)]
        self.current = self.rng.randrange(P)
        self.turn = 0
        self.events: list[dict] = []      # log público completo
        self.winner: Optional[int] = None
        self.done = False
        # variante de times: cada dupla troca uma carta em segredo no início e após cada trio do time adversário
        self.pending_swaps: list[int] = list(range(P // 2)) if cfg.teams else []
        self._reset_turn()

    def team_trios(self, p: int) -> list[int]:
        if not self.cfg.teams:
            return self.trios[p]
        q = self.cfg.partner(p)
        return self.trios[p] + self.trios[q]

    def swap(self, team: int, give: dict[int, int]) -> dict:
        """Troca secreta: give = {assento: valor entregue ao parceiro}. Evento público não mostra os valores."""
        a, b = sorted(give)
        assert self.cfg.partner(a) == b and self.cfg.team_of(a) == team
        va, vb = give[a], give[b]
        self.hands[a].remove(va)
        self.hands[b].remove(vb)
        self.hands[a] = sorted(self.hands[a] + [vb])
        self.hands[b] = sorted(self.hands[b] + [va])
        ev = {'type': 'swap', 't': self.turn, 'team': team, 'players': [a, b], 'give': {a: va, b: vb}}
        self.events.append(ev)
        return ev

    # ------------------------------------------------------------------ estado do turno
    def _reset_turn(self):
        P = self.cfg.n_players
        self.revealed: list[tuple[Action, int]] = []
        self.low_taken = [0] * P
        self.high_taken = [0] * P
        self.center_up: set[int] = set()

    def hand_sizes(self) -> list[int]:
        return [len(h) for h in self.hands]

    def center_present(self) -> list[bool]:
        return [v is not None for v in self.center]

    def legal_actions(self) -> list[Action]:
        acts = []
        for i, v in enumerate(self.center):
            if v is not None and i not in self.center_up:
                acts.append(Action.center(i))
        for j, h in enumerate(self.hands):
            if self.low_taken[j] + self.high_taken[j] < len(h):
                acts.append(Action.hand(j, 'low'))
                acts.append(Action.hand(j, 'high'))
        return acts

    def is_legal(self, a: Action) -> bool:
        if a.kind == 'C':
            return 0 <= a.pos < len(self.center) and self.center[a.pos] is not None and a.pos not in self.center_up
        if a.kind == 'H':
            return (0 <= a.player < len(self.hands) and a.end in ('low', 'high')
                    and self.low_taken[a.player] + self.high_taken[a.player] < len(self.hands[a.player]))
        return False

    def peek(self, a: Action) -> int:
        """Valor que a ação revelaria (uso interno do motor/oráculo)."""
        if a.kind == 'C':
            return self.center[a.pos]
        h = self.hands[a.player]
        return h[self.low_taken[a.player]] if a.end == 'low' else h[len(h) - 1 - self.high_taken[a.player]]

    # ------------------------------------------------------------------ dinâmica
    def step(self, a: Action) -> dict:
        """Revela uma carta. Retorna {'value', 'turn_over', 'result'}."""
        assert not self.done
        assert self.is_legal(a), a
        v = self.peek(a)
        depth = 0
        if a.kind == 'C':
            self.center_up.add(a.pos)
        else:
            if a.end == 'low':
                depth = self.low_taken[a.player]
                self.low_taken[a.player] += 1
            else:
                depth = self.high_taken[a.player]
                self.high_taken[a.player] += 1
        self.revealed.append((a, v))
        self.events.append({'type': 'reveal', 't': self.turn, 'p': self.current, 'kind': a.kind,
                            'pos': a.pos, 'player': a.player, 'end': a.end, 'depth': depth,
                            'value': v, 'k': len(self.revealed)})
        if len(self.revealed) >= 2 and v != self.revealed[-2][1]:
            return self._end_turn('fail', v)
        if len(self.revealed) == self.cfg.copies:
            return self._end_turn('trio', v)
        if not self.legal_actions():
            return self._end_turn('fail', v)
        return {'value': v, 'turn_over': False, 'result': None}

    def _end_turn(self, result: str, v: int) -> dict:
        p = self.current
        if result == 'trio':
            for i in self.center_up:
                self.center[i] = None
            for j in range(self.cfg.n_players):
                lo, hi = self.low_taken[j], self.high_taken[j]
                if lo or hi:
                    h = self.hands[j]
                    self.hands[j] = h[lo:len(h) - hi]
            self.trios[p].append(v)
            if (self.cfg.instant_win_value is not None and v == self.cfg.instant_win_value) \
                    or len(self.team_trios(p)) >= self.cfg.trios_to_win:
                self.winner = p
                self.done = True
            if self.cfg.teams and not self.done:
                me = self.cfg.team_of(p)
                self.pending_swaps += [t for t in range(self.cfg.n_players // 2) if t != me]
        self.events.append({'type': 'end', 't': self.turn, 'p': p, 'result': result,
                            'value': v if result == 'trio' else None})
        self._reset_turn()
        self.turn += 1
        self.current = (p + 1) % self.cfg.n_players
        if not self.done and (self.turn >= self.cfg.max_turns or not self.legal_actions()):
            self.done = True
        return {'value': v, 'turn_over': True, 'result': result}
