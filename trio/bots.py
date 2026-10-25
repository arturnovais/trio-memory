"""Agentes de referência (scriptados).

- RandomBot: ações legais ao acaso.
- MemoryBot(window=W): política gulosa baseada em amostragem de mundos
  consistentes com o que ele lembra. W=None -> memória perfeita; W=0 -> sem
  memória (só o turno corrente, a própria mão e o estado visível).
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Optional

from .engine import Action, TrioGame
from .knowledge import Knowledge, certain_count, known_value, sample_world, world_value


def public_state(game: TrioGame, p: int) -> dict:
    """O que o jogador p enxerga agora (sem memória do passado)."""
    return {
        'me': p,
        'my_hand': list(game.hands[p]),
        'sizes': game.hand_sizes(),
        'center_present': game.center_present(),
        'trios': [list(t) for t in game.trios],
        'turn_revealed': list(game.revealed),
        'low_taken': list(game.low_taken),
        'high_taken': list(game.high_taken),
        'center_up': set(game.center_up),
        'legal': game.legal_actions(),
        'turn': game.turn,
        'cfg': game.cfg,
    }


class Agent:
    name = 'agent'

    def reset(self, game: TrioGame, seat: int):
        self.seat = seat
        self.cfg = game.cfg

    def observe(self, ev: dict):
        pass

    def act(self, st: dict) -> Action:
        raise NotImplementedError

    def choose_swap(self, st: dict) -> int:
        """Variante de times: valor da carta entregue ao parceiro (padrão: ao acaso)."""
        return random.Random(st['turn'] * 101 + self.seat).choice(st['my_hand'])


class RandomBot(Agent):
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.name = 'random'

    def act(self, st):
        return self.rng.choice(st['legal'])


def advance(a: Action, lt: list[int], ht: list[int], cu: set[int]):
    lt2, ht2, cu2 = list(lt), list(ht), set(cu)
    if a.kind == 'C':
        cu2.add(a.pos)
    elif a.end == 'low':
        lt2[a.player] += 1
    else:
        ht2[a.player] += 1
    return lt2, ht2, cu2


def score_actions(view, st: dict, worlds: list, copies: int, instant_win: Optional[int],
                  seat: int, explore_bonus: float = 0.01, own_penalty: float = 0.005) -> dict:
    """P(estimada) de completar um trio neste turno, para cada ação legal.

    Usa mundos amostrados da View: P(a revela v), e para a continuação as
    fontes certas (certain_count) mais as melhores fontes incertas,
    condicionadas a a ter revelado v.
    """
    legal = st['legal']
    lt, ht, cu = st['low_taken'], st['high_taken'], st['center_up']
    revealed = st['turn_revealed']
    target = revealed[-1][1] if revealed else None
    needed_after = copies - len(revealed) - 1
    S, A = len(worlds), len(legal)
    if S == 0:
        return {a: 0.0 for a in legal}
    V = [[world_value(w, b, lt, ht) for b in legal] for w in worlds]
    # valor da próxima carta da mesma ponta (depois de revelar a ponta atual)
    nxt = []
    for b in legal:
        if b.kind == 'H' and lt[b.player] + ht[b.player] + 1 < view.sizes[b.player]:
            lt2, ht2, _ = advance(b, lt, ht, cu)
            nxt.append((lt2, ht2))
        else:
            nxt.append(None)
    N = [[(world_value(w, b, *nxt[ib]) if nxt[ib] else None) for ib, b in enumerate(legal)] for w in worlds]
    KV = [known_value(view, b, lt, ht) for b in legal]
    KN = [(known_value(view, b, *nxt[ib]) if nxt[ib] else None) for ib, b in enumerate(legal)]

    scores = {}
    for ia, a in enumerate(legal):
        lt2, ht2, cu2 = advance(a, lt, ht, cu)
        groups = Counter(V[s][ia] for s in range(S))
        total = 0.0
        for val, cnt in groups.items():
            if target is not None and val != target:
                continue
            p_val = cnt / S
            if needed_after <= 0:
                total += p_val
                continue
            c = certain_count(view, val, lt2, ht2, cu2)
            if c >= needed_after:
                total += p_val
                continue
            idx = [s for s in range(S) if V[s][ia] == val]
            probs = []
            for ib, b in enumerate(legal):
                if ib == ia:
                    if N[0][ib] is None or KN[ib] == val:
                        continue
                    hits = sum(1 for s in idx if N[s][ib] == val)
                else:
                    if KV[ib] == val:
                        continue          # já contada em certain_count
                    hits = sum(1 for s in idx if V[s][ib] == val)
                probs.append(hits / len(idx))
            probs.sort(reverse=True)
            s_cont = 1.0
            for k in range(needed_after - c):
                s_cont *= probs[k] if k < len(probs) else 0.0
            total += p_val * s_cont
        if a.kind == 'H' and a.player == seat:
            total -= own_penalty
        elif len(groups) > 1:
            total += explore_bonus
        if target is None and len(groups) == 1 and next(iter(groups)) == instant_win:
            total += 0.05
        scores[a] = total
    return scores


def swap_singleton(hand: list[int], rng: random.Random, avoid: Optional[int] = 7) -> int:
    """Heurística de troca: entregar um número de que se tem só uma cópia (não forma par na própria mão)."""
    c = Counter(hand)
    singles = [v for v in hand if c[v] == 1 and v != avoid] or [v for v in hand if c[v] == 1] or list(hand)
    return rng.choice(singles)


class MemoryBot(Agent):
    def __init__(self, window: Optional[int] = None, n_samples: int = 48, seed: int = 0, swap_policy: str = 'single'):
        self.swap_policy = swap_policy
        self.window = window
        self.n_samples = n_samples
        self.rng = random.Random(seed)
        self.name = 'perfect' if window is None else f'window{window}'

    def reset(self, game, seat):
        super().reset(game, seat)
        self.K = Knowledge(game.cfg, seat, game.hands[seat], game.hand_sizes(), len(game.center))

    def observe(self, ev):
        self.K.observe(ev)

    def choose_swap(self, st):
        if self.swap_policy == 'random':
            return self.rng.choice(st['my_hand'])
        if self.swap_policy.startswith('mix:'):
            # 'mix:q:b': dá o 7 (se tiver) com prob. q; senão quebra um par com prob. b; senão carta solta
            q, b = (float(x) for x in self.swap_policy.split(':')[1:3])
            hand = st['my_hand']
            if 7 in hand and self.rng.random() < q:
                return 7
            paired = [v for v in hand if hand.count(v) >= 2]
            if paired and self.rng.random() < b:
                return self.rng.choice(paired)
            return swap_singleton(hand, self.rng)
        # convenção focal dos LLMs (dar o 7 quando se tem um); _asym: só o parceiro de assento menor a usa
        if self.swap_policy in ('focal7', 'focal7_rand') or (self.swap_policy == 'focal7_asym' and self.seat < 2):
            if 7 in st['my_hand']:
                return 7
            if self.swap_policy == 'focal7_rand':
                return self.rng.choice(st['my_hand'])
        return swap_singleton(st['my_hand'], self.rng)

    def act(self, st):
        view = self.K.view(self.window)
        worlds = [w for w in (sample_world(view, self.rng) for _ in range(self.n_samples)) if w is not None]
        scores = score_actions(view, st, worlds, self.cfg.copies, self.cfg.instant_win_value, self.seat)
        best = max(scores.values())
        cands = [a for a, s in scores.items() if s >= best - 1e-9]
        return self.rng.choice(cands)
