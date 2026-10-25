"""Estado de conhecimento de um jogador: o que uma memória perfeita conteria.

O jogo é um sistema fechado, então "o que deveria estar na memória" é
computável exatamente: valores já vistos em cada posição do centro, pontas já
reveladas de cada mão (prefixo/sufixo ordenado), trios já retirados e a própria
mão. Esta classe consome o log público de eventos e mantém esse estado,
incluindo invalidações (cartas que saem do jogo mudam as pontas das mãos).

`view(window=W)` simula uma memória limitada: só fatos vistos nas últimas W
revelações (fatos do turno corrente estão abertos na mesa e são sempre visíveis).
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from .engine import Action, Config


@dataclass
class View:
    me: Optional[int]
    n_values: int
    copies: int
    sizes: list[int]
    center_present: list[bool]
    center_known: dict[int, int]              # pos -> valor (só posições presentes)
    hand_arr: list[list[Optional[int]]]        # por jogador, valores conhecidos por índice ordenado
    claimed: dict[int, int]                    # valor -> jogador que fez o trio
    my_hand: list[int]

    def in_play(self) -> list[int]:
        return [v for v in range(1, self.n_values + 1) if v not in self.claimed]


class Knowledge:
    def __init__(self, cfg: Config, me: Optional[int], my_hand: list[int], sizes: list[int], center_size: int):
        self.cfg = cfg
        self.me = me
        self.my_hand = sorted(my_hand) if me is not None else []
        self.sizes = list(sizes)
        self.center_present = [True] * center_size
        self.center_val: list[Optional[int]] = [None] * center_size
        self.center_ts: list[int] = [-1] * center_size
        P = cfg.n_players
        self.prefix: list[list[list[int]]] = [[] for _ in range(P)]   # [valor, ts]
        self.suffix: list[list[list[int]]] = [[] for _ in range(P)]
        self.claimed: dict[int, int] = {}
        self.n_reveals = 0           # contador global de revelações (relógio da memória)
        self.turn_start_reveal = 0   # revelação em que o turno corrente começou
        self._turn_low = [0] * P
        self._turn_high = [0] * P
        self._turn_center: list[int] = []

    # ------------------------------------------------------------------ atualização
    def observe(self, ev: dict):
        if ev['type'] == 'swap':
            # mãos que trocaram cartas: o que se sabia das pontas deixa de ser certo
            for j in ev['players']:
                if j == self.me:
                    gave = ev['give'][j]
                    got = ev['give'][[q for q in ev['players'] if q != j][0]]
                    h = list(self.my_hand)
                    h.remove(gave)
                    self.my_hand = sorted(h + [got])
                else:
                    self.prefix[j] = []
                    self.suffix[j] = []
            return
        if ev['type'] == 'reveal':
            ts = self.n_reveals
            self.n_reveals += 1
            v = ev['value']
            if ev['kind'] == 'C':
                self.center_val[ev['pos']] = v
                self.center_ts[ev['pos']] = ts
                self._turn_center.append(ev['pos'])
            else:
                j, d = ev['player'], ev['depth']
                lst = self.prefix[j] if ev['end'] == 'low' else self.suffix[j]
                if d < len(lst):
                    lst[d] = [v, ts]
                else:
                    assert d == len(lst), (ev, lst)
                    lst.append([v, ts])
                if ev['end'] == 'low':
                    self._turn_low[j] += 1
                else:
                    self._turn_high[j] += 1
        elif ev['type'] == 'end':
            if ev['result'] == 'trio':
                v = ev['value']
                self.claimed[v] = ev['p']
                for i in self._turn_center:
                    self.center_present[i] = False
                    self.center_val[i] = None
                for j in range(self.cfg.n_players):
                    lo, hi = self._turn_low[j], self._turn_high[j]
                    if not (lo or hi):
                        continue
                    new_size = self.sizes[j] - lo - hi
                    self.prefix[j] = self.prefix[j][lo:][:new_size]
                    self.suffix[j] = self.suffix[j][hi:][:new_size]
                    self.sizes[j] = new_size
                    if j == self.me:
                        h = self.my_hand
                        self.my_hand = h[lo:len(h) - hi]
            P = self.cfg.n_players
            self._turn_low = [0] * P
            self._turn_high = [0] * P
            self._turn_center = []
            self.turn_start_reveal = self.n_reveals

    # ------------------------------------------------------------------ consulta
    def view(self, window: Optional[int] = None) -> View:
        """Fatos lembrados. window=None: memória perfeita; window=0: só o turno corrente."""
        def remembered(ts: int) -> bool:
            if window is None or ts >= self.turn_start_reveal:
                return True
            return self.n_reveals - ts <= window

        center_known = {i: v for i, v in enumerate(self.center_val)
                        if v is not None and self.center_present[i] and remembered(self.center_ts[i])}
        arrs = []
        for j in range(self.cfg.n_players):
            size = self.sizes[j]
            if j == self.me:
                arrs.append(list(self.my_hand))
                continue
            arr: list[Optional[int]] = [None] * size
            for d, (v, ts) in enumerate(self.prefix[j]):
                if not remembered(ts):
                    break
                if d < size:
                    arr[d] = v
            for e, (v, ts) in enumerate(self.suffix[j]):
                if not remembered(ts):
                    break
                if size - 1 - e >= 0:
                    arr[size - 1 - e] = v
            arrs.append(arr)
        return View(me=self.me, n_values=self.cfg.n_values, copies=self.cfg.copies,
                    sizes=list(self.sizes), center_present=list(self.center_present),
                    center_known=center_known, hand_arr=arrs, claimed=dict(self.claimed),
                    my_hand=list(self.my_hand))


# ---------------------------------------------------------------------- funções sobre View
def hand_index(view: View, a: Action, low_taken: list[int], high_taken: list[int]) -> int:
    size = view.sizes[a.player]
    return low_taken[a.player] if a.end == 'low' else size - 1 - high_taken[a.player]


def known_value(view: View, a: Action, low_taken: list[int], high_taken: list[int]) -> Optional[int]:
    """Valor que a ação certamente revelará, se for dedutível pela View; senão None."""
    if a.kind == 'C':
        return view.center_known.get(a.pos)
    arr = view.hand_arr[a.player]
    idx = hand_index(view, a, low_taken, high_taken)
    if 0 <= idx < len(arr):
        return arr[idx]
    return None


def certain_count(view: View, v: int, low_taken: list[int], high_taken: list[int],
                  center_up: set[int]) -> int:
    """Quantas cartas v podem ser reveladas com certeza a partir do estado do turno."""
    n = sum(1 for i, x in view.center_known.items() if x == v and i not in center_up)
    for j, arr in enumerate(view.hand_arr):
        lo, hi = low_taken[j], len(arr) - 1 - high_taken[j]
        a = lo
        while a <= hi and arr[a] == v:
            a += 1
        n += a - lo
        b = hi
        while b >= a and arr[b] == v:
            b -= 1
        n += hi - b
    return n


def unknown_pool(view: View) -> Counter:
    known = Counter()
    for v in view.center_known.values():
        known[v] += 1
    for arr in view.hand_arr:
        for v in arr:
            if v is not None:
                known[v] += 1
    pool = Counter()
    for v in view.in_play():
        k = view.copies - known[v]
        if k > 0:
            pool[v] = k
    return pool


def sample_world(view: View, rng: random.Random, tries: int = 50):
    """Amostra uma configuração oculta consistente com a View.

    Retorna (hands, center) completos ou None. Aproximação: preenche as mãos em
    ordem aleatória escolhendo cartas uniformemente entre as compatíveis com as
    pontas conhecidas; o resto vai para as posições desconhecidas do centro.
    """
    base_pool = unknown_pool(view)
    unk_center = [i for i, present in enumerate(view.center_present)
                  if present and i not in view.center_known]
    slots = []
    for j, arr in enumerate(view.hand_arr):
        idx = [k for k, x in enumerate(arr) if x is None]
        if not idx:
            continue
        lo = max([x for x in arr[:idx[0]] if x is not None], default=1)
        hi = min([x for x in arr[idx[-1] + 1:] if x is not None], default=view.n_values)
        slots.append((j, idx, lo, hi))
    for _ in range(tries):
        pool = list(base_pool.elements())
        rng.shuffle(slots)
        hands = [list(arr) for arr in view.hand_arr]
        ok = True
        for j, idx, lo, hi in slots:
            cand = [k for k, v in enumerate(pool) if lo <= v <= hi]
            if len(cand) < len(idx):
                ok = False
                break
            pick = set(rng.sample(cand, len(idx)))
            chosen = sorted(pool[k] for k in pick)
            pool = [v for k, v in enumerate(pool) if k not in pick]
            for k, v in zip(idx, chosen):
                hands[j][k] = v
        if not ok or len(pool) != len(unk_center):
            continue
        rng.shuffle(pool)
        center = [None] * len(view.center_present)
        for i, v in view.center_known.items():
            center[i] = v
        for i, v in zip(unk_center, pool):
            center[i] = v
        return hands, center
    return None


def world_value(world, a: Action, low_taken: list[int], high_taken: list[int]) -> int:
    hands, center = world
    if a.kind == 'C':
        return center[a.pos]
    h = hands[a.player]
    return h[low_taken[a.player]] if a.end == 'low' else h[len(h) - 1 - high_taken[a.player]]
