"""Executa partidas e mede erros de decisão em relação a uma memória perfeita.

Para cada decisão do jogador ativo, um rastreador de conhecimento perfeito
(o que ele *poderia* saber se lembrasse de tudo) classifica a escolha:
- known_mismatch: no meio do turno, revelou carta cujo valor era dedutível e != alvo
- missed_certain: dava para completar o trio com certeza e ele escolheu carta não-certa
- missed_guaranteed (por turno): havia trio garantido no início do turno e não fez trio
- regret (opcional): P(trio) da melhor ação - P(trio) da ação escolhida (via amostragem)
"""
from __future__ import annotations

import random
from typing import Optional

from .bots import public_state, score_actions
from .engine import Config, TrioGame
from .knowledge import Knowledge, certain_count, known_value, sample_world


class NaiveMemory:
    """Memória sem invalidação: lembra o último valor visto em cada (mão, ponta, profundidade)."""
    def __init__(self):
        self.vals = {}

    def observe(self, ev):
        if ev['type'] == 'reveal' and ev['kind'] == 'H':
            self.vals[(ev['player'], ev['end'], ev['depth'])] = ev['value']

    def value(self, a, low_taken, high_taken):
        if a.kind != 'H':
            return None
        d = low_taken[a.player] if a.end == 'low' else high_taken[a.player]
        return self.vals.get((a.player, a.end, d))


def guaranteed_values(view, st, copies) -> list[int]:
    lt, ht, cu = st['low_taken'], st['high_taken'], st['center_up']
    return [v for v in view.in_play() if certain_count(view, v, lt, ht, cu) >= copies]


def play_game(cfg: Config, seed: int, agents: list, regret_seats: Optional[set] = None,
              regret_samples: int = 64, verbose: bool = False) -> dict:
    game = TrioGame(cfg, seed)
    P = cfg.n_players
    for s, ag in enumerate(agents):
        ag.reset(game, s)
    trackers = [Knowledge(cfg, s, game.hands[s], game.hand_sizes(), len(game.center)) for s in range(P)]
    naive = NaiveMemory()
    rng = random.Random(seed * 7919 + 1)
    decisions, turns, swaps = [], [], []
    turn_rec = None
    while not game.done:
        while game.pending_swaps:
            team = game.pending_swaps.pop(0)
            seats = [s for s in range(P) if cfg.team_of(s) == team]
            give = {}
            for s in seats:
                stp = public_state(game, s)
                v = agents[s].choose_swap(stp)
                if v not in game.hands[s]:
                    v = rng.choice(game.hands[s])
                give[s] = v
            before = {s: list(game.hands[s]) for s in seats}
            ev = game.swap(team, give)
            for s in seats:
                q = cfg.partner(s)
                # utilidade imediata: quantas cópias do número recebido o parceiro já tinha
                swaps.append({'turn': game.turn, 'giver': s, 'value': give[s],
                              'giver_count': before[s].count(give[s]),
                              'receiver_had': before[q].count(give[s]),
                              'agent': agents[s].name})
            for ag in agents:
                ag.observe(ev)
            for t in trackers:
                t.observe(ev)
            continue
        p = game.current
        st = public_state(game, p)
        view = trackers[p].view()
        first = not st['turn_revealed']
        if first:
            gv = guaranteed_values(view, st, cfg.copies)
            turn_rec = {'turn': game.turn, 'p': p, 'guaranteed': gv, 'n_reveals': 0}
        a = agents[p].act(st)
        if not game.is_legal(a):
            raise RuntimeError(f'ação ilegal de {agents[p].name}: {a}')
        kv = known_value(view, a, st['low_taken'], st['high_taken'])
        target = st['turn_revealed'][-1][1] if not first else None
        rec = {'turn': game.turn, 'p': p, 'k': len(st['turn_revealed']) + 1, 'kind': a.kind,
               'own': a.kind == 'H' and a.player == p, 'known_value': kv, 'target': target}
        if target is not None:
            # 'certo' = dá para completar o trio com certeza a partir daqui (fontes conhecidas suficientes)
            needed = cfg.copies - len(st['turn_revealed'])
            c = certain_count(view, target, st['low_taken'], st['high_taken'], st['center_up'])
            rec['certain_avail'] = c >= needed
            rec['known_mismatch'] = kv is not None and kv != target
            # oportunidade de recordação: alguma ação legal tem valor sabido = alvo (já vista e alcançável)
            rec['recall_opp'] = any(known_value(view, b, st['low_taken'], st['high_taken']) == target
                                    for b in st['legal'])
            rec['recall_hit'] = kv == target
            rec['missed_certain'] = rec['certain_avail'] and kv != target
            # fato obsoleto: uma memória sem invalidação "prometeria" o alvo, mas o valor atual não é o alvo
            nv = naive.value(a, st['low_taken'], st['high_taken'])
            rec['stale_choice'] = nv == target and kv != target
            rec['stale_trap'] = any(naive.value(b, st['low_taken'], st['high_taken']) == target and
                                    known_value(view, b, st['low_taken'], st['high_taken']) != target
                                    for b in st['legal'])
        if regret_seats and p in regret_seats:
            worlds = [w for w in (sample_world(view, rng) for _ in range(regret_samples)) if w is not None]
            sc = score_actions(view, st, worlds, cfg.copies, None, p, explore_bonus=0, own_penalty=0)
            rec['p_best'] = max(sc.values())
            rec['p_chosen'] = sc[a]
        n0 = len(game.events)
        out = game.step(a)
        rec['value'] = out['value']
        decisions.append(rec)
        turn_rec['n_reveals'] += 1
        for ev in game.events[n0:]:
            for ag in agents:
                ag.observe(ev)
            for t in trackers:
                t.observe(ev)
            naive.observe(ev)
        if out['turn_over']:
            turn_rec['result'] = out['result']
            turn_rec['trio_value'] = out['value'] if out['result'] == 'trio' else None
            turn_rec['missed_guaranteed'] = bool(turn_rec['guaranteed']) and out['result'] != 'trio'
            turns.append(turn_rec)
            if verbose:
                print(turn_rec)
    return {
        'seed': seed, 'cfg': cfg.tag(), 'winner': game.winner, 'n_turns': game.turn, 'teams': cfg.teams,
        'trios': game.trios, 'agents': [ag.name for ag in agents],
        'decisions': decisions, 'turns': turns, 'events': game.events, 'swaps': swaps,
    }


def seat_summary(res: dict, seat: int) -> dict:
    ds = [d for d in res['decisions'] if d['p'] == seat]
    ts = [t for t in res['turns'] if t['p'] == seat]
    mid = [d for d in ds if d['target'] is not None]
    g = [t for t in ts if t['guaranteed']]
    teams = res.get('teams', False)
    won = res['winner'] is not None and (res['winner'] % 2 == seat % 2 if teams else res['winner'] == seat)
    out = {
        'win': int(won), 'trios': len(res['trios'][seat]), 'turns': len(ts),
        'trio_turns': sum(t['result'] == 'trio' for t in ts),
        'mid_decisions': len(mid),
        'known_mismatch': sum(d['known_mismatch'] for d in mid),
        'certain_avail': sum(d['certain_avail'] for d in mid),
        'missed_certain': sum(d['missed_certain'] for d in mid),
        'guaranteed_turns': len(g),
        'missed_guaranteed': sum(t['missed_guaranteed'] for t in g),
        'n_turns_game': res['n_turns'],
    }
    out['recall_opp'] = sum(d.get('recall_opp', False) for d in mid)
    out['recall_hit'] = sum(d.get('recall_opp', False) and d.get('recall_hit', False) for d in mid)
    out['stale_trap'] = sum(d.get('stale_trap', False) for d in mid)
    out['stale_choice'] = sum(d.get('stale_choice', False) for d in mid)
    rg = [d for d in ds if 'p_best' in d]
    if rg:
        out['regret_sum'] = sum(d['p_best'] - d['p_chosen'] for d in rg)
        out['regret_n'] = len(rg)
    return out
