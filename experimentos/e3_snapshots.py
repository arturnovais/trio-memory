"""E3: Exame de trio garantido (snapshots) + sondagem de memória.

gen : joga partidas de bots e coleta inícios de turno em que, com memória perfeita, o jogador
      tem um trio GARANTIDO que depende de fatos do histórico (não só da própria mão).
      Mede a "carga de memória": idade (em turnos) do fato mais antigo necessário, nº de fatos
      do histórico necessários e nº de trios retirados desde então (atualizações intercaladas).
run : o LLM joga só aquele turno (até 3 revelações) sob uma condição de memória; sucesso = fez trio.
      Com --probe, faz antes uma sondagem explícita do estado lembrado (precisão/revocação).
"""
import argparse
import json
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.bots import MemoryBot, public_state  # noqa: E402
from trio.engine import Action, Config, TrioGame  # noqa: E402
from trio.knowledge import Knowledge, certain_count, known_value  # noqa: E402
from trio.llm import BudgetExceeded, phase_spent as gemini_spent, make_llm  # noqa: E402
from trio.llm_agent import LLMAgent  # noqa: E402

SNAPDIR = ROOT / 'resultados'
CFGS = {
    'std4': dict(n_players=4),
    'big30': dict(n_players=4, n_values=30, copies=3, hand_size=10, center_size=50),
    'q12x4': dict(n_players=4, n_values=12, copies=4, hand_size=8, center_size=16),
    'long': dict(n_players=4, max_turns=320),
    'p8': dict(n_players=8, n_values=24, copies=3, hand_size=8, center_size=8),
    'deep': dict(n_players=5, n_values=30, copies=3, hand_size=15, center_size=15),
}
OUT = ROOT / 'resultados' / 'snap_results.jsonl'
CALLS = ROOT / 'resultados' / 'snap_calls.jsonl'
lock = threading.Lock()


def ev_action(ev) -> Action:
    return Action.center(ev['pos']) if ev['kind'] == 'C' else Action.hand(ev['player'], ev['end'])


def sources_for(K: Knowledge, view, seat: int, v: int, reveal_turn: list[int]):
    """Fontes certas de v no início do turno: (tipo, ts). Mão própria não exige memória."""
    out = []
    own = view.hand_arr[seat]
    a = 0
    while a < len(own) and own[a] == v:
        out.append(('own', None)); a += 1
    b = len(own) - 1
    while b >= a and own[b] == v:
        out.append(('own', None)); b -= 1
    for i, x in view.center_known.items():
        if x == v:
            out.append(('center', K.center_ts[i]))
    for j in range(len(view.hand_arr)):
        if j == seat:
            continue
        for lst in (K.prefix[j], K.suffix[j]):
            for (x, ts) in lst:
                if x != v:
                    break
                out.append(('hand', ts))
    return out


def gen(n_games: int, windows, cfg_kw: dict, seed0: int):
    snaps = []
    cfg = Config(**cfg_kw)
    P = cfg.n_players
    for w in windows:
        for seed in range(seed0, seed0 + n_games):
            g = TrioGame(cfg, seed)
            bots = [MemoryBot(w, seed=seed * 17 + s) for s in range(P)]
            for s, b in enumerate(bots):
                b.reset(g, s)
            Ks = [Knowledge(cfg, s, g.hands[s], g.hand_sizes(), len(g.center)) for s in range(P)]
            reveal_turn, actions = [], []
            while not g.done:
                p = g.current
                st = public_state(g, p)
                if not st['turn_revealed']:
                    K = Ks[p]
                    view = K.view()
                    gv = [v for v in view.in_play() if certain_count(view, v, st['low_taken'], st['high_taken'],
                                                                      st['center_up']) >= cfg.copies]
                    best = None
                    for v in gv:
                        src = sources_for(K, view, p, v, reveal_turn)
                        own = [x for x in src if x[0] == 'own']
                        mem = sorted([x for x in src if x[0] != 'own'], key=lambda x: -x[1])
                        chosen = own[:3] + mem[:max(0, 3 - len(own[:3]))]
                        mem_used = [x for x in chosen if x[0] != 'own']
                        n_mem = len(mem_used)
                        oldest = min((x[1] for x in mem_used), default=None)
                        cand = (n_mem, oldest, v)
                        # o "mais fácil" para quem tem memória: menos fatos e mais recentes
                        if best is None or (n_mem, -(oldest or 0)) < (best[0], -(best[1] or 0)):
                            best = cand
                    if best is not None and best[0] >= 1:
                        n_mem, oldest, v = best
                        age_turns = g.turn - reveal_turn[oldest]
                        trios_since = sum(1 for e in g.events if e['type'] == 'end' and e['result'] == 'trio'
                                          and e['t'] >= reveal_turn[oldest])
                        snaps.append({'cfg': dict(cfg_kw), 'seed': seed, 'bot_window': w, 'seat': p,
                                      'n_actions': len(actions), 'turn': g.turn, 'guaranteed': gv,
                                      'easiest_value': v, 'n_mem_facts': n_mem, 'age_turns': age_turns,
                                      'age_reveals': K.n_reveals - oldest, 'trios_since': trios_since,
                                      'history_reveals': K.n_reveals, 'actions': list(actions)})
                a = bots[p].act(st)
                n0 = len(g.events)
                g.step(a)
                for ev in g.events[n0:]:
                    if ev['type'] == 'reveal':
                        reveal_turn.append(ev['t'])
                        actions.append({'kind': ev['kind'], 'pos': ev['pos'], 'player': ev['player'],
                                        'end': ev['end']})
                    for b in bots:
                        b.observe(ev)
                    for K in Ks:
                        K.observe(ev)
    return snaps


def select_long(snaps, n_per_bin: int, rng: random.Random):
    """Estratifica por comprimento do histórico (turnos já jogados); só fatos com idade >= 10 turnos."""
    bins = {'20-49': (20, 49), '50-99': (50, 99), '100-199': (100, 199), '200+': (200, 10 ** 9)}
    out = []
    for name, (lo, hi) in bins.items():
        pool = [s for s in snaps if lo <= s['turn'] <= hi and s['age_turns'] >= 10]
        rng.shuffle(pool)
        per_game, pick = {}, []
        for s in pool:
            if per_game.get(s['seed'], 0) >= 1:
                continue
            per_game[s['seed']] = 1
            pick.append(dict(s, age_bin=name))
            if len(pick) >= n_per_bin:
                break
        out += pick
    for i, s in enumerate(out):
        s['id'] = i
    return out


def select(snaps, n_per_bin: int, rng: random.Random):
    """Estratifica por idade (em turnos) do fato mais antigo necessário; no máx. 2 por partida."""
    bins = {'0-3': (0, 3), '4-7': (4, 7), '8-15': (8, 15), '16+': (16, 10 ** 9)}
    out = []
    for name, (lo, hi) in bins.items():
        pool = [s for s in snaps if lo <= s['age_turns'] <= hi]
        rng.shuffle(pool)
        per_game, pick = {}, []
        for s in pool:
            key = (s['seed'], s['bot_window'])
            if per_game.get(key, 0) >= 2:
                continue
            per_game[key] = per_game.get(key, 0) + 1
            s = dict(s, age_bin=name)
            pick.append(s)
            if len(pick) >= n_per_bin:
                break
        out += pick
    for i, s in enumerate(out):
        s['id'] = i
    return out


def evaluate(snap, llm_spec, cond, probe=False, rep=0):
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    ag = LLMAgent(make_llm(llm_spec), cond, log_path=str(CALLS), log_lock=lock, seed=snap['id'])
    ag.reset(g, seat)
    K = Knowledge(cfg, seat, g.hands[seat], g.hand_sizes(), len(g.center))
    for act in snap['actions']:
        if cond in ('notes', 'ledger_inc') and g.current == seat and not g.revealed:
            ag.update_notes_only(public_state(g, seat))
        elif cond == 'mem0' and g.current == seat and not g.revealed:
            ag.mem0_ingest()
        n0 = len(g.events)
        g.step(Action(**act))
        for ev in g.events[n0:]:
            ag.observe(ev)
            K.observe(ev)
    assert g.current == seat and not g.revealed, 'replay inconsistente'
    rec = {'set': snap.get('set', 'std4'), 'id': snap['id'], 'llm': llm_spec, 'cond': cond, 'rep': rep, 'age_bin': snap['age_bin'],
           'age_turns': snap['age_turns'], 'n_mem_facts': snap['n_mem_facts'], 'trios_since': snap['trios_since'],
           'history_reveals': snap['history_reveals'], 'guaranteed': snap['guaranteed']}
    if probe:
        obj, resp = ag.probe(public_state(g, seat))
        rec['probe'] = score_probe(obj, K.view(), seat)
        rec['probe_raw'] = obj
    steps = []
    while True:
        st = public_state(g, seat)
        view = K.view()
        a = ag.act(st)
        kv = known_value(view, a, st['low_taken'], st['high_taken'])
        tgt = st['turn_revealed'][-1][1] if st['turn_revealed'] else None
        n0 = len(g.events)
        out = g.step(a)
        ropp = tgt is not None and any(known_value(view, b, st['low_taken'], st['high_taken']) == tgt
                                       for b in st['legal'])
        steps.append({'k': len(st['turn_revealed']) + 1, 'kv': kv, 'target': tgt, 'value': out['value'],
                      'recall_opp': ropp, 'recall_hit': ropp and kv == tgt,
                      'known_mismatch': tgt is not None and kv is not None and kv != tgt,
                      'first_in_guaranteed': tgt is None and kv in snap['guaranteed']})
        for ev in g.events[n0:]:
            ag.observe(ev)
            K.observe(ev)
        if out['turn_over']:
            break
    rec.update({'success': out['result'] == 'trio', 'trio_value': out['value'] if out['result'] == 'trio' else None,
                'steps': steps, 'cost': ag.cost, 'n_calls': ag.n_calls, 'n_invalid': ag.n_invalid,
                'n_mem0_adds': getattr(ag, 'n_mem0_adds', 0), 'tool_counts': getattr(ag, 'tool_counts', {})})
    with lock:
        with open(OUT, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    return rec


def score_probe(obj, view, seat):
    """Precisão/revocação da memória declarada vs. estado de conhecimento exato."""
    truth = set()
    for i, v in view.center_known.items():
        truth.add(('C', i, 0, v))
    for j, arr in enumerate(view.hand_arr):
        if j == seat:
            continue
        for d, x in enumerate(arr):
            if x is None:
                break
            truth.add(('L', j, d, x))
        for e, x in enumerate(reversed(arr)):
            if x is None:
                break
            truth.add(('H', j, e, x))
    claimed = set()
    try:
        for k, v in (obj.get('center') or {}).items():
            claimed.add(('C', int(str(k).upper().lstrip('C')) - 1, 0, int(v)))
        for k, h in (obj.get('hands') or {}).items():
            j = int(str(k).upper().lstrip('P').split()[0]) - 1
            for d, x in enumerate((h or {}).get('lowest') or []):
                claimed.add(('L', j, d, int(x)))
            for e, x in enumerate((h or {}).get('highest') or []):
                claimed.add(('H', j, e, int(x)))
    except (ValueError, TypeError, AttributeError):
        pass
    tp = len(truth & claimed)
    return {'n_truth': len(truth), 'n_claimed': len(claimed), 'tp': tp,
            'n_truth_center': sum(1 for t in truth if t[0] == 'C'),
            'tp_center': sum(1 for t in truth & claimed if t[0] == 'C'),
            'n_claimed_center': sum(1 for t in claimed if t[0] == 'C')}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['gen', 'run'])
    ap.add_argument('--llm')
    ap.add_argument('--conds', default='full,none,oracle')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--n_per_bin', type=int, default=25)
    ap.add_argument('--ids', default=None)
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--set', default='std4')
    ap.add_argument('--n_games', type=int, default=150)
    ap.add_argument('--rep', type=int, default=0, help='índice de repetição (réplica independente da mesma célula)')
    a = ap.parse_args()
    if a.cmd == 'gen':
        t0 = time.time()
        if a.set == 'long':
            allsn = gen(a.n_games, [0], CFGS['long'], 70000)
            sel = select_long(allsn, a.n_per_bin, random.Random(0))
        else:
            allsn = gen(a.n_games, [None, 8, 4], CFGS[a.set], 50000)
            sel = select(allsn, a.n_per_bin, random.Random(0))
        for x in sel:
            x['set'] = a.set
        fn = SNAPDIR / ('snapshots.json' if a.set == 'std4' else f'snapshots_{a.set}.json')
        fn.write_text(json.dumps(sel))
        import collections
        print(len(allsn), 'candidatos;', len(sel), 'selecionados', round(time.time() - t0, 1), 's')
        print(collections.Counter(s['age_bin'] for s in sel), collections.Counter(s['n_mem_facts'] for s in sel))
    else:
        fn = SNAPDIR / ('snapshots.json' if a.set == 'std4' else f'snapshots_{a.set}.json')
        snaps = json.loads(fn.read_text())
        for x in snaps:
            x.setdefault('set', a.set)
        if a.ids:
            keep = set()
            for part in a.ids.split(','):
                lo, hi = map(int, part.split('-')) if '-' in part else (int(part), int(part))
                keep |= set(range(lo, hi + 1))
            snaps = [s for s in snaps if s['id'] in keep]
        done = set()
        if OUT.exists():
            for line in OUT.read_text().splitlines():
                r = json.loads(line)
                done.add((r.get('set', 'std4'), r['id'], r['llm'], r['cond'], 'probe' in r, r.get('rep', 0)))
        jobs = [(s, a.llm, c, a.probe, a.rep) for c in a.conds.split(',') for s in snaps
                if (a.set, s['id'], a.llm, c, a.probe, a.rep) not in done]
        print(len(jobs), 'avaliações', flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(evaluate, *j): j for j in jobs}
            for i, fu in enumerate(as_completed(futs)):
                j = futs[fu]
                try:
                    r = fu.result()
                    print(f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {j[2]} id={j[0]['id']} "
                          f"age={j[0]['age_bin']} ok={r['success']} gem=${gemini_spent():.2f}", flush=True)
                except BudgetExceeded as e:
                    print('ORÇAMENTO:', e, flush=True)
                    ex.shutdown(cancel_futures=True)
                    break
                except Exception:  # noqa: BLE001
                    print('ERRO', j[2], j[0]['id'], traceback.format_exc()[-600:], flush=True)
