"""E16 (fase 11): linha de base programada para a ferramenta de consulta. Um jogador perfeito consulta até 6 números
(como o LLM) escolhidos por uma política e também vê os números revelados desde a sua última vez (eventos recentes).
Políticas: hand6 (números da mão primeiro, depois aleatórios), hand3 (três da mão, perto da média dos LLMs),
rand6 (seis ao acaso), opp6 (oportunidades primeiro, depois mão, depois acaso), all12 (todos: teto).
Saída: resultados/e16_lookup_bots.jsonl."""
import json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experimentos'))
from trio.bots import public_state  # noqa: E402
from trio.engine import Action, Config, TrioGame  # noqa: E402
from e15_chave_bots import KeyedBot, opp_numbers  # noqa: E402
POL = ['hand6', 'hand3', 'rand6', 'opp6', 'all12']

def choose(pol, hand, opp, n_values, rng):
    allv = list(range(1, n_values + 1)); hv = sorted(set(hand)); rng.shuffle(hv)
    others = [v for v in allv if v not in hv]; rng.shuffle(others)
    if pol == 'all12': return set(allv)
    if pol == 'rand6': return set(rng.sample(allv, 6))
    if pol == 'hand3': return set(hv[:3])
    if pol == 'hand6': return set((hv + others)[:6])
    if pol == 'opp6':
        op = [v for v in opp if v in allv]; rng.shuffle(op)
        seq = op + [v for v in hv if v not in op] + [v for v in others if v not in op]
        return set(seq[:6])

def one(args):
    snap, pol, rep = args
    cfg = Config(**snap['cfg']); seat = snap['seat']; rng = random.Random(7919 * rep + snap['id'])
    g = TrioGame(cfg, snap['seed'])
    for act in snap['actions']:
        g.step(Action(**act))
    hand = list(g.hands[seat])
    # eventos recentes: valores revelados desde a última jogada do agente (como no harness)
    last = max([e['t'] for e in g.events if e.get('p') == seat and e['type'] == 'reveal'] or [-1])
    recent = {e['value'] for e in g.events if e['type'] == 'reveal' and e.get('t', -1) > last}
    ks = choose(pol, hand, opp_numbers(g.events, seat, hand), cfg.n_values, rng) | recent
    g = TrioGame(cfg, snap['seed'])
    ag = KeyedBot(ks, None, seed=1000 * rep + snap['id']); ag.reset(g, seat)
    for act in snap['actions']:
        n0 = len(g.events); g.step(Action(**act))
        for ev in g.events[n0:]:
            ag.observe(ev)
    t0 = g.turn
    while g.turn == t0 and not g.done:
        n0 = len(g.events); g.step(ag.act(public_state(g, seat)))
        for ev in g.events[n0:]:
            ag.observe(ev)
    end = [e for e in g.events if e['type'] == 'end'][-1]
    return {'id': snap['id'], 'age_turns': snap['age_turns'], 'pol': pol, 'rep': rep, 'success': end['result'] == 'trio',
            'g_in_hand': any(v in hand for v in snap['guaranteed']), 'asked_g': any(v in ks for v in snap['guaranteed'])}

if __name__ == '__main__':
    snaps = json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())
    jobs = [(s, p, r) for s in snaps for p in POL for r in range(5)]
    out = ROOT / 'resultados' / 'e16_lookup_bots.jsonl'
    with ProcessPoolExecutor(6) as ex, open(out, 'w') as f:
        for r in ex.map(one, jobs, chunksize=8):
            f.write(json.dumps(r) + '\n')
    import pandas as pd
    d = pd.read_json(out, lines=True); d['old'] = d.age_turns >= 4
    print(d.groupby('pol').success.mean().round(3))
    print(d[d.old].groupby('pol')[['success', 'asked_g']].mean().round(3))
    print(d[d.old].groupby(['pol', 'g_in_hand']).success.mean().round(3).unstack())
