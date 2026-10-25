"""E15: a perda da recuperação seletiva é estrutural? Bots de memória perfeita que só enxergam os fatos dos números
escolhidos por uma chave (como na recuperação), no exame STD.

Chaves: 'perfect' (tudo), 'hand' (números da mão), 'goal7' (só o 7), 'hand7' (mão + 7), 'opp' (detector de
oportunidade calculado só do log, como em rag_opp). Fatos do turno corrente ficam sempre visíveis.
Saída: resultados/e15_chave_bots.jsonl.
"""
import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.bots import MemoryBot, public_state, score_actions  # noqa: E402
from trio.engine import Action, Config, TrioGame  # noqa: E402
from trio.knowledge import sample_world  # noqa: E402
from trio.render import src_text  # noqa: E402

KEYS = ['perfect', 'hand', 'goal7', 'hand7', 'opp']


def opp_numbers(events, seat, hand):
    claimed = {e['value'] for e in events if e['type'] == 'end' and e['result'] == 'trio'}
    srcs = {}
    for e in events:
        if e['type'] == 'reveal' and not (e['kind'] != 'C' and e['player'] == seat):
            srcs.setdefault(e['value'], set()).add(src_text(e))
    return {v for v in set(srcs) | set(hand) if v not in claimed and hand.count(v) + len(srcs.get(v, ())) >= 3}


class KeyedBot(MemoryBot):
    def __init__(self, keyset, *a, **k):
        super().__init__(*a, **k)
        self.keyset = keyset

    def act(self, st):
        view = self.K.view()
        keep = set(self.keyset) | {v for _, v in st['turn_revealed']}
        center = {i: v for i, v in view.center_known.items() if v in keep}
        arrs = [list(arr) if j == self.seat else [x if (x is None or x in keep) else None for x in arr]
                for j, arr in enumerate(view.hand_arr)]
        # um fato oculto no meio de um prefixo invalida os de dentro (a ponta só alcança o que é contíguo)
        for j, arr in enumerate(arrs):
            if j == self.seat:
                continue
            k = 0
            while k < len(arr) and arr[k] is not None:
                k += 1
            for t in range(k, len(arr)):
                if arr[t] is not None and any(x is None for x in arr[:t]) and any(x is None for x in arr[t + 1:]):
                    arr[t] = None
        view = dataclasses.replace(view, center_known=center, hand_arr=arrs)
        worlds = [w for w in (sample_world(view, self.rng) for _ in range(self.n_samples)) if w is not None]
        scores = score_actions(view, st, worlds, self.cfg.copies, self.cfg.instant_win_value, self.seat)
        best = max(scores.values())
        return self.rng.choice([a for a, s in scores.items() if s >= best - 1e-9])


def one(args):
    snap, key, rep = args
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    for act in snap['actions']:
        g.step(Action(**act))
    hand = list(g.hands[seat])
    ks = {'perfect': set(range(1, cfg.n_values + 1)), 'hand': set(hand), 'goal7': {7}, 'hand7': set(hand) | {7},
          'opp': opp_numbers(g.events, seat, hand)}[key]
    g = TrioGame(cfg, snap['seed'])
    ag = KeyedBot(ks, None, seed=1000 * rep + snap['id'])
    ag.reset(g, seat)
    for act in snap['actions']:
        n0 = len(g.events)
        g.step(Action(**act))
        for ev in g.events[n0:]:
            ag.observe(ev)
    t0 = g.turn
    while g.turn == t0 and not g.done:
        n0 = len(g.events)
        g.step(ag.act(public_state(g, seat)))
        for ev in g.events[n0:]:
            ag.observe(ev)
    end = [e for e in g.events if e['type'] == 'end'][-1]
    return {'id': snap['id'], 'age_turns': snap['age_turns'], 'key': key, 'rep': rep, 'success': end['result'] == 'trio',
            'g_in_hand': any(v in hand for v in snap['guaranteed'])}


if __name__ == '__main__':
    long_set = len(sys.argv) > 1 and sys.argv[1] == 'long'
    snaps = json.loads((ROOT / 'resultados' / ('snapshots_long.json' if long_set else 'snapshots.json')).read_text())
    keys, reps = (['perfect', 'hand', 'opp'], 3) if long_set else (KEYS, 5)
    jobs = [(s, k, r) for s in snaps for k in keys for r in range(reps)]
    out = ROOT / 'resultados' / ('e15_chave_bots_long.jsonl' if long_set else 'e15_chave_bots.jsonl')
    with ProcessPoolExecutor(4) as ex, open(out, 'w') as f:
        for r in ex.map(one, jobs, chunksize=16):
            f.write(json.dumps(r) + '\n')
    import pandas as pd
    d = pd.read_json(out, lines=True)
    d['old'] = d.age_turns >= 4
    print(d.groupby('key').success.mean().round(3))
    print(d[d.old].groupby(['key', 'g_in_hand']).success.mean().round(3).unstack())
