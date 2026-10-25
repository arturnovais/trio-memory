"""E13: régua de bots aplicada ao próprio exame (piso de sorte e janela de memória equivalente).

Para cada item (std e long), um bot de janela W (ou aleatório) recebe o histórico do item e joga aquele turno;
sucesso = fazer um trio no turno (mesmo critério dos LLMs). 5 repetições por item (o bot amostra mundos).
Saída: resultados/e13_regua_exame.jsonl.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.bots import MemoryBot, RandomBot, public_state  # noqa: E402
from trio.engine import Action, Config, TrioGame  # noqa: E402

POLICIES = ['random', 0, 4, 8, 16, 32, None]


def one(args):
    set_, snap, pol, rep = args
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    ag = RandomBot(seed=rep) if pol == 'random' else MemoryBot(pol, seed=1000 * rep + snap['id'])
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
    return {'set': set_, 'id': snap['id'], 'age_bin': snap['age_bin'], 'policy': str(pol), 'rep': rep,
            'success': end['result'] == 'trio', 'guaranteed_trio': end['result'] == 'trio' and end['value'] in snap['guaranteed']}


if __name__ == '__main__':
    jobs = []
    for set_, fn in [('std4', 'snapshots.json'), ('long', 'snapshots_long.json')]:
        for snap in json.loads((ROOT / 'resultados' / fn).read_text()):
            jobs += [(set_, snap, p, r) for p in POLICIES for r in range(5)]
    out = ROOT / 'resultados' / 'e13_regua_exame.jsonl'
    with ProcessPoolExecutor(4) as ex, open(out, 'w') as f:
        for r in ex.map(one, jobs, chunksize=16):
            f.write(json.dumps(r) + '\n')
    import pandas as pd
    df = pd.read_json(out, lines=True)
    print(df.groupby(['set', 'policy'])[['success', 'guaranteed_trio']].mean().round(3).unstack(0).to_string())
