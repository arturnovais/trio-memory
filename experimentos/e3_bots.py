"""E3-bots: taxa de acerto de bots com janela de memória W nos mesmos snapshots do exame.

Serve de régua: o acerto de um LLM vira uma "janela de memória efetiva" equivalente.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.bots import MemoryBot, public_state  # noqa: E402
from trio.engine import Action, Config, TrioGame  # noqa: E402

SET = sys.argv[1] if len(sys.argv) > 1 else 'std4'
SNAPS = ROOT / 'resultados' / ('snapshots.json' if SET == 'std4' else f'snapshots_{SET}.json')
OUT = ROOT / 'resultados' / ('snap_bots.jsonl' if SET == 'std4' else f'snap_bots_{SET}.jsonl')
WINDOWS = [0, 1, 2, 4, 8, 12, 16, 24, 32, None]


def run(args):
    snap, w, rep = args
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    bot = MemoryBot(w, seed=1000 * rep + snap['id'])
    bot.reset(g, seat)
    for act in snap['actions']:
        n0 = len(g.events)
        g.step(Action(**act))
        for ev in g.events[n0:]:
            bot.observe(ev)
    while True:
        n0 = len(g.events)
        out = g.step(bot.act(public_state(g, seat)))
        for ev in g.events[n0:]:
            bot.observe(ev)
        if out['turn_over']:
            break
    return {'id': snap['id'], 'W': str(w), 'rep': rep, 'age_bin': snap['age_bin'], 'success': out['result'] == 'trio'}


if __name__ == '__main__':
    snaps = json.loads(SNAPS.read_text())
    jobs = [(s, w, r) for s in snaps for w in WINDOWS for r in range(5)]
    with Pool(12) as p, open(OUT, 'w') as f:
        for r in p.imap_unordered(run, jobs, chunksize=4):
            f.write(json.dumps(r) + '\n')
    print('ok', len(jobs))
