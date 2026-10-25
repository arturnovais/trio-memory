"""E1: o jogo exige memória? Curva desempenho x janela de memória (bots).

Assento 0 = bot testado (janela W de revelações lembradas, ou aleatório);
demais assentos = bots de memória perfeita. Mesmas sementes para todos os W.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trio.bots import MemoryBot, RandomBot  # noqa: E402
from trio.engine import Config  # noqa: E402
from trio.runner import play_game, seat_summary  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'resultados' / 'e1_bots.jsonl'
WINDOWS = ['random', 0, 1, 2, 4, 8, 16, 32, None]


def job(args):
    P, n_values, copies, w, seed, opp = args
    cfg = Config(n_players=P, n_values=n_values, copies=copies)
    test = RandomBot(seed) if w == 'random' else MemoryBot(w, seed=seed)
    others = [MemoryBot(None if opp == 'perfect' else 0, seed=seed * 31 + s) for s in range(1, P)]
    res = play_game(cfg, seed, [test] + others)
    out = seat_summary(res, 0)
    out.update({'P': P, 'cfg': cfg.tag(), 'W': str(w), 'seed': seed, 'opp': opp})
    return out


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    jobs = []
    for P in (3, 4, 5, 6):
        for w in WINDOWS:
            for seed in range(n):
                jobs.append((P, 12, 3, w, seed, 'perfect'))
    # oponentes sem memória (o quanto a memória vale contra jogadores fracos)
    for w in ('random', 0, 4, None):
        for seed in range(n):
            jobs.append((4, 12, 3, w, seed, 'nomem'))
    t0 = time.time()
    with Pool(12) as pool, open(OUT, 'w') as f:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=8)):
            f.write(json.dumps(r) + '\n')
            if i % 2000 == 0:
                print(i, len(jobs), round(time.time() - t0, 1), flush=True)
    print('done', round(time.time() - t0, 1), 's')
