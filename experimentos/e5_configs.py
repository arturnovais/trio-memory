"""E5: configurações de dificuldade — sensibilidade à memória (bots) e tamanho do histórico."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trio.bots import MemoryBot
from trio.engine import Config
from trio.runner import play_game, seat_summary

CONFIGS = {
    'std4':   dict(n_players=4),
    'std6':   dict(n_players=6),
    'c20x3':  dict(n_players=4, n_values=20, copies=3, hand_size=9, center_size=24),
    'c24x3':  dict(n_players=5, n_values=24, copies=3, hand_size=10, center_size=22),
    'q12x4':  dict(n_players=4, n_values=12, copies=4, hand_size=8, center_size=16),
    'big30':  dict(n_players=4, n_values=30, copies=3, hand_size=10, center_size=50),
    'p8':     dict(n_players=8, n_values=24, copies=3, hand_size=8, center_size=8),
    'deep':   dict(n_players=5, n_values=30, copies=3, hand_size=15, center_size=15),
}

def job(a):
    name, w, seed = a
    cfg = Config(**CONFIGS[name])
    agents = [MemoryBot(w, seed=seed)] + [MemoryBot(None, seed=seed * 31 + s) for s in range(1, cfg.n_players)]
    res = play_game(cfg, seed, agents)
    out = seat_summary(res, 0)
    out.update({'cfgname': name, 'W': str(w), 'seed': seed,
                'reveals': sum(1 for e in res['events'] if e['type'] == 'reveal')})
    return out

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    jobs = [(c, w, s) for c in (sys.argv[2].split(',') if len(sys.argv) > 2 else CONFIGS) for w in (0, 8, 16, 32, None) for s in range(n)]
    t0 = time.time()
    with Pool(12) as p, open('resultados/e5_configs.jsonl', 'a') as f:
        for r in p.imap_unordered(job, jobs, chunksize=4):
            f.write(json.dumps(r) + '\n')
    print('done', round(time.time() - t0), 's')
