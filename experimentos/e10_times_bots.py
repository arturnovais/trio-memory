"""E10a: variante de times com bots — quanto valem a memória e a escolha da troca secreta.

Time A (P1+P3) contra time B (P2+P4), 9 cartas cada, sem centro. Cada linha compara uma política do time A
contra o time B fixo (memória perfeita, troca 'single'). Saída: resultados/e10_times_bots.jsonl.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.bots import MemoryBot  # noqa: E402
from trio.engine import Config  # noqa: E402
from trio.runner import play_game  # noqa: E402

CFG = Config(n_players=4, hand_size=9, center_size=0, teams=True)
POLICIES = {'perfect_single': (None, 'single'), 'perfect_random': (None, 'random'),
            'w8_single': (8, 'single'), 'w0_single': (0, 'single')}


def one(args):
    name, seed = args
    w, sp = POLICIES[name]
    agents = [MemoryBot(w, seed=seed * 10 + 0, swap_policy=sp), MemoryBot(None, seed=seed * 10 + 1),
              MemoryBot(w, seed=seed * 10 + 2, swap_policy=sp), MemoryBot(None, seed=seed * 10 + 3)]
    res = play_game(CFG, seed, agents)
    sw = [x for x in res['swaps'] if x['giver'] % 2 == 0]
    return {'policy': name, 'seed': seed, 'win_A': int(res['winner'] is not None and res['winner'] % 2 == 0),
            'trios_A': len(res['trios'][0]) + len(res['trios'][2]), 'turns': res['n_turns'],
            'swap_receiver_had': [x['receiver_had'] for x in sw], 'swap_giver_count': [x['giver_count'] for x in sw]}


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    jobs = [(p, s) for p in POLICIES for s in range(n)]
    with ProcessPoolExecutor(8) as ex, open(ROOT / 'resultados' / 'e10_times_bots.jsonl', 'w') as f:
        for r in ex.map(one, jobs, chunksize=8):
            f.write(json.dumps(r) + '\n')
    import pandas as pd
    df = pd.read_json(ROOT / 'resultados' / 'e10_times_bots.jsonl', lines=True)
    print(df.groupby('policy')[['win_A', 'trios_A', 'turns']].agg(['mean', 'count']).round(3))
