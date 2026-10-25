"""E11: a convenção focal dos LLMs explica a perda nos times? Bots de memória perfeita com políticas de troca
que imitam o LLM (dar o 7), uma versão assimétrica (só um parceiro sinaliza) e as de referência.

Time A (P1+P3) contra time B fixo (memória perfeita, troca 'single'). Saída: resultados/e11_convencao_bots.jsonl.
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
POLICIES = ['single', 'random', 'focal7', 'focal7_rand', 'focal7_asym']


def one(args):
    sp, seed = args
    agents = [MemoryBot(None, seed=seed * 10 + 0, swap_policy=sp), MemoryBot(None, seed=seed * 10 + 1),
              MemoryBot(None, seed=seed * 10 + 2, swap_policy=sp), MemoryBot(None, seed=seed * 10 + 3)]
    res = play_game(CFG, seed, agents)
    sw = [x for x in res['swaps'] if x['giver'] % 2 == 0]
    by_turn = {}
    for x in sw:
        by_turn.setdefault(x['turn'], []).append(x['value'])
    return {'policy': sp, 'seed': seed, 'win_A': int(res['winner'] is not None and res['winner'] % 2 == 0),
            'trios_A': len(res['trios'][0]) + len(res['trios'][2]), 'turns': res['n_turns'],
            'n_swaps': len(sw), 'gave7': sum(x['value'] == 7 for x in sw),
            'null': sum(len(v) == 2 and v[0] == v[1] for v in by_turn.values()), 'swap_events': len(by_turn),
            'broke_pair': sum(x['giver_count'] >= 2 for x in sw)}


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    jobs = [(p, s) for p in POLICIES for s in range(n)]
    out = ROOT / 'resultados' / 'e11_convencao_bots.jsonl'
    with ProcessPoolExecutor(4) as ex, open(out, 'w') as f:
        for r in ex.map(one, jobs, chunksize=16):
            f.write(json.dumps(r) + '\n')
    import pandas as pd
    df = pd.read_json(out, lines=True)
    g = df.groupby('policy')
    t = pd.DataFrame({'games': g.size(), 'win': g.win_A.mean(), 'trios_A': g.trios_A.mean(),
                      'gave7': g.gave7.sum() / g.n_swaps.sum(), 'null': g.null.sum() / g.swap_events.sum(),
                      'broke_pair': g.broke_pair.sum() / g.n_swaps.sum()})
    print(t.round(3))
