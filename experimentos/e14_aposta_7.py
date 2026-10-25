"""E14: apostar no 7 em vez de fechar um trio garantido custa vitórias? (validade normativa do exame)

Assento 0: bot de memória perfeita que, no início do turno, quando há um trio garantido de outro número e ele conhece
(ou tem na mão) um 7, começa revelando esse 7 em vez de seguir a política normal. Contra 3 bots de memória perfeita.
Compara com o bot normal nas mesmas mãos. Saída: resultados/e14_aposta_7.jsonl.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.bots import MemoryBot  # noqa: E402
from trio.engine import Config  # noqa: E402
from trio.knowledge import certain_count, known_value  # noqa: E402
from trio.runner import play_game  # noqa: E402

CFG = Config()


class Gambler(MemoryBot):
    """Prefere o 7 quando há um trio garantido de outro número."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_gambles = 0
        self.n_opps = 0

    def act(self, st):
        if not st['turn_revealed']:
            view = self.K.view()
            lo, hi, up = st['low_taken'], st['high_taken'], st['center_up']
            guaranteed = [v for v in view.in_play() if v != 7 and certain_count(view, v, lo, hi, up) >= 3]
            sevens = [a for a in st['legal'] if known_value(view, a, lo, hi) == 7]
            if guaranteed:
                self.n_opps += 1
                if sevens and 7 in view.in_play():
                    self.n_gambles += 1
                    return sevens[0]
        return super().act(st)


def one(args):
    pol, seed = args
    a0 = Gambler(None, seed=seed * 10) if pol == 'gamble7' else MemoryBot(None, seed=seed * 10)
    agents = [a0] + [MemoryBot(None, seed=seed * 10 + k) for k in (1, 2, 3)]
    res = play_game(CFG, seed, agents)
    return {'policy': pol, 'seed': seed, 'win': int(res['winner'] == 0), 'trios': len(res['trios'][0]),
            'turns': res['n_turns'], 'gambles': getattr(a0, 'n_gambles', 0), 'opps': getattr(a0, 'n_opps', 0)}


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    jobs = [(p, s) for p in ('perfect', 'gamble7') for s in range(n)]
    out = ROOT / 'resultados' / 'e14_aposta_7.jsonl'
    with ProcessPoolExecutor(4) as ex, open(out, 'w') as f:
        for r in ex.map(one, jobs, chunksize=16):
            f.write(json.dumps(r) + '\n')
    import pandas as pd
    d = pd.read_json(out, lines=True)
    print(d.groupby('policy')[['win', 'trios', 'gambles', 'opps']].mean().round(3))
    w = d.pivot(index='seed', columns='policy', values='win')
    print('paired win diff', round((w.gamble7 - w.perfect).mean(), 4), 'n', len(w))
