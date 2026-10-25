"""E12: decomposição do custo das trocas dos LLMs nos times com bots de memória perfeita.

Política 'mix:q:b' dos dois parceiros do time A: dá o 7 (se tiver) com probabilidade q; senão quebra um par com
probabilidade b; senão entrega uma carta solta (heurística). Varre q e b; procura a combinação cujas taxas
(dá o 7, troca nula, quebra par) batem com as observadas nos LLMs (34%, 26%, 39%).
Saída: resultados/e12_troca_calibrada.jsonl.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experimentos'))
from e11_convencao_bots import one  # noqa: E402

QS = [0.0, 0.25, 0.5, 0.75, 1.0]
BS = [0.0, 0.2, 0.4, 0.6]

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    pols = [f'mix:{q}:{b}' for q in QS for b in BS]
    jobs = [(p, s) for p in pols for s in range(n)]
    out = ROOT / 'resultados' / 'e12_troca_calibrada.jsonl'
    with ProcessPoolExecutor(4) as ex, open(out, 'w') as f:
        for r in ex.map(one, jobs, chunksize=32):
            f.write(json.dumps(r) + '\n')
    import pandas as pd
    df = pd.read_json(out, lines=True)
    g = df.groupby('policy')
    t = pd.DataFrame({'win': g.win_A.mean(), 'gave7': g.gave7.sum() / g.n_swaps.sum(),
                      'null': g.null.sum() / g.swap_events.sum(), 'broke_pair': g.broke_pair.sum() / g.n_swaps.sum()})
    print(t.round(3).to_string())
