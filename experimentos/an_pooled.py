"""Perda agrupada nos agentes perto do teto, com dependência entre agentes e entre itens do mesmo jogo tratada por
bootstrap por JOGO (cluster = semente da partida de onde o item veio; use --item para agrupar só por item).

Para cada condição (toolstate, rag) vs full: pares (agente, item) na 1ª rodada; a diferença média (cond − full) e um
IC 95% por reamostragem de ITENS (cada item carrega todos os seus agentes), 10 000 réplicas. Também o teste de sinal
por agente (quantos agentes perdem) e a média das perdas por agente.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEAR = ['gemini:gemini-3.8-flash:low', 'gemini:gemini-3.1-pro-preview:low', 'vertex:xai/grok-4.6', 'gemini:gemma-4-31b-it',
        'claude:opus:low', 'claude:sonnet:low', 'gemini:gemini-3.5-flash:low', 'gemini:gemini-3.1-flash-lite:high']


def main(conds=('toolstate', 'rag'), reps=10_000, seed=0, by_game=True):
    import json
    snaps = json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())
    game_of = {sn['id']: sn['seed'] for sn in snaps}
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4').replace({'std': 'std4'})
    df['rep'] = df['rep'].fillna(0)
    df = df[(df.set == 'std4') & (df.rep == 0)].drop_duplicates(['id', 'llm', 'cond'], keep='first')
    rng = np.random.default_rng(seed)
    for cond in conds:
        rows = []
        for m in NEAR:
            a = df[(df.llm == m) & (df.cond == cond)].set_index('id').success
            b = df[(df.llm == m) & (df.cond == 'full')].set_index('id').success
            ids = a.index.intersection(b.index)
            for i in ids:
                rows.append((m, game_of[i] if by_game else i, float(a[i]) - float(b[i])))
        d = pd.DataFrame(rows, columns=['llm', 'id', 'dlt'])
        by_item = d.groupby('id').dlt.apply(list)
        items = list(by_item.index)
        boots = []
        for _ in range(reps):
            pick = rng.choice(len(items), len(items), replace=True)
            vals = np.concatenate([by_item.iloc[k] for k in pick])
            boots.append(vals.mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        per_agent = d.groupby('llm').dlt.mean()
        print(f"{cond}: {len(d)} pares em {len(items)} {'jogos' if by_game else 'itens'}; perda agrupada {100 * d['dlt'].mean():.1f} pontos, "
              f"IC 95% por cluster [{100 * lo:.1f}, {100 * hi:.1f}]; agentes que perdem: {(per_agent < 0).sum()} de {len(per_agent)}; "
              f"média das perdas por agente {100 * per_agent.mean():.1f}")
        print('   ', {k.split(':')[1][:14]: round(100 * v, 1) for k, v in per_agent.items()})


if __name__ == '__main__':
    main(by_game='--item' not in sys.argv)
