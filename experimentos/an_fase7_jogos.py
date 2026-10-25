"""Partidas completas em outros modelos (tabela nova da fase 7): trios por turno com o histórico e diferença pareada
(bootstrap 95%) para notas, consulta (toolstate) e chave de mão (rag), nas sementes comuns com o histórico."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_json(ROOT / 'resultados' / 'llm_games.jsonl', lines=True)
df = df[(df.cfg == 'p4_v12x3_h7_c8') & (df.opp == 'perfect') & (df.tag == 'main')].drop_duplicates(['llm', 'cond', 'seed'])
for spec in ('gemini:gemini-3.5-flash:low', 'gemini:gemma-4-31b-it', 'vertex:claude-opus-5-5:low', 'vertex:claude-sonnet-5-5:low', 'gemini:gemini-3.8-flash:low'):
    g = df[df.llm == spec]; A = g[g.cond == 'full'].set_index('seed')
    out = [f'{spec.split(":")[1]:18s} full_deals={len(A):3d} full_tpt={100*A.trio_turns.sum()/max(1,A.turns.sum()):5.1f} MG={100*A.missed_guaranteed.sum()/max(1,A.guaranteed_turns.sum()):4.1f}({int(A.guaranteed_turns.sum())})']
    for c in ('notes', 'toolstate', 'rag'):
        B = g[g.cond == c].set_index('seed'); ss = sorted(set(A.index) & set(B.index))
        if not ss: continue
        a, b = A.loc[ss], B.loc[ss]; rng = np.random.default_rng(1)
        f = lambda ix: 100 * (b.trio_turns.values[ix].sum() / b.turns.values[ix].sum() - a.trio_turns.values[ix].sum() / a.turns.values[ix].sum())
        est = f(np.arange(len(ss))); lo, hi = np.percentile([f(rng.choice(len(ss), len(ss))) for _ in range(4000)], [2.5, 97.5])
        out.append(f'{c}: n={len(ss)} hist={100*a.trio_turns.sum()/a.turns.sum():.1f} d={est:+.1f} [{lo:+.1f}, {hi:+.1f}] MG={100*b.missed_guaranteed.sum()/max(1,b.guaranteed_turns.sum()):.0f}')
    print(' | '.join(out))
