"""Tabela 7 com as sementes novas: por harness, trios/turno nas partidas comuns com o histórico e diferença pareada."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
from an_fase6 import paired_games, NAMES, ROOT
df = pd.read_json(ROOT / 'resultados' / 'llm_games.jsonl', lines=True)
df = df[(df.cfg == 'p4_v12x3_h7_c8') & (df.opp == 'perfect')].drop_duplicates(['llm', 'cond', 'seed'])
df['model'] = df.llm.map(lambda x: NAMES.get(x, x))
m = 'Gemini 3.8 Flash'
g = df[df.model == m]
full_seeds = set(g[g.cond == 'full'].seed)
print('full seeds', len(full_seeds), min(full_seeds), max(full_seeds))
rng = np.random.default_rng(0)
for c in ['full', 'notes', 'ledger', 'toolstate', 'rag_all', 'rag_opp', 'rag_opp_hand', 'rag', 'toolmem', 'oracle', 'oracle_prob', 'window', 'none', 'scratch', 'mem0']:
    gc = g[(g.cond == c) & g.seed.isin(full_seeds)]
    if not len(gc): continue
    tpt = 100 * gc.trio_turns.sum() / gc.turns.sum()
    win = 100 * gc.win.mean()
    bs = [100 * gc.trio_turns.values[s].sum() / max(1, gc.turns.values[s].sum()) for s in (rng.choice(len(gc), len(gc)) for _ in range(2000))]
    pr = paired_games(m, 'full', c) if c != 'full' else None
    d = f"{100*pr[1]:+.1f} [{100*pr[2]:+.1f}, {100*pr[3]:+.1f}] n={pr[0]}" if pr else '--'
    print(f"{c:14s} games={len(gc):3d} win={win:4.1f} tpt={tpt:5.1f} [{np.percentile(bs,2.5):.1f}, {np.percentile(bs,97.5):.1f}]  d_vs_full={d}")
