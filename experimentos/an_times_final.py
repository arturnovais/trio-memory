"""Linhas LLM da Tab. 8 (times) + comparações pareadas (própria vs heurística imposta; própria vs aleatória)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from an_fase6 import wilson
ROOT = Path(__file__).resolve().parents[1]
spec = sys.argv[1] if len(sys.argv) > 1 else 'gemini:gemini-3.8-flash:low'
g = pd.read_json(ROOT / 'resultados' / 'e10_times_llm.jsonl', lines=True)
g = g[g.llm == spec].drop_duplicates(['mode', 'seed'])
def row(mode, seeds=None):
    d = g[g['mode'] == mode]
    if seeds is not None: d = d[d.seed.isin(seeds)]
    sw = [s for ss in d.swaps for s in ss if s['giver'] % 2 == 0]
    pairs = {}
    for ss in d.swaps:
        for s in ss:
            if s['giver'] % 2 == 0: pairs.setdefault((id(ss), s['turn']), []).append(s['value'])
    null = [len(v) == 2 and v[0] == v[1] for v in pairs.values()]
    lo, hi = wilson(int(d.win_A.sum()), len(d))
    print(f"{mode:10s} deals={len(d):3d} win={100*d.win_A.mean():.0f}% ({100*lo:.0f}--{100*hi:.0f}) gave7={100*np.mean([s['value']==7 for s in sw]):.0f}% "
          f"null={100*np.mean(null):.0f}% broke_pair={100*np.mean([s['giver_count']>=2 for s in sw]):.0f}% recv_had={100*np.mean([s['receiver_had']>=1 for s in sw]):.0f}%")
def paired(m1, m2):
    a = g[g['mode'] == m1].set_index('seed').win_A; b = g[g['mode'] == m2].set_index('seed').win_A
    ids = a.index.intersection(b.index); a, b = a[ids].values, b[ids].values; d = b - a
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    rng = np.random.default_rng(0); boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    print(f"{m1} vs {m2}: {len(ids)} deals; {100*a.mean():.1f}% vs {100*b.mean():.1f}%; diff {100*d.mean():+.1f} "
          f"[{100*np.percentile(boots,2.5):+.1f}, {100*np.percentile(boots,97.5):+.1f}]; McNemar p={p:.2g}")
row('llm2'); row('llm2_heur')
if (g['mode']=='llm2_rand').any(): row('llm2_rand')
if (g['mode']=='llm2_rand').any(): common = set(g[g['mode']=='llm2_rand'].seed); row('llm2', common)
paired('llm2', 'llm2_heur')
if (g['mode']=='llm2_rand').any(): paired('llm2', 'llm2_rand')
