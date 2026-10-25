"""Times: troca própria (llm2) vs heurística imposta (llm2_heur) nas mesmas mãos — McNemar exato e bootstrap pareado."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]
spec = sys.argv[1] if len(sys.argv) > 1 else 'gemini:gemini-3.8-flash:low'
g = pd.read_json(ROOT / 'resultados' / 'e10_times_llm.jsonl', lines=True)
g = g[g.llm == spec].drop_duplicates(['mode', 'seed'])
a = g[g['mode'] == 'llm2'].set_index('seed').win_A
b = g[g['mode'] == 'llm2_heur'].set_index('seed').win_A
ids = a.index.intersection(b.index)
a, b = a[ids].values, b[ids].values
d = b - a
n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
rng = np.random.default_rng(0)
boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
print(f'{spec}: {len(ids)} mãos pareadas; própria {100*a.mean():.1f}% vs heurística {100*b.mean():.1f}%; '
      f'dif {100*d.mean():+.1f} [{100*np.percentile(boots,2.5):+.1f}, {100*np.percentile(boots,97.5):+.1f}]; '
      f'discordantes {n01}/{n10}; McNemar p={p:.3f}')
