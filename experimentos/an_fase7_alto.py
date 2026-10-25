"""Tabela de esforço alto (fase 7): por agente perto do teto, histórico, chave de mão (rag), consulta (toolstate) e
ferramentas de recuperação (toolmem) em esforço alto, com o esforço baixo nos mesmos itens, e McNemar contra o
histórico no mesmo esforço."""
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]
res = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
res['set'] = res['set'].fillna('std4'); res['rep'] = res['rep'].fillna(0)
res = res[(res.set == 'std4') & (res.rep == 0)]
def cell(spec, cond):
    return res[(res.llm == spec) & (res.cond == cond)].drop_duplicates('id').set_index('id').success.astype(bool)
AG = [('Gemini 3.8 Flash', 'gemini:gemini-3.8-flash:high', 'gemini:gemini-3.8-flash:high', 'gemini:gemini-3.8-flash:low'),
      ('Gemini 3.5 Flash', 'gemini:gemini-3.5-flash:high', 'gemini:gemini-3.5-flash:high', 'gemini:gemini-3.5-flash:low'),
      ('Gemini 3.1 Pro', 'gemini:gemini-3.1-pro-preview:high', 'gemini:gemini-3.1-pro-preview:high', 'gemini:gemini-3.1-pro-preview:low'),
      ('Claude Opus 5.5 (API)', 'vertex:claude-opus-5-5:high', 'claude:opus:high', 'vertex:claude-opus-5-5:low'),
      ('Claude Sonnet 5.5 (API)', 'vertex:claude-sonnet-5-5:high', 'claude:sonnet:high', 'vertex:claude-sonnet-5-5:low'),
      ('Gemini 3.1 Flash-Lite', 'gemini:gemini-3.1-flash-lite:high', 'gemini:gemini-3.1-flash-lite:high', None),
      ('Grok 4.6 (default)', 'vertex:xai/grok-4.6', 'vertex:xai/grok-4.6', None)]
for name, spec, spec_ts, low in AG:
    full = cell(spec, 'full'); out = [f'{name:26s} n_full={len(full):3d} full={100*full.mean() if len(full) else float("nan"):5.1f}']
    for c, sp in (('rag', spec), ('toolstate', spec_ts), ('toolmem', spec)):
        x = cell(sp, c)
        base = full if sp == spec else cell(sp, 'full')
        ids = x.index.intersection(base.index)
        if len(ids) == 0:
            out.append(f'{c}=--'); continue
        n10 = int((base[ids] & ~x[ids]).sum()); n01 = int((~base[ids] & x[ids]).sum())
        p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        lowtxt = ''
        if low is not None:
            lo = cell(low, c); li = lo.index.intersection(ids)
            if len(li): lowtxt = f' low={100*lo[li].mean():.0f}(n{len(li)})'
        out.append(f'{c}={100*x[ids].mean():5.1f} vs {100*base[ids].mean():5.1f} n={len(ids)} p={p:.2g}{lowtxt}')
    print(' | '.join(out))
