"""Fase 7: execuções de controle.

1) Claude Opus 5.5 / Sonnet 5.5 pela API do Vertex (esforço baixo) × Claude Code nas mesmas células;
2) esforço alto nos harnesses de recuperação (rag = chave de mão de 8; toolstate = consulta; toolmem);
3) controles de interface no Gemma 4 31B; configuração de 8 jogadores (p8); partidas completas dos Claudes no Vertex.
Saída: texto + resultados/tabelas/f9_fase7_*.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experimentos'))
from an_controles import per_item  # noqa: E402

res = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
res['set'] = res['set'].fillna('std4'); res['rep'] = res['rep'].fillna(0)


def cell(spec, cond, set_='std4', rep=0):
    d = res[(res.llm == spec) & (res.cond == cond) & (res.set == set_) & (res.rep == rep)].drop_duplicates('id')
    return d.set_index('id').success.astype(bool)


def mc(a, b):
    ids = a.index.intersection(b.index)
    n10 = int((a[ids] & ~b[ids]).sum()); n01 = int((~a[ids] & b[ids]).sum())
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
    return len(ids), 100 * a[ids].mean(), 100 * b[ids].mean(), p


def wilson(k, n, z=1.959964):
    ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / den
    return 100 * (c - h), 100 * (c + h)


rows = []
def line(tag, spec_a, cond_a, spec_b, cond_b, set_='std4'):
    a, b = cell(spec_a, cond_a, set_), cell(spec_b, cond_b, set_)
    if len(a) == 0 or len(b) == 0:
        print(f'{tag:44s} (sem dados: {len(a)} / {len(b)})'); return
    n, pa, pb, p = mc(a, b)
    print(f'{tag:44s} n={n:3d}  {cond_a}={pa:5.1f}  {cond_b}={pb:5.1f}  diff={pb - pa:+6.1f}  p={p:.2g}')
    rows.append(dict(tag=tag, spec_a=spec_a, cond_a=cond_a, spec_b=spec_b, cond_b=cond_b, set=set_, n=n, a=pa, b=pb, p=p))


print('== 1. Claude 5.5 pela API do Vertex (esforço baixo), 100 itens')
for m in ('opus', 'sonnet'):
    vx, cc = f'vertex:claude-{m}-5-5:low', f'claude:{m}:low'
    for c in ('full', 'rag', 'toolstate'):
        a = cell(vx, c)
        if len(a):
            lo, hi = wilson(int(a.sum()), len(a))
            print(f'   {m} vertex {c:10s} n={len(a):3d} acc={100*a.mean():5.1f} [{lo:.0f}, {hi:.0f}]')
    line(f'{m} vertex: rag vs full', vx, 'full', vx, 'rag')
    line(f'{m} vertex: toolstate vs full', vx, 'full', vx, 'toolstate')
    for c in ('full', 'rag', 'toolstate'):
        line(f'{m} {c}: Claude Code vs Vertex', cc, c, vx, c)

print('\n== 2. Esforço alto nos harnesses de recuperação (pareado com o histórico no mesmo esforço)')
HIGH = [('Gemini 3.8 Flash', 'gemini:gemini-3.8-flash:high', ('rag', 'toolstate', 'toolmem')),
        ('Gemini 3.5 Flash', 'gemini:gemini-3.5-flash:high', ('rag', 'toolstate')),
        ('Gemini 3.1 Pro', 'gemini:gemini-3.1-pro-preview:high', ('rag', 'toolstate')),
        ('Opus 5.5 (Vertex)', 'vertex:claude-opus-5-5:high', ('rag',)),
        ('Sonnet 5.5 (Vertex)', 'vertex:claude-sonnet-5-5:high', ('rag',)),
        ('Opus 5.5 (Claude Code)', 'claude:opus:high', ('toolstate',)),
        ('Sonnet 5.5 (Claude Code)', 'claude:sonnet:high', ('toolstate',)),
        ('3.1 Flash-Lite (alto)', 'gemini:gemini-3.1-flash-lite:high', ('rag', 'toolstate', 'toolmem'))]
for name, spec, conds in HIGH:
    for c in conds:
        line(f'{name}: {c} vs full (alto)', spec, 'full', spec, c)

print('\n== 2b. Política de consulta (itens de fato antigo, idade >= 4 turnos)')
snaps = json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())
from trio.engine import Action, Config, TrioGame  # noqa: E402
hand = {}
for s in snaps:
    g = TrioGame(Config(**s['cfg']), s['seed'])
    for act in s['actions']:
        g.step(Action(**act))
    hand[s['id']] = any(v in g.hands[s['seat']] for v in s['guaranteed'])
r0 = res[(res.set == 'std4') & (res.rep == 0)].copy(); r0['g_in_hand'] = r0.id.map(hand)
pol = []
for spec, cond in [('gemini:gemini-3.8-flash:high', 'toolstate'), ('gemini:gemini-3.5-flash:high', 'toolstate'),
                   ('gemini:gemini-3.8-flash:low', 'toolstate'), ('gemini:gemini-3.5-flash:low', 'toolstate'),
                   ('vertex:claude-opus-5-5:low', 'toolstate'), ('vertex:claude-sonnet-5-5:low', 'toolstate'),
                   ('claude:opus:low', 'toolstate'), ('claude:sonnet:low', 'toolstate'),
                   ('gemini:gemma-4-31b-it', 'toolstate'), ('gemini:gemma-4-31b-it', 'toolstate_batch'),
                   ('gemini:gemma-4-31b-it', 'toolstate_all')]:
    if not ((r0.llm == spec) & (r0.cond == cond)).any():
        continue
    d = per_item(spec, cond, snaps, r0)
    old = d[d.age_turns >= 4]
    row = dict(spec=spec, cond=cond, n=len(d), acc=100 * d.ok.mean(), n_old=len(old), nums_old=old.n_numbers.mean(),
               asked_old=100 * old.asked_g.mean(), acc_asked=100 * old[old.asked_g].ok.mean() if old.asked_g.any() else np.nan,
               acc_not=100 * old[~old.asked_g].ok.mean() if (~old.asked_g).any() else np.nan, acc_old=100 * old.ok.mean(),
               held=100 * old[old.g_in_hand].ok.mean(), not_held=100 * old[~old.g_in_hand].ok.mean())
    pol.append(row)
    print('   ' + ' '.join(f'{k}={v:.1f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()))

print('\n== 3a. Controles de interface no Gemma 4 31B (100 itens)')
for c in ('toolstate_batch', 'toolstate_all', 'toolstate_hand', 'toolstate_index'):
    line(f'Gemma: {c} vs full', 'gemini:gemma-4-31b-it', 'full', 'gemini:gemma-4-31b-it', c)
    line(f'Gemma: {c} vs toolstate', 'gemini:gemma-4-31b-it', 'toolstate', 'gemini:gemma-4-31b-it', c)

print('\n== 3b. Configuração de 8 jogadores (p8)')
for spec in ('gemini:gemini-3.8-flash:low', 'gemini:gemma-4-31b-it'):
    for c in ('rag', 'toolstate', 'notes', 'oracle'):
        line(f'p8 {spec.split(":")[1]}: {c} vs full', spec, 'full', spec, c, set_='p8')

print('\n== 3c. Partidas completas (Claude no Vertex)')
df = pd.read_json(ROOT / 'resultados' / 'llm_games.jsonl', lines=True)
df = df[(df.cfg == 'p4_v12x3_h7_c8') & (df.opp == 'perfect')].drop_duplicates(['llm', 'cond', 'seed'])
games = []
for spec in ('vertex:claude-sonnet-5-5:low', 'vertex:claude-opus-5-5:low'):
    g = df[df.llm == spec]
    if g.empty:
        continue
    A = g[g.cond == 'full'].set_index('seed')
    for c in ('full', 'notes', 'toolstate', 'rag'):
        B = g[g.cond == c].set_index('seed')
        ss = sorted(set(A.index) & set(B.index))
        if not ss:
            continue
        a, b = A.loc[ss], B.loc[ss]
        tpt = 100 * b.trio_turns.sum() / b.turns.sum()
        mg = 100 * b.missed_guaranteed.sum() / max(1, b.guaranteed_turns.sum())
        km = 100 * b.known_mismatch.sum() / max(1, b.mid_decisions.sum())
        rng = np.random.default_rng(1)
        f = lambda ix: 100 * (b.trio_turns.values[ix].sum() / b.turns.values[ix].sum() - a.trio_turns.values[ix].sum() / a.turns.values[ix].sum())
        est = f(np.arange(len(ss))); bs = [f(rng.choice(len(ss), len(ss))) for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        hist = 100 * a.trio_turns.sum() / a.turns.sum()
        print(f'   {spec.split(":")[1]:18s} {c:10s} deals={len(ss):3d} tpt={tpt:5.1f} (full {hist:5.1f}) diff={est:+5.1f} [{lo:+5.1f}, {hi:+5.1f}] MG={mg:4.1f} KM={km:4.1f} gt={int(b.guaranteed_turns.sum())}')
        games.append(dict(spec=spec, cond=c, deals=len(ss), tpt=tpt, full=hist, diff=est, lo=lo, hi=hi, mg=mg, km=km))

out = ROOT / 'resultados' / 'tabelas'
pd.DataFrame(rows).to_csv(out / 'f9_fase7_mcnemar.csv', index=False)
pd.DataFrame(pol).to_csv(out / 'f9_fase7_politica.csv', index=False)
pd.DataFrame(games).to_csv(out / 'f9_fase7_partidas.csv', index=False)
