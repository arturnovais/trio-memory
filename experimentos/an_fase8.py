"""Fase 8: reanálises grátis e experimentos de controle."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from trio.engine import Action, Config, TrioGame  # noqa: E402
res = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
res['set'] = res['set'].fillna('std4'); res['rep'] = res['rep'].fillna(0)
res = res[res.set == 'std4']
snaps = json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())
hand = {}
for s in snaps:
    g = TrioGame(Config(**s['cfg']), s['seed'])
    for act in s['actions']:
        g.step(Action(**act))
    hand[s['id']] = any(v in g.hands[s['seat']] for v in s['guaranteed'])
def cell(spec, cond, rep=0):
    d = res[(res.llm == spec) & (res.cond == cond) & (res.rep == rep)].drop_duplicates('id').set_index('id')
    return d.success.astype(bool)
def paired(a, b):
    ids = a.index.intersection(b.index); x, y = a[ids], b[ids]
    n10 = int((x & ~y).sum()); n01 = int((~x & y).sum())
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
    return len(ids), 100 * x.mean(), 100 * y.mean(), p
def show(lbl, a, b):
    n, pa, pb, p = paired(a, b); print(f'{lbl:55s} n={n:3d} {pa:5.1f} -> {pb:5.1f}  diff={pb-pa:+5.1f}  p={p:.2g}')
print('== A. lookup tool em 100 itens (esforço baixo, 1a rodada)')
for spec in ['gemini:gemini-3.8-flash:low', 'gemini:gemini-3.1-pro-preview:low', 'gemini:gemini-3.5-flash:low', 'gemini:gemma-4-31b-it',
             'vertex:claude-opus-5-5:low', 'vertex:claude-sonnet-5-5:low']:
    show(f'{spec} history vs lookup', cell(spec, 'full'), cell(spec, 'toolstate'))
print('\n== B. hábito da mão: lookup tool com mão no fim / 12 números antes (100 itens; rodadas 0 e 1)')
for spec in ['gemini:gemini-3.8-flash:low', 'gemini:gemini-3.1-pro-preview:low']:
    base = pd.concat([cell(spec, 'toolstate', 0), cell(spec, 'toolstate', 1)])
    for c in ('toolstate_handlast', 'toolstate_nums12'):
        for rep in (0, 1):
            x = cell(spec, c, rep)
            if len(x): show(f'{spec} lookup vs {c} r{rep}', cell(spec, 'toolstate', rep), x)
print('\n== C. chave de mão estrita sobre o oráculo (oracle_hand)')
for spec in ['gemini:gemini-3.8-flash:low']:
    x = cell(spec, 'oracle_hand')
    if len(x): show(f'{spec} oracle vs oracle_hand', cell(spec, 'oracle'), x); show(f'{spec} history vs oracle_hand', cell(spec, 'full'), x)
print('\n== D. segunda rodada do histórico (rep 1) nos agentes perto do teto')
for spec in ['gemini:gemini-3.8-flash:low', 'gemini:gemini-3.1-pro-preview:low', 'gemini:gemini-3.5-flash:low', 'gemini:gemma-4-31b-it',
             'gemini:gemini-3.1-flash-lite:high', 'vertex:claude-opus-5-5:low', 'vertex:claude-sonnet-5-5:low', 'vertex:xai/grok-4.6']:
    a, b = cell(spec, 'full', 0), cell(spec, 'full', 1)
    if len(b): show(f'{spec} history r0 vs r1', a, b)
print('\n== E. dificuldade nos agentes fracos: sucesso com o histórico por (número na mão, fatos lembrados exigidos)')
weak = []
for spec in res[(res.cond == 'full') & (res.rep == 0)].llm.unique():
    if ':high' in spec or spec.startswith('claude:'): continue
    a = cell(spec, 'full')
    if len(a) >= 48 and a.mean() < 0.9: weak.append(spec)
d = res[(res.cond == 'full') & (res.rep == 0) & res.llm.isin(weak)].drop_duplicates(['llm', 'id']).copy()
d['in_hand'] = d.id.map(hand)
print('agentes fracos:', len(weak))
print(d.groupby(['n_mem_facts', 'in_hand']).success.agg(['count', 'mean']).round(3).to_string())

print('\n== F. política de consulta por condição (todas as rodadas; item 30 fora por causa do teste de fumaça)')
import re
from an_controles import agent_name  # noqa: E402
by_key = {(s['seed'], s['turn']): s for s in snaps}
hands = {}
for s in snaps:
    g = TrioGame(Config(**s['cfg']), s['seed'])
    for act in s['actions']:
        g.step(Action(**act))
    hands[s['id']] = set(g.hands[s['seat']])
def policy(spec, cond):
    name = agent_name(spec, cond); occ = {}; rows = []
    with open(ROOT / 'resultados' / 'snap_calls.jsonl') as fh:
        for ln in fh:
            if f'"agent": "{name}"' not in ln:
                continue
            c = json.loads(ln); s = by_key.get((c['seed'], c['turn']))
            if s is None or s['id'] == 30 or s.get('set', 'std4') not in ('std4', None):
                continue
            if str(c['k']) == '1':
                occ[s['id']] = occ.get(s['id'], -1) + 1
                rows.append({'id': s['id'], 'rep': occ[s['id']], 'age': s['age_turns'], 'g': s['guaranteed'], 'nums': []})
            if not rows or rows[-1]['id'] != s['id']:
                continue
            for t in (c.get('tools') or []):
                head = t.split('\n=>')[0]
                if 'lookup_number' in head:
                    m = re.search(r'"args":\s*(\{.*?\})', head)
                    rows[-1]['nums'] += [int(x) for x in re.findall(r'\d+', m.group(1))] if m else []
    d = pd.DataFrame(rows)
    d['n_hand'] = [sum(v in hands[i] for v in ns) for i, ns in zip(d.id, d.nums)]
    d['n'] = d.nums.map(len); d['asked_g'] = [any(v in g for v in ns) for g, ns in zip(d.g, d.nums)]
    d['g_in_hand'] = d.id.map(hand)
    ok = res[(res.llm == spec) & (res.cond == cond)].drop_duplicates(['id', 'rep']).set_index(['id', 'rep']).success
    d['ok'] = [bool(ok.get((i, r), np.nan)) if (i, r) in ok.index else np.nan for i, r in zip(d.id, d.rep)]
    d = d[d.ok.notna()]; old = d[d.age >= 4]
    return dict(n=len(d), hand_share=100 * d.n_hand.sum() / max(1, d.n.sum()), nums=old.n.mean(), asked=100 * old.asked_g.mean(),
                ok_asked=100 * old[old.asked_g].ok.astype(float).mean(), ok_not=100 * old[~old.asked_g].ok.astype(float).mean(),
                ok_old=100 * old.ok.astype(float).mean(), old_inhand=100 * old[old.g_in_hand].ok.astype(float).mean(),
                old_notinhand=100 * old[~old.g_in_hand].ok.astype(float).mean(), acc=100 * d.ok.astype(float).mean())
for spec in ['gemini:gemini-3.8-flash:low', 'gemini:gemini-3.1-pro-preview:low']:
    for c in ('toolstate', 'toolstate_handlast', 'toolstate_nums12'):
        r = policy(spec, c)
        print(f'{spec.split(":")[1]:22s} {c:20s} ' + ' '.join(f'{k}={v:.1f}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()))

print('\n== G. Opus 5.5 (API): hábito da mão; chave estrita; rodadas repetidas do histórico')
spec = 'vertex:claude-opus-5-5:low'
for c in ('toolstate_handlast', 'toolstate_nums12'):
    show(f'opus lookup vs {c}', cell(spec, 'toolstate'), cell(spec, c))
    r = policy(spec, c); print('   ', {k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})
r = policy(spec, 'toolstate'); print('    base', {k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})
f38 = 'gemini:gemini-3.8-flash:low'
x = cell(f38, 'oracle_hand')
show('3.8F oracle vs oracle_hand', cell(f38, 'oracle'), x); show('3.8F hand key vs oracle_hand', cell(f38, 'rag'), x)
for spec in [f38, 'gemini:gemini-3.1-pro-preview:low', 'gemini:gemini-3.5-flash:low', 'gemini:gemini-3.1-flash-lite:high',
             'gemini:gemma-4-31b-it', 'vertex:claude-opus-5-5:low', 'vertex:claude-sonnet-5-5:low', 'vertex:xai/grok-4.6']:
    if len(cell(spec, 'full', 1)):
        show(f'{spec} hist r0 vs r1', cell(spec, 'full', 0), cell(spec, 'full', 1))
        show(f'{spec} hist r1 vs lookup', cell(spec, 'full', 1), cell(spec, 'toolstate', 0))
        show(f'{spec} hist r1 vs hand key', cell(spec, 'full', 1), cell(spec, 'rag', 0))

print('\n== H. esforço alto ampliado a 100 itens (Tabela 7)')
for m in ('gemini-3.5-flash', 'gemini-3.1-pro-preview'):
    hi, lo = f'gemini:{m}:high', f'gemini:{m}:low'
    for c in ('full', 'rag', 'toolstate'):
        print(f'  {m} {c}: high n={len(cell(hi, c))} acc={100*cell(hi, c).mean():.1f}   low n={len(cell(lo, c))} acc={100*cell(lo, c).mean():.1f}')
    for c in ('rag', 'toolstate'):
        show(f'{m} high: history vs {c}', cell(hi, 'full'), cell(hi, c))

print('\n== I. fração das consultas na mão, 1ª rodada (coluna nova da Tabela 6)')
def hand_share_r0(spec, cond):
    name = agent_name(spec, cond); seen = set(); tot = hnd = 0
    with open(ROOT / 'resultados' / 'snap_calls.jsonl') as fh:
        cur = None
        for ln in fh:
            if f'"agent": "{name}"' not in ln: continue
            c = json.loads(ln); s = by_key.get((c['seed'], c['turn']))
            if s is None or s.get('set', 'std4') not in ('std4', None): continue
            if str(c['k']) == '1':
                cur = s['id'] if s['id'] not in seen else None
                seen.add(s['id'])
                if s['id'] == 30 and cond in ('toolstate_handlast', 'toolstate_nums12'): cur = None
            if cur is None or cur != s['id']: continue
            for t in (c.get('tools') or []):
                head = t.split('\n=>')[0]
                if 'lookup_number' in head:
                    m = re.search(r'"args":\s*(\{.*?\})', head)
                    ns = [int(x) for x in re.findall(r'\d+', m.group(1))] if m else []
                    tot += len(ns); hnd += sum(v in hands[s['id']] for v in ns)
    return 100 * hnd / tot if tot else float('nan'), len(seen)
for spec, cond in [('vertex:xai/grok-4.6', 'toolstate'), ('gemini:gemini-3.1-pro-preview:low', 'toolstate'), ('gemini:gemini-3.5-flash:low', 'toolstate'),
                   ('gemini:gemma-4-31b-it', 'toolstate'), ('claude:opus:low', 'toolstate'), ('vertex:claude-opus-5-5:low', 'toolstate'),
                   ('gemini:gemini-3.1-flash-lite:high', 'toolstate'), ('claude:sonnet:low', 'toolstate'), ('vertex:claude-sonnet-5-5:low', 'toolstate'),
                   ('gemini:gemini-3.8-flash:low', 'toolstate'), ('gemini:gemini-3.8-flash:low', 'toolstate_handlast'), ('gemini:gemini-3.8-flash:low', 'toolstate_nums12'),
                   ('gemini:gemini-3.8-flash:low', 'toolstate_hand'), ('gemini:gemini-3.8-flash:low', 'toolstate_no7'), ('gemini:gemini-3.8-flash:low', 'toolstate_index'),
                   ('gemini:gemini-3.8-flash:low', 'toolstate_fc'), ('gemini:gemini-3.8-flash:low', 'toolstate_batch'), ('gemini:gemini-3.8-flash:low', 'toolstate_all')]:
    try:
        sh, n = hand_share_r0(spec, cond); print(f'  {spec:38s} {cond:20s} hand={sh:.0f}% items={n}')
    except Exception as e:
        print('  ERR', spec, cond, e)

print('\n== J. fase 10: orçamento (12 chamadas, sem instrução) contra a ferramenta de consulta com 6 chamadas')
for spec in ['gemini:gemini-3.8-flash:low', 'gemini:gemini-3.5-flash:low', 'gemini:gemma-4-31b-it', 'vertex:claude-opus-5-5:low', 'vertex:claude-sonnet-5-5:low']:
    x = cell(spec, 'toolstate_12')
    if len(x) < 30: continue
    show(f'{spec} lookup(6) vs lookup(12)', cell(spec, 'toolstate'), x)
    show(f'{spec} history vs lookup(12)', cell(spec, 'full'), x)
    print('    hand share 6 calls: %.0f%%   12 calls: %.0f%%' % (hand_share_r0(spec, 'toolstate')[0], hand_share_r0(spec, 'toolstate_12')[0]))
