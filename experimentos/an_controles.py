"""Controles de interface do tool-state e Claudes 5.5 no harness de ferramenta.

Por agente × condição (std4): acerto, consultas por item, números por consulta, se algum número garantido foi
consultado, 1ª consulta ao 7, acerto condicionado a ter consultado um garantido, e a divisão dos itens de fato antigo
(número garantido na mão / fora da mão). McNemar pareado contra o tool-state básico e o histórico completo.
Uso: an_controles.py [llm_spec ...]
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.llm import make_llm  # noqa: E402

CONDS = ['toolstate', 'toolstate_fc', 'toolstate_batch', 'toolstate_index', 'toolstate_all', 'toolstate_hand', 'toolstate_no7', 'rag', 'full']


def agent_name(spec, cond):
    return f'{make_llm(spec).name}|{cond}'


def per_item(spec, cond, snaps, res):
    """Uma linha por item: usa a primeira tentativa registrada (rep 0) de cada (seed, turn)."""
    by_key = {(s['seed'], s['turn']): s for s in snaps}
    name = agent_name(spec, cond)
    rows = {}
    with open(ROOT / 'resultados' / 'snap_calls.jsonl') as fh:
        for ln in fh:
            if f'"agent": "{name}"' not in ln:
                continue
            c = json.loads(ln)
            s = by_key.get((c['seed'], c['turn']))
            if s is None:
                continue
            r = rows.get(s['id'])
            if c['k'] == 1:
                if r is not None and r['seen_k1']:
                    r['closed'] = True          # 2ª réplica: ignora
                    continue
                r = rows.setdefault(s['id'], {'id': s['id'], 'age_turns': s['age_turns'], 'g': s['guaranteed'],
                                              'seen_k1': True, 'closed': False, 'n_lookups': 0, 'n_numbers': 0,
                                              'asked_g': False, 'first7': False, 'asked': set()})
            if r is None or r['closed']:
                continue
            for t in (c.get('tools') or []):
                head = t.split('\n=>')[0]
                if 'lookup_number' not in head:
                    continue
                m = re.search(r'"args":\s*(\{.*?\})', head)
                nums = [int(x) for x in re.findall(r'\d+', m.group(1))] if m else []
                r['n_lookups'] += 1
                r['n_numbers'] += len(nums)
                if r['n_lookups'] == 1 and nums[:1] == [7]:
                    r['first7'] = True
                r['asked'].update(nums)
                if any(v in nums for v in s['guaranteed']):
                    r['asked_g'] = True
    df = pd.DataFrame(rows.values()) if rows else pd.DataFrame()
    sub = res[(res.llm == spec) & (res.cond == cond)].drop_duplicates('id')
    ok = dict(zip(sub.id, sub.success))
    hand = dict(zip(sub.id, sub.g_in_hand))
    if df.empty:
        df = pd.DataFrame({'id': list(ok)})
        df['age_turns'] = df.id.map(dict(zip(sub.id, sub.age_turns)))
        for col in ('n_lookups', 'n_numbers'):
            df[col] = 0
        df['asked_g'] = df['first7'] = False
    df['ok'] = df.id.map(ok)
    df = df.dropna(subset=['ok'])
    df['ok'] = df.ok.astype(bool)
    df['g_in_hand'] = df.id.map(hand).fillna(False).astype(bool)
    for col in ('asked_g', 'first7'):
        df[col] = df[col].fillna(False).astype(bool)
    return df


def mcnemar(res, spec_a, cond_a, spec_b, cond_b):
    a = res[(res.llm == spec_a) & (res.cond == cond_a)].drop_duplicates('id').set_index('id').success
    b = res[(res.llm == spec_b) & (res.cond == cond_b)].drop_duplicates('id').set_index('id').success
    ids = a.index.intersection(b.index)
    n01 = int(((~a[ids]) & b[ids]).sum())
    n10 = int((a[ids] & (~b[ids])).sum())
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
    return len(ids), float(a[ids].mean()), float(b[ids].mean()), p


if __name__ == '__main__':
    specs = sys.argv[1:] or ['gemini:gemini-3.8-flash:low', 'claude:sonnet:low', 'claude:opus:low', 'gemini:gemma-4-31b-it']
    snaps = json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())
    res = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    res['set'] = res['set'].fillna('std4')
    res = res[res.set == 'std4']
    res['rep'] = res['rep'].fillna(0)
    res = res[res.rep == 0]
    snap_hand = {}
    from trio.engine import Action, Config, TrioGame
    for s in snaps:
        g = TrioGame(Config(**s['cfg']), s['seed'])
        for act in s['actions']:
            g.step(Action(**act))
        snap_hand[s['id']] = any(v in g.hands[s['seat']] for v in s['guaranteed'])
    res['g_in_hand'] = res.id.map(snap_hand)
    out = []
    for spec in specs:
        for cond in CONDS:
            if not ((res.llm == spec) & (res.cond == cond)).any():
                continue
            d = per_item(spec, cond, snaps, res)
            old = d[d.age_turns >= 4]
            row = {'llm': make_llm(spec).name, 'cond': cond, 'n': len(d), 'acc': d.ok.mean(),
                   'lookups/item': d.n_lookups.mean(), 'nums/call': d.n_numbers.sum() / max(1, d.n_lookups.sum()),
                   'asked_g': d.asked_g.mean(), 'acc|asked_g': d[d.asked_g].ok.mean() if d.asked_g.any() else float('nan'),
                   'acc|not': d[~d.asked_g].ok.mean() if (~d.asked_g).any() else float('nan'),
                   'first7': d.first7.mean(),
                   'n_old': len(old), 'acc_old': old.ok.mean() if len(old) else float('nan'),
                   'asked_g_old': old.asked_g.mean() if len(old) else float('nan'),
                   'nums_old': old.n_numbers.mean() if len(old) else float('nan'),
                   'acc_old|asked': old[old.asked_g].ok.mean() if old.asked_g.any() else float('nan'),
                   'acc_old|not': old[~old.asked_g].ok.mean() if (~old.asked_g).any() else float('nan'),
                   'old_held': old[old.g_in_hand].ok.mean() if len(old) else float('nan'),
                   'old_not_held': old[~old.g_in_hand].ok.mean() if len(old) else float('nan'),
                   'n_old_not_held': int((~old.g_in_hand).sum())}
            if cond != 'toolstate' and ((res.llm == spec) & (res.cond == 'toolstate')).any():
                n, a, b, p = mcnemar(res, spec, cond, spec, 'toolstate')
                row['p_vs_toolstate'] = p
            if cond != 'full' and ((res.llm == spec) & (res.cond == 'full')).any():
                n, a, b, p = mcnemar(res, spec, cond, spec, 'full')
                row['p_vs_full'] = p
                row['full_common'] = b
            out.append(row)
    t = pd.DataFrame(out)
    pd.set_option('display.width', 250)
    print(t.round(3).to_string(index=False))
    t.to_csv(ROOT / 'resultados' / 'tabelas' / 'f8_controles.csv', index=False)
