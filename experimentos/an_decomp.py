"""Decomposição lembrar × usar no exame de trio garantido.

Para cada avaliação com sondagem: o modelo declarou (na sondagem) todos os fatos do histórico
necessários para algum trio garantido? Cruza isso com o sucesso da decisão.
- lembrou & errou  -> falha de USO (integração/raciocínio)
- não lembrou & errou -> falha de ARMAZENAMENTO/RECUPERAÇÃO
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.engine import Action, Config, TrioGame  # noqa: E402
from trio.knowledge import Knowledge  # noqa: E402

SHORT = {'claude:opus:low': 'Opus 5.5', 'claude:sonnet:low': 'Sonnet 5.5', 'gemini:gemini-3.1-pro-preview:low': 'Gemini 3.1 Pro',
         'gemini:gemini-3.8-flash:low': 'Gemini 3.8 Flash', 'gemini:gemini-3.1-flash-lite:low': 'Gemini 3.1 Flash-Lite',
         'gemini:gemini-2.5-flash-lite:0': 'Gemini 2.5 Flash-Lite'}


def needed_facts(snap):
    """Para cada valor garantido: conjuntos de fatos (do histórico) que bastam para o trio."""
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    K = Knowledge(cfg, seat, g.hands[seat], g.hand_sizes(), len(g.center))
    for a in snap['actions']:
        n0 = len(g.events)
        g.step(Action(**a))
        for ev in g.events[n0:]:
            K.observe(ev)
    v = K.view()
    out = {}
    for val in snap['guaranteed']:
        own = 0
        arr = v.hand_arr[seat]
        a = 0
        while a < len(arr) and arr[a] == val:
            own += 1
            a += 1
        b = len(arr) - 1
        while b >= a and arr[b] == val:
            own += 1
            b -= 1
        facts = [('C', i, 0, x) for i, x in v.center_known.items() if x == val]
        for j, arr in enumerate(v.hand_arr):
            if j == seat:
                continue
            for d, x in enumerate(arr):
                if x != val:
                    break
                facts.append(('L', j, d, x))
            for e, x in enumerate(reversed(arr)):
                if x != val:
                    break
                facts.append(('H', j, e, x))
        out[val] = (max(0, cfg.copies - own), facts)
    return out


def claimed_facts(obj):
    cl = set()
    try:
        for k, x in (obj.get('center') or {}).items():
            cl.add(('C', int(str(k).upper().lstrip('C')) - 1, 0, int(x)))
        for k, h in (obj.get('hands') or {}).items():
            j = int(str(k).upper().lstrip('P').split()[0]) - 1
            for d, x in enumerate((h or {}).get('lowest') or []):
                cl.add(('L', j, d, int(x)))
            for e, x in enumerate((h or {}).get('highest') or []):
                cl.add(('H', j, e, int(x)))
    except (ValueError, TypeError, AttributeError):
        pass
    return cl


if __name__ == '__main__':
    snapsets = {}
    for name, fn in [('std4', 'snapshots.json'), ('q12x4', 'snapshots_q12x4.json'), ('long', 'snapshots_long.json'), ('big30', 'snapshots_big30.json')]:
        p = ROOT / 'resultados' / fn
        if p.exists():
            snapsets[name] = {s['id']: s for s in json.loads(p.read_text())}
    cache = {}
    rows = []
    for line in open(ROOT / 'resultados' / 'snap_results.jsonl'):
        r = json.loads(line)
        if 'probe_raw' not in r:
            continue
        st = r.get('set', 'std4')
        snap = snapsets[st][r['id']]
        key = (st, r['id'])
        if key not in cache:
            cache[key] = needed_facts(snap)
        cl = claimed_facts(r['probe_raw'])
        recalled = False
        for val, (need, facts) in cache[key].items():
            if sum(1 for f in facts if f in cl) >= need:
                recalled = True
        rows.append({'set': st, 'model': SHORT.get(r['llm'], r['llm']), 'cond': {'ledger': 'scratch'}.get(r['cond'], r['cond']), 'recalled': recalled,
                     'success': r['success']})
    df = pd.DataFrame(rows)
    t = df.groupby(['set', 'model', 'cond']).apply(lambda g: pd.Series({
        'n': len(g), 'recalled%': 100 * g.recalled.mean(),
        'success%': 100 * g.success.mean(),
        'succ|recalled%': 100 * g[g.recalled].success.mean() if g.recalled.any() else float('nan'),
        'succ|not_rec%': 100 * g[~g.recalled].success.mean() if (~g.recalled).any() else float('nan'),
        'fail_use': int(((g.recalled) & (~g.success)).sum()), 'fail_store': int(((~g.recalled) & (~g.success)).sum()),
    })).reset_index()
    pd.set_option('display.width', 220)
    print(t.round(1).to_string(index=False))
    t.to_csv(ROOT / 'resultados' / 'tabelas' / 'decomposicao.csv', index=False)
