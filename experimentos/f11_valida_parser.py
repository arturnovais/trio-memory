"""Fase 11: valida o rótulo 'completo' do parser de estados escritos (Tabela 3) com um juiz independente (Gemini).
Amostra 120 estados (metade rotulada completa, metade não), pede ao juiz se o texto afirma cada fonte de cada número
garantido e mede a concordância. Saída: resultados/f11_valida_parser.jsonl."""
import json, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experimentos'))
import an_estado_escrito as A  # noqa: E402
from trio.llm import _google_key, _ledger_update, GEMINI_PRICES  # noqa: E402
import pandas as pd  # noqa: E402
MODEL = 'gemini-3.1-pro-preview'
def collect():
    snaps = {s['id']: s for s in json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())}
    res = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True); res['set'] = res['set'].fillna('std4')
    res = res[(res.set == 'std4') & res.cond.isin(('scratch', 'notes', 'ledger_inc'))].drop_duplicates(['id', 'llm', 'cond'])
    first = {}
    for line in open(ROOT / 'resultados' / 'snap_calls.jsonl'):
        r = json.loads(line); key = (r.get('seed'), r.get('turn'), r.get('agent'))
        if r.get('k') == 1 and key not in first and r.get('agent', '').split('|')[-1] in ('scratch', 'notes', 'ledger_inc'):
            first[key] = r
    rows = []
    for _, r in res.iterrows():
        s = snaps[r.id]; truth = A.true_sources(s)
        name = r.llm.split(':')[1].split('/')[-1] if r.llm.count(':') else r.llm
        c = [v for k, v in first.items() if k[0] == s['seed'] and k[1] == s['turn'] and k[2].endswith('|' + r.cond) and name.split(':')[0] in k[2]]
        if not c: continue
        call = c[0]
        text = call.get('response', '').split('{"reveal"')[0] if r.cond == 'scratch' else (call.get('notes') or '')
        facts = A.written_state(r.cond, call)
        comp = {g: all((src, g) in facts for src in srcs) for g, srcs in truth.items()}
        rows.append({'llm': r.llm, 'cond': r.cond, 'id': r.id, 'text': text[:6000], 'truth': {str(g): sorted(v) for g, v in truth.items()},
                     'parser_complete': any(comp.values())})
    return rows
PROMPT = """Below is a memory note written by a player of a card game, and a list of facts (location -> card value). For each number, say whether the note states ALL of its listed facts (the same card value at the same location; wording may differ, e.g. 'P3 lowest is 1', 'Player 3's lowest card: 1', 'C4=1'). Answer only with JSON: {"<number>": true/false, ...}.
FACTS: %s
NOTE:
%s"""
def judge(row):
    facts = {g: [f'{src} = {g}' for src in srcs] for g, srcs in row['truth'].items()}
    body = {'contents': [{'role': 'user', 'parts': [{'text': PROMPT % (json.dumps(facts), row['text'])}]}],
            'generationConfig': {'maxOutputTokens': 4000, 'thinkingConfig': {'thinkingLevel': 'low'}}}
    req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent', data=json.dumps(body).encode(),
                                 headers={'x-goog-api-key': _google_key(), 'Content-Type': 'application/json'})
    out = json.load(urllib.request.urlopen(req, timeout=300)); um = out.get('usageMetadata', {}); pin, pout = GEMINI_PRICES.get(MODEL, (2.0, 12.0))
    _ledger_update('gemini', (um.get('promptTokenCount', 0) * pin + (um.get('candidatesTokenCount', 0) + um.get('thoughtsTokenCount', 0)) * pout) / 1e6)
    t = ''.join(p.get('text', '') for p in out['candidates'][0]['content']['parts'] if not p.get('thought'))
    j = json.loads(t[t.find('{'): t.rfind('}') + 1])
    return {**{k: row[k] for k in ('llm', 'cond', 'id', 'parser_complete')}, 'judge': j, 'judge_complete': any(bool(v) for v in j.values())}
if __name__ == '__main__':
    rows = collect(); rng = random.Random(0)
    pos = [r for r in rows if r['parser_complete']]; neg = [r for r in rows if not r['parser_complete']]
    sample = rng.sample(pos, 60) + rng.sample(neg, 60)
    with ThreadPoolExecutor(8) as ex, open(ROOT / 'resultados' / 'f11_valida_parser.jsonl', 'w') as f:
        for r in ex.map(judge, sample):
            f.write(json.dumps(r) + '\n')
    d = pd.read_json(ROOT / 'resultados' / 'f11_valida_parser.jsonl', lines=True)
    print('n', len(d), 'concordância %.1f%%' % (100 * (d.parser_complete == d.judge_complete).mean()))
    print(pd.crosstab(d.parser_complete, d.judge_complete))
