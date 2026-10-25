"""Família completa das comparações pareadas do exame citadas na Sec. 5 (McNemar exato na 1ª rodada de cada célula),
com correção de Holm sobre a família inteira. Saída: resultados/tabelas/f8_holm.csv e um resumo impresso.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
F = 'gemini:gemini-3.8-flash:low'
PRO = 'gemini:gemini-3.1-pro-preview:low'
GROK = 'vertex:xai/grok-4.6'
GEMMA = 'gemini:gemma-4-31b-it'
OPUS = 'claude:opus:low'
SON = 'claude:sonnet:low'
F35 = 'gemini:gemini-3.5-flash:low'
FLH = 'gemini:gemini-3.1-flash-lite:high'
FL = 'gemini:gemini-3.1-flash-lite:low'
HAIKU = 'vertex:claude-haiku-4-5'
SON46 = 'vertex:claude-sonnet-4-6'
GPT = 'vertex:openai/gpt-oss-120b-maas:low'
QN = 'vertex:qwen/qwen3-next-80b-a3b-instruct-maas'
F25 = 'gemini:gemini-2.5-flash:0'
F25H = 'gemini:gemini-2.5-flash:4096'
NEAR = [F, PRO, GROK, GEMMA, OPUS, SON, F35, FLH]

FAMILY = []   # (rótulo, llm_a, cond_a, llm_b, cond_b, set)
for m in NEAR:
    FAMILY.append((f'{m}: rag vs full', m, 'rag', m, 'full', 'std4'))
    FAMILY.append((f'{m}: toolstate vs full', m, 'toolstate', m, 'full', 'std4'))
for m in (F, PRO, GROK, FLH, FL, HAIKU, SON46, GPT):
    FAMILY.append((f'{m}: toolmem vs full', m, 'toolmem', m, 'full', 'std4'))
for m in (F, PRO, GROK, GEMMA, FLH):
    FAMILY.append((f'{m}: rag_opp vs full', m, 'rag_opp', m, 'full', 'std4'))
FAMILY += [
    (f'{F}: window vs full', F, 'window', F, 'full', 'std4'),
    (f'{F}: rag_all vs rag', F, 'rag_all', F, 'rag', 'std4'),
    (f'{F}: toolstate vs toolmem', F, 'toolstate', F, 'toolmem', 'std4'),
    (f'{F}: toolstate_batch vs toolstate', F, 'toolstate_batch', F, 'toolstate', 'std4'),
    (f'{F}: toolstate_index vs toolstate', F, 'toolstate_index', F, 'toolstate', 'std4'),
    (f'{F}: toolstate_all vs toolstate', F, 'toolstate_all', F, 'toolstate', 'std4'),
    (f'{F}: toolstate_batch vs full', F, 'toolstate_batch', F, 'full', 'std4'),
    (f'{F}: toolstate_all vs full', F, 'toolstate_all', F, 'full', 'std4'),
    (f'{F}: toolstate_hand vs toolstate', F, 'toolstate_hand', F, 'toolstate', 'std4'),
    (f'{F}: toolstate p8 vs full', F, 'toolstate', F, 'full', 'p8'),
    (f'{F}: rag p8 vs full', F, 'rag', F, 'full', 'p8'),
    (f'{F}: toolstate long vs toolmem', F, 'toolstate', F, 'toolmem', 'long'),
    (f'{F}: rag_all long vs rag', F, 'rag_all', F, 'rag', 'long'),
    (f'{PRO}: rag long vs toolstate', PRO, 'rag', PRO, 'toolstate', 'long'),
    (f'{FL}: scratch vs full', FL, 'scratch', FL, 'full', 'std4'),
    (f'{QN}: scratch vs full', QN, 'scratch', QN, 'full', 'std4'),
    (f'{FL}: oracle_prob vs oracle', FL, 'oracle_prob', FL, 'oracle', 'std4'),
    (f'{QN}: oracle_prob vs oracle', QN, 'oracle_prob', QN, 'oracle', 'std4'),
    (f'{FL}: full high vs low', FLH, 'full', FL, 'full', 'std4'),
    (f'{FL}: oracle high vs low', FLH, 'oracle', FL, 'oracle', 'std4'),
    (f'{F25}: oracle high vs low', F25H, 'oracle', F25, 'oracle', 'std4'),
    (f'{F25H}: oracle vs full (high)', F25H, 'oracle', F25H, 'full', 'std4'),
]
for m in (F, PRO, GEMMA, FLH):
    FAMILY.append((f'{m}: toolstate_no7 vs toolstate', m, 'toolstate_no7', m, 'toolstate', 'std4'))


def main():
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    df['rep'] = df['rep'].fillna(0)
    df = df[df.rep == 0].drop_duplicates(['set', 'id', 'llm', 'cond'], keep='first')
    rows = []
    for lab, la, ca, lb, cb, st in FAMILY:
        a = df[(df.set == st) & (df.llm == la) & (df.cond == ca)].set_index('id').success
        b = df[(df.set == st) & (df.llm == lb) & (df.cond == cb)].set_index('id').success
        ids = a.index.intersection(b.index)
        if len(ids) < 20:
            print('pulada (n<20):', lab, len(ids))
            continue
        n01 = int(((~a[ids]) & b[ids]).sum())
        n10 = int((a[ids] & (~b[ids])).sum())
        p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        rows.append({'comparison': lab, 'n': len(ids), 'acc_a': a[ids].mean(), 'acc_b': b[ids].mean(),
                     'delta': a[ids].mean() - b[ids].mean(), 'p': p})
    t = pd.DataFrame(rows).sort_values('p').reset_index(drop=True)
    m = len(t)
    t['p_holm'] = [min(1.0, max((m - j) * t.p[j] for j in range(i + 1))) for i in range(m)]   # step-down
    t['sig_holm'] = t.p_holm < 0.05
    pd.set_option('display.width', 250)
    print(t.round(4).to_string())
    print(f'\n{m} comparações; {int(t.sig_holm.sum())} significativas após Holm; '
          f'{int((t.p < 0.05).sum())} com p<0,05 sem correção')
    t.to_csv(ROOT / 'resultados' / 'tabelas' / 'f8_holm.csv', index=False)


if __name__ == '__main__':
    main()
