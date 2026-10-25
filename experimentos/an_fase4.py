"""Recalcula dos dados brutos as tabelas das seções 10 e 11 do relatório (fase 4/5). Saída: resultados/tabelas/fase4_*.csv"""
import json
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / 'resultados'
d = pd.DataFrame([json.loads(l) for l in open(R / 'mem_results.jsonl')])
d['hist'] = d['hist'].fillna('full')
d = d.drop_duplicates(['id', 'llm', 'hist'], keep='last')
fam = ['word', 'capital', 'element', 'translation', 'qa', 'mixed', 'mixed_big']
x = d[d.rep.isin(fam) & ((d.n == 100) | d.rep.isin(['mixed', 'mixed_big']))]
x = x[~((x.rep == 'mixed') & (x.n != 400))]
t = (x.pivot_table(index=['llm', 'hist', 'type'], columns='rep', values='ok', aggfunc='mean') * 100).round(0)
t.to_csv(R / 'tabelas' / 'fase4_familias.csv')
print(t.to_string())
s = d[d.rep.astype(str).str.contains('swap')]
t2 = (s.pivot_table(index=['llm', 'hist', 'type'], columns=['rep', 'moved'], values='ok', aggfunc='mean') * 100).round(0)
t2.to_csv(R / 'tabelas' / 'fase5_trocas.csv')
print(t2.to_string())
