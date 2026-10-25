import pandas as pd, json
rows = [json.loads(l) for l in open('resultados/snap_results.jsonl')]
df = pd.DataFrame(rows)
df['km'] = df.steps.apply(lambda s: any(x['known_mismatch'] for x in s))
df['first_ok'] = df.steps.apply(lambda s: s[0]['first_in_guaranteed'])
pd.set_option('display.width', 220)
order = ['0-3','4-7','8-15','16+']
t = df.pivot_table(index=['llm','cond'], columns='age_bin', values='success', aggfunc='mean')[order]
t['all'] = df.groupby(['llm','cond']).success.mean()
t['n'] = df.groupby(['llm','cond']).success.size()
print((t*100).round(0).astype(int).to_string() if False else t.round(2).to_string())
pr = df[df.probe.notna()].copy()
if len(pr):
    pr['recall'] = pr.probe.apply(lambda p: p['tp']/max(p['n_truth'],1))
    pr['prec'] = pr.probe.apply(lambda p: p['tp']/max(p['n_claimed'],1) if p['n_claimed'] else float('nan'))
    print(pr.groupby(['llm','cond','age_bin'])[['recall','prec']].mean().unstack().round(2).to_string())
