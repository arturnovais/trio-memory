import pandas as pd, numpy as np, sys
df = pd.read_json('resultados/llm_games.jsonl', lines=True)
df = df[df.tag == 'main']
def agg(d):
    T = d.turns.sum()
    return pd.Series({
        'games': len(d), 'win%': 100*d.win.mean(), 'trios/game': d.trios.mean(),
        'trio%turn': 100*d.trio_turns.sum()/max(T,1),
        'KM%': 100*d.known_mismatch.sum()/max(d.mid_decisions.sum(),1),
        'MC%': 100*d.missed_certain.sum()/max(d.certain_avail.sum(),1),
        'MG%': 100*d.missed_guaranteed.sum()/max(d.guaranteed_turns.sum(),1),
        'G_turns': d.guaranteed_turns.sum(),
        'regret': d.regret_sum.sum()/max(d.regret_n.sum(),1),
        'inv': d.n_invalid.sum(), 'cost$': d.cost.sum()})
g = df.groupby(['llm','cond']).apply(agg).reset_index()
pd.set_option('display.width', 200)
print(g.round(2).to_string(index=False))
