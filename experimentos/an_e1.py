import pandas as pd
df = pd.read_json('resultados/e1_bots.jsonl', lines=True)
df['W'] = df['W'].astype(str)
order = ['random','0','1','2','4','8','16','32','None']
for opp in ['perfect','nomem']:
    d = df[df.opp==opp]
    g = d.groupby(['P','W']).agg(n=('win','size'), win=('win','mean'), trios=('trios','mean'), T=('turns','sum'),
        game_len=('n_turns_game','mean'), tt=('trio_turns','sum'),
        km=('known_mismatch','sum'), mid=('mid_decisions','sum'), mc=('missed_certain','sum'), ca=('certain_avail','sum'),
        mg=('missed_guaranteed','sum'), gturns=('guaranteed_turns','sum')).reset_index()
    g['trio_rate'] = g['tt']/g['T']; g['km_rate']=g['km']/g['mid']; g['mc_rate']=g['mc']/g['ca']; g['mg_rate']=g['mg']/g['gturns']
    g['gturn_frac'] = g['gturns']/g['T']
    g['Wo'] = g.W.map({w:i for i,w in enumerate(order)}); g=g.sort_values(['P','Wo'])
    print('=== opp', opp)
    print(g[['P','W','n','win','trios','trio_rate','game_len','km_rate','mc_rate','mg_rate','gturn_frac']].round(3).to_string(index=False))
