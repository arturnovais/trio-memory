"""Análise consolidada: tabelas com IC95% (bootstrap) para E1-E7. Saída em resultados/tabelas/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'resultados'
TAB = R / 'tabelas'
TAB.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)

SHORT = {
    'claude:opus:low': 'Opus 5.5', 'claude:sonnet:low': 'Sonnet 5.5', 'claude:haiku:low:2048': 'Haiku 4.5',
    'gemini:gemini-3.1-pro-preview:low': 'Gemini 3.1 Pro', 'gemini:gemini-3.8-flash:low': 'Gemini 3.8 Flash',
    'gemini:gemini-3.1-flash-lite:low': 'Gemini 3.1 Flash-Lite', 'gemini:gemini-2.5-flash-lite:0': 'Gemini 2.5 Flash-Lite',
}
MODEL_ORDER = list(SHORT.values())


def boot_ratio(num, den, n=2000):
    """IC95% de sum(num)/sum(den) reamostrando unidades (partidas ou snapshots)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, len(num), size=(n, len(num)))
    with np.errstate(invalid='ignore', divide='ignore'):
        bs = num[idx].sum(1) / den[idx].sum(1)
    return num.sum() / den.sum(), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def fmt(m, lo, hi, pct=True):
    if np.isnan(m):
        return '-'
    k = 100 if pct else 1
    return f"{m * k:.1f} [{lo * k:.1f}, {hi * k:.1f}]" if pct else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def e1():
    df = pd.read_json(R / 'e1_bots.jsonl', lines=True)
    df['W'] = df['W'].astype(str)
    d = df[df.opp == 'perfect']
    rows = []
    for (P, W), g in d.groupby(['P', 'W']):
        rows.append({'P': P, 'W': W, 'win': g.win.mean(), 'trios': g.trios.mean(),
                     'trio_rate': g.trio_turns.sum() / g.turns.sum(),
                     'km_rate': g.known_mismatch.sum() / g.mid_decisions.sum(),
                     'mg_rate': g.missed_guaranteed.sum() / max(g.guaranteed_turns.sum(), 1), 'n': len(g)})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'e1_bots.csv', index=False)
    return t


def e2(tag='main', cfg='p4_v12x3_h7_c8'):
    df = pd.read_json(R / 'llm_games.jsonl', lines=True)
    df = df[(df.tag == tag) & (df.cfg == cfg)]
    rows = []
    for (llm, cond), g in df.groupby(['llm', 'cond']):
        tr = boot_ratio(g.trio_turns, g.turns)
        km = boot_ratio(g.known_mismatch, g.mid_decisions)
        mg = boot_ratio(g.missed_guaranteed, g.guaranteed_turns)
        wn = boot_ratio(g.win, np.ones(len(g)))
        rg = boot_ratio(g.regret_sum.fillna(0), g.regret_n.fillna(0))
        rows.append({'model': SHORT.get(llm, llm), 'cond': cond, 'games': len(g), 'turns': int(g.turns.sum()),
                     'trio_rate': tr[0], 'trio_lo': tr[1], 'trio_hi': tr[2], 'win': wn[0],
                     'km': km[0], 'km_lo': km[1], 'km_hi': km[2], 'mg': mg[0], 'g_turns': int(g.guaranteed_turns.sum()),
                     'regret': rg[0], 'invalid': int(g.n_invalid.sum()), 'cost': g.cost.sum()})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / f'e2_{tag}_{cfg}.csv', index=False)
    return t


def snaps(set_name='std4'):
    rows = [json.loads(line) for line in open(R / 'snap_results.jsonl')]
    df = pd.DataFrame(rows)
    df['set'] = df['set'].fillna('std4') if 'set' in df else 'std4'
    df = df[df.set == set_name].copy()
    df['cond'] = df['cond'].replace({'ledger': 'scratch'})  # bug: 'ledger' do exame = histórico + estado escrito
    df['model'] = df.llm.map(lambda x: SHORT.get(x, x))
    out = []
    for (m, c), g in df.groupby(['model', 'cond']):
        s = boot_ratio(g.success.astype(float), np.ones(len(g)))
        rec = {'model': m, 'cond': c, 'n': len(g), 'success': s[0], 'lo': s[1], 'hi': s[2]}
        for b in ['0-3', '4-7', '8-15', '16+', '20-49', '50-99', '100-199', '200+']:
            gb = g[g.age_bin == b]
            rec[b] = gb.success.mean() if len(gb) else np.nan
        pr = g[g.probe.notna()] if 'probe' in g else g.iloc[0:0]
        if len(pr):
            tp = pr.probe.apply(lambda p: p['tp'])
            nt = pr.probe.apply(lambda p: p['n_truth'])
            nc = pr.probe.apply(lambda p: p['n_claimed'])
            rec['probe_recall'] = tp.sum() / max(nt.sum(), 1)
            rec['probe_precision'] = tp.sum() / max(nc.sum(), 1)
        out.append(rec)
    t = pd.DataFrame(out)
    t.to_csv(TAB / f'snap_{set_name}.csv', index=False)
    return t, df


def snap_bots(set_name='std4'):
    fn = R / ('snap_bots.jsonl' if set_name == 'std4' else f'snap_bots_{set_name}.jsonl')
    if not fn.exists():
        return None
    df = pd.read_json(fn, lines=True)
    df['W'] = df.W.astype(str)
    t = df.pivot_table(index='W', columns='age_bin', values='success', aggfunc='mean')
    t['all'] = df.groupby('W').success.mean()
    return t


def effective_window(success_rate, bot_table):
    """Interpola a janela W de bot com a mesma taxa de acerto global."""
    pts = [(float(w) if w != 'None' else np.inf, r) for w, r in bot_table['all'].items()]
    pts = sorted([p for p in pts if np.isfinite(p[0])])
    ws, rs = zip(*pts)
    if success_rate >= max(rs):
        return f'>{int(max(ws))}'
    return f'{np.interp(success_rate, rs, ws):.0f}'


if __name__ == '__main__':
    t1 = e1()
    print('== E1 (4 jogadores) ==')
    print(t1[t1.P == 4].round(3).to_string(index=False))
    t2 = e2()
    print('\n== E2 (on-policy, padrão) ==')
    t2['m_order'] = t2.model.map({m: i for i, m in enumerate(MODEL_ORDER)})
    t2 = t2.sort_values(['m_order', 'cond'])
    print(t2.drop(columns='m_order').round(3).to_string(index=False))
    for s in ['std4', 'q12x4', 'long', 'big30']:
        try:
            t3, _ = snaps(s)
        except Exception as e:  # noqa: BLE001
            print('sem dados', s, e)
            continue
        bt = snap_bots(s)
        if bt is not None and len(t3):
            t3['W_eff'] = t3.success.map(lambda x: effective_window(x, bt))
        print(f'\n== Exame de trio garantido: {s} ==')
        print(t3.round(3).to_string(index=False))
        if bt is not None:
            print(bt.round(2).to_string())
