"""Análise da fase ICAART: exame (modelos × harness), partidas (escada de decomposição) e times."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / 'resultados' / 'tabelas'
NAMES = {
    'gemini:gemini-3.8-flash:low': 'Gemini 3.8 Flash', 'gemini:gemini-3.8-flash:high': 'Gemini 3.8 Flash (high)',
    'gemini:gemini-3.1-flash-lite:low': 'Gemini 3.1 Flash-Lite', 'gemini:gemini-3.1-flash-lite:high': 'Gemini 3.1 Flash-Lite (high)',
    'gemini:gemini-2.5-flash-lite:0': 'Gemini 2.5 Flash-Lite', 'gemini:gemini-3.1-pro-preview:low': 'Gemini 3.1 Pro',
    'claude:opus:low': 'Claude Opus 5.5', 'claude:sonnet:low': 'Claude Sonnet 5.5', 'claude:haiku:low:2048': 'Claude Haiku 4.5 (CLI)',
    'vertex:openai/gpt-oss-120b-maas:low': 'gpt-oss-120b', 'vertex:deepseek-ai/deepseek-v3.2-maas': 'DeepSeek V3.2',
    'vertex:qwen/qwen3-235b-a22b-instruct-2507-maas': 'Qwen3 235B', 'vertex:claude-haiku-4-5': 'Claude Haiku 4.5',
    'vertex:claude-sonnet-4-6': 'Claude Sonnet 4.6', 'vertex:xai/grok-4.6': 'Grok 4.6',
    'gemini:gemini-2.5-flash-lite:4096': 'Gemini 2.5 Flash-Lite (high)', 'vertex:claude-haiku-4-5:4096': 'Claude Haiku 4.5 (high)',
    'vertex:qwen/qwen3-next-80b-a3b-instruct-maas': 'Qwen3-Next 80B Instruct', 'vertex:qwen/qwen3-next-80b-a3b-thinking-maas': 'Qwen3-Next 80B Thinking', 'vertex:openai/gpt-oss-120b-maas:high': 'gpt-oss-120b (high)',
    'gemini:gemini-3.5-flash:low': 'Gemini 3.5 Flash', 'gemini:gemma-4-31b-it': 'Gemma 4 31B',
    'gemini:gemini-2.5-flash:0': 'Gemini 2.5 Flash', 'gemini:gemini-2.5-flash:4096': 'Gemini 2.5 Flash (high)',
}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def exam():
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    # repetições independentes da mesma célula (rodada com sondagem, ou --rep) entram todas: a proporção é a média
    # sobre itens × repetições; o IC de Wilson usa o número de itens distintos (conservador)
    df['run'] = df.get('rep', 0).fillna(0).astype(int) * 2 + df.get('probe').notna().astype(int)
    df = df.drop_duplicates(['set', 'id', 'llm', 'cond', 'run'], keep='first')
    df['model'] = df.llm.map(lambda x: NAMES.get(x, x))
    rows = []
    for (st, m, c), g in df.groupby(['set', 'model', 'cond']):
        n = g.id.nunique()
        k = int(round(g.success.mean() * n))
        lo, hi = wilson(k, n)
        steps = [s for ss in g.steps for s in ss]
        ro = [s for s in steps if s.get('recall_opp')]
        tc = {}
        for t in g.tool_counts.dropna() if 'tool_counts' in g else []:
            for kk, vv in (t or {}).items():
                tc[kk] = tc.get(kk, 0) + vv
        rows.append({'set': st, 'model': m, 'cond': c, 'n': n, 'runs': g.run.nunique(), 'acc': g.success.mean(), 'lo': lo, 'hi': hi,
                     'rhr': (sum(s.get('recall_hit', False) for s in ro) / len(ro)) if ro else np.nan, 'n_ro': len(ro),
                     'km': np.mean([s.get('known_mismatch', False) for s in steps if s.get('target') is not None]) if steps else np.nan,
                     'cost_item': g.cost.mean(), 'invalid': g.n_invalid.sum() / max(1, g.n_calls.sum()),
                     'tools_per_item': sum(tc.values()) / n, 'tool_mix': json.dumps(tc)})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'f6_exame.csv', index=False)
    return df, t


LADDER = ('none', 'full', 'oracle', 'oracle_prob')


def games(common=True):
    """Partidas completas. common=True: por modelo, só as sementes presentes em TODAS as condições da escada que o
    modelo tem (mesmas mãos); as demais condições usam as sementes comuns com 'full'."""
    df = pd.read_json(ROOT / 'resultados' / 'llm_games.jsonl', lines=True)
    df = df[(df.cfg == 'p4_v12x3_h7_c8') & (df.opp == 'perfect')]
    df = df.drop_duplicates(['llm', 'cond', 'seed'])
    df['model'] = df.llm.map(lambda x: NAMES.get(x, x))
    if common:
        keep = []
        for m, g in df.groupby('model'):
            lad = [c for c in LADDER if (g.cond == c).any()]
            seeds = set.intersection(*[set(g[g.cond == c].seed) for c in lad]) if lad else set()
            for c, gc in g.groupby('cond'):
                ss = seeds if c in lad else (set(gc.seed) & set(g[g.cond == 'full'].seed) if (g.cond == 'full').any() else set(gc.seed))
                keep.append(gc[gc.seed.isin(ss)])
        df = pd.concat(keep)
    rows = []
    for (m, c), g in df.groupby(['model', 'cond']):
        tt, tr = g.turns.sum(), g.trio_turns.sum()
        rr = (g.recall_hit.sum() / g.recall_opp.sum()) if g.recall_opp.sum() else np.nan
        km = g.known_mismatch.sum() / max(1, g.mid_decisions.sum())
        mg = g.missed_guaranteed.sum() / max(1, g.guaranteed_turns.sum())
        # bootstrap por partida da taxa de trios por turno
        rng = np.random.default_rng(0)
        idx = np.arange(len(g))
        bs = [g.trio_turns.values[s].sum() / max(1, g.turns.values[s].sum())
              for s in (rng.choice(idx, len(idx)) for _ in range(2000))]
        rows.append({'model': m, 'cond': c, 'games': len(g), 'seeds': f'{g.seed.min()}-{g.seed.max()}', 'win': g.win.mean(), 'tpt': tr / tt,
                     'tpt_lo': np.percentile(bs, 2.5), 'tpt_hi': np.percentile(bs, 97.5), 'rhr': rr, 'km': km,
                     'mg': mg, 'regret': g.regret_sum.sum() / g.regret_n.sum() if 'regret_sum' in g else np.nan,
                     'cost_game': g.cost.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'f6_partidas.csv', index=False)
    return t


def teams():
    p = ROOT / 'resultados' / 'e10_times_llm.jsonl'
    if not p.exists():
        return None
    df = pd.read_json(p, lines=True)
    df['model'] = df.llm.map(lambda x: NAMES.get(x, x))
    rows = []
    for (m, mode), g in df.groupby(['model', 'mode']):
        sw = [s for ss in g.swaps for s in ss if s['giver'] % 2 == 0]
        sw_pairs = {}
        for ss in g.swaps:
            for s in ss:
                if s['giver'] % 2 == 0:
                    sw_pairs.setdefault((id(ss), s['turn']), []).append(s['value'])
        null = [len(v) == 2 and v[0] == v[1] for v in sw_pairs.values()]
        seven = np.mean([s['value'] == 7 for s in sw]) if sw else np.nan
        lo, hi = wilson(int(g.win_A.sum()), len(g))
        st = sum(g.stale_trap)
        rows.append({'model': m, 'mode': mode, 'games': len(g), 'win': g.win_A.mean(), 'win_lo': lo, 'win_hi': hi,
                     'trios_A': g.trios_A.mean(), 'trios_B': g.trios_B.mean(),
                     'swap_gives_7': seven, 'swap_null': np.mean(null) if null else np.nan,
                     'swap_receiver_had': np.mean([s['receiver_had'] >= 1 for s in sw]) if sw else np.nan,
                     'swap_breaks_pair': np.mean([s['giver_count'] >= 2 for s in sw]) if sw else np.nan,
                     'stale_trap': st, 'stale_choice': sum(g.stale_choice),
                     'cost_game': g.cost.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'f6_times.csv', index=False)
    return t


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 300)
    _, t = exam()
    sel = sys.argv[1] if len(sys.argv) > 1 else 'std4'
    print(t[t.set == sel].drop(columns=['set', 'tool_mix']).round(3).to_string(index=False))
    print(games().round(3).to_string(index=False))
    tt = teams()
    if tt is not None:
        print(tt.round(3).to_string(index=False))


def tool_failures(model_spec='gemini:gemini-3.8-flash:low', cond='toolmem', set_='std4'):
    """Nos itens do exame com ferramentas: o agente buscou o número do trio garantido? Relaciona busca e acerto."""
    snaps = json.loads((ROOT / 'resultados' / ('snapshots.json' if set_ == 'std4' else f'snapshots_{set_}.json')).read_text())
    by_key = {(s['seed'], s['turn']): s for s in snaps}
    res = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    res['set'] = res['set'].fillna('std4')
    res = res[(res.llm == model_spec) & (res.cond == cond) & (res.set == set_)].drop_duplicates('id')
    ok = dict(zip(res.id, res.success))
    agent = make_agent_name(model_spec, cond)
    calls = [json.loads(l) for l in open(ROOT / 'resultados' / 'snap_calls.jsonl') if f'"agent": "{agent}"' in l]
    rows = {}
    for c in calls:
        s = by_key.get((c['seed'], c['turn']))
        if s is None:
            continue
        r = rows.setdefault(s['id'], {'id': s['id'], 'age_bin': s['age_bin'], 'n_tools': 0, 'searched_value': False,
                                      'any_tool': False, 'first_tools': None})
        tl = c.get('tools') or []
        if c['k'] == 1:
            r['first_tools'] = len(tl)
        r['n_tools'] += len(tl)
        r['any_tool'] |= bool(tl)
        for t in tl:
            head = t.split('\n=>')[0]
            if 'search_history' in head and any(f'"{v}"' in head or f' {v}"' in head or f'"{v} ' in head
                                                for v in s['guaranteed']):
                r['searched_value'] = True
            if 'read_turns' in head:
                r['searched_value'] = r['searched_value'] or False
    df = pd.DataFrame(rows.values())
    if df.empty:
        return df
    df['ok'] = df.id.map(ok)
    return df.dropna(subset=['ok'])


def make_agent_name(spec, cond):
    from trio.llm import make_llm  # noqa: F401
    p = spec.split(':')
    if p[0] == 'gemini':
        return f'{p[1]}-{p[2]}|{cond}'
    if p[0] == 'vertex':
        return p[1].split('/')[-1] + (f'-{p[2]}' if len(p) > 2 and p[2] else '') + f'|{cond}'
    return spec + '|' + cond


def mcnemar(model_a, cond_a, model_b, cond_b, set_='std4'):
    """Teste exato de McNemar nos itens comuns (pareado por item)."""
    from scipy.stats import binomtest
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    df = df[df.set == set_].drop_duplicates(['id', 'llm', 'cond'])
    a = df[(df.llm == model_a) & (df.cond == cond_a)].set_index('id').success
    b = df[(df.llm == model_b) & (df.cond == cond_b)].set_index('id').success
    ids = a.index.intersection(b.index)
    a, b = a.loc[ids], b.loc[ids]
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return len(ids), a.mean(), b.mean(), n10, n01, p



def paired_games(model, a, b, n_boot=4000):
    """Diferença pareada por semente em trios por turno (b - a), IC bootstrap."""
    df = pd.read_json(ROOT / 'resultados' / 'llm_games.jsonl', lines=True)
    df = df[(df.cfg == 'p4_v12x3_h7_c8') & (df.opp == 'perfect')].drop_duplicates(['llm', 'cond', 'seed'])
    df['model'] = df.llm.map(lambda x: NAMES.get(x, x))
    A = df[(df.model == model) & (df.cond == a)].set_index('seed')
    B = df[(df.model == model) & (df.cond == b)].set_index('seed')
    ss = sorted(set(A.index) & set(B.index))
    if not ss:
        return None
    A, B = A.loc[ss], B.loc[ss]
    rng = np.random.default_rng(1)
    def d(ix):
        return B.trio_turns.values[ix].sum() / B.turns.values[ix].sum() - A.trio_turns.values[ix].sum() / A.turns.values[ix].sum()
    est = d(np.arange(len(ss)))
    bs = [d(rng.choice(len(ss), len(ss))) for _ in range(n_boot)]
    return len(ss), est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def failure_split(model_spec, cond, set_='std4'):
    """Itens falhos: a 1ª revelação mirou um número garantido? (perceber o trio vs. executar)."""
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    g = df[(df.llm == model_spec) & (df.cond == cond) & (df.set == set_)]
    fail = g[~g.success]
    if not len(fail):
        return None
    noticed = fail.steps.map(lambda st: bool(st) and bool(st[0].get('first_in_guaranteed')))
    ok_first = g.steps.map(lambda st: bool(st) and bool(st[0].get('first_in_guaranteed')))
    # entre os que miraram certo na 1ª, quantos completaram?
    follow = g[ok_first].success.mean() if ok_first.any() else np.nan
    return {'n': len(g), 'fails': len(fail), 'fail_wrong_target': 1 - noticed.mean(),
            'first_on_guaranteed': ok_first.mean(), 'success_given_target': follow}


def age_gradient(model_spec, cond, set_='std4'):
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    g = df[(df.llm == model_spec) & (df.cond == cond) & (df.set == set_)]
    return g.groupby('age_bin').success.agg(['mean', 'size']).round(2).to_dict('index')


def first_queries(agent):
    """Primeira busca de cada item (turno do exame): fração que pede o número 7."""
    import re as _re
    snaps = {(s['seed'], s['turn']): s for s in json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())}
    first = {}
    for l in open(ROOT / 'resultados' / 'snap_calls.jsonl'):
        if f'"agent": "{agent}"' not in l:
            continue
        r = json.loads(l)
        key = (r['seed'], r['turn'])
        if key not in snaps or key in first:
            continue
        for t in r.get('tools') or []:
            m = _re.search(r'"query": "([^"]*)"', t.split('\n=>')[0])
            if m:
                first[key] = m.group(1).strip()
                break
    n_items = len({(r_seed, r_turn) for (r_seed, r_turn) in snaps})
    q7 = sum(1 for v in first.values() if v == '7')
    return {'items_with_search': len(first), 'first_is_7': q7, 'share_of_first_searches': q7 / max(1, len(first))}


def coverage():
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    df['model'] = df.llm.map(lambda x: NAMES.get(x, x))
    return df.groupby(['set', 'model', 'cond']).id.nunique().unstack('cond')
