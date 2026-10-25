"""Figuras do artigo ICAART (PDF vetorial em paper/figs)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experimentos'))
from an_fase6 import exam, games  # noqa: E402

FIG = ROOT / 'paper' / 'figs'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42})
COL = {'none': '#5f5f5f', 'full': '#1f77b4', 'oracle': '#d62728', 'oracle_num': '#2ca02c'}
MK = {'none': 's', 'full': 'o', 'oracle': 'D', 'oracle_num': '^'}
LAB = {'none': 'none', 'full': 'history', 'oracle': 'oracle', 'oracle_num': 'oracle-num'}


def exam_first():
    """Tabela do exame só com a 1ª rodada de cada célula (rep 0), como as tabelas e o texto do artigo."""
    from an_fase6 import NAMES, wilson
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    df['rep'] = df.get('rep', 0).fillna(0).astype(int)
    df = df[df.rep == 0].drop_duplicates(['set', 'id', 'llm', 'cond'], keep='first')
    df['model'] = df.llm.map(lambda x: NAMES.get(x, x))
    rows = []
    for (st, m, c), g in df.groupby(['set', 'model', 'cond']):
        n = len(g); k = int(g.success.sum()); lo, hi = wilson(k, n)
        rows.append({'set': st, 'model': m, 'cond': c, 'n': n, 'runs': 1, 'acc': k / n, 'lo': lo, 'hi': hi})
    return pd.DataFrame(rows)


def fig_models(t):
    s = t[(t.set == 'std4') & t.cond.isin(COL) & (t.n >= 30)]   # células incompletas (ex.: Grok sem memória, 9 itens) ficam de fora
    CANON = ['Gemini 3.8 Flash', 'Gemini 3.1 Pro', 'Grok 4.6', 'Gemma 4 31B', 'Claude Opus 5.5', 'Gemini 3.5 Flash', 'Claude Sonnet 5.5']
    h = s[s.cond == 'full'].copy(); h['tie'] = h.model.map(lambda m: -CANON.index(m) if m in CANON else 0)
    order = h.sort_values(['acc', 'tie']).model.tolist()   # empates na ordem das Figs. 3-4
    order = [m for m in order if (s.model == m).sum() >= 2 and '(high)' not in m and 'CLI' not in m]
    SHORT = {'Qwen3-Next 80B Thinking': 'Qwen3-Next Thinking', 'Qwen3-Next 80B Instruct': 'Qwen3-Next Instruct', 'Qwen3 235B': 'Qwen3-235B'}
    fig, ax = plt.subplots(figsize=(3.0, 2.18))
    fig.subplots_adjust(left=0.42, right=0.99, top=0.995, bottom=0.196)
    off = {'none': -0.27, 'full': -0.09, 'oracle': 0.09, 'oracle_num': 0.27}
    for c in COL:
        d = s[s.cond == c].set_index('model')
        ys, xs, lo, hi = [], [], [], []
        for i, m in enumerate(order):
            if m in d.index and d.loc[m].n >= 8:
                r = d.loc[m]
                ys.append(i + off[c]); xs.append(100 * r.acc); lo.append(max(0, 100 * (r.acc - r.lo))); hi.append(max(0, 100 * (r.hi - r.acc)))
        ax.errorbar(xs, ys, xerr=[lo, hi], fmt=MK[c], ms=3.0 if c != 'oracle' else 2.6, color=COL[c], elinewidth=0.8, capsize=0, label=LAB[c])
    ax.set_yticks(range(len(order)))
    n48 = {m for m in order if (s[(s.model == m) & (s.cond == 'full')].n <= 60).any()}
    ax.set_yticklabels([SHORT.get(m, m) + ('$^\\dagger$' if m in n48 else '') for m in order])
    ax.axvline(90, color='0.4', lw=0.6, ls='--')
    ax.set_xlabel('guaranteed trios completed in the exam (%)', labelpad=1.5, fontsize=7.0, x=0.42)
    ax.tick_params(axis='y', labelsize=7.0, length=0)
    ax.tick_params(axis='x', labelsize=7.0)
    ax.set_xlim(-3, 103)
    ax.grid(axis='x', lw=0.3, alpha=0.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.36, -0.15), ncol=4, frameon=False, handletextpad=0.1, columnspacing=0.5, fontsize=6.8)
    fig.savefig(FIG / 'models.pdf')


HARN = [('window', 'window'), ('rag', 'hand key'), ('rag_all', 'hand, uncapped'),
        ('rag_opp', 'opp. key'), ('rag_opp_hand', 'opp.+hand'), ('toolmem', 'retrieval tools'), ('toolstate', 'lookup tool'), ('full', 'history'),
        ('scratch', 'scratch'), ('notes', 'notes'), ('ledger_inc', 'ledger'), ('mem0', 'mem0'),
        ('oracle', 'oracle')]
GROUPS = [(-0.5, 6.5, 'selected past'), (6.5, 8.5, 'full log'), (8.5, 11.5, 'consol.'), (11.5, 13.5, 'oracle')]


def fig_harness(t, set_='std4', models=None, fn='harness.pdf', h=2.95):
    """Fig. 3 (fase 8): condições nas linhas, agrupadas como na Tabela 2; agentes nas colunas, fortes | fracos.
    Número = % de trios garantidos; cor = pontos perdidos em relação ao histórico do mesmo agente."""
    s = t[t.set == set_]
    models = models or ['Gemini 3.8 Flash', 'Gemini 3.1 Pro', 'Grok 4.6', 'Gemma 4 31B', 'Claude Opus 5.5', 'Gemini 3.5 Flash', 'Claude Sonnet 5.5',
              'Gemini 3.1 Flash-Lite (high)', 'Claude Sonnet 4.6', 'Gemini 3.1 Flash-Lite', 'Claude Haiku 4.5']
    models = [m for m in models if (s.model == m).any()]
    n_strong = sum(1 for m in models if m not in ('Gemini 3.1 Flash-Lite (high)', 'Claude Sonnet 4.6', 'Gemini 3.1 Flash-Lite', 'Claude Haiku 4.5'))
    XLAB = {}   # nomes completos, como na Fig. 2
    H = [('full', 'history'), ('scratch', 'scratch'), ('notes', 'notes'), ('oracle', 'oracle'),   # ledger, Mem0 e opp.+hand (uma célula cada) ficam no texto
         ('window', 'last 8 turns'), ('rag', 'hand key'), ('rag_all', 'hand key, uncapped'), ('rag_opp', 'opportunity key'),
         ('toolmem', 'retrieval tools'), ('toolstate', 'lookup tool')]
    G = [(-0.5, 1.5, 'full log'), (1.5, 2.5, 'consol.'), (2.5, 3.5, 'perfect'), (3.5, 9.5, 'selected part')]
    M = np.full((len(H), len(models)), np.nan)
    for j, m in enumerate(models):
        for i, (c, _) in enumerate(H):
            r = s[(s.model == m) & (s.cond == c)]
            if len(r) and r.n.iloc[0] >= 30:
                M[i, j] = 100 * r.acc.iloc[0]
    base = M[0].copy()
    if 'Gemini 3.1 Flash-Lite (high)' in models:      # células de 48 itens: mostrar e sombrear o histórico nos mesmos 48 itens
        jf = models.index('Gemini 3.1 Flash-Lite (high)'); base[jf] = 87.5; M[0, jf] = 87.5; M[[h_[0] for h_ in H].index('oracle'), jf] = 97.9   # oráculo nos mesmos 48 itens
    D = np.clip(base[None, :] - M, 0, None)          # pontos perdidos vs histórico
    HOLM = {('Gemini 3.8 Flash', c) for c in ('window', 'rag', 'toolmem', 'toolstate')} | {('Claude Opus 5.5', 'rag'), ('Claude Opus 5.5', 'toolstate'),
            ('Gemini 3.1 Pro', 'rag'), ('Gemini 3.5 Flash', 'rag'), ('Gemma 4 31B', 'rag'), ('Gemma 4 31B', 'toolstate'), ('Claude Sonnet 5.5', 'rag'),
            ('Claude Sonnet 5.5', 'toolstate'), ('Grok 4.6', 'rag'), ('Gemini 3.1 Flash-Lite', 'toolmem'), ('Gemini 3.1 Flash-Lite (high)', 'toolmem'),
            ('Gemini 3.1 Flash-Lite (high)', 'rag'), ('Claude Haiku 4.5', 'toolmem')}   # an_holm.py: perdas vs histórico significativas após Holm
    NS = {('Gemini 3.1 Pro', 'toolstate'), ('Gemini 3.5 Flash', 'toolstate'), ('Claude Sonnet 4.6', 'toolmem'), ('Gemini 3.1 Flash-Lite (high)', 'toolstate'),
          ('Gemini 3.1 Pro', 'toolmem'), ('Gemini 3.1 Flash-Lite', 'scratch'), ('Gemini 3.1 Pro', 'rag_opp'), ('Grok 4.6', 'toolmem'),
          ('Gemini 3.1 Flash-Lite (high)', 'rag_opp'), ('Grok 4.6', 'rag_opp'), ('Gemini 3.8 Flash', 'rag_opp'), ('Grok 4.6', 'toolstate'),
          ('Gemma 4 31B', 'rag_opp')}   # an_holm.py: testadas contra o histórico, não significativas
    fig, ax = plt.subplots(figsize=(3.25, h))
    fig.subplots_adjust(left=0.29, right=0.905, top=0.585, bottom=0.10)
    cmap = matplotlib.colormaps['OrRd'].copy(); cmap.set_bad('#ececec')
    ax.imshow(np.ma.masked_invalid(np.where(np.isnan(M), np.nan, D)), cmap=cmap, vmin=-6, vmax=70, aspect='auto', interpolation='none')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue   # não rodado: célula cinza vazia
            lab = str(int(np.floor(v + 0.5 + 1e-6))) + ('*' if (models[j], H[i][0]) in HOLM else '°' if (models[j], H[i][0]) in NS else '')
            ax.text(j, i, lab, ha='center', va='center', fontsize=(7.0 if len(lab) >= 4 else 7.2 if len(lab) == 3 else 7.9),
                    color='white' if D[i, j] > 30 else 'black', fontweight='bold' if i == 0 else 'normal')
    for j in range(M.shape[1] - 1):
        ax.axvline(j + 0.5, color='white', lw=1.2)
    for i in range(M.shape[0] - 1):
        ax.axhline(i + 0.5, color='white', lw=0.9)
    ax.axvline(n_strong - 0.5, color='0.15', lw=1.1)
    xr = M.shape[1] - 0.5
    for y0, y1, lab in G:
        ax.axhline(y1, color='0.15', lw=0.8) if y1 < M.shape[0] - 0.5 else None
        ax.plot([xr + 0.12, xr + 0.25, xr + 0.25, xr + 0.12], [y0 + 0.12, y0 + 0.12, y1 - 0.12, y1 - 0.12], color='0.25', lw=0.6, clip_on=False)
        ax.text(xr + 0.45, (y0 + y1) / 2, lab, ha='left', va='center', rotation=90 if y1 - y0 > 1.5 else 0, fontsize=5.9 if len(lab) > 10 else 6.4, clip_on=False)
    ax.set_yticks(range(len(H)))
    ax.set_yticklabels([h_[1] for h_ in H], fontsize=7.8)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(models)))
    n48 = {m for m in models if ((s.model == m) & (s.cond == 'full')).any() and s[(s.model == m) & (s.cond == 'full')].n.iloc[0] < 100}
    ax.set_xticklabels([XLAB.get(m, m) + ('$^\\dagger$' if m in n48 else '$^\\ddagger$' if m == 'Gemini 3.1 Flash-Lite (high)' else '') for m in models], rotation=90, ha='center', va='bottom', fontsize=7.2)
    ax.tick_params(length=0, pad=1.5)
    ax.text((n_strong - 1) / 2, M.shape[0] - 0.5 + 0.55, 'strong agents', ha='center', va='top', fontsize=6.8, fontweight='bold')
    ax.text(n_strong + (M.shape[1] - n_strong - 1) / 2, M.shape[0] - 0.5 + 0.55, 'weaker (‡: repaired)', ha='center', va='top', fontsize=6.8, fontweight='bold')
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(FIG / fn)   # sem barra de cores: a legenda da figura explica o sombreado


def fig_strong(t, fn='strong.pdf'):
    """Figura-resumo (fase 9): os oito agentes fortes com o histórico, o oráculo, a ferramenta de consulta e a chave de mão."""
    s = t[t.set == 'std4']
    ag = ['Gemini 3.8 Flash', 'Gemini 3.1 Pro', 'Grok 4.6', 'Gemma 4 31B', 'Claude Opus 5.5', 'Gemini 3.5 Flash', 'Claude Sonnet 5.5',
          ]
    LAB = {}
    C = [('full', 'history', 'o', '#1f77b4'), ('oracle', 'oracle (whole state)', 'D', '#2ca02c'),
         ('toolstate', 'lookup tool', 's', '#ff7f0e'), ('rag', 'hand key', 'v', '#9467bd')]
    fig, ax = plt.subplots(figsize=(3.25, 1.62))
    fig.subplots_adjust(left=0.30, right=0.98, top=0.98, bottom=0.32)
    for i, m in enumerate(ag[::-1]):
        vals = []
        for c, lab, mk, col in C:
            r = s[(s.model == m) & (s.cond == c)]
            if len(r):
                v = 100 * r.acc.iloc[0]; vals.append(v)
                ax.plot(v, i, mk, color=col, ms=3.6 if mk != 'D' else 3.0, label=lab if i == 0 else None, zorder=3)
        if vals:
            ax.plot([min(vals), max(vals)], [i, i], color='0.8', lw=0.8, zorder=1)
    ax.set_yticks(range(len(ag)))
    ax.set_yticklabels([LAB.get(m, m) for m in ag[::-1]], fontsize=6.8)
    ax.set_xlim(40, 102); ax.set_xlabel('guaranteed trios completed in the exam (%)', fontsize=6.8, labelpad=1)
    ax.tick_params(axis='both', labelsize=6.8, length=0); ax.grid(axis='x', lw=0.3, alpha=0.5)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.30, -0.20), ncol=4, frameon=False, fontsize=6.4, handletextpad=0.1, columnspacing=0.6)
    fig.savefig(FIG / fn)


def fig_ladder(g):
    conds = [('none', 'no memory'), ('full', 'full history'), ('oracle', 'perfect memory'), ('oracle_prob', '+ probabilities')]
    models = ['Gemini 3.8 Flash', 'gpt-oss-120b', 'DeepSeek V3.2', 'Gemini 3.1 Flash-Lite']
    models = [m for m in models if (g.model == m).any()]
    fig, ax = plt.subplots(figsize=(3.35, 2.0))
    w = 0.2
    cols = ['#9e9e9e', '#1f77b4', '#d62728', '#9467bd']
    for j, (c, lab) in enumerate(conds):
        xs, ys, lo, hi = [], [], [], []
        for i, m in enumerate(models):
            r = g[(g.model == m) & (g.cond == c)]
            if len(r):
                r = r.iloc[0]
                xs.append(i + (j - 1.5) * w); ys.append(100 * r.tpt)
                lo.append(100 * (r.tpt - r.tpt_lo)); hi.append(100 * (r.tpt_hi - r.tpt))
        ax.bar(xs, ys, w, color=cols[j], label=lab, yerr=[lo, hi], error_kw={'elinewidth': 0.6})
        for xx, yy in zip(xs, ys):
            if yy < 0.5:
                ax.text(xx, 0.8, '0', ha='center', va='bottom', fontsize=6)
    ax.axhline(43.6, color='k', ls='--', lw=0.8)
    ax.axhline(11.3, color='k', ls=':', lw=0.8)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.replace('Gemini ', 'Gemini\n').replace('DeepSeek ', 'DeepSeek\n').replace('gpt-oss-120b', 'gpt-oss\n120b') for m in models])
    ax.set_ylabel('trios per turn (%)')
    ax.set_ylim(0, 68)
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.2), frameon=False, handlelength=1, columnspacing=0.6)
    fig.savefig(FIG / 'ladder.pdf', bbox_inches='tight')




def fig_age():
    """Perfil por idade do fato mais antigo: (a) harnesses do 3.8 Flash; (b) 3.1 Flash-Lite por esforço."""
    df = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    df['set'] = df['set'].fillna('std4')
    df = df[df.set == 'std4']
    bins = ['0-3', '4-7', '8-15', '16+']
    F, L = 'gemini:gemini-3.8-flash:low', 'gemini:gemini-3.1-flash-lite:'
    panels = [('(a) Gemini 3.8 Flash', [(F, 'full', 'full history', '#1f77b4', '-', 'o'),
                                        (F, 'toolmem', 'retrieval tools', '#d62728', '-', 's'),
                                        (F, 'toolstate', 'lookup of perfect state', '#8c564b', '--', 'x'),
                                        (F, 'rag', 'auto-retrieval', '#ff7f0e', '-', '^'),
                                        (F, 'window', 'last 8 turns', '#9467bd', '-', 'v')]),
              ('(b) Gemini 3.1 Flash-Lite', [(L + 'low', 'full', 'full, low effort', '#555555', '-', 'o'),
                                             (L + 'low', 'oracle', 'perfect memory, low', '#d62728', '--', 's'),
                                             (L + 'high', 'full', 'full, high effort', '#2ca02c', '-', 'D')])]
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.75), sharey=True)
    for ax, (title, lines) in zip(axs, panels):
        for spec, c, lab, col, ls, mk in lines:
            g = df[(df.llm == spec) & (df.cond == c)]
            if not len(g):
                continue
            ys = [100 * g[g.age_bin == b].success.mean() for b in bins]
            ax.plot(range(4), ys, ls=ls, marker=mk, ms=3, color=col, lw=1.0, label=lab)
        ax.set_title(title, fontsize=7)
        ax.set_xticks(range(4))
        ax.set_xticklabels(bins, fontsize=6.5)
        ax.set_xlabel('age of oldest needed fact (turns)', fontsize=6.5)
        ax.set_ylim(0, 105)
        ax.grid(axis='y', lw=0.3, alpha=0.5)
        ax.legend(loc='lower left', ncol=1, frameon=False, fontsize=5.0, handlelength=1.5, labelspacing=0.2, borderaxespad=0.2)
    axs[0].set_ylabel('guaranteed trios (%)')
    fig.savefig(FIG / 'age.pdf', bbox_inches='tight')


if __name__ == '__main__':
    t = exam_first()
    fig_models(t)
    fig_harness(t)
    fig_strong(t)
    fig_ladder(games())
    fig_age()
    print('ok')
