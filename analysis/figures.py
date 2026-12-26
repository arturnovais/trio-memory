"""The two figures of the paper with results: scores by agent, and by agent and condition."""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from trio.models import STRONG, WEAKER
from trio.paths import FIGURES

from .common import cell, percent, wilson
from .holm_family import tests_against_history

FONT = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
        'pdf.fonttype': 42}
MIN_ITEMS = 30
SUBSET_LIMIT = 60   # cells with fewer items are marked as run on a subset

LITE_HIGH = 'Gemini 3.1 Flash-Lite (high)'
HARNESS_AGENTS = [*STRONG, LITE_HIGH, 'Claude Sonnet 4.6', 'Gemini 3.1 Flash-Lite', 'Claude Haiku 4.5']

MEMORY_MARKS = {'none': ('no memory', 's', '#5f5f5f', 3.6), 'full': ('history', 'o', '#1f77b4', 3.6),
                'oracle': ('oracle (perfect memory)', 'D', '#d62728', 3.1)}

COLUMNS = [('full', 'history'), ('scratch', 'scratch'), ('notes', 'notes'), ('oracle', 'oracle'), ('rag', 'hand key'),
           ('rag_all', 'uncapped\nkey'), ('window', 'last 8\nturns'), ('rag_opp', 'opport.\nkey'),
           ('toolmem', 'retrieval\ntools'), ('toolstate', 'lookup\ntool')]
COLUMN_GROUPS = [(0, 1, 'full log'), (2, 2, 'own state'), (3, 3, 'perfect'), (4, 7, 'selected by the harness'),
                 (8, 9, 'selected by the agent')]


def by_history_score(agents: list[str]) -> list[str]:
    """Agents from the lowest score with the history to the highest; ties keep the order of the paper."""
    return sorted(agents, key=lambda agent: (percent(cell(agent, 'full')), -agents.index(agent)))


def error_bar(success: pd.Series) -> tuple[float, list[list[float]]]:
    score = percent(success)
    low, high = wilson(int(success.sum()), len(success))
    return score, [[max(0, score - low)], [max(0, high - score)]]


def runs_on_subset(agent: str) -> bool:
    return len(cell(agent, 'full')) <= SUBSET_LIMIT


def draw_models() -> None:
    agents = by_history_score([*STRONG, *WEAKER])
    fig, ax = plt.subplots(figsize=(2.95, 2.62))
    fig.subplots_adjust(left=0.425, right=0.985, top=0.995, bottom=0.193)
    for (condition, (_, marker, color, size)), offset in zip(MEMORY_MARKS.items(), (-0.27, 0.0, 0.27)):
        for row, agent in enumerate(agents):
            success = cell(agent, condition)
            if len(success) < MIN_ITEMS:
                continue
            score, interval = error_bar(success)
            ax.errorbar([score], [row + offset], xerr=interval, fmt=marker, ms=size, color=color, elinewidth=0.9,
                        capsize=0)
    ax.set_yticks(range(len(agents)))
    ax.set_yticklabels([agent + ('†' if runs_on_subset(agent) else '') for agent in agents], fontsize=7.8)
    border = len(agents) - len(STRONG) - 0.5
    ax.axhline(border, color='0.4', lw=0.7, ls='--')
    ax.text(2, border + 0.08, 'strong agents', fontsize=7.2, color='0.3', va='bottom')
    ax.text(100, agents.index('Gemini 3.1 Flash-Lite'), 'weaker agents', fontsize=7.2, color='0.3', va='center',
            ha='right')
    ax.set_xlabel('guaranteed trios completed (%)', labelpad=1.5, fontsize=8, x=0.45)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=7.8)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.6, len(agents) - 0.4)
    ax.grid(axis='x', lw=0.3, alpha=0.5)
    handles = [plt.Line2D([], [], marker=marker, color=color, ls='none', ms=3.6)
               for _, marker, color, _ in MEMORY_MARKS.values()]
    fig.legend(handles, [label for label, *_ in MEMORY_MARKS.values()], loc='lower center', ncol=3, frameon=False,
               handletextpad=0.1, columnspacing=0.8, fontsize=7.6, bbox_to_anchor=(0.5, -0.012))
    save(fig, FIGURES / 'models.pdf')


def harness_scores(conditions: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Scores (%) and numbers of items, agents by conditions; nan where a cell was not run.

    Gemini 3.1 Flash-Lite at the high setting has the selected conditions on 48 items only, so all its cells are
    shown on those items.
    """
    subset = cell(LITE_HIGH, 'rag').index
    scores = np.full((len(HARNESS_AGENTS), len(conditions)), np.nan)
    items = np.zeros(scores.shape, int)
    for row, agent in enumerate(HARNESS_AGENTS):
        for column, condition in enumerate(conditions):
            success = cell(agent, condition)
            if agent == LITE_HIGH:
                success = success[success.index.isin(subset)]
            if len(success) >= MIN_ITEMS:
                scores[row, column] = percent(success)
                items[row, column] = len(success)
    return scores, items


def cell_label(score: float, significant: bool | None) -> str:
    """The rounded score, with * for a loss that is significant after Holm and ° for a test that is not."""
    mark = {True: '*', False: '°', None: ''}[significant]
    return f'{int(score + 0.5 + 1e-6)}{mark}'


def color_map(missing: str) -> matplotlib.colors.Colormap:
    colors = matplotlib.colormaps['OrRd'].copy()
    colors.set_bad(missing)
    return colors


def draw_harness() -> None:
    conditions = [condition for condition, _ in COLUMNS]
    scores, items = harness_scores(conditions)
    lost = np.clip(scores[:, [0]] - scores, 0, None)
    tests = tests_against_history()
    n_rows, n_columns = scores.shape

    fig, ax = plt.subplots(figsize=(6.3, 2.62))
    fig.subplots_adjust(left=0.235, right=0.995, top=0.775, bottom=0.01)
    ax.pcolormesh(np.arange(n_columns + 1) - 0.5, np.arange(n_rows + 1) - 0.5, np.ma.masked_invalid(lost),
                  cmap=color_map('#f0f0f0'), vmin=-6, vmax=70, edgecolors='white', linewidth=1.2)
    for row, column in zip(*np.nonzero(~np.isnan(scores))):
        label = cell_label(scores[row, column], tests.get((HARNESS_AGENTS[row], conditions[column])))
        ax.text(column, row, label, ha='center', va='center', fontsize=8.6,
                color='white' if lost[row, column] > 45 else 'black',
                fontweight='bold' if column == 0 else 'normal',
                fontstyle='italic' if items[row, column] < SUBSET_LIMIT else 'normal')
    ax.axhline(len(STRONG) - 0.5, color='0.15', lw=1.1)
    for first, last, label in COLUMN_GROUPS:
        ax.plot([first - 0.42, last + 0.42], [-2.2, -2.2], color='0.3', lw=0.7, clip_on=False)
        ax.text((first + last) / 2, -2.32, label, ha='center', va='bottom', fontsize=8.2, clip_on=False)
    ax.set_xticks(range(n_columns))
    ax.xaxis.tick_top()
    ax.set_xticklabels([label for _, label in COLUMNS], fontsize=7.9, linespacing=1.05)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([agent.replace(' (high)', ', high') for agent in HARNESS_AGENTS], fontsize=8.4)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xlim(-0.5, n_columns - 0.5)
    ax.tick_params(length=0, pad=2)
    hide_frame(ax)
    save(fig, FIGURES / 'harness.pdf')


def hide_frame(ax: Axes) -> None:
    for side in ax.spines.values():
        side.set_visible(False)


def save(fig: plt.Figure, path) -> None:
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, metadata={'CreationDate': None})
    plt.close(fig)
    print(path.relative_to(path.parents[2]))


def main() -> None:
    with plt.rc_context({**FONT, 'mathtext.fontset': 'stix'}):
        draw_models()
        draw_harness()


if __name__ == '__main__':
    main()
