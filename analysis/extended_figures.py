"""The three figures of the extended results, saved next to their source."""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

from trio.models import STRONG, WEAKER
from trio.paths import DOCS_SOURCE

from .common import cell, percent
from .figures import (
    FONT,
    HARNESS_AGENTS,
    LITE_HIGH,
    MIN_ITEMS,
    by_history_score,
    cell_label,
    color_map,
    error_bar,
    harness_scores,
    hide_frame,
    runs_on_subset,
    save,
)
from .holm_family import tests_against_history

SMALL_FONT = {'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
              'ytick.labelsize': 7}

MEMORY_MARKS = {'none': ('none', 's', '#5f5f5f', -0.27), 'full': ('history', 'o', '#1f77b4', -0.09),
                'oracle': ('oracle', 'D', '#d62728', 0.09), 'oracle_num': ('oracle-num', '^', '#2ca02c', 0.27)}
MAIN_MARKS = {'full': ('history', 'o', '#1f77b4'), 'oracle': ('oracle (whole state)', 'D', '#2ca02c'),
              'toolstate': ('lookup tool', 's', '#ff7f0e'), 'rag': ('hand key', 'v', '#9467bd')}

ROWS = {'full': 'history', 'scratch': 'scratch', 'notes': 'notes', 'oracle': 'oracle', 'window': 'last 8 turns',
        'rag': 'hand key', 'rag_all': 'hand key, uncapped', 'rag_opp': 'opportunity key',
        'toolmem': 'retrieval tools', 'toolstate': 'lookup tool'}
ROW_GROUPS = [(-0.5, 1.5, 'full log'), (1.5, 2.5, 'consol.'), (2.5, 3.5, 'perfect'), (3.5, 9.5, 'selected part')]


def draw_models() -> None:
    agents = by_history_score([*STRONG, *WEAKER])
    fig, ax = plt.subplots(figsize=(3.0, 2.18))
    fig.subplots_adjust(left=0.42, right=0.99, top=0.995, bottom=0.196)
    for condition, (label, marker, color, offset) in MEMORY_MARKS.items():
        cells = {row: cell(agent, condition) for row, agent in enumerate(agents)}
        points = {row: error_bar(success) for row, success in cells.items() if len(success) >= MIN_ITEMS}
        scores = [score for score, _ in points.values()]
        intervals = np.hstack([interval for _, interval in points.values()])
        ax.errorbar(scores, [row + offset for row in points], xerr=intervals, fmt=marker,
                    ms=2.6 if marker == 'D' else 3.0, color=color, elinewidth=0.8, capsize=0, label=label)
    ax.set_yticks(range(len(agents)))
    ax.set_yticklabels([agent + ('$^\\dagger$' if runs_on_subset(agent) else '') for agent in agents])
    ax.axvline(90, color='0.4', lw=0.6, ls='--')
    ax.set_xlabel('guaranteed trios completed in the exam (%)', labelpad=1.5, fontsize=7.0, x=0.42)
    ax.tick_params(axis='y', labelsize=7.0, length=0)
    ax.tick_params(axis='x', labelsize=7.0)
    ax.set_xlim(-3, 103)
    ax.grid(axis='x', lw=0.3, alpha=0.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.36, -0.15), ncol=4, frameon=False, handletextpad=0.1,
              columnspacing=0.5, fontsize=6.8)
    save(fig, DOCS_SOURCE / 'models.pdf')


def draw_harness() -> None:
    scores = harness_scores(list(ROWS))[0].T
    lost = np.clip(scores[[0]] - scores, 0, None)
    tests = tests_against_history()
    n_rows, n_columns = scores.shape

    fig, ax = plt.subplots(figsize=(3.25, 2.95))
    fig.subplots_adjust(left=0.29, right=0.905, top=0.585, bottom=0.10)
    ax.imshow(np.ma.masked_invalid(lost), cmap=color_map('#ececec'), vmin=-6, vmax=70, aspect='auto',
              interpolation='none')
    for row, column in zip(*np.nonzero(~np.isnan(scores))):
        label = cell_label(scores[row, column], tests.get((HARNESS_AGENTS[column], list(ROWS)[row])))
        ax.text(column, row, label, ha='center', va='center', fontsize={2: 7.9, 3: 7.2}.get(len(label), 7.0),
                color='white' if lost[row, column] > 30 else 'black', fontweight='bold' if row == 0 else 'normal')
    for column in range(n_columns - 1):
        ax.axvline(column + 0.5, color='white', lw=1.2)
    for row in range(n_rows - 1):
        ax.axhline(row + 0.5, color='white', lw=0.9)
    ax.axvline(len(STRONG) - 0.5, color='0.15', lw=1.1)
    _draw_row_groups(ax, n_rows, n_columns - 0.5)

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(ROWS.values(), fontsize=7.8)
    ax.xaxis.tick_top()
    ax.set_xticks(range(n_columns))
    ax.set_xticklabels(map(_agent_label, HARNESS_AGENTS), rotation=90, ha='center', va='bottom', fontsize=7.2)
    ax.tick_params(length=0, pad=1.5)
    n_weaker = n_columns - len(STRONG)
    for center, label in (((len(STRONG) - 1) / 2, 'strong agents'),
                          (len(STRONG) + (n_weaker - 1) / 2, 'weaker (‡: high effort)')):
        ax.text(center, n_rows + 0.05, label, ha='center', va='top', fontsize=6.8, fontweight='bold')
    hide_frame(ax)
    save(fig, DOCS_SOURCE / 'harness.pdf')


def _agent_label(agent: str) -> str:
    if len(cell(agent, 'full')) < 100:
        return agent + '$^\\dagger$'
    return agent + ('$^\\ddagger$' if agent == LITE_HIGH else '')


def _draw_row_groups(ax: plt.Axes, n_rows: int, right: float) -> None:
    for top, bottom, label in ROW_GROUPS:
        if bottom < n_rows - 0.5:
            ax.axhline(bottom, color='0.15', lw=0.8)
        ax.plot([right + 0.12, right + 0.25, right + 0.25, right + 0.12],
                [top + 0.12, top + 0.12, bottom - 0.12, bottom - 0.12], color='0.25', lw=0.6, clip_on=False)
        ax.text(right + 0.45, (top + bottom) / 2, label, ha='left', va='center',
                rotation=90 if bottom - top > 1.5 else 0, fontsize=5.9 if len(label) > 10 else 6.4, clip_on=False)


def draw_strong() -> None:
    fig, ax = plt.subplots(figsize=(3.25, 1.62))
    fig.subplots_adjust(left=0.30, right=0.98, top=0.98, bottom=0.32)
    for row, agent in enumerate(reversed(STRONG)):
        scores = {condition: percent(cell(agent, condition)) for condition in MAIN_MARKS}
        for condition, (label, marker, color) in MAIN_MARKS.items():
            ax.plot(scores[condition], row, marker, color=color, ms=3.0 if marker == 'D' else 3.6,
                    label=label if row == 0 else None, zorder=3)
        ax.plot([min(scores.values()), max(scores.values())], [row, row], color='0.8', lw=0.8, zorder=1)
    ax.set_yticks(range(len(STRONG)))
    ax.set_yticklabels(reversed(STRONG), fontsize=6.8)
    ax.set_xlim(40, 102)
    ax.set_xlabel('guaranteed trios completed in the exam (%)', fontsize=6.8, labelpad=1)
    ax.tick_params(axis='both', labelsize=6.8, length=0)
    ax.grid(axis='x', lw=0.3, alpha=0.5)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.30, -0.20), ncol=4, frameon=False, fontsize=6.4,
              handletextpad=0.1, columnspacing=0.6)
    save(fig, DOCS_SOURCE / 'strong.pdf')


def main() -> None:
    with plt.rc_context({**FONT, **SMALL_FONT}):
        draw_models()
        draw_harness()
        draw_strong()


if __name__ == '__main__':
    main()
