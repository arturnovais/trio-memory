"""Scripted agents by the number of reveals they remember: complete games and the exam."""

from __future__ import annotations

import pandas as pd

from trio.paths import SCRIPTED_EXAM, SCRIPTED_GAMES

from .common import save_table

WINDOWS = ['random', '0', '1', '2', '4', '8', '16', '32', 'None']
WINDOW_NAMES = {'random': 'random reveals', '0': 'this turn only', 'None': 'perfect memory'}


def scripted_games() -> pd.DataFrame:
    games = pd.read_json(SCRIPTED_GAMES, lines=True, dtype={'W': str})
    groups = games.groupby(['opp', 'P', 'W'])
    total = groups.sum(numeric_only=True)
    table = pd.DataFrame({
        'games': groups.size(), 'win': 100 * groups.win.mean(), 'trios': groups.trios.mean(),
        'trios per turn': 100 * total.trio_turns / total.turns, 'turns in game': groups.n_turns_game.mean(),
        'known mismatches': 100 * total.known_mismatch / total.mid_decisions,
        'missed guaranteed trios': 100 * total.missed_guaranteed / total.guaranteed_turns,
        'turns with a guaranteed trio': 100 * total.guaranteed_turns / total.turns,
    }).reset_index()
    table['opp'] = table.opp.map({'perfect': 'perfect memory', 'nomem': 'no memory'})
    return _name_windows(table.rename(columns={'opp': 'opponents', 'P': 'players', 'W': 'window'}))


def scripted_exam() -> pd.DataFrame:
    exam = pd.read_json(SCRIPTED_EXAM, lines=True, dtype={'policy': str})
    table = exam.groupby(['set', 'policy'])[['success', 'guaranteed_trio']].mean().mul(100).reset_index()
    return _name_windows(table.rename(columns={'policy': 'window', 'success': 'completed',
                                               'guaranteed_trio': 'completed with a guaranteed number'}))


def _name_windows(table: pd.DataFrame) -> pd.DataFrame:
    others = [column for column in table.columns[:3] if column in ('opponents', 'players', 'set')]
    ranks = table.window.map(WINDOWS.index)
    table = table.assign(rank=ranks).sort_values([*others, 'rank'], ascending=[column != 'opponents' for column in
                                                                                [*others, 'rank']])
    return table.assign(window=table.window.map(lambda window: WINDOW_NAMES.get(window, window))).drop(columns='rank')


def main() -> None:
    save_table(scripted_games(), 'scripted_games')
    save_table(scripted_exam(), 'scripted_exam')


if __name__ == '__main__':
    main()
