"""Complete games: every condition of every agent, with the paired difference from the history on the same deals."""

from __future__ import annotations

import pandas as pd

from trio.harnesses import HARNESSES
from trio.models import NAMES

from .common import load_games, paired_games, save_table, trios_per_turn


def games_table() -> pd.DataFrame:
    rows = []
    groups = {key: games for key, games in load_games().groupby(['agent', 'cond'])}
    for agent in NAMES.values():
        for condition in HARNESSES:
            if (agent, condition) not in groups:
                continue
            games = groups[agent, condition]
            row = {'agent': agent, 'condition': HARNESSES[condition].label, 'deals': len(games),
                   'win': 100 * games.win.mean(), 'trios per turn': trios_per_turn(games)}
            history = groups.get((agent, 'full'))
            if condition != 'full' and history is not None:
                paired = paired_games(history, games)
                row |= {'paired deals': paired['deals'], 'history': paired['history'], 'paired': paired['condition'],
                        'difference': paired['difference'], 'from': paired['low'], 'to': paired['high']}
            row |= {'missed guaranteed trios': 100 * games.missed_guaranteed.sum() / games.guaranteed_turns.sum(),
                    'known mismatches': 100 * games.known_mismatch.sum() / games.mid_decisions.sum()}
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    save_table(games_table(), 'complete_games')


if __name__ == '__main__':
    main()
