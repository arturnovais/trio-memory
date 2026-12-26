"""The team variant: wins and swapped cards by swap policy, with the tests on the same deals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trio.models import NAMES
from trio.paths import SCRIPTED_TEAMS, SCRIPTED_TEAMS_MIXED, TEAM_GAMES

from .common import mcnemar, save_table, wilson

MODES = {'llm2': 'own choice', 'llm2_heur': 'singleton forced', 'llm2_rand': 'random card forced',
         'llm_bot': 'own choice, scripted partner'}
SCRIPTED = {'single': 'singleton', 'random': 'random card', 'mix:0.0:0.4': 'break a pair with probability 0.4'}


def _row(team: str, swap: str, wins: pd.Series, broken_pairs: float) -> dict:
    low, high = wilson(int(wins.sum()), len(wins))
    return {'team A': team, 'swap': swap, 'deals': len(wins), 'win': 100 * wins.mean(), 'low': low, 'high': high,
            'broke a pair': 100 * broken_pairs}


def _broken_pairs(swaps: pd.Series) -> float:
    """Share of the cards given by the agents of team A (seats 0 and 2) that broke a pair of the giver."""
    given = [swap for game in swaps for swap in game if swap['giver'] % 2 == 0]
    return float(np.mean([swap['giver_count'] >= 2 for swap in given]))


def _bootstrap(difference: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    boots = [difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(10000)]
    return tuple(100 * np.percentile(boots, [2.5, 97.5]))


def main() -> None:
    scripted = pd.concat([pd.read_json(path, lines=True) for path in (SCRIPTED_TEAMS, SCRIPTED_TEAMS_MIXED)])
    rows = []
    for policy, name in SCRIPTED.items():
        games = scripted[scripted.policy == policy]
        rows.append(_row('scripted', name, games.win_A, games.broke_pair.sum() / games.n_swaps.sum()))

    teams = pd.read_json(TEAM_GAMES, lines=True).drop_duplicates(['llm', 'mode', 'seed'])
    tests = []
    for spec in (spec for spec in NAMES if spec in set(teams.llm)):
        by_mode = {mode: games.set_index('seed') for mode, games in teams[teams.llm == spec].groupby('mode')}
        for mode in (mode for mode in MODES if mode in by_mode):
            games = by_mode[mode]
            rows.append(_row(NAMES[spec], MODES[mode], games.win_A, _broken_pairs(games.swaps)))
            if mode in ('llm2_heur', 'llm2_rand'):
                own = by_mode['llm2'].win_A
                test = mcnemar(own, games.win_A)
                common = own.index.intersection(games.index)
                low, high = _bootstrap((games.win_A[common] - own[common]).to_numpy())
                tests.append({'team A': NAMES[spec], 'swap': MODES[mode], 'deals': test.n, 'own choice': test.first,
                              'forced': test.second, 'difference': test.difference, 'low': low, 'high': high,
                              'p': test.p})
    save_table(pd.DataFrame(rows), 'team_games')
    table = pd.DataFrame(tests)
    save_table(table, 'team_tests')
    print('\nForced swap against own choice:', '; '.join(f'{row["team A"]}, {row.swap}: p={row.p:.2g}'
                                                        for _, row in table.iterrows()))


if __name__ == '__main__':
    main()
