"""Every published cell of at least five items has its row in the tables of runs."""

import csv
from pathlib import Path

import pandas as pd

from analysis.common import load_exam, load_games
from experiments.jobs import parse_ids
from trio.exam import load_items
from trio.models import NAMES
from trio.paths import TEAM_GAMES

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'


def _rows(file: str) -> list[dict]:
    with open(EXPERIMENTS / file, newline='') as table:
        return list(csv.DictReader(table))


def test_exam_runs():
    listed = {}
    for row in _rows('exam_runs.csv'):
        ids = {item['id'] for item in load_items(row['set'])} if row['items'] == 'all' else parse_ids(row['items'])
        listed[row['set'], row['model'], row['condition'], int(row['rep']), row['probe'] == 'yes'] = ids
    logged = {key: set(rows.id) for key, rows in load_exam().groupby(['set', 'llm', 'cond', 'rep', 'probed'])
              if len(rows) >= 5}
    assert listed == logged


def test_game_runs():
    listed = {(row['model'], row['condition']): parse_ids(row['deals']) for row in _rows('game_runs.csv')}
    games = load_games()
    assert listed == {key: set(rows.seed) for key, rows in games[games.agent.notna()].groupby(['llm', 'cond'])}


def test_team_runs():
    listed = {(row['model'], row['mode']): parse_ids(row['deals']) for row in _rows('team_runs.csv')}
    teams = pd.read_json(TEAM_GAMES, lines=True)
    assert listed == {key: set(rows.seed) for key, rows in teams.groupby(['llm', 'mode'])}
    assert {row['model'] for row in _rows('team_runs.csv')} <= set(NAMES)
