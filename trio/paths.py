"""The files of `results/`, each named once."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
TABLES = RESULTS / 'tables'
FIGURES = RESULTS / 'figures'
DOCS_SOURCE = ROOT / 'docs' / 'src'

EXAM_RESULTS = RESULTS / 'exam_results.jsonl'
EXAM_CALLS = RESULTS / 'exam_calls.jsonl'
GAMES = RESULTS / 'games.jsonl'
GAME_CALLS = RESULTS / 'game_calls.jsonl'
TEAM_GAMES = RESULTS / 'team_games.jsonl'
TEAM_CALLS = RESULTS / 'team_calls.jsonl'
MEM0_REPLAY = RESULTS / 'mem0_replay.jsonl'
MEM0_REPLAY_FULL_STORE = RESULTS / 'mem0_replay_full_store.jsonl'
STATE_PARSER_JUDGE = RESULTS / 'state_parser_judge.jsonl'

SCRIPTED_GAMES = RESULTS / 'scripted_games.jsonl'
SCRIPTED_EXAM = RESULTS / 'scripted_exam.jsonl'
SCRIPTED_KEYS = RESULTS / 'scripted_keys.jsonl'
SCRIPTED_LOOKUPS = RESULTS / 'scripted_lookups.jsonl'
SCRIPTED_TEAMS = RESULTS / 'scripted_teams.jsonl'
SCRIPTED_TEAMS_MIXED = RESULTS / 'scripted_teams_mixed.jsonl'
