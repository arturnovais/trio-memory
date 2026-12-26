"""Ask an LLM judge whether 120 written states name every card of a guaranteed trio, to check the state parser.

    python -m experiments.validate_state_parser

The sample is drawn from the first runs with a written state: 60 states that the parser labels complete and 60 that
it does not. The stored labels come from the same procedure, except that the five states listed there for Gemini 3.1
Flash-Lite at the high setting are the ones of the low setting on the same items.
"""

from __future__ import annotations

import json
import random

from analysis.common import attempts, first_runs, main_items
from trio.agent import append_jsonl
from trio.answers import last_json_object
from trio.backends import make_backend
from trio.paths import STATE_PARSER_JUDGE
from trio.written_state import (
    CONDITIONS,
    complete_numbers,
    needed_places,
    scratch_text,
    view_before_turn,
    written_facts,
)

from .jobs import run_jobs

JUDGE = 'gemini:gemini-3.1-pro-preview:low'
PER_LABEL = 60
LONGEST_NOTE = 6000

PROMPT = """Below is a memory note written by a player of a card game, and a list of facts (location -> card value). \
For each number, say whether the note states ALL of its listed facts (the same card value at the same location; \
wording may differ, e.g. 'P3 lowest is 1', 'Player 3's lowest card: 1', 'C4=1'). Answer only with JSON: \
{"<number>": true/false, ...}.
FACTS: %s
NOTE:
%s"""


def labelled_states() -> list[dict]:
    runs = first_runs()
    runs = runs[(runs['set'] == 'std4') & runs.cond.isin(CONDITIONS)]
    views = {number: view_before_turn(item) for number, item in main_items().items()}
    calls = {key: attempts(*key) for key in set(zip(runs.agent, runs.cond))}
    states = []
    for run in runs.itertuples():
        call = calls[run.agent, run.cond][run.id][0][0]
        needed = needed_places(views[run.id], main_items()[run.id]['guaranteed'])
        states.append({'llm': run.llm, 'cond': run.cond, 'id': run.id, 'needed': needed,
                       'text': scratch_text(call) if run.cond == 'scratch' else call.get('notes') or '',
                       'parser_complete': bool(complete_numbers(written_facts(run.cond, call), needed))})
    return states


def draw_sample(states: list[dict]) -> list[dict]:
    rng = random.Random(0)
    complete = [state for state in states if state['parser_complete']]
    incomplete = [state for state in states if not state['parser_complete']]
    return rng.sample(complete, PER_LABEL) + rng.sample(incomplete, PER_LABEL)


def judge_prompt(state: dict) -> str:
    facts = {str(value): [f'{place} = {value}' for place in sorted(places)]
             for value, places in state['needed'].items()}
    return PROMPT % (json.dumps(facts), state['text'][:LONGEST_NOTE])


def judge(state: dict) -> dict:
    labels = last_json_object(make_backend(JUDGE).complete('', judge_prompt(state)).text)
    if not labels:
        raise ValueError(f'no labels for item {state["id"]}')
    return {**{key: state[key] for key in ('llm', 'cond', 'id', 'parser_complete')}, 'judge': labels,
            'judge_complete': any(labels.values())}


def main() -> None:
    if STATE_PARSER_JUDGE.exists():
        raise SystemExit(f'{STATE_PARSER_JUDGE} exists; move it away to judge the states again')
    sample = [(state,) for state in draw_sample(labelled_states())]
    run_jobs(sample, lambda state: append_jsonl(STATE_PARSER_JUDGE, judge(state)), workers=8)


if __name__ == '__main__':
    main()
