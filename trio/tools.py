"""The tools that an agent can call before a reveal. Each takes the agent and the arguments, and returns a text."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from .prompts import (
    NOTES_LIMIT,
    known_places,
    never_revealed_line,
    number_line,
    reveal_lines,
    rules_sections,
    turn_lines,
)

if TYPE_CHECKING:
    from .agent import LLMAgent

SEARCH_RESULTS = 20
TURNS_PER_READ = 15


def search_history(agent: LLMAgent, args: dict) -> str:
    """The most recent of the past reveals that share the most words with the query."""
    query = _words(str(args.get('query', '')))
    if not query:
        return 'empty query'
    scored = []
    for line in reveal_lines(agent.finished_events(), agent.seat):
        words = set(_words(line.split('[turn result')[0]))
        scored.append((len(words.intersection(query)), line))
    best = max((score for score, _ in scored), default=0)
    if best == 0:
        return f'no past reveal matches {query}'
    hits = [line for score, line in scored if score == best]
    return (f'{len(hits)} matching reveals (showing up to {SEARCH_RESULTS} most recent, oldest first):\n'
            + '\n'.join(hits[-SEARCH_RESULTS:]))


def _words(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', text.lower())


def read_turns(agent: LLMAgent, args: dict) -> str:
    lines = turn_lines(agent.finished_events(), agent.seat)
    try:
        first, last = int(args.get('from', 1)), int(args.get('to', len(lines)))
    except (TypeError, ValueError):
        return 'invalid arguments'
    first = max(1, first)
    last = min(len(lines), last, first + TURNS_PER_READ - 1)
    return '\n'.join(lines[first - 1:last]) or f'no turns in that range ({len(lines)} turns played)'


def lookup_number(agent: LLMAgent, args: dict) -> str:
    return _lookup(agent, _requested_numbers(args)[:1])


def lookup_numbers(agent: LLMAgent, args: dict) -> str:
    return _lookup(agent, _requested_numbers(args))


def _requested_numbers(args: dict) -> list[int]:
    requested = args['numbers'] if 'numbers' in args else args.get('number', '')
    text = requested if isinstance(requested, str) else json.dumps(requested)
    return [int(digits) for digits in re.findall(r'\d+', text)]


def _lookup(agent: LLMAgent, numbers: list[int]) -> str:
    if not numbers:
        return 'invalid arguments'
    view = agent.tracker.view()
    places = known_places(view)
    distinct = list(dict.fromkeys(numbers))[:view.n_values]
    return '\n'.join([number_line(value, places.get(value, [])) for value in distinct] + [never_revealed_line(view)])


def write_notes(agent: LLMAgent, args: dict) -> str:
    agent.notes = str(args.get('text', ''))[:NOTES_LIMIT]
    return 'notepad updated'


def read_rules(agent: LLMAgent, args: dict) -> str:
    sections = rules_sections(agent.cfg)
    return sections.get(str(args.get('topic', 'all')).lower().strip(), sections['all'])
