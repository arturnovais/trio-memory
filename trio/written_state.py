"""Reads the states that agents write before they act (scratch, notes, ledger) and compares them with the tracker.

A place is ('C', position) or ('P', player, depth, end). Everything counts from 1, as in the prompts.
"""

from __future__ import annotations

import json
import re

from .exam import replay, start_game
from .knowledge import KnowledgeTracker, View
from .prompts import known_places

CONDITIONS = ('scratch', 'notes', 'ledger_inc')

DEPTHS = {'': 1, '1st': 1, '2nd': 2, '3rd': 3, '4th': 4, '5th': 5, '6th': 6, 'second': 2, 'third': 3}
DEPTH = r'((?:\d(?:st|nd|rd|th)|second|third)?)'
HAND_PLACE = rf"P(\d)\s*(?:'s\s*)?(?:hand\s*)?{DEPTH}[\s-]*(lowest|highest|low|high)\b"

# '- 12s: C1, P1 highest', '12: ...', 'number 12 = ...'
NUMBER_LINE = re.compile(r"^\s*(?:[-*•]\s*)?(?:#|number\s*|value\s*)?(\d{1,2})'?s?\s*(?:\([^)]*\))?\s*[:=]",
                         re.IGNORECASE)
# 'C3=12', 'C3 is 12', 'C3 -> 12', 'C3 (12)'
CENTER_CARD = re.compile(r'\bC(\d+)\s*(?:=|:|->|→|is|was|\(|-)\s*(\d{1,2})\b')
# 'P2 lowest is 3', "P2's 2nd highest card: 9"
HAND_CARD = re.compile(HAND_PLACE + r'\s*(?:card\s*)?(?:=|:|->|→|is|was|\(|-)\s*(\d{1,2})\b', re.IGNORECASE)
# 'P2: lowest=6, 2nd highest=9'
PLAYER_LINE = re.compile(r'^\s*(?:[-*•]\s*)?P(\d)\b[^:]*:')
END_CARD = re.compile(DEPTH + r'[\s-]*(lowest|highest)\s*(?:=|:|->|is|\()\s*(\d{1,2})\b', re.IGNORECASE)

Facts = set[tuple[tuple, int]]


def written_facts(condition: str, call: dict) -> Facts:
    """The (place, number) pairs in the state written in a logged call."""
    if condition == 'scratch':
        return facts_from_text(scratch_text(call))
    notes = call.get('notes') or ''
    return facts_from_ledger(notes) if condition == 'ledger_inc' else facts_from_text(notes)


def scratch_text(call: dict) -> str:
    return call['response'].split('{"reveal"')[0]


def facts_from_text(text: str) -> Facts:
    facts: Facts = set()
    for line in text.split('\n'):
        if number := NUMBER_LINE.match(line):
            places = line[number.end():]
            value = int(number.group(1))
            facts |= {(('C', int(pos)), value) for pos in re.findall(r'\bC(\d+)\b', places)}
            facts |= {(_hand_place(*found.groups()), value)
                      for found in re.finditer(HAND_PLACE, places, re.IGNORECASE)}
        facts |= {(('C', int(pos)), int(value)) for pos, value in CENTER_CARD.findall(line)}
        facts |= {(_hand_place(*place), int(value)) for *place, value in HAND_CARD.findall(line)}
        if player := PLAYER_LINE.match(line):
            facts |= {(_hand_place(player.group(1), depth, end.lower()), int(value))
                      for depth, end, value in END_CARD.findall(line[player.end():])}
    return facts


def _hand_place(player: str, depth: str, end: str) -> tuple:
    # 'Lowest' with a capital is read as the highest end, as in the analysis of the paper. Reading it as the lowest
    # would label three more states of one cell as complete (Gemini 3.1 Flash-Lite with notes: 61 instead of 58).
    return 'P', int(player), DEPTHS.get(depth, 1), 'lowest' if end.startswith('low') else 'highest'


def facts_from_ledger(text: str) -> Facts:
    try:
        ledger = json.loads(text)
    except json.JSONDecodeError:
        return facts_from_text(text)
    facts: Facts = set()
    for name, value in (ledger.get('center') or {}).items():
        position = re.fullmatch(r'C(\d+)', name)
        if position and str(value).isdigit():
            facts.add((('C', int(position.group(1))), int(value)))
    for name, ends in (ledger.get('hands') or {}).items():
        player = re.fullmatch(r'P(\d)', name)
        if player and isinstance(ends, dict):
            facts |= {(('P', int(player.group(1)), depth, end), int(value)) for end in ('lowest', 'highest')
                      for depth, value in enumerate(ends.get(end) or [], start=1) if str(value).isdigit()}
    return facts


def view_before_turn(item: dict) -> View:
    """What a perfect memory knows at the start of an exam item."""
    game = start_game(item)
    tracker = KnowledgeTracker(game, item['seat'])
    replay(game, item, [tracker])
    return tracker.view()


def true_facts(view: View) -> dict[tuple, int]:
    """The number at every known place, the hand of the player included."""
    return {_place_from_text(place, view.me): value
            for value, places in known_places(view).items() for place in places}


def needed_places(view: View, guaranteed: list[int]) -> dict[int, set[tuple]]:
    """For each guaranteed number, the places of its cards that the player must remember."""
    places = known_places(view)
    return {value: {_place_from_text(place, view.me) for place in places[value] if not place.startswith('your')}
            for value in guaranteed}


def _place_from_text(place: str, me: int) -> tuple:
    if place.startswith('C'):
        return 'C', int(place[1:])
    owner, *depth, end = place.split()
    return 'P', me + 1 if owner == 'your' else int(owner[1:]), DEPTHS[depth[0] if depth else ''], end


def complete_numbers(facts: Facts, needed: dict[int, set[tuple]]) -> list[int]:
    """The guaranteed numbers with every remembered card in the written state."""
    return [value for value, places in needed.items() if all((place, value) in facts for place in places)]
