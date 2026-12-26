"""Reads the JSON answers of the models."""

from __future__ import annotations

import json
import re

from .bots import PlayerState
from .engine import Action
from .prompts import END_NAMES, place_text


def json_objects(text: str) -> list[dict]:
    """The top-level JSON objects in the text of an answer."""
    objects, depth, start, in_string, escaped = [], 0, 0, False, False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"' and depth > 0:
            in_string = True
        elif char == '{':
            if depth == 0:
                start = index
            depth += 1
        elif char == '}' and depth > 0:
            depth -= 1
            if depth == 0:
                objects += _parse_object(text[start:index + 1])
    return objects


def _parse_object(text: str) -> list[dict]:
    try:
        return [json.loads(text)]
    except json.JSONDecodeError:
        return []


def last_json_object(text: str) -> dict:
    objects = json_objects(text)
    return objects[-1] if objects else {}


def parse_action(text: str, state: PlayerState) -> tuple[Action | None, dict | None, str]:
    """The action in the last answer object, the object itself, and what is wrong with it if there is no action."""
    answer = next((found for found in reversed(json_objects(text)) if 'reveal' in found), None)
    if answer is None:
        return None, None, 'no JSON object with a "reveal" field found'
    reveal = str(answer['reveal']).strip().upper().replace(' ', '')
    if match := re.fullmatch(r'C(\d+)', reveal):
        action = Action.center(int(match.group(1)) - 1)
    elif match := re.fullmatch(r'P(\d+)(?:\(YOU\))?(LOWEST|HIGHEST|LOW|HIGH)?', reveal):
        end = (match.group(2) or str(answer.get('end', ''))).strip().lower()
        end = next((name for name in END_NAMES if end.startswith(name)), None)
        if end is None:
            return None, answer, 'missing "end" (lowest/highest) for a hand reveal'
        action = Action.hand(int(match.group(1)) - 1, end)
    else:
        return None, answer, f"could not parse reveal={answer['reveal']!r}"
    if action not in state.legal:
        return None, answer, f'illegal reveal {place_text(action)} (not available now)'
    return action, answer, ''
