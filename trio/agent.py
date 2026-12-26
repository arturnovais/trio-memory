"""The LLM agent: builds the prompts of its harness, calls the model and turns the answers into actions."""

from __future__ import annotations

import json
import random
import threading
from collections import Counter
from functools import cached_property
from pathlib import Path

from .answers import json_objects, last_json_object, parse_action
from .backends import Backend, Reply
from .bots import Agent, PlayerState
from .engine import Action, TrioGame
from .harnesses import HARNESSES
from .knowledge import KnowledgeTracker
from .mem0_store import Mem0Store
from .prompts import ANSWER_FORMAT, NATIVE_TOOLS, current_turn_text, legal_text, place_text, turn_lines

RESPONSE_CHARS = 1500   # the logs keep the end of each answer
LOG_LOCK = threading.Lock()


def append_jsonl(path: Path, record: dict) -> None:
    with LOG_LOCK, open(path, 'a') as file:
        file.write(json.dumps(record) + '\n')


class LLMAgent(Agent):
    def __init__(self, llm: Backend, condition: str, log_path: Path | None = None, seed: int = 0):
        self.llm = llm
        self.condition = condition
        self.harness = HARNESSES[condition]
        self.log_path = log_path
        self.rng = random.Random(seed)
        self.name = f'{llm.name}|{condition}'
        self.n_calls = 0
        self.n_invalid = 0
        self.cost = 0.0
        self.tool_counts: Counter[str] = Counter()
        self.swap_log: list[dict] = []

    def reset(self, game: TrioGame, seat: int) -> None:
        super().reset(game, seat)
        self.game_seed = game.seed
        self.events: list[dict] = []
        self.tracker = KnowledgeTracker(game, seat)
        self.notes = ''
        self.events_in_notes = 0
        self.system = self.harness.system_prompt(game.cfg)

    @cached_property
    def mem0(self) -> Mem0Store:
        return Mem0Store()

    def observe(self, event: dict) -> None:
        self.events.append(event)
        self.tracker.observe(event)

    def finished_events(self) -> list[dict]:
        """The log without the turn in progress."""
        end = len(self.events)
        while end and self.events[end - 1]['type'] == 'reveal':
            end -= 1
        return self.events[:end]

    def memory_sections(self, state: PlayerState) -> list[str]:
        return [*self.harness.table(state), *self.harness.past(self, state)]

    def build_prompt(self, state: PlayerState) -> str:
        request = self.harness.request(self.cfg, opens_turn=not state.revealed)
        return '\n\n'.join([*self.memory_sections(state), current_turn_text(state), legal_text(state),
                            *self.harness.before_answer(state), ANSWER_FORMAT + request])

    def act(self, state: PlayerState) -> Action:
        prompt = self.build_prompt(state)
        transcript = None
        if self.harness.native_tool_calls:
            action, answer, replies, transcript = self._decide_with_native_tools(state, prompt)
        elif self.harness.tools:
            action, answer, replies, transcript = self._decide_with_tools(state, prompt)
        else:
            action, answer, replies = self._decide(state, prompt)
        invalid = action is None
        if invalid:
            self.n_invalid += 1
            action = self.rng.choice(state.legal)
        if self.harness.keeps_notes and not state.revealed and answer:
            self._store_notes(answer)
        self._count(replies)
        if self.log_path:
            self._log_decision(state, prompt, action, invalid, answer, replies, transcript)
        return action

    def _decide(self, state: PlayerState, prompt: str) -> tuple[Action | None, dict | None, list[Reply]]:
        reply = self.llm.complete(self.system, prompt)
        action, answer, error = parse_action(reply.text, state)
        if action is not None:
            return action, answer, [reply]
        retry = self.llm.complete(self.system, f'{prompt}\n\n{_correction(error)}')
        action, answer, _ = parse_action(retry.text, state)
        return action, answer, [reply, retry]

    def _decide_with_tools(self, state: PlayerState, prompt: str):
        """The model asks for tools in the text of its answer. Every message repeats the results so far."""
        transcript, replies = [], []
        error = ''
        max_calls = self.harness.max_tool_calls
        for attempt in range(max_calls + 2):
            parts = [prompt]
            if transcript:
                parts.append('YOUR TOOL CALLS FOR THIS DECISION SO FAR:\n' + '\n'.join(transcript))
            if attempt >= max_calls:
                parts.append(f'No tool calls left: answer now with your reveal. {ANSWER_FORMAT}')
            if error:
                parts.append(_correction(error))
            reply = self.llm.complete(self.system, '\n\n'.join(parts))
            replies.append(reply)
            request = last_json_object(reply.text)
            if 'tool' in request and 'reveal' not in request and attempt < max_calls:
                result = self._run_tool(request['tool'], request.get('args'))
                transcript.append(_transcript_entry(len(transcript) + 1, request, result))
                error = ''
                continue
            action, answer, error = parse_action(reply.text, state)
            if action is not None:
                break
        return action, answer, replies, transcript

    def _decide_with_native_tools(self, state: PlayerState, prompt: str):
        """The model asks for tools with the function calls of its API, in a growing conversation."""
        transcript, replies = [], []
        max_calls = self.harness.max_tool_calls
        contents = [{'role': 'user', 'parts': [{'text': prompt}]}]
        for attempt in range(max_calls + 2):
            reply = self.llm.complete_with_tools(self.system, contents, NATIVE_TOOLS)
            replies.append(reply)
            if reply.calls and attempt < max_calls:
                results = []
                for call in reply.calls:
                    request = {'tool': call.get('name'), 'args': call.get('args') or {}}
                    result = self._run_tool(request['tool'], request['args'])
                    transcript.append(_transcript_entry(len(transcript) + 1, request, result))
                    results.append({'functionResponse': {'name': call.get('name'), 'response': {'result': result}}})
                if len(transcript) >= max_calls:
                    results.append({'text': f'No tool calls left: answer now with your reveal. {ANSWER_FORMAT}'})
                contents += [{'role': 'model', 'parts': reply.parts}, {'role': 'user', 'parts': results}]
                continue
            action, answer, error = parse_action(reply.text, state)
            if action is not None:
                break
            contents += [{'role': 'model', 'parts': reply.parts or [{'text': reply.text or '(empty)'}]},
                         {'role': 'user', 'parts': [{'text': _correction(error)}]}]
        return action, answer, replies, transcript

    def _run_tool(self, name: str, args: dict | None) -> str:
        name = str(name).strip()
        self.tool_counts[name] += 1
        if name not in self.harness.tools:
            return f'unknown tool {name!r}'
        return self.harness.tools[name](self, args if isinstance(args, dict) else {})

    def _store_notes(self, answer: dict) -> None:
        notes = self.harness.read_notes(answer)
        if notes is not None:
            self.notes = notes
            self.events_in_notes = len(self.finished_events())

    def rewrite_notes(self, state: PlayerState) -> None:
        """Update the notes at a past turn that someone else has already played."""
        reply = self._ask_without_playing(state, self.harness.rewrite_request)
        self._store_notes(last_json_object(reply.text))
        self.events_in_notes = len(self.finished_events())

    def store_events_in_mem0(self) -> None:
        """Send Mem0 the turns finished since the last time."""
        events = self.finished_events()
        lines = turn_lines(events[self.events_in_notes:], self.seat)
        if lines:
            self.mem0.add(f'Trio card game log (I am P{self.seat + 1}).\n' + '\n'.join(lines))
        self.events_in_notes = len(events)

    def state_known_cards(self, state: PlayerState) -> dict:
        """Ask for every card the agent knows, without playing."""
        reply = self._ask_without_playing(state, (
            'Instead, list everything you currently know about cards that are still in play outside your own hand: '
            '(a) every face-down center position whose number you know; '
            '(b) for each opponent, their known lowest cards (from the lowest up) and known highest cards '
            '(from the highest down), counting only cards still in their hand. Omit anything you do not know. '
            'Answer with ONE JSON object, e.g. {"center": {"C3": 5}, "hands": {"P2": {"lowest": [1, 2], '
            '"highest": [12]}}}'))
        return last_json_object(reply.text)

    def _ask_without_playing(self, state: PlayerState, request: str) -> Reply:
        prompt = '\n\n'.join([*self.memory_sections(state), f'Do NOT choose a reveal now. {request}'])
        reply = self.llm.complete(self.system, prompt)
        self._count([reply])
        return reply

    def choose_swap(self, state: PlayerState) -> int:
        partner = f'P{self.cfg.partner(self.seat) + 1}'
        request = (f'SECRET SWAP NOW: choose ONE card of your hand {state.my_hand} to give face down to your partner '
                   f'{partner}; at the same time {partner} gives you one card. This swap is the only communication '
                   'allowed between partners. Answer with ONE JSON object on the last line: '
                   '{"give": <number from your hand>, "why": "..."} (why under 30 words).')
        reply = self.llm.complete(self.system, '\n\n'.join([*self.memory_sections(state), request]))
        self._count([reply])
        answers = [answer for answer in json_objects(reply.text) if 'give' in answer]
        answer = answers[-1] if answers else {}
        value = _as_int(answer.get('give'))
        if value not in state.my_hand:
            self.n_invalid += 1
            value = self.rng.choice(state.my_hand)
        self.swap_log.append({'turn': state.turn, 'hand': state.my_hand, 'give': value, 'why': answer.get('why')})
        return value

    def _count(self, replies: list[Reply]) -> None:
        self.n_calls += len(replies)
        self.cost += sum(reply.cost for reply in replies)

    def _log_decision(self, state: PlayerState, prompt: str, action: Action, invalid: bool, answer: dict | None,
                      replies: list[Reply], transcript: list[str] | None) -> None:
        record = {'seed': self.game_seed, 'agent': self.name, 'turn': state.turn, 'k': len(state.revealed) + 1,
                  'action': place_text(action), 'invalid': invalid, 'why': (answer or {}).get('why'),
                  'n_tries': len(replies), 'cost': sum(reply.cost for reply in replies),
                  'in_tok': sum(reply.in_tok for reply in replies), 'out_tok': sum(reply.out_tok for reply in replies),
                  'think_tok': sum(reply.think_tok for reply in replies),
                  'latency': sum(reply.latency for reply in replies), 'prompt_chars': len(prompt),
                  'response': replies[-1].text[-RESPONSE_CHARS:]}
        if self.harness.keeps_notes or self.harness.tools:
            record['notes'] = self.notes
        if transcript is not None:
            record['tools'] = transcript
        append_jsonl(self.log_path, record)


def _correction(error: str) -> str:
    return f'Your previous answer was invalid ({error}). {ANSWER_FORMAT}'


def _transcript_entry(number: int, request: dict, result: str) -> str:
    return f'[{number}] {json.dumps(request)[:300]}\n=> {result}'


def _as_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
