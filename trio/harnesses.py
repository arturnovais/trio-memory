"""The harness conditions: what each one shows of the past. `HARNESSES` maps the name used in the logs to its class.

A harness only decides how the past reaches the prompt. The rules, the table, the current turn, the legal reveals and
the answer format are the same in all conditions, except where a variant changes one of them on purpose.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from . import prompts
from .bots import MemoryBot, PlayerState, player_state, sample_worlds, score_actions
from .engine import Config, TrioGame
from .prompts import NOTES_LIMIT, event_place, turn_lines
from .runner import step
from .tools import lookup_number, lookup_numbers, read_rules, read_turns, search_history, write_notes

if TYPE_CHECKING:
    from .agent import LLMAgent

WINDOW_TURNS = 8
HAND_KEY_REVEALS = 8
MAX_TOOL_CALLS = 6


class Harness:
    label: str
    tools: ClassVar[dict[str, Callable]] = {}
    max_tool_calls = MAX_TOOL_CALLS
    native_tool_calls = False
    keeps_notes = False         # the agent rewrites its own memory in the answer that opens each of its turns
    rebuilt_in_replay = False   # the agent also does so at its past turns when an exam item is replayed

    def rules(self, cfg: Config) -> str:
        return prompts.rules_text(cfg)

    def system_prompt(self, cfg: Config) -> str:
        return self.rules(cfg)

    def table(self, state: PlayerState) -> list[str]:
        return [prompts.table_text(state)]

    def past(self, agent: LLMAgent, state: PlayerState) -> list[str]:
        raise NotImplementedError

    def before_answer(self, state: PlayerState) -> list[str]:
        return []

    def request(self, cfg: Config, opens_turn: bool) -> str:
        """What the harness asks for besides the reveal."""
        return ''


class NoMemory(Harness):
    label = 'no memory'

    def past(self, agent, state):
        return ['HISTORY: not available. You remember nothing about previous turns; use only what you can see now.']


class History(Harness):
    label = 'history'

    def past(self, agent, state):
        return [_history_section(agent)]


class Scratch(History):
    label = 'scratch'

    def request(self, cfg, opens_turn):
        return (' Before the JSON, write a section MEMORY listing every revealed card that is still in play and '
                'where it is now (center position, or which end of which hand and how deep), then decide.')


class HistoryListTrios(History):
    label = 'history, told to list the known trios'

    def request(self, cfg, opens_turn):
        return (' Before choosing, list the numbers for which all three copies are at known positions (your hand '
                'included).' if opens_turn else '')


class HistoryWithOpportunities(History):
    label = 'history, with the opportunity numbers'

    def past(self, agent, state):
        numbers = sorted(opportunity_numbers(agent.finished_events(), agent.seat, state.my_hand))
        title = ('NUMBERS THAT MAY BE COMPLETABLE (copies in your hand plus distinct places where the number was seen '
                 'in the log reach three; some places may be out of date): ')
        return [_history_section(agent), title + (_comma_list(numbers) or 'none')]


class HistoryNoInstantWin(History):
    label = 'history, no instant win in the rules'

    def rules(self, cfg):
        return prompts.rules_text(_without_instant_win(cfg))


class HistoryWithOtherTable(Harness):
    label = 'history, mixed with another game'

    def past(self, agent, state):
        other = _other_table_lines(agent.cfg, agent.game_seed)
        lines = []
        for index, line in enumerate(turn_lines(agent.finished_events(), agent.seat)):
            lines.append(f'[Table A] {line}')
            lines += [f'[Table B] {other_line}' for other_line in other[index:index + 1]]
        title = ('EVENT LOG (oldest first). You play at TABLE A. The log also contains events from TABLE B, a '
                 'different game with different cards and players that happens to use the same names; Table B events '
                 'are irrelevant to your game:\n')
        return [title + ('\n'.join(lines) or '(empty)')]


@cache
def _other_table_lines(cfg: Config, seed: int, max_turns: int = 80) -> list[str]:
    game = TrioGame(cfg, 900000 + seed)
    bots = [MemoryBot(seed=seat) for seat in range(cfg.n_players)]
    for seat, bot in enumerate(bots):
        bot.reset(game, seat)
    while not game.done and game.turn < max_turns:
        step(game, bots[game.current].act(player_state(game, game.current)), bots)
    return turn_lines(game.events, me=-1)


class Notes(Harness):
    label = 'notes'
    keeps_notes = True
    rebuilt_in_replay = True
    title = 'YOUR NOTES'
    rewrite_request = ('Only rewrite your notes. Answer with ONE JSON object: {"notes": "..."} '
                       f'(max {NOTES_LIMIT} characters); it REPLACES the old notes.')

    def system_prompt(self, cfg):
        return (self.rules(cfg)
                + '\n\nMEMORY: you do not see the full game history. You keep NOTES that you rewrite at the '
                  'start of each of your turns; they are your only memory of older events. Write down '
                  'whatever will help you win later (e.g. where numbers were seen).')

    def past(self, agent, state):
        recent = turn_lines(agent.finished_events()[agent.events_in_notes:], agent.seat)
        return [f'{self.title} (your only memory of older events):\n{agent.notes or "(empty)"}',
                'EVENTS SINCE YOU LAST UPDATED YOUR NOTES:\n' + ('\n'.join(recent) or '(none)')]

    def request(self, cfg, opens_turn):
        return (f' Also include a "notes" field (max {NOTES_LIMIT} characters) with your updated notes: they '
                'will REPLACE the old ones, so keep everything still useful.' if opens_turn else '')

    def read_notes(self, answer: dict) -> str | None:
        """The new notes in an answer, or None if it has no valid ones."""
        notes = answer.get('notes')
        return notes[:NOTES_LIMIT] if isinstance(notes, str) else None


class Ledger(Notes):
    label = 'ledger'
    title = 'YOUR LEDGER'
    rewrite_request = ('Only update your ledger. Answer with ONE JSON object: '
                       '{"ledger": {"center": {"C3": 5}, "hands": {"P2": {"lowest": [1, 2], "highest": [12]}}}}; '
                       'it REPLACES the old ledger.')

    def system_prompt(self, cfg):
        return (self.rules(cfg)
                + '\n\nMEMORY: you do not see the full game history. You maintain a LEDGER, a structured record of '
                  'every revealed card that is still in play, which you update at the start of each of your turns '
                  'from the events since your last update; it is your only memory of older events. Keep it exact: '
                  'record center cards by position, and for each opponent their known lowest cards (from the lowest '
                  'up) and known highest cards (from the highest down). When a trio is taken, delete those cards '
                  "(that player's known ends shift) and delete taken center positions.")

    def request(self, cfg, opens_turn):
        return (' Also include a "ledger" field with your updated ledger (it REPLACES the old one), as a JSON '
                'object: {"center": {"C3": 5}, "hands": {"P2": {"lowest": [1, 2], "highest": [12]}}}.'
                if opens_turn else '')

    def read_notes(self, answer):
        ledger = answer.get('ledger')
        return json.dumps(ledger) if isinstance(ledger, dict) else None


class LedgerFromEmpty(Ledger):
    label = 'ledger, empty when the agent starts to play'
    rebuilt_in_replay = False


class Mem0(Harness):
    label = 'Mem0'

    def past(self, agent, state):
        numbers = [state.revealed[-1][1]] if state.revealed else sorted(set(state.my_hand))
        memories = agent.mem0.search(mem0_query(numbers))
        recent = turn_lines(agent.finished_events()[agent.events_in_notes:], agent.seat)
        return ['RETRIEVED MEMORIES (top 10 from your long-term memory store, most relevant first):\n'
                + ('\n'.join(f'- {memory}' for memory in memories) or '(nothing retrieved)'),
                'RECENT EVENTS (not yet stored in long-term memory):\n' + ('\n'.join(recent) or '(none)')]


def mem0_query(numbers: list[int]) -> str:
    return ("Which cards were revealed where (center positions, players' lowest/highest cards) for the numbers "
            f'{_comma_list(numbers)}?')


class Oracle(Harness):
    label = 'oracle'

    def past(self, agent, state):
        return [prompts.memory_text(agent.tracker.view())]


class OracleByNumber(Harness):
    label = 'oracle, by number'

    def past(self, agent, state):
        return [prompts.memory_by_number_text(agent.tracker.view())]


class OracleWithProbabilities(Harness):
    label = 'oracle, with probabilities'
    n_worlds = 96
    n_shown = 10

    def past(self, agent, state):
        view = agent.tracker.view()
        scores = score_actions(view, state, sample_worlds(view, agent.rng, self.n_worlds),
                               instant_win=agent.cfg.instant_win_value, explore_bonus=0.0, own_penalty=0.0)
        best = sorted(scores.items(), key=lambda item: -item[1])[:self.n_shown]
        return [prompts.memory_text(view),
                'DECISION AID (computed from your perfect memory by sampling the unknown cards): estimated probability '
                'that each reveal ends in a trio THIS turn, assuming good follow-up reveals (top 10):\n'
                + '\n'.join(f'- {prompts.place_text(action)}: {score:.2f}' for action, score in best)]


class OracleInLogFormat(Harness):
    label = 'oracle, in the format of the log'

    def past(self, agent, state):
        lines = [f"{place.replace('your', f'P{agent.seat + 1} (you)')} -> {value}"
                 for value, places in prompts.known_places(agent.tracker.view()).items() for place in places]
        return ["KNOWN CARDS STILL IN PLAY (perfect, up-to-date memory of every past reveal, in the log's format):\n"
                + ('\n'.join(sorted(lines)) or '(none)')]


class OracleHandNumbers(Harness):
    label = 'oracle, only the numbers in hand'

    def past(self, agent, state):
        places = prompts.known_places(agent.tracker.view())
        return ['\n'.join([prompts.NUMBER_INDEX_TITLE.format(which=' IN YOUR HAND')]
                          + [prompts.number_line(value, places[value]) for value in places if value in state.my_hand])]


class LastTurns(Harness):
    label = 'last 8 turns'

    def past(self, agent, state):
        lines = turn_lines(agent.finished_events(), agent.seat)
        shown = lines[-WINDOW_TURNS:]
        title = (f'RECENT HISTORY (only the last {WINDOW_TURNS} turns are available to you; '
                 f'{len(lines) - len(shown)} older turns are not shown):\n')
        return [title + ('\n'.join(shown) or '(no turns played yet)')]


class SinceLastTurn(Harness):
    label = 'events since its last turn'

    def past(self, agent, state):
        return [_recent_section(agent, 'not available to you')]


class RetrievalKey(Harness):
    """Shows the past reveals of some numbers. After the first card of a turn, only those of that card's number."""

    limit: int | None = None

    def key(self, agent: LLMAgent, state: PlayerState) -> set[int]:
        raise NotImplementedError

    def title(self, numbers: str) -> str:
        raise NotImplementedError

    def past(self, agent, state):
        numbers = {state.revealed[-1][1]} if state.revealed else self.key(agent, state)
        hits = [line for value, line in _dated_reveals(agent.finished_events()) if value in numbers]
        if self.limit is not None:
            hits = hits[-self.limit:]
        title = self.title(f'{{{_comma_list(sorted(numbers))}}}')
        return [f'RETRIEVED MEMORIES ({title}):\n' + ('\n'.join(hits) or '(nothing retrieved)')]


class HandKey(RetrievalKey):
    label = 'hand key'
    limit = HAND_KEY_REVEALS

    def key(self, agent, state):
        return set(state.my_hand)

    def title(self, numbers):
        return (f'top {self.limit} past reveals matching numbers {numbers}, most recent first selection; the rest of '
                'the history is not shown')


class UncappedHandKey(HandKey):
    label = 'uncapped hand key'
    limit = None

    def title(self, numbers):
        return f'all past reveals matching numbers {numbers}; the rest of the history is not shown'


class OpportunityKey(RetrievalKey):
    label = 'opportunity key'

    def key(self, agent, state):
        return opportunity_numbers(agent.finished_events(), agent.seat, state.my_hand)

    def title(self, numbers):
        return (f'all past reveals of the numbers that may currently be completable, {numbers}; the rest of the '
                'history is not shown')


class OpportunityAndHandKey(OpportunityKey):
    label = 'opportunity and hand key'

    def key(self, agent, state):
        return super().key(agent, state) | set(state.my_hand)

    def title(self, numbers):
        return ('all past reveals of the numbers in your hand and of those that may currently be completable, '
                f'{numbers}; the rest of the history is not shown')


class RetrievalTools(Harness):
    label = 'retrieval tools'
    tools: ClassVar = {'search_history': search_history, 'read_turns': read_turns, 'write_notes': write_notes}
    tools_text = prompts.SEARCH_TOOL_TEXT + prompts.NOTES_TOOL_TEXT

    def system_prompt(self, cfg):
        return f'{self.rules(cfg)}\n\n{prompts.tools_text(self.tools_text, self.max_tool_calls)}'

    def past(self, agent, state):
        return [f'YOUR NOTEPAD:\n{agent.notes or "(empty)"}',
                _recent_section(agent, 'only available through your tools')]


class RetrievalToolsBriefRules(RetrievalTools):
    label = 'retrieval tools, rules on request'
    tools: ClassVar = {**RetrievalTools.tools, 'rules': read_rules}
    tools_text = RetrievalTools.tools_text + prompts.RULES_TOOL_TEXT

    def rules(self, cfg):
        return prompts.brief_rules_text(cfg)


class LookupTool(RetrievalTools):
    label = 'lookup tool'
    tools: ClassVar = {'lookup_number': lookup_number, 'lookup_numbers': lookup_number, 'write_notes': write_notes}
    tools_text = prompts.LOOKUP_TOOL_TEXT + prompts.NOTES_TOOL_TEXT


class LookupHandLast(LookupTool):
    label = 'lookup tool, hand shown last'

    def table(self, state):
        return [prompts.table_text(state, show_hand=False)]

    def before_answer(self, state):
        return [prompts.hand_text(state)]


class LookupNumbersFirst(LookupTool):
    label = 'lookup tool, list of numbers first'

    def table(self, state):
        numbers = _comma_list(range(1, state.cfg.n_values + 1))
        return [f'NUMBERS IN THE GAME: {numbers} ({state.cfg.copies} copies of each).', prompts.table_text(state)]


class LookupBatch(LookupTool):
    label = 'lookup tool, several numbers per call'
    tools: ClassVar = {'lookup_number': lookup_numbers, 'lookup_numbers': lookup_numbers, 'write_notes': write_notes}
    tools_text = prompts.BATCH_LOOKUP_TOOL_TEXT + prompts.NOTES_TOOL_TEXT


class LookupTwelveCalls(LookupTool):
    label = 'lookup tool, twelve calls'
    max_tool_calls = 12


class LookupAllNumbers(LookupTwelveCalls):
    label = 'lookup tool, told to ask for all twelve'

    def request(self, cfg, opens_turn):
        return (f' Before your first reveal, look up every number from 1 to {cfg.n_values}, one call per number, '
                'and only then decide.' if opens_turn else '')


class LookupHandNumbers(LookupTool):
    label = 'lookup tool, told to look up the hand'

    def request(self, cfg, opens_turn):
        return ' Before your first reveal, look up every number in your hand.' if opens_turn else ''


class LookupWithIndex(LookupTool):
    label = 'lookup tool, with an index of known numbers'

    def past(self, agent, state):
        known = prompts.known_places(agent.tracker.view())
        index = ('MEMORY INDEX: numbers with at least one known copy still in play in your memory (where each copy is '
                 f"can be obtained with lookup_number): {_comma_list(known) or 'none'}")
        return [*super().past(agent, state), index]


class LookupNoInstantWin(LookupTool):
    label = 'lookup tool, no instant win in the rules'

    def rules(self, cfg):
        return prompts.rules_text(_without_instant_win(cfg))


class LookupNativeCalls(LookupTool):
    label = 'lookup tool, native function calling'
    native_tool_calls = True

    def system_prompt(self, cfg):
        return (f'{self.rules(cfg)}\n\nTOOLS: before deciding you may call the tools lookup_number and write_notes (at '
                f'most {self.max_tool_calls} calls per decision). When ready, answer with your reveal as a JSON object '
                'instead of a tool call.')


HARNESSES: dict[str, Harness] = {
    'none': NoMemory(),
    # the full log
    'full': History(),
    'full_hint': HistoryListTrios(),
    'full_opp': HistoryWithOpportunities(),
    'full_no7': HistoryNoInstantWin(),
    'interf': HistoryWithOtherTable(),
    'scratch': Scratch(),
    # a consolidated state
    'notes': Notes(),
    'ledger_inc': Ledger(),
    'ledger': LedgerFromEmpty(),
    'mem0': Mem0(),
    'oracle': Oracle(),
    'oracle_num': OracleByNumber(),
    'oracle_prob': OracleWithProbabilities(),
    'oracle_log': OracleInLogFormat(),
    'oracle_hand': OracleHandNumbers(),
    # a part of the past, selected by the harness
    'window': LastTurns(),
    'recent': SinceLastTurn(),
    'rag': HandKey(),
    'rag_all': UncappedHandKey(),
    'rag_opp': OpportunityKey(),
    'rag_opp_hand': OpportunityAndHandKey(),
    # a part of the past, selected by the agent
    'toolmem': RetrievalTools(),
    'toolall': RetrievalToolsBriefRules(),
    'toolstate': LookupTool(),
    'toolstate_handlast': LookupHandLast(),
    'toolstate_nums12': LookupNumbersFirst(),
    'toolstate_batch': LookupBatch(),
    'toolstate_12': LookupTwelveCalls(),
    'toolstate_all': LookupAllNumbers(),
    'toolstate_hand': LookupHandNumbers(),
    'toolstate_index': LookupWithIndex(),
    'toolstate_no7': LookupNoInstantWin(),
    'toolstate_fc': LookupNativeCalls(),
}


def opportunity_numbers(events: list[dict], me: int, my_hand: list[int]) -> set[int]:
    """Numbers whose three copies were seen, counting the hand and the distinct places in the log outside it."""
    taken = {event['value'] for event in events if event['type'] == 'end' and event['result'] == 'trio'}
    places: dict[int, set[str]] = {}
    for event in events:
        if event['type'] == 'reveal' and event['player'] != me:
            places.setdefault(event['value'], set()).add(event_place(event))
    return {value for value in places.keys() | set(my_hand)
            if value not in taken and my_hand.count(value) + len(places.get(value, ())) >= 3}


def _history_section(agent: LLMAgent) -> str:
    lines = turn_lines(agent.finished_events(), agent.seat)
    return 'GAME HISTORY (every public event so far, oldest first):\n' + ('\n'.join(lines) or '(no turns played yet)')


def _recent_section(agent: LLMAgent, older_events: str) -> str:
    events = agent.finished_events()
    ends = [event for event in events if event['type'] == 'end']
    last_own_turn = max((event['t'] for event in ends if event['p'] == agent.seat), default=-1)
    recent = turn_lines([event for event in events if event['t'] > last_own_turn], agent.seat)
    return (f'EVENTS SINCE YOUR LAST TURN (older events of the {len(ends)} turns played so far are {older_events}):\n'
            + ('\n'.join(recent) or '(none)'))


def _dated_reveals(events: list[dict]) -> list[tuple[int, str]]:
    """The number and the text of every past reveal, for the retrieval keys."""
    dated, reveals = [], []
    for event in events:
        if event['type'] == 'reveal':
            reveals.append(event)
        elif event['type'] == 'end':
            turn = f"Turn {event['t'] + 1} (P{event['p'] + 1})"
            taken = f"  [trio of {event['value']} taken]" if event['result'] == 'trio' else ''
            dated += [(reveal['value'], f"{turn}: {event_place(reveal)} -> {reveal['value']}{taken}")
                      for reveal in reveals]
            reveals = []
    return dated


def _without_instant_win(cfg: Config) -> Config:
    return dataclasses.replace(cfg, instant_win_value=None)


def _comma_list(numbers) -> str:
    return ', '.join(map(str, numbers))
