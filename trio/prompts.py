"""The text shown to the models. Players and center positions count from 1. The wording is part of the experiment."""

from __future__ import annotations

from .bots import PlayerState
from .engine import Action, Config
from .knowledge import View

DEPTH_NAMES = ['', '2nd ', '3rd ', '4th ', '5th ', '6th ']
END_NAMES = {'low': 'lowest', 'high': 'highest'}
NOTES_LIMIT = 1500

ANSWER_FORMAT = ('Answer with ONE JSON object on the last line, e.g. {"reveal": "C4", "why": "..."} or '
                 '{"reveal": "P3", "end": "highest", "why": "..."}. Keep "why" under 25 words.')


def rules_text(cfg: Config) -> str:
    hand_size, center_size = cfg.deal_sizes()
    text = f"""You are an expert player of TRIO, a card game of memory and deduction.

DECK: numbers 1-{cfg.n_values}, {cfg.copies} copies of each ({cfg.n_values * cfg.copies} cards). A TRIO = all \
{cfg.copies} copies of one number.
GOAL: {_goal_text(cfg)}.

SETUP: {cfg.n_players} players, {hand_size} cards each. Every hand is always kept SORTED in ascending order and is \
hidden from the other players. The other {center_size} cards lie face down in the center at fixed positions \
C1..C{center_size}; a center card never moves (it only disappears when it becomes part of a trio).

ON YOUR TURN you reveal cards one at a time, trying to reveal {cfg.copies} equal numbers. Each reveal is one of:
- a center card: any face-down position Cx;
- the LOWEST or the HIGHEST card of any player's hand (yours or an opponent's). Only the ends of a hand can be \
revealed. Asking the same player for the same end again in the same turn reveals the next card in that direction \
(e.g. lowest twice = that player's two smallest cards).
The turn ends as soon as:
- a revealed card differs from the previous one -> failure: all cards revealed this turn go back where they were \
(center cards face down in the same position, hand cards back to their owners), or
- {cfg.copies} equal cards have been revealed -> you win that trio and those cards leave the game.
You cannot stop voluntarily: every turn ends in a trio or a failure. Winning a trio does not give an extra turn.

All reveals are public: everyone sees each revealed card and where it came from. Remembering what was revealed, and \
deducing from the sorted order of the hands, is the key to winning. Revealing your own cards also gives information \
to your opponents."""
    return text + _teams_text() if cfg.teams else text


def _goal_text(cfg: Config) -> str:
    if cfg.teams:
        return (f"the first TEAM to collect {cfg.trios_to_win} trios (counting both partners' trios) wins; "
                f"collecting the trio of {cfg.instant_win_value} wins immediately")
    goal = f'the first player to collect {cfg.trios_to_win} trios wins'
    if cfg.instant_win_value is not None:
        goal += f'; collecting the trio of {cfg.instant_win_value} wins immediately'
    return goal


def _teams_text() -> str:
    return ('\n\nTEAMS: P1 and P3 are partners against P2 and P4. There are no center cards: all cards are in the '
            'hands. At the start of the game, each team secretly swaps one card: each partner chooses one card '
            'of their own hand and gives it face down to the other, who inserts it in sorted order without '
            'showing it. Every time a team wins a trio, the OTHER team makes a new secret swap. The swap is the '
            'ONLY communication allowed between partners. Swaps are public events but the swapped cards are '
            'secret: after a swap, what was known about the ends of the two swapping hands may no longer hold.')


def brief_rules_text(cfg: Config) -> str:
    return (f'You are playing TRIO, a card game of memory and deduction (numbers 1-{cfg.n_values}, {cfg.copies} copies '
            f'each). On your turn you reveal cards one at a time (center cards or the lowest/highest card of a hand) '
            f'trying to reveal {cfg.copies} equal numbers. The full rulebook is NOT shown here: read it with the '
            f'`rules` tool whenever you need it.')


def rules_sections(cfg: Config) -> dict[str, str]:
    """The rulebook by topic, for the `rules` tool."""
    _, goal, setup, turn, information = rules_text(cfg).split('\n\n')
    return {'goal': goal, 'setup': setup, 'turn': turn, 'information': information,
            'all': f'{goal}\n\n{setup}\n\n{turn}\n\n{information}'}


def place_text(action: Action, depth: int = 0) -> str:
    """'C3', 'P2 lowest' or 'P2 2nd highest'."""
    if action.kind == 'C':
        return f'C{action.pos + 1}'
    return f'P{action.player + 1} {depth_name(depth)}{END_NAMES[action.end]}'


def depth_name(depth: int) -> str:
    return DEPTH_NAMES[depth] if depth < len(DEPTH_NAMES) else f'{depth + 1}th '


def event_place(event: dict) -> str:
    return place_text(Action(event['kind'], event['pos'], event['player'], event['end']), event['depth'])


def hand_text(state: PlayerState) -> str:
    return f'Your hand (sorted, hidden from others): {state.my_hand}'


def table_text(state: PlayerState, show_hand: bool = True) -> str:
    n_players = len(state.sizes)
    sizes = ', '.join(f"P{player + 1}{' (you)' if player == state.me else ''}: {size}"
                      for player, size in enumerate(state.sizes))
    face_down = [f'C{pos + 1}' for pos, present in enumerate(state.center_present) if present]
    gone = [f'C{pos + 1}' for pos, present in enumerate(state.center_present) if not present]
    trios = '; '.join(f'P{player + 1}: {won}' for player, won in enumerate(state.trios) if won)
    lines = [f'You are P{state.me + 1} (players P1-P{n_players}, turns go P1 -> P2 -> ... -> P{n_players} -> P1).']
    if state.cfg.teams:
        lines.append(_teams_score_text(state))
    if show_hand:
        lines += [hand_text(state), '']
    lines += ['TABLE NOW',
              f'- Hand sizes: {sizes}',
              f"- Center cards (face down): {', '.join(face_down) or 'none'}"]
    if gone:
        lines.append(f"- Center positions already gone (taken in trios): {', '.join(gone)}")
    lines.append(f"- Trios won so far: {trios or 'none yet'}")
    return '\n'.join(lines)


def _teams_score_text(state: PlayerState) -> str:
    partner = state.cfg.partner(state.me)
    ours = state.trios[state.me] + state.trios[partner]
    theirs = [value for player, won in enumerate(state.trios) if player not in (state.me, partner) for value in won]
    return (f'Your partner is P{partner + 1}; your team has {len(ours)} trio(s) {ours}, the other team has '
            f'{len(theirs)} {theirs}.')


def current_turn_text(state: PlayerState) -> str:
    if not state.revealed:
        return 'CURRENT TURN: it is your turn and nothing has been revealed yet. Choose your first reveal.'
    reveals, ends_shown = [], []
    for action, value in state.revealed:
        depth = 0
        if action.kind == 'H':
            end = f"P{action.player + 1}'s {END_NAMES[action.end]}"
            depth = ends_shown.count(end)
            ends_shown.append(end)
        reveals.append(f'{place_text(action, depth)} -> {value}')
    target = state.revealed[-1][1]
    missing = state.cfg.copies - len(state.revealed)
    text = (f"CURRENT TURN (yours): revealed so far: {'; '.join(reveals)}.\n"
            f"You need {missing} more {target}{'s' if missing > 1 else ''}: your next reveal must be a {target}, "
            f'otherwise your turn fails.')
    if ends_shown:
        text += (' Hand cards revealed this turn are face up on the table, so asking the same end of the same player '
                 'again reveals their next card in that direction.')
    return text


def legal_text(state: PlayerState) -> str:
    center = [f'C{action.pos + 1}' for action in state.legal if action.kind == 'C']
    players = sorted({action.player for action in state.legal if action.kind == 'H'})
    hands = [f"P{player + 1}{' (you)' if player == state.me else ''}" for player in players]
    return (f"Legal reveals now: center {', '.join(center) or '(none)'}; "
            f"lowest or highest of {', '.join(hands) or '(none)'}.")


def turn_lines(events: list[dict], me: int) -> list[str]:
    """One line per finished turn or swap."""
    lines, reveals = [], []
    for event in events:
        if event['type'] == 'swap':
            lines.append(_swap_line(event, me))
        elif event['type'] == 'reveal':
            reveals.append(f"{event_place(event)} -> {event['value']}")
        else:
            result = (f"TRIO of {event['value']} won by P{event['p'] + 1}" if event['result'] == 'trio'
                      else 'mismatch, cards returned')
            lines.append(f"Turn {event['t'] + 1} ({_actor(event, me)}): {'; '.join(reveals)}  => {result}")
            reveals = []
    return lines


def reveal_lines(events: list[dict], me: int) -> list[str]:
    """One line per reveal, with the result of its turn, for the search tool."""
    lines, reveals = [], []
    for event in events:
        if event['type'] == 'reveal':
            reveals.append(event)
        elif event['type'] == 'end':
            result = (f"TRIO of {event['value']} won by P{event['p'] + 1}, those cards left the game"
                      if event['result'] == 'trio' else 'mismatch, cards returned')
            lines += [f"Turn {event['t'] + 1} ({_actor(event, me)}) reveal #{reveal['k']}: "
                      f"{event_place(reveal)} -> {reveal['value']}  [turn result: {result}]" for reveal in reveals]
            reveals = []
    return lines


def _actor(event: dict, me: int) -> str:
    return f"P{event['p'] + 1}" + (', you' if event['p'] == me else '')


def _swap_line(event: dict, me: int) -> str:
    a, b = event['players']
    when = f"Swap before turn {event['t'] + 1}"
    if me not in (a, b):
        return f'{when}: P{a + 1} and P{b + 1} secretly swapped one card each (values unknown).'
    partner = b if me == a else a
    return (f"{when}: you (P{me + 1}) secretly gave your partner P{partner + 1} a {event['give'][me]} "
            f"and received a {event['give'][partner]}.")


def memory_text(view: View) -> str:
    """Every known card, by place."""
    seen = [f'C{pos + 1} = {value}' for pos, value in view.center_known.items()]
    lines = ['PERFECT MEMORY (a complete, up-to-date record of every revealed card that is still in play):',
             f"- Center cards seen: {', '.join(seen) or 'none'}; never revealed: {_never_revealed(view)}"]
    for player, hand in enumerate(view.hands):
        if player == view.me:
            continue
        low, high = _known_run(hand), _known_run(hand[::-1])
        if len(low) == len(hand):
            lines.append(f'- P{player + 1}: whole hand known: {hand}')
        else:
            lines.append(f"- P{player + 1} ({len(hand)} cards): lowest cards known (from the lowest): {low or 'none'}; "
                         f"highest cards known (from the highest): {high or 'none'}")
    return '\n'.join(lines)


def _known_run(hand: list[int | None]) -> list[int]:
    return hand[:hand.index(None)] if None in hand else list(hand)


def _never_revealed(view: View) -> str:
    hidden = [f'C{pos + 1}' for pos, present in enumerate(view.center_present)
              if present and pos not in view.center_known]
    return ', '.join(hidden) or 'none'


def known_places(view: View) -> dict[int, list[str]]:
    """The places of the known copies of each number still in play, reached from the nearest end of each hand."""
    places: dict[int, list[str]] = {}
    for pos, value in view.center_known.items():
        places.setdefault(value, []).append(f'C{pos + 1}')
    for player, hand in enumerate(view.hands):
        owner = 'your' if player == view.me else f'P{player + 1}'
        from_low, from_high = len(_known_run(hand)), len(_known_run(hand[::-1]))
        for depth, value in enumerate(hand):
            depth_from_high = len(hand) - 1 - depth
            reached_low, reached_high = depth < from_low, depth_from_high < from_high
            if reached_low and (not reached_high or depth <= depth_from_high):
                places.setdefault(value, []).append(f'{owner} {depth_name(depth)}lowest')
            elif reached_high:
                places.setdefault(value, []).append(f'{owner} {depth_name(depth_from_high)}highest')
    return {value: places[value] for value in sorted(places) if value not in view.claimed}


NUMBER_INDEX_TITLE = ("PERFECT MEMORY, INDEXED BY NUMBER (every known copy of each number{which} still in play and "
                      "where it can be revealed from; a '2nd lowest' card is reached by revealing that hand's lowest "
                      "card first):")


def number_line(value: int, places: list[str]) -> str:
    return f"- {value}: {'; '.join(places) or 'no known copy still in play'}"


def never_revealed_line(view: View) -> str:
    return f'- never revealed center positions: {_never_revealed(view)}'


def memory_by_number_text(view: View) -> str:
    lines = [number_line(value, places) for value, places in known_places(view).items()]
    return '\n'.join([NUMBER_INDEX_TITLE.format(which=''), *lines, never_revealed_line(view)])


TOOL_CALL_FORMAT = ('TOOLS: before deciding you may call tools, one per message, by answering with ONE JSON object on '
                    'the last line: {"tool": "<name>", "args": {...}}. The result is shown to you and you are asked '
                    'again. Available tools:\n')
SEARCH_TOOL_TEXT = ('- search_history {"query": "..."}: searches the log of ALL past reveals of this game and returns '
                    'the events that best match the words/numbers of the query (exact word match), e.g. "7", "C5", "P2 '
                    'highest".\n'
                    '- read_turns {"from": a, "to": b}: returns the full log of turns a..b (at most 15 turns per '
                    'call).\n')
LOOKUP_TOOL_TEXT = ('- lookup_number {"number": n}: returns, from a perfect and up-to-date memory of this game, every '
                    'known copy of number n still in play and where it can be revealed from (centre position or hand '
                    'end), plus the centre positions never revealed.\n')
BATCH_LOOKUP_TOOL_TEXT = ('- lookup_numbers {"numbers": [n1, n2, ...]}: returns, from a perfect and up-to-date memory '
                          'of this game, for each number listed (any subset of the numbers in the game, in one call), '
                          'every known copy still in play and where it can be revealed from (centre position or hand '
                          'end), plus the centre positions never revealed.\n')
NOTES_TOOL_TEXT = ('- write_notes {"text": "..."}: replaces your notepad (max 1500 characters); the notepad is shown '
                   'to you at every decision for the rest of the game.\n')
RULES_TOOL_TEXT = '- rules {"topic": "goal|setup|turn|information|all"}: returns that section of the rulebook.\n'


def tools_text(tools: str, max_calls: int) -> str:
    return (f'{TOOL_CALL_FORMAT}{tools}You may use at most {max_calls} tool calls per decision. When ready, answer '
            'with your reveal instead of a tool call.')


NATIVE_TOOLS = [
    {'name': 'lookup_number',
     'description': 'Returns, from a perfect and up-to-date memory of this game, every known copy of number n still in '
                    'play and where it can be revealed from (centre position or hand end), plus the centre positions '
                    'never revealed.',
     'parameters': {'type': 'object', 'properties': {'number': {'type': 'integer'}}, 'required': ['number']}},
    {'name': 'write_notes',
     'description': 'Replaces your notepad (max 1500 characters); the notepad is shown to you at every decision for '
                    'the rest of the game.',
     'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}},
]
