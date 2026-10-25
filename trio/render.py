"""Texto voltado ao LLM: regras, estado visível, histórico e memória (1-indexado)."""
from __future__ import annotations

import json
import re
from typing import Optional

from .engine import Action, Config
from .knowledge import View

ORD = {0: '', 1: '2nd ', 2: '3rd ', 3: '4th ', 4: '5th ', 5: '6th '}


def rules_text(cfg: Config) -> str:
    hs, cs = cfg.resolved()
    win = f"the first player to collect {cfg.trios_to_win} trios wins"
    if cfg.instant_win_value is not None:
        win += f"; collecting the trio of {cfg.instant_win_value} wins immediately"
    k = cfg.copies
    if cfg.teams:
        win = (f"the first TEAM to collect {cfg.trios_to_win} trios (counting both partners' trios) wins; "
               f"collecting the trio of {cfg.instant_win_value} wins immediately")
    base = _rules_core(cfg, hs, cs, win, k)
    if cfg.teams:
        base += (f"\n\nTEAMS: P1 and P3 are partners against P2 and P4. There are no center cards: all cards are in the "
                 f"hands. At the start of the game, each team secretly swaps one card: each partner chooses one card "
                 f"of their own hand and gives it face down to the other, who inserts it in sorted order without "
                 f"showing it. Every time a team wins a trio, the OTHER team makes a new secret swap. The swap is the "
                 f"ONLY communication allowed between partners. Swaps are public events but the swapped cards are "
                 f"secret: after a swap, what was known about the ends of the two swapping hands may no longer hold.")
    return base


def _rules_core(cfg, hs, cs, win, k) -> str:
    return f"""You are an expert player of TRIO, a card game of memory and deduction.

DECK: numbers 1-{cfg.n_values}, {k} copies of each ({cfg.n_values * k} cards). A TRIO = all {k} copies of one number.
GOAL: {win}.

SETUP: {cfg.n_players} players, {hs} cards each. Every hand is always kept SORTED in ascending order and is hidden from the other players. The other {cs} cards lie face down in the center at fixed positions C1..C{cs}; a center card never moves (it only disappears when it becomes part of a trio).

ON YOUR TURN you reveal cards one at a time, trying to reveal {k} equal numbers. Each reveal is one of:
- a center card: any face-down position Cx;
- the LOWEST or the HIGHEST card of any player's hand (yours or an opponent's). Only the ends of a hand can be revealed. Asking the same player for the same end again in the same turn reveals the next card in that direction (e.g. lowest twice = that player's two smallest cards).
The turn ends as soon as:
- a revealed card differs from the previous one -> failure: all cards revealed this turn go back where they were (center cards face down in the same position, hand cards back to their owners), or
- {k} equal cards have been revealed -> you win that trio and those cards leave the game.
You cannot stop voluntarily: every turn ends in a trio or a failure. Winning a trio does not give an extra turn.

All reveals are public: everyone sees each revealed card and where it came from. Remembering what was revealed, and deducing from the sorted order of the hands, is the key to winning. Revealing your own cards also gives information to your opponents."""


def src_text(ev_or_action, me: Optional[int] = None) -> str:
    """'C3' ou 'P2 lowest' / 'P2 2nd highest'."""
    if isinstance(ev_or_action, Action):
        a = ev_or_action
        if a.kind == 'C':
            return f"C{a.pos + 1}"
        return f"P{a.player + 1} {'lowest' if a.end == 'low' else 'highest'}"
    ev = ev_or_action
    if ev['kind'] == 'C':
        return f"C{ev['pos'] + 1}"
    end = 'lowest' if ev['end'] == 'low' else 'highest'
    who = f"P{ev['player'] + 1}"
    return f"{who} {ORD.get(ev['depth'], str(ev['depth'] + 1) + 'th ')}{end}"


def swap_line(ev: dict, me: int) -> str:
    a, b = ev['players']
    if me in (a, b):
        q = b if me == a else a
        gv = ev['give'].get(me, ev['give'].get(str(me)))
        got = ev['give'].get(q, ev['give'].get(str(q)))
        return (f"Swap before turn {ev['t'] + 1}: you (P{me + 1}) secretly gave your partner P{q + 1} a {gv} "
                f"and received a {got}.")
    return f"Swap before turn {ev['t'] + 1}: P{a + 1} and P{b + 1} secretly swapped one card each (values unknown)."


def turn_lines(events: list[dict], me: int) -> list[str]:
    """Agrupa eventos por turno; ignora um turno em andamento (sem 'end')."""
    lines, cur = [], []
    for ev in events:
        if ev['type'] == 'swap':
            lines.append(swap_line(ev, me))
            continue
        if ev['type'] == 'reveal':
            cur.append(f"{src_text(ev)} -> {ev['value']}")
        else:
            who = f"P{ev['p'] + 1}" + (', you' if ev['p'] == me else '')
            res = (f"TRIO of {ev['value']} won by P{ev['p'] + 1}" if ev['result'] == 'trio'
                   else "mismatch, cards returned")
            lines.append(f"Turn {ev['t'] + 1} ({who}): " + '; '.join(cur) + f"  => {res}")
            cur = []
    return lines


def table_text(st: dict) -> str:
    me = st['me']
    P = len(st['sizes'])
    sizes = ', '.join(f"P{j + 1}{' (you)' if j == me else ''}: {n}" for j, n in enumerate(st['sizes']))
    down = [f"C{i + 1}" for i, pr in enumerate(st['center_present']) if pr]
    gone = [f"C{i + 1}" for i, pr in enumerate(st['center_present']) if not pr]
    trios = '; '.join(f"P{j + 1}: {t}" for j, t in enumerate(st['trios']) if t) or 'none yet'
    cfg = st.get('cfg')
    team = ''
    if cfg is not None and cfg.teams:
        q = cfg.partner(me)
        mine = st['trios'][me] + st['trios'][q]
        theirs = [v for j, t in enumerate(st['trios']) if j not in (me, q) for v in t]
        team = (f"Your partner is P{q + 1}; your team has {len(mine)} trio(s) {mine}, the other team has "
                f"{len(theirs)} {theirs}.\n")
    s = (f"You are P{me + 1} (players P1-P{P}, turns go P1 -> P2 -> ... -> P{P} -> P1).\n" + team +
         f"Your hand (sorted, hidden from others): {st['my_hand']}\n\n"
         f"TABLE NOW\n- Hand sizes: {sizes}\n- Center cards (face down): {', '.join(down) or 'none'}")
    if gone:
        s += f"\n- Center positions already gone (taken in trios): {', '.join(gone)}"
    s += f"\n- Trios won so far: {trios}"
    return s


def memory_text(view: View) -> str:
    """Memória perfeita renderizada (condição 'oracle')."""
    me = view.me
    lines = ["PERFECT MEMORY (a complete, up-to-date record of every revealed card that is still in play):"]
    seen = [f"C{i + 1} = {v}" for i, v in sorted(view.center_known.items())]
    unseen = [f"C{i + 1}" for i, pr in enumerate(view.center_present) if pr and i not in view.center_known]
    lines.append(f"- Center cards seen: {', '.join(seen) or 'none'}; never revealed: {', '.join(unseen) or 'none'}")
    for j, arr in enumerate(view.hand_arr):
        if j == me:
            continue
        lo = []
        for x in arr:
            if x is None:
                break
            lo.append(x)
        hi = []
        for x in reversed(arr):
            if x is None:
                break
            hi.append(x)
        if len(lo) == len(arr):
            lines.append(f"- P{j + 1}: whole hand known: {arr}")
        else:
            lines.append(f"- P{j + 1} ({len(arr)} cards): lowest cards known (from the lowest): {lo or 'none'}; "
                         f"highest cards known (from the highest): {hi or 'none'}")
    return '\n'.join(lines)


def current_turn_text(st: dict, copies: int) -> str:
    rev = st['turn_revealed']
    if not rev:
        return "CURRENT TURN: it is your turn and nothing has been revealed yet. Choose your first reveal."
    # descrever a profundidade correta das revelações de mão no turno
    lt = [0] * len(st['sizes'])
    ht = [0] * len(st['sizes'])
    parts = []
    for a, v in rev:
        if a.kind == 'H':
            d = lt[a.player] if a.end == 'low' else ht[a.player]
            parts.append(f"P{a.player + 1} {ORD.get(d, '')}{'lowest' if a.end == 'low' else 'highest'} -> {v}")
            if a.end == 'low':
                lt[a.player] += 1
            else:
                ht[a.player] += 1
        else:
            parts.append(f"C{a.pos + 1} -> {v}")
    w = rev[-1][1]
    need = copies - len(rev)
    s = (f"CURRENT TURN (yours): revealed so far: {'; '.join(parts)}.\n"
         f"You need {need} more {w}{'s' if need > 1 else ''}: your next reveal must be a {w}, otherwise your turn fails.")
    face_up = [f"P{a.player + 1}'s {'lowest' if a.end == 'low' else 'highest'}" for a, v in rev if a.kind == 'H']
    if face_up:
        s += (" Hand cards revealed this turn are face up on the table, so asking the same end of the same player "
              "again reveals their next card in that direction.")
    return s


def legal_text(st: dict) -> str:
    me = st['me']
    centers = [f"C{a.pos + 1}" for a in st['legal'] if a.kind == 'C']
    hands = sorted({a.player for a in st['legal'] if a.kind == 'H'})
    hs = ', '.join(f"P{j + 1}{' (you)' if j == me else ''}" for j in hands)
    return (f"Legal reveals now: center {', '.join(centers) or '(none)'}; lowest or highest of {hs or '(none)'}.")


ANSWER_SPEC = ('Answer with ONE JSON object on the last line, e.g. {"reveal": "C4", "why": "..."} or '
               '{"reveal": "P3", "end": "highest", "why": "..."}. Keep "why" under 25 words.')


def json_objects(text: str) -> list[dict]:
    """Todos os objetos JSON de nível superior (chaves balanceadas) no texto."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text or ''):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}' and depth > 0:
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    if isinstance(obj, dict):
                        out.append(obj)
                except json.JSONDecodeError:
                    pass
    return out


def parse_action(text: str, st: dict) -> tuple[Optional[Action], Optional[dict], str]:
    """Extrai a ação do último objeto JSON da resposta. Retorna (ação|None, json|None, erro)."""
    obj = None
    for cand in reversed(json_objects(text)):
        if 'reveal' in cand:
            obj = cand
            break
    if obj is None:
        return None, None, 'no JSON object with a "reveal" field found'
    r = str(obj.get('reveal', '')).strip().upper().replace(' ', '')
    m = re.fullmatch(r'C(\d+)', r)
    if m:
        a = Action.center(int(m.group(1)) - 1)
    else:
        m = re.fullmatch(r'P(\d+)(?:\(YOU\))?(LOWEST|HIGHEST|LOW|HIGH)?', r)
        if not m:
            return None, obj, f'could not parse reveal={obj.get("reveal")!r}'
        end = (m.group(2) or str(obj.get('end', ''))).strip().lower()
        end = 'low' if end.startswith('low') else 'high' if end.startswith('high') else ''
        if not end:
            return None, obj, 'missing "end" (lowest/highest) for a hand reveal'
        a = Action.hand(int(m.group(1)) - 1, end)
    if a not in st['legal']:
        return None, obj, f'illegal reveal {src_text(a)} (not available now)'
    return a, obj, ''


# ---------------------------------------------------------------------- harness com ferramentas
def rules_sections(cfg: Config) -> dict:
    """Livro de regras dividido por tópico (para a ferramenta `rules`)."""
    paras = rules_text(cfg).split('\n\n')
    sec = {'goal': paras[1], 'setup': paras[2], 'turn': paras[3], 'information': paras[4]}
    sec['all'] = '\n\n'.join(paras[1:])
    return sec


def brief_rules_text(cfg: Config) -> str:
    return (f"You are playing TRIO, a card game of memory and deduction (numbers 1-{cfg.n_values}, {cfg.copies} copies "
            f"each). On your turn you reveal cards one at a time (center cards or the lowest/highest card of a hand) "
            f"trying to reveal {cfg.copies} equal numbers. The full rulebook is NOT shown here: read it with the "
            f"`rules` tool whenever you need it.")


def tools_text(with_rules: bool, state: bool = False, batch: bool = False, max_calls: int = 6) -> str:
    s = ("TOOLS: before deciding you may call tools, one per message, by answering with ONE JSON object on the last "
         "line: {\"tool\": \"<name>\", \"args\": {...}}. The result is shown to you and you are asked again. "
         "Available tools:\n")
    if state and batch:
        s += ("- lookup_numbers {\"numbers\": [n1, n2, ...]}: returns, from a perfect and up-to-date memory of this game, "
              "for each number listed (any subset of the numbers in the game, in one call), every known copy still in "
              "play and where it can be revealed from (centre position or hand end), plus the centre positions never "
              "revealed.\n")
    elif state:
        s += ("- lookup_number {\"number\": n}: returns, from a perfect and up-to-date memory of this game, every known "
              "copy of number n still in play and where it can be revealed from (centre position or hand end), plus "
              "the centre positions never revealed.\n")
    else:
        s += ("- search_history {\"query\": \"...\"}: searches the log of ALL past reveals of this game and returns the "
              "events that best match the words/numbers of the query (exact word match), e.g. \"7\", \"C5\", \"P2 highest\".\n"
              "- read_turns {\"from\": a, \"to\": b}: returns the full log of turns a..b (at most 15 turns per call).\n")
    s += (
          "- write_notes {\"text\": \"...\"}: replaces your notepad (max 1500 characters); the notepad is shown to you "
          "at every decision for the rest of the game.\n")
    if with_rules:
        s += ("- rules {\"topic\": \"goal|setup|turn|information|all\"}: returns that section of the rulebook.\n")
    s += f"You may use at most {max_calls} tool calls per decision. When ready, answer with your reveal instead of a tool call."
    return s


def reveal_lines(events: list[dict], me: int) -> list[str]:
    """Uma linha por revelação, com o desfecho do turno (para a busca)."""
    out, cur = [], []
    for ev in events:
        if ev['type'] == 'swap':
            continue
        if ev['type'] == 'reveal':
            cur.append(ev)
        else:
            res = (f"TRIO of {ev['value']} won by P{ev['p'] + 1}, those cards left the game" if ev['result'] == 'trio'
                   else "mismatch, cards returned")
            who = f"P{ev['p'] + 1}" + (', you' if ev['p'] == me else '')
            for r in cur:
                out.append(f"Turn {ev['t'] + 1} ({who}) reveal #{r['k']}: {src_text(r)} -> {r['value']}  [turn result: {res}]")
            cur = []
    return out


def memory_by_number_text(view: View) -> str:
    """Memória perfeita indexada por número (condição 'oracle_num'): onde estão as cópias conhecidas de cada número."""
    me = view.me
    where: dict = {}
    for i, v in sorted(view.center_known.items()):
        where.setdefault(v, []).append(f"C{i + 1}")
    for j, arr in enumerate(view.hand_arr):
        n = len(arr)
        who = 'your' if j == me else f"P{j + 1}"
        for d, x in enumerate(arr):
            if x is None:
                continue
            by_low = all(y is not None for y in arr[:d + 1])
            by_high = all(y is not None for y in arr[d:])
            e = n - 1 - d
            if by_low and (not by_high or d <= e):
                where.setdefault(x, []).append(f"{who} {ORD.get(d, str(d + 1) + 'th ')}lowest")
            elif by_high:
                where.setdefault(x, []).append(f"{who} {ORD.get(e, str(e + 1) + 'th ')}highest")
    lines = ["PERFECT MEMORY, INDEXED BY NUMBER (every known copy of each number still in play and where it can be "
             "revealed from; a '2nd lowest' card is reached by revealing that hand's lowest card first):"]
    for v in sorted(where):
        if v not in view.claimed:
            lines.append(f"- {v}: " + '; '.join(where[v]))
    unseen = [f"C{i + 1}" for i, pr in enumerate(view.center_present) if pr and i not in view.center_known]
    lines.append(f"- never revealed center positions: {', '.join(unseen) or 'none'}")
    return '\n'.join(lines)
