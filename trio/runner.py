"""Plays complete games and scores every decision against a perfect memory."""

from __future__ import annotations

from collections.abc import Iterable

from .bots import Agent, PlayerState, player_state
from .engine import Action, Config, TrioGame
from .knowledge import KnowledgeTracker, View, guaranteed_numbers, known_value


def step(game: TrioGame, action: Action, observers: Iterable) -> str | None:
    """Play one action and show the new public events to every observer."""
    first_new = len(game.events)
    result = game.step(action)
    _announce(game.events[first_new:], observers)
    return result


def _announce(events: list[dict], observers: Iterable) -> None:
    for event in events:
        for observer in observers:
            observer.observe(event)


def play_game(cfg: Config, seed: int, agents: list[Agent]) -> dict:
    """Play one game and return its log, with one record per decision and per turn."""
    game = TrioGame(cfg, seed)
    for seat, agent in enumerate(agents):
        agent.reset(game, seat)
    trackers = [KnowledgeTracker(game, seat) for seat in range(cfg.n_players)]
    observers = [*agents, *trackers]
    decisions, turns, swaps = [], [], []
    while not game.done:
        while game.pending_swaps:
            swaps += _swap(game, game.pending_swaps.pop(0), agents, observers)
        seat = game.current
        state = player_state(game, seat)
        view = trackers[seat].view()
        if not state.revealed:
            turns.append({'turn': game.turn, 'p': seat, 'guaranteed': guaranteed_numbers(view, state.progress),
                          'n_reveals': 0})
        action = agents[seat].act(state)
        decision = score_decision(view, state, action)
        decision['value'] = game.value_of(action)
        decisions.append(decision)
        result = step(game, action, observers)
        turns[-1]['n_reveals'] += 1
        if result is not None:
            turns[-1]['result'] = result
            turns[-1]['trio_value'] = decision['value'] if result == 'trio' else None
            turns[-1]['missed_guaranteed'] = bool(turns[-1]['guaranteed']) and result != 'trio'
    return {'seed': seed, 'cfg': cfg.tag(), 'winner': game.winner, 'n_turns': game.turn, 'teams': cfg.teams,
            'trios': game.trios, 'agents': [agent.name for agent in agents],
            'decisions': decisions, 'turns': turns, 'events': game.events, 'swaps': swaps}


def _swap(game: TrioGame, team: int, agents: list[Agent], observers: list) -> list[dict]:
    """Let both partners of a team choose a card, and record what each choice did to their hands."""
    seats = [seat for seat in range(game.cfg.n_players) if game.cfg.team_of(seat) == team]
    give = {seat: agents[seat].choose_swap(player_state(game, seat)) for seat in seats}
    records = [{'turn': game.turn, 'giver': seat, 'value': give[seat],
                'giver_count': game.hands[seat].count(give[seat]),
                'receiver_had': game.hands[game.cfg.partner(seat)].count(give[seat]),
                'agent': agents[seat].name} for seat in seats]
    _announce([game.swap(team, give)], observers)
    return records


def score_decision(view: View, state: PlayerState, action: Action) -> dict:
    """Compare one reveal with what a perfect memory knows. After the first card, the target is its number."""
    known = known_value(view, action, state.progress)
    target = state.revealed[-1][1] if state.revealed else None
    record = {'turn': state.turn, 'p': state.me, 'k': len(state.revealed) + 1, 'kind': action.kind,
              'own': action.kind == 'H' and action.player == state.me, 'known_value': known, 'target': target}
    if target is not None:
        record['known_mismatch'] = known is not None and known != target
    return record


def seat_summary(game: dict, seat: int) -> dict:
    """Totals of one seat over a game, as stored in the logs."""
    decisions = [d for d in game['decisions'] if d['p'] == seat]
    later = [d for d in decisions if d['target'] is not None]
    turns = [t for t in game['turns'] if t['p'] == seat]
    guaranteed = [t for t in turns if t['guaranteed']]
    winner = game['winner']
    won = winner is not None and (winner % 2 == seat % 2 if game['teams'] else winner == seat)
    return {
        'win': int(won), 'trios': len(game['trios'][seat]), 'turns': len(turns),
        'trio_turns': sum(t['result'] == 'trio' for t in turns),
        'mid_decisions': len(later),
        'known_mismatch': sum(d['known_mismatch'] for d in later),
        'guaranteed_turns': len(guaranteed),
        'missed_guaranteed': sum(t['missed_guaranteed'] for t in guaranteed),
        'n_turns_game': game['n_turns'],
    }
