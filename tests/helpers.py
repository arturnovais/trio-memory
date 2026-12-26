"""Shared by the tests: games built by hand, scripted games and a model with fixed answers."""

from __future__ import annotations

from collections.abc import Sequence

from trio.backends import Backend, Reply
from trio.bots import Agent, player_state
from trio.engine import Action, Config, TrioGame
from trio.runner import step


class ScriptedModel(Backend):
    """Gives the listed answers in order and keeps the prompts it was asked."""

    name = 'scripted'

    def __init__(self, answers: Sequence[str] = ()):
        self.answers = list(answers)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> Reply:
        self.prompts.append((system, user))
        return Reply(self.answers.pop(0))


def small_game() -> TrioGame:
    game = TrioGame(Config(n_players=3), seed=1)
    game.hands = [[2, 2, 5], [3, 8, 9], [2, 7, 12]]
    game.center = [4, 2, 6]
    game.current = 0
    return game


def play(game: TrioGame, actions: Sequence[Action], observers: Sequence) -> str | None:
    result = None
    for action in actions:
        result = step(game, action, observers)
    return result


def play_out(game: TrioGame, agents: Sequence[Agent], observers: Sequence, after_step) -> None:
    for seat, agent in enumerate(agents):
        agent.reset(game, seat)
    while not game.done:
        action = agents[game.current].act(player_state(game, game.current))
        step(game, action, [*agents, *observers])
        after_step()
