"""Team games: two seats of an LLM agent with the history against two scripted agents with a perfect memory.

    python -m experiments.run_team_games --group main
    python -m experiments.run_team_games --model gemini:gemini-3.8-flash:low --mode llm2_heur --deals 0-99
"""

from __future__ import annotations

import argparse
import random
import time

from trio.agent import LLMAgent, append_jsonl
from trio.backends import make_backend
from trio.bots import MemoryBot, PlayerState, swap_random, swap_single
from trio.engine import Config
from trio.paths import TEAM_CALLS, TEAM_GAMES
from trio.runner import play_game, seat_summary

from .jobs import finished, load_runs, parse_ids, run_jobs

CONFIG = Config(n_players=4, hand_size=9, center_size=0, teams=True)
CONDITION = 'full'
MODES = {
    'llm2': 'two LLM agents that choose their own swaps',
    'llm2_heur': 'two LLM agents, each forced to give a number held once',
    'llm2_rand': 'two LLM agents, each forced to give a random card',
    'llm_bot': 'one LLM agent, which chooses its swaps, and a scripted partner',
}
FORCED_SWAPS = {'llm2_heur': swap_single, 'llm2_rand': swap_random}


class ForcedSwapAgent(LLMAgent):
    """An LLM agent whose swaps follow a fixed policy."""

    def __init__(self, *args, policy, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy = policy

    def choose_swap(self, state: PlayerState) -> int:
        return self.policy(state.my_hand, random.Random(state.turn * 7 + self.seat))


def play(spec: str, mode: str, deal: int) -> dict:
    team = [_llm_agent(spec, mode, deal), MemoryBot(seed=deal * 10 + 2) if mode == 'llm_bot'
            else _llm_agent(spec, mode, deal)]
    seats = {0: team[0]} if mode == 'llm_bot' else {0: team[0], 2: team[1]}
    start = time.time()
    game = play_game(CONFIG, deal, [team[0], MemoryBot(seed=deal * 10 + 1), team[1], MemoryBot(seed=deal * 10 + 3)])
    summaries = {seat: seat_summary(game, seat) for seat in seats}
    trios = [len(won) for won in game['trios']]
    return {'llm': spec, 'mode': mode, 'cond': CONDITION, 'seed': deal, 'win_A': summaries[0]['win'],
            'trios_A': trios[0] + trios[2], 'trios_B': trios[1] + trios[3], 'n_turns': game['n_turns'],
            'swaps': game['swaps'], 'trios_all': game['trios'],
            'swap_log': {seat: agent.swap_log for seat, agent in seats.items()}, 'seat': summaries,
            'cost': sum(agent.cost for agent in seats.values()), 'secs': round(time.time() - start, 1)}


def _llm_agent(spec: str, mode: str, deal: int) -> LLMAgent:
    backend = make_backend(spec)
    if mode in FORCED_SWAPS:
        return ForcedSwapAgent(backend, CONDITION, log_path=TEAM_CALLS, seed=deal, policy=FORCED_SWAPS[mode])
    return LLMAgent(backend, CONDITION, log_path=TEAM_CALLS, seed=deal)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--group', help='run every row of this group in team_runs.csv')
    parser.add_argument('--model', help='model spec, see trio/models.py')
    parser.add_argument('--mode', choices=MODES, help='; '.join(f'{mode}: {text}' for mode, text in MODES.items()))
    parser.add_argument('--deals', default='0-9', help='seeds of the deals, for example 0-99')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    runs = load_runs('team_runs.csv', args.group) if args.group else [
        {'model': args.model, 'mode': args.mode, 'deals': args.deals}]
    done = finished(TEAM_GAMES, lambda r: (r['llm'], r['mode'], r['seed']))
    jobs = [(run['model'], run['mode'], deal) for run in runs for deal in sorted(parse_ids(run['deals']))
            if (run['model'], run['mode'], deal) not in done]
    run_jobs(jobs, lambda *job: append_jsonl(TEAM_GAMES, play(*job)), args.workers)


if __name__ == '__main__':
    main()
