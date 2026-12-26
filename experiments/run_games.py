"""Complete games of an LLM agent against scripted agents with a perfect memory. Finished games are skipped.

    python -m experiments.run_games --group main
    python -m experiments.run_games --model gemini:gemini-3.8-flash:low --condition toolstate --deals 0-29
"""

from __future__ import annotations

import argparse
import time

from trio.agent import LLMAgent, append_jsonl
from trio.backends import make_backend
from trio.bots import MemoryBot
from trio.engine import Config
from trio.harnesses import HARNESSES
from trio.paths import GAME_CALLS, GAMES
from trio.runner import play_game, seat_summary

from .jobs import finished, load_runs, parse_ids, run_jobs

CONFIG = Config(n_players=4)


def play(spec: str, condition: str, deal: int, tag: str) -> dict:
    agent = LLMAgent(make_backend(spec), condition, log_path=GAME_CALLS, seed=deal)
    opponents = [MemoryBot(seed=deal * 31 + seat) for seat in range(1, CONFIG.n_players)]
    start = time.time()
    game = play_game(CONFIG, deal, [agent, *opponents])
    return {**seat_summary(game, 0), 'llm': spec, 'cond': condition, 'cfg': CONFIG.tag(), 'seed': deal,
            'opp': 'perfect', 'tag': tag, 'cost': agent.cost, 'n_calls': agent.n_calls, 'n_invalid': agent.n_invalid,
            'tool_counts': agent.tool_counts, 'secs': round(time.time() - start, 1), 'trios_all': game['trios'],
            'winner': game['winner'], 'decisions': [d for d in game['decisions'] if d['p'] == 0],
            'turn_recs': [t for t in game['turns'] if t['p'] == 0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--group', help='run every row of this group in game_runs.csv')
    parser.add_argument('--model', help='model spec, see trio/models.py')
    parser.add_argument('--condition', choices=HARNESSES)
    parser.add_argument('--deals', default='0-9', help='seeds of the deals, for example 0-29')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    runs = load_runs('game_runs.csv', args.group) if args.group else [
        {'model': args.model, 'condition': args.condition, 'deals': args.deals}]
    done = finished(GAMES, lambda r: (r['llm'], r['cond'], r['seed']))
    jobs = [(run['model'], run['condition'], deal, 'main') for run in runs for deal in sorted(parse_ids(run['deals']))
            if (run['model'], run['condition'], deal) not in done]
    run_jobs(jobs, lambda *job: append_jsonl(GAMES, play(*job)), args.workers)


if __name__ == '__main__':
    main()
