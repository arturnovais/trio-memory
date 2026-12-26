"""Run every experiment with scripted agents. It needs no model and gives the same records each time.

    python -m experiments.scripted games      # one agent with a limited memory against perfect memories
    python -m experiments.scripted exam       # agents with a limited memory take the exam
    python -m experiments.scripted keys       # a perfect memory that only sees the numbers of a retrieval key
    python -m experiments.scripted lookups    # the same, with the numbers that a lookup policy asks for
    python -m experiments.scripted teams      # team games by swap policy
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from trio import paths
from trio.bots import KeyedMemoryBot, MemoryBot, RandomBot, SwapPolicy, swap_mixed, swap_random, swap_seven, swap_single
from trio.engine import Config, TrioGame
from trio.exam import load_items, play_scripted, replay, start_game
from trio.harnesses import opportunity_numbers
from trio.runner import play_game, seat_summary

GAME_WINDOWS = ('random', 0, 1, 2, 4, 8, 16, 32, None)
EXAM_WINDOWS = ('random', 0, 4, 8, 16, 32, None)
KEYS = ('perfect', 'hand', 'goal7', 'hand7', 'opp')
LOOKUP_POLICIES = ('hand6', 'hand3', 'rand6', 'opp6', 'all12')
EXAM_REPEATS = range(5)
TEAM_CONFIG = Config(n_players=4, hand_size=9, center_size=0, teams=True)

# The swap policy of each partner of team A. The other team always gives a number held once.
SWAP_POLICIES: dict[str, tuple[SwapPolicy, SwapPolicy]] = {
    'single': (swap_single, swap_single),
    'random': (swap_random, swap_random),
    'focal7': (swap_seven(swap_single), swap_seven(swap_single)),
    'focal7_rand': (swap_seven(swap_random), swap_seven(swap_random)),
    'focal7_asym': (swap_seven(swap_single), swap_single),
}
MIXED_SWAP_POLICIES = {f'mix:{seven}:{pair}': (swap_mixed(seven, pair), swap_mixed(seven, pair))
                       for seven in (0.0, 0.25, 0.5, 0.75, 1.0) for pair in (0.0, 0.2, 0.4, 0.6)}


def play_with_window(n_players: int, window: int | str | None, seed: int, opponents: str) -> dict:
    cfg = Config(n_players=n_players)
    agent = RandomBot(seed) if window == 'random' else MemoryBot(window, seed=seed)
    others = [MemoryBot(None if opponents == 'perfect' else 0, seed=seed * 31 + seat) for seat in range(1, n_players)]
    summary = seat_summary(play_game(cfg, seed, [agent, *others]), 0)
    return {**summary, 'P': n_players, 'cfg': cfg.tag(), 'W': str(window), 'seed': seed, 'opp': opponents}


def take_exam_with_window(exam_set: str, item: dict, window: int | str | None, rep: int) -> dict:
    agent = RandomBot(rep) if window == 'random' else MemoryBot(window, seed=1000 * rep + item['id'])
    end = play_scripted(item, agent)
    success = end['result'] == 'trio'
    return {'set': exam_set, 'id': item['id'], 'age_bin': item['age_bin'], 'policy': str(window), 'rep': rep,
            'success': success, 'guaranteed_trio': success and end['value'] in item['guaranteed']}


def take_exam_with_key(item: dict, key: str, rep: int) -> dict:
    game = start_game(item)
    replay(game, item, [])
    hand = game.hands[item['seat']]
    numbers = {'perfect': range(1, game.cfg.n_values + 1), 'hand': hand, 'goal7': [7], 'hand7': [*hand, 7],
               'opp': opportunity_numbers(game.events, item['seat'], hand)}[key]
    end = play_scripted(item, KeyedMemoryBot(numbers, seed=1000 * rep + item['id']))
    return {'id': item['id'], 'age_turns': item['age_turns'], 'key': key, 'rep': rep,
            'success': end['result'] == 'trio', 'g_in_hand': any(value in hand for value in item['guaranteed'])}


def take_exam_with_lookups(item: dict, policy: str, rep: int) -> dict:
    """The agent also sees the numbers revealed since its last turn, as an LLM agent with the lookup tool does."""
    game = start_game(item)
    replay(game, item, [])
    hand = game.hands[item['seat']]
    asked = choose_lookups(policy, game, item['seat'], random.Random(7919 * rep + item['id']))
    visible = asked | _numbers_since_last_turn(game, item['seat'])
    end = play_scripted(item, KeyedMemoryBot(visible, seed=1000 * rep + item['id']))
    return {'id': item['id'], 'age_turns': item['age_turns'], 'pol': policy, 'rep': rep,
            'success': end['result'] == 'trio', 'g_in_hand': any(value in hand for value in item['guaranteed']),
            'asked_g': any(value in visible for value in item['guaranteed'])}


def choose_lookups(policy: str, game: TrioGame, seat: int, rng: random.Random) -> set[int]:
    hand = game.hands[seat]
    numbers = list(range(1, game.cfg.n_values + 1))
    in_hand = sorted(set(hand))
    rng.shuffle(in_hand)
    others = [value for value in numbers if value not in in_hand]
    rng.shuffle(others)
    if policy == 'all12':
        return set(numbers)
    if policy == 'rand6':
        return set(rng.sample(numbers, 6))
    if policy == 'hand3':
        return set(in_hand[:3])
    if policy == 'hand6':
        return set([*in_hand, *others][:6])
    opportunities = list(opportunity_numbers(game.events, seat, hand))
    rng.shuffle(opportunities)
    rest = [value for value in [*in_hand, *others] if value not in opportunities]
    return set([*opportunities, *rest][:6])


def _numbers_since_last_turn(game: TrioGame, seat: int) -> set[int]:
    reveals = [event for event in game.events if event['type'] == 'reveal']
    last_own_turn = max((event['t'] for event in reveals if event['p'] == seat), default=-1)
    return {event['value'] for event in reveals if event['t'] > last_own_turn}


def play_teams(policy: str, seed: int) -> dict:
    first, second = (SWAP_POLICIES | MIXED_SWAP_POLICIES)[policy]
    agents = [MemoryBot(seed=seed * 10, swap=first), MemoryBot(seed=seed * 10 + 1),
              MemoryBot(seed=seed * 10 + 2, swap=second), MemoryBot(seed=seed * 10 + 3)]
    game = play_game(TEAM_CONFIG, seed, agents)
    swaps = [swap for swap in game['swaps'] if swap['giver'] % 2 == 0]
    exchanges: dict[int, list[int]] = {}
    for swap in swaps:
        exchanges.setdefault(swap['turn'], []).append(swap['value'])
    return {'policy': policy, 'seed': seed, 'win_A': seat_summary(game, 0)['win'],
            'trios_A': len(game['trios'][0]) + len(game['trios'][2]), 'turns': game['n_turns'],
            'n_swaps': len(swaps), 'gave7': sum(swap['value'] == 7 for swap in swaps),
            'null': sum(len(set(values)) == 1 for values in exchanges.values()), 'swap_events': len(exchanges),
            'broke_pair': sum(swap['giver_count'] >= 2 for swap in swaps)}


def write_log(path: Path, work: Callable[..., dict], jobs: list[tuple]) -> None:
    with ProcessPoolExecutor() as pool, open(path, 'w') as log:
        log.writelines(json.dumps(record) + '\n' for record in pool.map(work, *zip(*jobs), chunksize=16))
    print(f'{len(jobs)} records written to {path.name}')


def run_games() -> None:
    jobs = [(n_players, window, seed, 'perfect')
            for n_players in (3, 4, 5, 6) for window in GAME_WINDOWS for seed in range(600)]
    jobs += [(4, window, seed, 'nomem') for window in ('random', 0, 4, None) for seed in range(600)]
    write_log(paths.SCRIPTED_GAMES, play_with_window, jobs)


def run_exam() -> None:
    write_log(paths.SCRIPTED_EXAM, take_exam_with_window,
              [(exam_set, item, window, rep) for exam_set in ('std4', 'long') for item in load_items(exam_set)
               for window in EXAM_WINDOWS for rep in EXAM_REPEATS])


def run_keys() -> None:
    write_log(paths.SCRIPTED_KEYS, take_exam_with_key,
              [(item, key, rep) for item in load_items('std4') for key in KEYS for rep in EXAM_REPEATS])


def run_lookups() -> None:
    write_log(paths.SCRIPTED_LOOKUPS, take_exam_with_lookups,
              [(item, policy, rep) for item in load_items('std4') for policy in LOOKUP_POLICIES
               for rep in EXAM_REPEATS])


def run_teams() -> None:
    for path, policies in ((paths.SCRIPTED_TEAMS, SWAP_POLICIES), (paths.SCRIPTED_TEAMS_MIXED, MIXED_SWAP_POLICIES)):
        write_log(path, play_teams, [(policy, seed) for policy in policies for seed in range(1000)])


RUNS = {'games': run_games, 'exam': run_exam, 'keys': run_keys, 'lookups': run_lookups, 'teams': run_teams}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiment', choices=RUNS)
    RUNS[parser.parse_args().experiment]()


if __name__ == '__main__':
    main()
