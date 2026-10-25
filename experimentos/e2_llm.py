"""E2+: LLM no assento 0 contra bots de memória perfeita, sob diferentes regimes de memória.

Uso: python experimentos/e2_llm.py --llm claude:haiku:low --conds full,none,oracle --seeds 0-29 --workers 6
Resultados: resultados/llm_games.jsonl (1 linha por partida) e resultados/llm_calls.jsonl (1 por chamada).
Retomável: pula (llm, cond, cfg, seed) já presentes.
"""
import argparse
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.bots import MemoryBot  # noqa: E402
from trio.engine import Config  # noqa: E402
from trio.llm import BudgetExceeded, phase_spent as gemini_spent, make_llm  # noqa: E402
from trio.llm_agent import LLMAgent  # noqa: E402
from trio.runner import play_game, seat_summary  # noqa: E402

GAMES = ROOT / 'resultados' / 'llm_games.jsonl'
CALLS = ROOT / 'resultados' / 'llm_calls.jsonl'
lock = threading.Lock()


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def done_keys() -> set:
    keys = set()
    if GAMES.exists():
        for line in GAMES.read_text().splitlines():
            r = json.loads(line)
            keys.add((r['llm'], r['cond'], r['cfg'], r['seed'], r.get('opp', 'perfect')))
    return keys


def run_one(llm_spec, cond, cfg, seed, opp, tag):
    llm = make_llm(llm_spec)
    ag = LLMAgent(llm, cond, log_path=str(CALLS), log_lock=lock, seed=seed)
    P = cfg.n_players
    opp_w = None if opp == 'perfect' else int(opp.replace('w', ''))
    others = [MemoryBot(opp_w, seed=seed * 31 + s) for s in range(1, P)]
    t0 = time.time()
    res = play_game(cfg, seed, [ag] + others, regret_seats={0})
    out = seat_summary(res, 0)
    out.update({'llm': llm_spec, 'cond': cond, 'cfg': cfg.tag(), 'seed': seed, 'opp': opp, 'tag': tag,
                'cost': ag.cost, 'n_calls': ag.n_calls, 'n_invalid': ag.n_invalid, 'tool_counts': ag.tool_counts,
                'secs': round(time.time() - t0, 1), 'trios_all': res['trios'], 'winner': res['winner'],
                'decisions': [d for d in res['decisions'] if d['p'] == 0],
                'turn_recs': [t for t in res['turns'] if t['p'] == 0]})
    with lock:
        with open(GAMES, 'a') as f:
            f.write(json.dumps(out) + '\n')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', required=True)
    ap.add_argument('--conds', default='full,none,oracle')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--players', type=int, default=4)
    ap.add_argument('--values', type=int, default=12)
    ap.add_argument('--copies', type=int, default=3)
    ap.add_argument('--center', type=int, default=None)
    ap.add_argument('--hand', type=int, default=None)
    ap.add_argument('--opp', default='perfect')
    ap.add_argument('--tag', default='main')
    a = ap.parse_args()
    cfg = Config(n_players=a.players, n_values=a.values, copies=a.copies, center_size=a.center, hand_size=a.hand)
    done = done_keys()
    jobs = [(a.llm, c, cfg, s, a.opp, a.tag) for s in parse_seeds(a.seeds) for c in a.conds.split(',')
            if (a.llm, c, cfg.tag(), s, a.opp) not in done]
    print(f'{len(jobs)} partidas a rodar ({a.llm}, {cfg.tag()})', flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs)):
            j = futs[fu]
            try:
                r = fu.result()
                print(f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {j[1]} seed={j[3]} win={r['win']} "
                      f"trios={r['trios']} turns={r['turns']} calls={r['n_calls']} inv={r['n_invalid']} "
                      f"cost=${r['cost']:.3f} gem_total=${gemini_spent():.2f}", flush=True)
            except BudgetExceeded as e:
                print('ORÇAMENTO:', e, flush=True)
                ex.shutdown(cancel_futures=True)
                break
            except Exception:  # noqa: BLE001
                print('ERRO', j[1], j[3], traceback.format_exc()[-800:], flush=True)
