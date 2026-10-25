"""E10b: variante de times com LLMs — o LLM joga com um parceiro contra uma dupla de bots de memória perfeita.

Configurações do time A (assentos P1+P3):
  llm2      : dois agentes LLM (mesmo modelo), cada um escolhe a própria troca secreta
  llm2_rand : dois agentes LLM, mas a carta da troca é sorteada (isola o valor da escolha da troca)
  llm2_heur : dois agentes LLM, mas a troca é a heurística dos bots (carta solta) — custo direto da escolha do LLM
  llm_bot   : LLM no P1 com um bot de memória perfeita (troca 'single') como parceiro
Time B (P2+P4): bots de memória perfeita com troca 'single'. Saída: resultados/e10_times_llm.jsonl.
"""
import argparse
import json
import random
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
from trio.llm import BudgetExceeded, make_llm, phase_spent  # noqa: E402
from trio.llm_agent import LLMAgent  # noqa: E402
from trio.runner import play_game, seat_summary  # noqa: E402

OUT = ROOT / 'resultados' / 'e10_times_llm.jsonl'
CALLS = ROOT / 'resultados' / 'e10_calls.jsonl'
CFG = Config(n_players=4, hand_size=9, center_size=0, teams=True)
lock = threading.Lock()


class HeurSwapLLM(LLMAgent):
    def choose_swap(self, st):
        from trio.bots import swap_singleton
        return swap_singleton(st['my_hand'], random.Random(st['turn'] * 7 + self.seat))


class RandomSwapLLM(LLMAgent):
    def choose_swap(self, st):
        return random.Random(st['turn'] * 7 + self.seat).choice(st['my_hand'])


def run_one(spec, mode, cond, seed):
    def llm_agent(cls=LLMAgent):
        return cls(make_llm(spec), cond, log_path=str(CALLS), log_lock=lock, seed=seed)
    if mode == 'llm2':
        a0, a2 = llm_agent(), llm_agent()
    elif mode == 'llm2_rand':
        a0, a2 = llm_agent(RandomSwapLLM), llm_agent(RandomSwapLLM)
    elif mode == 'llm2_heur':
        a0, a2 = llm_agent(HeurSwapLLM), llm_agent(HeurSwapLLM)
    else:
        a0, a2 = llm_agent(), MemoryBot(None, seed=seed * 10 + 2)
    agents = [a0, MemoryBot(None, seed=seed * 10 + 1), a2, MemoryBot(None, seed=seed * 10 + 3)]
    t0 = time.time()
    res = play_game(CFG, seed, agents)
    llm_seats = [0, 2] if mode != 'llm_bot' else [0]
    sums = {s: seat_summary(res, s) for s in llm_seats}
    out = {'llm': spec, 'mode': mode, 'cond': cond, 'seed': seed,
           'win_A': int(res['winner'] is not None and res['winner'] % 2 == 0),
           'trios_A': len(res['trios'][0]) + len(res['trios'][2]), 'trios_B': len(res['trios'][1]) + len(res['trios'][3]),
           'n_turns': res['n_turns'], 'swaps': res['swaps'], 'trios_all': res['trios'],
           'swap_log': {s: getattr(agents[s], 'swap_log', []) for s in llm_seats},
           'seat': sums, 'cost': sum(agents[s].cost for s in llm_seats), 'secs': round(time.time() - t0, 1),
           'stale_trap': sum(v['stale_trap'] for v in sums.values()),
           'stale_choice': sum(v['stale_choice'] for v in sums.values())}
    with lock:
        with open(OUT, 'a') as f:
            f.write(json.dumps(out) + '\n')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', required=True)
    ap.add_argument('--modes', default='llm2,llm2_rand,llm_bot')
    ap.add_argument('--cond', default='full')
    ap.add_argument('--seeds', default='0-29')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r['llm'], r['mode'], r['cond'], r['seed']))
    jobs = [(a.llm, m, a.cond, s) for s in range(lo, hi + 1) for m in a.modes.split(',')
            if (a.llm, m, a.cond, s) not in done]
    print(len(jobs), 'partidas', flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs)):
            j = futs[fu]
            try:
                r = fu.result()
                print(f"[{i + 1}/{len(jobs)}] {j[1]} seed={j[3]} winA={r['win_A']} trios={r['trios_A']}-{r['trios_B']} "
                      f"cost=${r['cost']:.3f} fase=${phase_spent():.2f}", flush=True)
            except BudgetExceeded as e:
                print('ORÇAMENTO:', e, flush=True)
                ex.shutdown(cancel_futures=True)
                break
            except Exception:  # noqa: BLE001
                print('ERRO', j, traceback.format_exc()[-800:], flush=True)
