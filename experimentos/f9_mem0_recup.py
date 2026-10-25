"""Fase 9: o que o Mem0 devolve? Refaz o replay de cada item do exame com o Mem0 (extração pelo Gemini 3.8 Flash)
e grava as 10 memórias recuperadas pela consulta da mão, sem chamar o agente. Saída: resultados/f9_mem0_recup.jsonl."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from trio.engine import Action, Config, TrioGame  # noqa: E402
from trio.llm import make_llm  # noqa: E402
from trio.llm_agent import LLMAgent  # noqa: E402
from trio.bots import public_state  # noqa: E402
OUT = ROOT / 'resultados' / ('f9_mem0_recup_b.jsonl' if '--b' in sys.argv else 'f9_mem0_recup.jsonl')
def run(snap):
    g = TrioGame(Config(**snap['cfg']), snap['seed']); seat = snap['seat']
    ag = LLMAgent(make_llm('gemini:gemini-3.8-flash:low'), 'mem0', log_path=None, seed=snap['id']); ag.reset(g, seat)
    for act in snap['actions']:
        if g.current == seat and not g.revealed:
            ag.mem0_ingest()
        n0 = len(g.events); g.step(Action(**act))
        for ev in g.events[n0:]:
            ag.observe(ev)
    hand = sorted(set(g.hands[seat]))
    query = ('Which cards were revealed where (center positions, players\' lowest/highest cards) for the numbers ' + ', '.join(map(str, hand)) + '?')
    hits = ag._mem0().search(query, filters={'user_id': ag._uid}, limit=10)   # como no experimento: 'limit' é ignorado; vale top_k=20 (padrão)
    mems = [h['memory'] for h in (hits.get('results') or [])]
    allm = [m['memory'] for m in (ag._mem0().get_all(filters={'user_id': ag._uid}, top_k=1000).get('results') or [])]
    return {'id': snap['id'], 'hand': hand, 'guaranteed': snap['guaranteed'], 'retrieved': mems, 'n_store': len(allm), 'store': allm}
if __name__ == '__main__':
    ids = None if len(sys.argv) < 2 or sys.argv[1] == 'all' else {int(x) for x in sys.argv[1].split(',')}
    snaps = [s for s in json.loads((ROOT / 'resultados' / 'snapshots.json').read_text()) if ids is None or s['id'] in ids]
    done = {json.loads(l)['id'] for l in OUT.open()} if OUT.exists() else set()
    snaps = [s for s in snaps if s['id'] not in done]
    k, K = (int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '0/1').split('/'))
    snaps = [s for s in snaps if s['id'] % K == k]
    with OUT.open('a') as fh:
        for r in map(run, snaps):
            fh.write(json.dumps(r) + '\n'); fh.flush(); print(r['id'], len(r['retrieved']), r['n_store'], flush=True)
