"""Testes de sanidade: regras, rastreador de conhecimento e amostragem."""
import random, time
from collections import Counter
from trio.engine import Config, TrioGame, Action
from trio.knowledge import Knowledge, sample_world
from trio.bots import RandomBot, MemoryBot, public_state


def check_knowledge(game, trackers):
    for t in trackers:
        v = t.view()
        for i, val in v.center_known.items():
            assert game.center[i] == val, ('center', i, val, game.center[i])
        for j, arr in enumerate(v.hand_arr):
            assert len(arr) == len(game.hands[j]), ('size', j)
            for k, x in enumerate(arr):
                if x is not None:
                    assert game.hands[j][k] == x, ('hand', j, k, x, game.hands[j])


def run(cfg, seed, agents, check=True):
    g = TrioGame(cfg, seed)
    P = cfg.n_players
    for s, a in enumerate(agents):
        a.reset(g, s)
    tr = [Knowledge(cfg, s, g.hands[s], g.hand_sizes(), len(g.center)) for s in range(P)]
    while not g.done:
        p = g.current
        a = agents[p].act(public_state(g, p))
        n0 = len(g.events)
        g.step(a)
        for ev in g.events[n0:]:
            for t in tr: t.observe(ev)
            for ag in agents: ag.observe(ev)
        if check:
            check_knowledge(g, tr)
            # conservação de cartas
            cnt = Counter(x for h in g.hands for x in h) + Counter(x for x in g.center if x is not None)
            for v in range(1, cfg.n_values + 1):
                claimed = sum(t.count(v) for t in g.trios)
                assert cnt[v] + 3 * claimed == cfg.copies or (claimed == 1 and cnt[v] == 0), (v, cnt[v], claimed)
    return g


def test_rules_example():
    cfg = Config(n_players=3)
    g = TrioGame(cfg, 1)
    g.hands = [[2, 2, 5], [3, 8, 9], [2, 7, 12]]
    g.center = [4, 2, 6]
    g.current = 0
    out = g.step(Action.hand(1, 'low'))      # 3
    out = g.step(Action.hand(2, 'low'))      # 2 -> erro
    assert out['turn_over'] and out['result'] == 'fail'
    assert g.hands[1] == [3, 8, 9] and g.current == 1
    g.current = 0
    g.step(Action.center(1)); g.step(Action.hand(0, 'low')); out = g.step(Action.hand(0, 'low'))
    assert out['result'] == 'trio' and g.trios[0] == [2] and g.hands[0] == [5] and g.center[1] is None


if __name__ == '__main__':
    test_rules_example()
    t0 = time.time()
    for seed in range(200):
        for P in (3, 4, 5, 6):
            cfg = Config(n_players=P)
            run(cfg, seed, [RandomBot(seed + s) for s in range(P)])
    print('random ok', round(time.time() - t0, 1), 's')
    t0 = time.time()
    lens = []
    for seed in range(20):
        cfg = Config(n_players=4)
        g = run(cfg, seed, [MemoryBot(None, seed=seed * 10 + s) for s in range(4)])
        lens.append(g.turn)
    print('perfect bots ok', round(time.time() - t0, 1), 's for 20 games; mean turns', sum(lens) / len(lens))
    # amostragem consistente com a verdade em contagem
    cfg = Config(n_players=4); g = TrioGame(cfg, 3); k = Knowledge(cfg, 0, g.hands[0], g.hand_sizes(), len(g.center))
    w = sample_world(k.view(), random.Random(0))
    assert w is not None
    print('sample ok')
