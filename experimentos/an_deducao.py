"""Quanto o rastreador (memória episódica perfeita, sem fechamento dedutivo) deixa de saber?

Para cada item do exame, amostra N mundos consistentes com a View do rastreador; uma posição desconhecida (centro
ou carta de mão) cujo valor é o mesmo em todos os mundos é tratada como dedutível. Com a View aumentada por essas
deduções, conta os números com 3 fontes certas que o rastreador não marca como garantidos.
O amostrador é aproximado (não é o posterior exato), então "constante em N mundos" é uma estimativa por cima.
"""
import dataclasses
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.engine import Action, Config, TrioGame  # noqa: E402
from trio.knowledge import Knowledge, certain_count, sample_world  # noqa: E402

N = 300


def analyse(snap):
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    K = Knowledge(cfg, seat, g.hands[seat], g.hand_sizes(), len(g.center))
    for act in snap['actions']:
        n0 = len(g.events)
        g.step(Action(**act))
        for ev in g.events[n0:]:
            K.observe(ev)
    view = K.view()
    rng = random.Random(snap['id'])
    worlds = [w for w in (sample_world(view, rng) for _ in range(N)) if w is not None]
    if not worlds:
        return None
    center = dict(view.center_known)
    for i, pr in enumerate(view.center_present):
        if pr and i not in center and len({w[1][i] for w in worlds}) == 1:
            center[i] = worlds[0][1][i]
    arrs = [list(a) for a in view.hand_arr]
    n_ded = sum(1 for i in center if i not in view.center_known)
    for j, arr in enumerate(arrs):
        for k, x in enumerate(arr):
            if x is None and len({w[0][j][k] for w in worlds}) == 1:
                arr[k] = worlds[0][0][j][k]
                n_ded += 1
    v2 = dataclasses.replace(view, center_known=center, hand_arr=arrs)
    z = [0] * cfg.n_players
    extra = [v for v in view.in_play()
             if certain_count(view, v, z, z, set()) < cfg.copies <= certain_count(v2, v, z, z, set())]
    return {'id': snap['id'], 'n_deduced_positions': n_ded, 'extra_guaranteed': extra, 'worlds': len(worlds)}


if __name__ == '__main__':
    rows = []
    for fn in ['snapshots.json', 'snapshots_long.json']:
        for snap in json.loads((ROOT / 'resultados' / fn).read_text()):
            r = analyse(snap)
            if r:
                r['set'] = fn
                rows.append(r)
    import pandas as pd
    d = pd.DataFrame(rows)
    d['has_extra'] = d.extra_guaranteed.map(bool)
    print(d.groupby('set')[['n_deduced_positions', 'has_extra']].mean().round(3))
    print(d.groupby('set').has_extra.sum())
