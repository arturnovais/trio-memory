"""A1: uso × armazenamento medidos por decisão a partir do estado que o próprio modelo escreveu.

Para cada item do exame em condições em que o modelo escreve o estado antes de agir (scratch: seção MEMORY;
notes: bloco de notas; ledger_inc: ledger JSON), extrai os fatos (fonte -> valor) do texto e compara com o
rastreador: para cada número garantido g, o estado escrito está COMPLETO se contém todas as fontes lembradas de g
(posições do centro e pontas de mãos adversárias; as cartas da própria mão estão sempre à vista).

Rótulo de um item errado: 'uso' se o estado escrito estava completo para algum garantido (o modelo tinha o fato,
escrito por ele mesmo, e não fez o trio); 'armazenamento' caso contrário. Também tipa a 1ª revelação dos itens
errados (número conhecido 7 / outro número conhecido não garantido / carta nunca vista).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trio.engine import Action, Config, TrioGame  # noqa: E402
from trio.knowledge import Knowledge  # noqa: E402
from trio.render import memory_by_number_text  # noqa: E402

ORDW = {'': 1, '1st': 1, '2nd': 2, '3rd': 3, '4th': 4, '5th': 5, '6th': 6, 'second': 2, 'third': 3}
SRC_HAND = r"P(\d)\s*(?:'s\s*)?(?:hand\s*)?((?:\d(?:st|nd|rd|th)|second|third)?)[\s-]*(lowest|highest|low|high)\b"


def true_sources(snap):
    """Fontes lembradas (não próprias) de cada número garantido, no formato canônico."""
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    K = Knowledge(cfg, seat, g.hands[seat], g.hand_sizes(), len(g.center))
    for act in snap['actions']:
        n0 = len(g.events)
        g.step(Action(**act))
        for ev in g.events[n0:]:
            K.observe(ev)
    out = {}
    for ln in memory_by_number_text(K.view()).split('\n')[1:]:
        m = re.match(r'- (\d+): (.*)', ln)
        if not m or int(m.group(1)) not in snap['guaranteed']:
            continue
        srcs = set()
        for part in m.group(2).split('; '):
            if part.startswith('your'):
                continue
            c = re.fullmatch(r'C(\d+)', part)
            h = re.fullmatch(r'P(\d) (\d(?:st|nd|rd|th) )?(lowest|highest)', part)
            if c:
                srcs.add(('C', int(c.group(1))))
            elif h:
                srcs.add(('P', int(h.group(1)), ORDW[(h.group(2) or '').strip()], h.group(3)))
        out[int(m.group(1))] = srcs
    return out


def _hand_src(m):
    end = 'lowest' if m.group(3).startswith('low') else 'highest'
    return ('P', int(m.group(1)), ORDW.get(m.group(2) or '', 1), end)


def facts_from_text(text):
    """Pares (fonte, valor) escritos em texto livre: formatos indexados por posição e por número."""
    facts = set()
    for ln in text.split('\n'):
        # indexado por número: "- 12s: C1, P1 highest" / "12: ..." / "Trio 12:"
        m = re.match(r"^\s*(?:[-*•]\s*)?(?:#|number\s*|value\s*)?(\d{1,2})'?s?\s*(?:\([^)]*\))?\s*[:=]", ln, re.I)
        if m:
            v = int(m.group(1))
            rest = ln[m.end():]
            for c in re.finditer(r'\bC(\d+)\b', rest):
                facts.add((('C', int(c.group(1))), v))
            for h in re.finditer(SRC_HAND, rest, re.I):
                facts.add((_hand_src(h), v))
        # indexado por posição: "C3=12", "C3 is 12", "C3 -> 12", "C3 (12)"
        for c in re.finditer(r'\bC(\d+)\s*(?:=|:|->|→|is|was|\(|-)\s*(\d{1,2})\b', ln):
            facts.add((('C', int(c.group(1))), int(c.group(2))))
        for h in re.finditer(SRC_HAND + r"\s*(?:card\s*)?(?:=|:|->|→|is|was|\(|-)\s*(\d{1,2})\b", ln, re.I):
            facts.add((_hand_src(h), int(h.group(4))))
        # "P2: lowest=6, 2nd highest=9" (jogador no início da linha)
        p = re.match(r'^\s*(?:[-*•]\s*)?P(\d)\b[^:]*:', ln)
        if p:
            for h in re.finditer(r"((?:\d(?:st|nd|rd|th)|second|third)?)[\s-]*(lowest|highest)\s*(?:=|:|->|is|\()\s*(\d{1,2})\b",
                                 ln[p.end():], re.I):
                facts.add((('P', int(p.group(1)), ORDW.get(h.group(1) or '', 1), h.group(2).lower()), int(h.group(3))))
    return facts


def facts_from_ledger(text):
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return facts_from_text(str(text))
    facts = set()
    for k, v in (d.get('center') or {}).items():
        c = re.fullmatch(r'C(\d+)', str(k))
        if c and str(v).isdigit():
            facts.add((('C', int(c.group(1))), int(v)))
    for pk, ends in (d.get('hands') or {}).items():
        p = re.fullmatch(r'P(\d)', str(pk))
        if not p or not isinstance(ends, dict):
            continue
        for end in ('lowest', 'highest'):
            for i, v in enumerate(ends.get(end) or []):
                if str(v).isdigit():
                    facts.add((('P', int(p.group(1)), i + 1, end), int(v)))
    return facts


def written_state(cond, call):
    if cond == 'scratch':
        txt = call.get('response', '')
        return facts_from_text(txt.split('{"reveal"')[0])
    if cond == 'ledger_inc':
        return facts_from_ledger(call.get('notes', ''))
    return facts_from_text(call.get('notes', '') or '')


def run(conds=('scratch', 'notes', 'ledger_inc'), set_='std4'):
    snaps = {s['id']: s for s in json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())}
    res = pd.read_json(ROOT / 'resultados' / 'snap_results.jsonl', lines=True)
    res['set'] = res['set'].fillna('std4')
    res = res[(res.set == set_) & res.cond.isin(conds)].drop_duplicates(['id', 'llm', 'cond'])
    # 1ª chamada de cada (semente, turno, agente)
    first = {}
    with open(ROOT / 'resultados' / 'snap_calls.jsonl') as f:
        for line in f:
            r = json.loads(line)
            key = (r.get('seed'), r.get('turn'), r.get('agent'))
            if r.get('k') == 1 and key not in first:
                first[key] = r
    truth = {}
    rows = []
    for _, r in res.iterrows():
        s = snaps[r.id]
        if r.id not in truth:
            truth[r.id] = true_sources(s)
        name = r.llm.split(':')[1].split('/')[-1] if r.llm.count(':') else r.llm
        cands = [v for k, v in first.items() if k[0] == s['seed'] and k[1] == s['turn'] and k[2].endswith('|' + r.cond)
                 and name.split(':')[0] in k[2]]
        if not cands:
            continue
        facts = written_state(r.cond, cands[0])
        comp = {g: all((src, g) in facts for src in srcs) for g, srcs in truth[r.id].items()}
        st0 = r.steps[0] if r.steps else {}
        kind = ('7' if st0.get('kv') == 7 else 'other known' if st0.get('kv') is not None else 'unseen card')
        rows.append({'llm': r.llm, 'cond': r.cond, 'id': r.id, 'success': bool(r.success), 'complete': any(comp.values()),
                     'n_facts': len(facts), 'first_in_g': bool(st0.get('first_in_guaranteed')), 'first_kind': kind})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    d = run()
    d.to_csv(ROOT / 'resultados' / 'tabelas' / 'f7_estado_escrito.csv', index=False)
    g = d.groupby(['llm', 'cond'])
    t = pd.DataFrame({'items': g.size(), 'acc': g.success.mean(), 'complete_all': g.complete.mean(),
                      'acc_if_complete': g.apply(lambda x: x[x.complete].success.mean()),
                      'fails': g.apply(lambda x: (~x.success).sum()),
                      'fail_use': g.apply(lambda x: (x.complete & ~x.success).sum()),
                      'fail_storage': g.apply(lambda x: (~x.complete & ~x.success).sum()),
                      'facts_median': g.n_facts.median()})
    print(t.round(2).to_string())
    f = d[~d.success & ~d.first_in_g]
    print(f.groupby(['llm', 'cond']).first_kind.value_counts(normalize=True).round(2).unstack().to_string())


def all_true_facts(snap):
    """Todos os pares (fonte, valor) que o rastreador conhece (inclui a própria mão como P<seat>)."""
    cfg = Config(**snap['cfg'])
    g = TrioGame(cfg, snap['seed'])
    seat = snap['seat']
    K = Knowledge(cfg, seat, g.hands[seat], g.hand_sizes(), len(g.center))
    for act in snap['actions']:
        n0 = len(g.events)
        g.step(Action(**act))
        for ev in g.events[n0:]:
            K.observe(ev)
    truth = {}
    for ln in memory_by_number_text(K.view()).split('\n')[1:]:
        m = re.match(r'- (\d+): (.*)', ln)
        if not m:
            continue
        for part in m.group(2).split('; '):
            part = part.replace('your', f'P{seat + 1}')
            c = re.fullmatch(r'C(\d+)', part)
            h = re.fullmatch(r'P(\d) (\d(?:st|nd|rd|th) )?(lowest|highest)', part)
            if c:
                truth[('C', int(c.group(1)))] = int(m.group(1))
            elif h:
                truth[('P', int(h.group(1)), ORDW[(h.group(2) or '').strip()], h.group(3))] = int(m.group(1))
    return truth


def precision(conds=('scratch', 'notes', 'ledger_inc')):
    """Pares escritos: corretos, com valor errado numa fonte conhecida, ou numa fonte que o rastreador não conhece."""
    snaps = {s['id']: s for s in json.loads((ROOT / 'resultados' / 'snapshots.json').read_text())}
    d = pd.read_csv(ROOT / 'resultados' / 'tabelas' / 'f7_estado_escrito.csv')
    first = {}
    with open(ROOT / 'resultados' / 'snap_calls.jsonl') as f:
        for line in f:
            r = json.loads(line)
            if r.get('k') == 1:
                first.setdefault((r.get('seed'), r.get('turn'), r.get('agent')), r)
    rows = []
    for _, x in d.iterrows():
        s = snaps[x.id]
        name = x.llm.split(':')[1].split('/')[-1]
        cands = [v for k, v in first.items() if k[0] == s['seed'] and k[1] == s['turn'] and k[2].endswith('|' + x.cond)
                 and name.split(':')[0] in k[2]]
        if not cands:
            continue
        facts = written_state(x.cond, cands[0])
        truth = all_true_facts(s)
        ok = sum(1 for src, v in facts if truth.get(src) == v)
        wrong = sum(1 for src, v in facts if src in truth and truth[src] != v)
        unk = sum(1 for src, v in facts if src not in truth)
        # algum número não garantido com >= 3 fontes escritas (verdadeiras ou não) fora da própria mão?
        by_v = {}
        for src, v in facts:
            by_v.setdefault(v, set()).add(src)
        false_trio = any(len(srcs) >= 3 and v not in s['guaranteed'] for v, srcs in by_v.items())
        rows.append({'llm': x.llm, 'cond': x.cond, 'id': x.id, 'success': x.success, 'complete': x.complete,
                     'first_in_g': x.first_in_g, 'first_kind': x.first_kind, 'ok': ok, 'wrong': wrong, 'unk': unk,
                     'false_trio': false_trio})
    return pd.DataFrame(rows)
