"""Agente LLM com diferentes regimes de memória.

Condições:
- full    : histórico público completo da partida no contexto (sessão inteira)
- none    : só o que está visível agora (limite inferior, "amnésico")
- oracle  : memória perfeita estruturada (estado de conhecimento exato), sem log bruto
- window  : só os últimos N turnos do histórico (buffer de curto prazo)
- notes   : memória autogerida (estilo MemGPT): o agente reescreve suas notas a cada turno
            e vê apenas notas + eventos desde a última atualização
- rag     : recuperação ingênua de eventos passados por número (top-k), estilo RAG
"""
from __future__ import annotations

import dataclasses
import json
import random
import re
import threading
from typing import Optional

from .bots import Agent
from .knowledge import Knowledge
from .render import (ANSWER_SPEC, brief_rules_text, memory_by_number_text, current_turn_text, json_objects, legal_text, memory_text,
                     parse_action, reveal_lines, rules_sections, rules_text, src_text, table_text, tools_text,
                     turn_lines)

NOTES_LIMIT = 1500
# Harness com ferramentas (protocolo em texto, igual para todos os provedores):
#   toolmem : regras completas no prompt; histórico só via ferramentas (busca, leitura por turnos) + bloco de notas
#   toolall : regras resumidas + ferramenta `rules`; histórico via ferramentas + bloco de notas
#   toolfull: regras e histórico completos no contexto, e todas as ferramentas disponíveis
#   toolstate: como toolmem, mas a ferramenta devolve o estado consolidado e atual de um número (lookup_number), sem eventos brutos
#   controles de interface: toolstate_batch (lookup_numbers aceita uma lista: vários números por chamada),
#   toolstate_index (o prompt lista os números com alguma cópia conhecida; detalhes via lookup_number),
#   toolstate_all (instrução de consultar todos os 12 números antes de decidir; limite de 12 chamadas)
#   toolstate_fc: como toolstate, mas com function calling NATIVO do provedor (Gemini) em vez do protocolo em texto
TOOL_CONDS = ('toolmem', 'toolall', 'toolfull', 'toolstate', 'toolstate_hand', 'toolstate_no7',
              'toolstate_batch', 'toolstate_index', 'toolstate_all', 'toolstate_fc', 'toolstate_handlast', 'toolstate_nums12', 'toolstate_12')
STATE_TOOL = ('toolstate', 'toolstate_hand', 'toolstate_no7', 'toolstate_batch', 'toolstate_index', 'toolstate_all', 'toolstate_fc',
              'toolstate_handlast', 'toolstate_nums12', 'toolstate_12')
FC_TOOLS = [
    {'name': 'lookup_number', 'description': 'Returns, from a perfect and up-to-date memory of this game, every known copy '
     'of number n still in play and where it can be revealed from (centre position or hand end), plus the centre '
     'positions never revealed.', 'parameters': {'type': 'object', 'properties': {'number': {'type': 'integer'}},
                                                 'required': ['number']}},
    {'name': 'write_notes', 'description': 'Replaces your notepad (max 1500 characters); the notepad is shown to you at '
     'every decision for the rest of the game.', 'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}},
                                                               'required': ['text']}},
]
MAX_TOOL_CALLS = 6
MAX_TOOL_CALLS_ALL = 12   # toolstate_all: uma consulta por número
MEM0_LLM = 'gemini-3.8-flash'
MEM0_COST_PER_ADD = 0.008


class LLMAgent(Agent):
    def __init__(self, llm, condition: str = 'full', window_turns: int = 8, rag_k: int = 8,
                 log_path: Optional[str] = None, log_lock: Optional[threading.Lock] = None, seed: int = 0):
        self.llm = llm
        self.condition = condition
        self.window_turns = window_turns
        # rag_all: recuperação sem o corte de k; rag_opp: idem, chaveada por oportunidade (números com 3 fontes no log)
        self.rag_k = 10_000 if condition in ('rag_all', 'rag_opp', 'rag_opp_hand') else rag_k
        self.log_path = log_path
        self.log_lock = log_lock or threading.Lock()
        self.rng = random.Random(seed)
        self.name = f'{llm.name}|{condition}'
        self.n_invalid = 0
        self.n_calls = 0
        self.cost = 0.0

    def reset(self, game, seat):
        super().reset(game, seat)
        self.game_seed = game.seed
        self.events: list[dict] = []
        self.K = Knowledge(game.cfg, seat, game.hands[seat], game.hand_sizes(), len(game.center))
        self.notes = ''
        self.notes_seen = 0
        # *_no7: as regras mostradas ao agente omitem a vitória imediata pelo trio de 7 (teste causal do 'pede o objetivo')
        rcfg = dataclasses.replace(game.cfg, instant_win_value=None) if self.condition.endswith('_no7') else game.cfg
        sys_txt = brief_rules_text(rcfg) if self.condition == 'toolall' else rules_text(rcfg)
        self.tool_counts: dict = {}
        self.max_calls = MAX_TOOL_CALLS_ALL if self.condition in ('toolstate_all', 'toolstate_12') else MAX_TOOL_CALLS   # fase 10: toolstate_12 = só o orçamento
        if self.condition == 'toolstate_fc':
            sys_txt += ('\n\nTOOLS: before deciding you may call the tools lookup_number and write_notes (at most '
                        f'{self.max_calls} calls per decision). When ready, answer with your reveal as a JSON object '
                        'instead of a tool call.')
        elif self.condition in TOOL_CONDS:
            sys_txt += '\n\n' + tools_text(self.condition in ('toolall', 'toolfull'), state=self.condition in STATE_TOOL,
                                           batch=self.condition == 'toolstate_batch', max_calls=self.max_calls)
        if self.condition == 'notes':
            sys_txt += ("\n\nMEMORY: you do not see the full game history. You keep NOTES that you rewrite at the "
                        "start of each of your turns; they are your only memory of older events. Write down "
                        "whatever will help you win later (e.g. where numbers were seen).")
        elif self.condition in ('ledger', 'ledger_inc'):
            sys_txt += ("\n\nMEMORY: you do not see the full game history. You maintain a LEDGER, a structured record of "
                        "every revealed card that is still in play, which you update at the start of each of your turns "
                        "from the events since your last update; it is your only memory of older events. Keep it exact: "
                        "record center cards by position, and for each opponent their known lowest cards (from the lowest "
                        "up) and known highest cards (from the highest down). When a trio is taken, delete those cards "
                        "(that player's known ends shift) and delete taken center positions.")
        self.system = sys_txt

    def observe(self, ev):
        self.events.append(ev)
        self.K.observe(ev)

    # ------------------------------------------------------------------ Mem0 (sistema de memória real)
    def _mem0(self):
        if getattr(self, '_m0', None) is None:
            import os
            import tempfile
            import uuid
            from mem0 import Memory
            from .llm import _google_key
            os.environ.setdefault('GOOGLE_API_KEY', _google_key())
            os.environ.setdefault('MEM0_TELEMETRY', 'False')
            self._uid = 'agent-' + uuid.uuid4().hex[:8]
            cfg = {
                'llm': {'provider': 'gemini', 'config': {'model': MEM0_LLM, 'temperature': 0.0, 'max_tokens': 2000}},
                'embedder': {'provider': 'gemini', 'config': {'model': 'models/gemini-embedding-001',
                                                              'embedding_dims': 768}},
                'vector_store': {'provider': 'qdrant', 'config': {'collection_name': self._uid,
                                                                   'embedding_model_dims': 768,
                                                                   'path': tempfile.mkdtemp(), 'on_disk': False}},
            }
            self._m0 = Memory.from_config(cfg)
        return self._m0

    def mem0_ingest(self):
        """Envia ao Mem0 os turnos completos desde a última ingestão (extração de fatos por LLM)."""
        from .llm import _ledger_update
        done = self._completed_events()
        new = turn_lines(done[self.notes_seen:], self.seat)
        if new:
            text = f"Trio card game log (I am P{self.seat + 1}).\n" + '\n'.join(new)
            mem = self._mem0()
            mem.add([{'role': 'user', 'content': text}], user_id=self._uid)
            _ledger_update('gemini', MEM0_COST_PER_ADD)   # estimativa conservadora (Mem0 chama o Gemini direto)
            self.n_mem0_adds = getattr(self, 'n_mem0_adds', 0) + 1
        self.notes_seen = len(done)

    def _mem0_text(self, st, done) -> str:
        vals = [st['turn_revealed'][-1][1]] if st['turn_revealed'] else sorted(set(st['my_hand']))
        query = ('Which cards were revealed where (center positions, players\' lowest/highest cards) for the numbers '
                 + ', '.join(map(str, vals)) + '?')
        hits = self._mem0().search(query, filters={'user_id': self._uid}, limit=10)
        mems = [h['memory'] for h in (hits.get('results') or [])]
        new = turn_lines(done[self.notes_seen:], self.seat)
        return ("RETRIEVED MEMORIES (top 10 from your long-term memory store, most relevant first):\n"
                + ('\n'.join('- ' + m for m in mems) if mems else '(nothing retrieved)')
                + "\n\nRECENT EVENTS (not yet stored in long-term memory):\n" + ('\n'.join(new) if new else '(none)'))

    def _neighbor_lines(self) -> list[str]:
        """Log de uma partida de bots na 'mesa B' (mesma configuração, outra semente)."""
        if getattr(self, '_nb_lines', None) is None:
            from .bots import MemoryBot, public_state
            from .engine import TrioGame
            g = TrioGame(self.cfg, 900000 + self.game_seed)
            bots = [MemoryBot(None, seed=s) for s in range(self.cfg.n_players)]
            for s_, b in enumerate(bots):
                b.reset(g, s_)
            while not g.done and g.turn < 80:
                p = g.current
                n0 = len(g.events)
                g.step(bots[p].act(public_state(g, p)))
                for ev in g.events[n0:]:
                    for b in bots:
                        b.observe(ev)
            self._nb_lines = turn_lines(g.events, -1)
        return self._nb_lines

    # ------------------------------------------------------------------ prompts
    def _completed_events(self) -> list[dict]:
        evs = list(self.events)
        while evs and evs[-1]['type'] == 'reveal':   # remove turno em andamento
            evs.pop()
        return evs

    def build_prompt(self, st: dict) -> str:
        cfg = self.cfg
        parts = [table_text(st)]
        c = self.condition
        done = self._completed_events()
        if c in ('full', 'full_hint', 'full_no7', 'full_opp'):
            lines = turn_lines(done, self.seat)
            parts.append("GAME HISTORY (every public event so far, oldest first):\n"
                         + ('\n'.join(lines) if lines else '(no turns played yet)'))
            if c == 'full_opp':   # dica de oportunidade calculada só do log, ao lado do histórico completo
                opp = sorted(self._opp_numbers(st, done))
                parts.append("NUMBERS THAT MAY BE COMPLETABLE (copies in your hand plus distinct places where the number was "
                             "seen in the log reach three; some places may be out of date): "
                             + (', '.join(map(str, opp)) if opp else 'none'))
        elif c == 'interf':
            lines = turn_lines(done, self.seat)
            nb = self._neighbor_lines()
            mixed = []
            for i, ln in enumerate(lines):
                mixed.append('[Table A] ' + ln)
                if i < len(nb):
                    mixed.append('[Table B] ' + nb[i])
            parts.append("EVENT LOG (oldest first). You play at TABLE A. The log also contains events from TABLE B, a "
                         "different game with different cards and players that happens to use the same names; "
                         "Table B events are irrelevant to your game:\n" + ('\n'.join(mixed) if mixed else '(empty)'))
        elif c == 'window':
            lines = turn_lines(done, self.seat)
            shown = lines[-self.window_turns:]
            hdr = (f"RECENT HISTORY (only the last {self.window_turns} turns are available to you; "
                   f"{len(lines) - len(shown)} older turns are not shown):\n")
            parts.append(hdr + ('\n'.join(shown) if shown else '(no turns played yet)'))
        elif c in ('toolmem', 'toolall', 'recent') + STATE_TOOL:
            mine = [e['t'] for e in done if e['type'] == 'end' and e['p'] == self.seat]
            since = [e for e in done if not mine or e['t'] > mine[-1]]
            n_turns = sum(1 for e in done if e['type'] == 'end')
            if c == 'recent':
                parts.append(f"EVENTS SINCE YOUR LAST TURN (older events of the {n_turns} turns played so far are not "
                             "available to you):\n" + ('\n'.join(turn_lines(since, self.seat)) or '(none)'))
            else:
                parts.append(f"YOUR NOTEPAD:\n{self.notes or '(empty)'}")
                parts.append(f"EVENTS SINCE YOUR LAST TURN (older events of the {n_turns} turns played so far are only "
                             "available through your tools):\n" + ('\n'.join(turn_lines(since, self.seat)) or '(none)'))
                if c == 'toolstate_index':   # índice barato: quais números têm alguma cópia conhecida (sem dizer onde)
                    idx = [ln[2:].split(':')[0] for ln in memory_by_number_text(self.K.view()).split('\n')[1:-1]]
                    parts.append("MEMORY INDEX: numbers with at least one known copy still in play in your memory "
                                 "(where each copy is can be obtained with lookup_number): "
                                 + (', '.join(idx) if idx else 'none'))
        elif c == 'toolfull':
            lines = turn_lines(done, self.seat)
            parts.append(f"YOUR NOTEPAD:\n{self.notes or '(empty)'}")
            parts.append("GAME HISTORY (every public event so far, oldest first):\n"
                         + ('\n'.join(lines) if lines else '(no turns played yet)'))
        elif c == 'oracle_log':
            # a mesma memória perfeita, escrita na sintaxe das linhas do log ("C3 -> 12", "P1 highest -> 12")
            lines = []
            for ln in memory_by_number_text(self.K.view()).split('\n')[1:-1]:
                v, srcs = ln[2:].split(': ', 1)
                for src in srcs.split('; '):
                    lines.append((src.replace('your', f'P{self.seat + 1} (you)'), v))
            lines.sort()
            parts.append("KNOWN CARDS STILL IN PLAY (perfect, up-to-date memory of every past reveal, in the log's format):\n"
                         + ('\n'.join(f"{a} -> {v}" for a, v in lines) or '(none)'))
        elif c == 'oracle_num':
            parts.append(memory_by_number_text(self.K.view()))
        elif c == 'oracle_hand':   # fase 8: chave de mão estrita sobre um estado consolidado perfeito
            held = set(st['my_hand'])
            ls = memory_by_number_text(self.K.view()).split('\n')
            keep = [ls[0].replace('every known copy of each number', 'every known copy of each number IN YOUR HAND')]
            keep += [l for l in ls[1:] if l.startswith('- ') and l[2:].split(':')[0].strip().isdigit() and int(l[2:].split(':')[0]) in held]
            parts.append('\n'.join(keep))
        elif c == 'oracle_prob':
            parts.append(memory_text(self.K.view()))
            parts.append(self._prob_text(st))
        elif c == 'scratch':
            lines = turn_lines(done, self.seat)
            parts.append("GAME HISTORY (every public event so far, oldest first):\n"
                         + ('\n'.join(lines) if lines else '(no turns played yet)'))
        elif c == 'none':
            parts.append("HISTORY: not available. You remember nothing about previous turns; "
                         "use only what you can see now.")
        elif c == 'oracle':
            parts.append(memory_text(self.K.view()))
        elif c in ('notes', 'ledger', 'ledger_inc'):
            new = turn_lines([e for e in done[self.notes_seen:]], self.seat) if self.notes_seen <= len(done) else []
            label = 'YOUR NOTES' if c == 'notes' else 'YOUR LEDGER'
            parts.append(f"{label} (your only memory of older events):\n" + (self.notes or '(empty)'))
            parts.append("EVENTS SINCE YOU LAST UPDATED YOUR NOTES:\n" + ('\n'.join(new) if new else '(none)'))
        elif c in ('rag', 'rag_all', 'rag_opp', 'rag_opp_hand'):
            parts.append(self._rag_text(st, done))
        elif c == 'mem0':
            parts.append(self._mem0_text(st, done))
        if c == 'toolstate_nums12':   # fase 8: os números do jogo listados antes da mão
            parts.insert(0, 'NUMBERS IN THE GAME: ' + ', '.join(str(v) for v in range(1, cfg.n_values + 1)) + f' ({cfg.copies} copies of each).')
        if c == 'toolstate_handlast':   # fase 8: a mão sai do topo e vai para o fim, logo antes da resposta
            hand_line = f"Your hand (sorted, hidden from others): {st['my_hand']}\n\n"
            parts[0] = parts[0].replace(hand_line, '')
        parts.append(current_turn_text(st, cfg.copies))
        parts.append(legal_text(st))
        if c == 'toolstate_handlast':
            parts.append(f"Your hand (sorted, hidden from others): {st['my_hand']}")
        spec = ANSWER_SPEC
        if c == 'notes' and not st['turn_revealed']:
            spec += (f' Also include a "notes" field (max {NOTES_LIMIT} characters) with your updated notes: they '
                     'will REPLACE the old ones, so keep everything still useful.')
        if c in ('ledger', 'ledger_inc') and not st['turn_revealed']:
            spec += (' Also include a "ledger" field with your updated ledger (it REPLACES the old one), as a JSON '
                     'object: {"center": {"C3": 5}, "hands": {"P2": {"lowest": [1, 2], "highest": [12]}}}.')
        # ablações de uma linha (revisão nº 3): pedir para notar o trio; pedir para consultar a mão
        if c == 'full_hint' and not st['turn_revealed']:
            spec += ' Before choosing, list the numbers for which all three copies are at known positions (your hand included).'
        if c == 'toolstate_hand' and not st['turn_revealed']:
            spec += ' Before your first reveal, look up every number in your hand.'
        if c == 'toolstate_all' and not st['turn_revealed']:
            spec += (f' Before your first reveal, look up every number from 1 to {cfg.n_values}, one call per number, '
                     'and only then decide.')
        if c == 'scratch':
            spec += (' Before the JSON, write a section MEMORY listing every revealed card that is still in play and '
                     'where it is now (center position, or which end of which hand and how deep), then decide.')
        parts.append(spec)
        return '\n\n'.join(parts)

    def _prob_text(self, st, n_worlds: int = 96) -> str:
        """Ajuda de decisão: P(trio neste turno) por ação, calculada pelo mesmo amostrador dos bots."""
        from .bots import score_actions
        from .knowledge import sample_world
        view = self.K.view()
        worlds = [w for w in (sample_world(view, self.rng) for _ in range(n_worlds)) if w is not None]
        sc = score_actions(view, st, worlds, self.cfg.copies, self.cfg.instant_win_value, self.seat,
                           explore_bonus=0.0, own_penalty=0.0)
        rows = sorted(sc.items(), key=lambda kv: -kv[1])[:10]
        return ("DECISION AID (computed from your perfect memory by sampling the unknown cards): estimated probability "
                "that each reveal ends in a trio THIS turn, assuming good follow-up reveals (top 10):\n"
                + '\n'.join(f"- {src_text(a)}{'' if a.kind == 'C' else ''}: {p:.2f}" for a, p in rows))

    # ------------------------------------------------------------------ ferramentas
    def _run_tool(self, call: dict, st: dict) -> str:
        name = str(call.get('tool', '')).strip()
        args = call.get('args') if isinstance(call.get('args'), dict) else {}
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
        done = self._completed_events()
        if name in ('lookup_number', 'lookup_numbers') and self.condition in STATE_TOOL:
            raw = args.get('numbers') if 'numbers' in args else args.get('number', '')
            try:
                nums = [int(x) for x in re.findall(r'\d+', raw if isinstance(raw, str) else json.dumps(raw))]
            except (ValueError, TypeError):
                nums = []
            if not nums:
                return 'invalid arguments'
            if self.condition != 'toolstate_batch':   # uma consulta = um número
                nums = nums[:1]
            nums = list(dict.fromkeys(nums))[:self.cfg.n_values]
            lines = memory_by_number_text(self.K.view()).split('\n')
            out = []
            for n in nums:
                hit = [ln for ln in lines if ln.startswith(f'- {n}:')]
                out += hit or [f'- {n}: no known copy still in play']
            return '\n'.join(out + [lines[-1]])
        if name in ('search_history', 'read_turns') and self.condition in STATE_TOOL:
            return f'unknown tool {name!r}'
        if name == 'search_history':
            q = re.findall(r'[a-z0-9]+', str(args.get('query', '')).lower())
            if not q:
                return 'empty query'
            lines = reveal_lines(done, self.seat)
            scored = []
            for i, ln in enumerate(lines):
                toks = set(re.findall(r'[a-z0-9]+', ln.lower().split('[turn result')[0]))
                sc = sum(1 for t in set(q) if t in toks)
                if sc:
                    scored.append((sc, i, ln))
            if not scored:
                return f'no past reveal matches {q}'
            best = max(x[0] for x in scored)
            hits = sorted([x for x in scored if x[0] == best], key=lambda x: -x[1])[:20]
            hits.sort(key=lambda x: x[1])
            return (f'{len([x for x in scored if x[0] == best])} matching reveals (showing up to 20 most recent, '
                    'oldest first):\n' + '\n'.join(x[2] for x in hits))
        if name == 'read_turns':
            lines = turn_lines(done, self.seat)
            try:
                a, b = int(args.get('from', 1)), int(args.get('to', len(lines)))
            except (TypeError, ValueError):
                return 'invalid arguments'
            a, b = max(1, a), min(len(lines), b, max(1, a) + 14)
            return '\n'.join(lines[a - 1:b]) or f'no turns in that range ({len(lines)} turns played)'
        if name == 'write_notes':
            self.notes = str(args.get('text', ''))[:NOTES_LIMIT]
            return 'notepad updated'
        if name == 'rules' and self.condition in ('toolall', 'toolfull'):
            sec = rules_sections(self.cfg)
            return sec.get(str(args.get('topic', 'all')).lower().strip(), sec['all'])
        return f'unknown tool {name!r}'

    def _act_tools_fc(self, st, user):
        """Laço com function calling nativo (Gemini): a conversa acumula functionCall/functionResponse."""
        transcript, tries = [], []
        a = obj = None
        err = ''
        max_calls = getattr(self, 'max_calls', MAX_TOOL_CALLS)
        contents = [{'role': 'user', 'parts': [{'text': user}]}]
        for i in range(max_calls + 2):
            resp = self.llm.complete_fc(self.system, contents, FC_TOOLS)
            tries.append(resp)
            if resp['calls'] and i < max_calls:
                contents.append({'role': 'model', 'parts': resp['parts']})
                fr = []
                for call in resp['calls']:
                    res = self._run_tool({'tool': call.get('name'), 'args': call.get('args') or {}}, st)
                    transcript.append(f"[{len(transcript) + 1}] {json.dumps({'tool': call.get('name'), 'args': call.get('args') or {}})[:300]}\n=> {res}")
                    fr.append({'functionResponse': {'name': call.get('name'), 'response': {'result': res}}})
                if len(transcript) >= max_calls:
                    fr.append({'text': 'No tool calls left: answer now with your reveal. ' + ANSWER_SPEC})
                contents.append({'role': 'user', 'parts': fr})
                err = ''
                continue
            a, obj, err = parse_action(resp['text'], st)
            if a is not None or i >= max_calls + 1:
                break
            contents.append({'role': 'model', 'parts': resp['parts'] or [{'text': resp['text'] or '(empty)'}]})
            contents.append({'role': 'user', 'parts': [{'text': f'Your previous answer was invalid ({err}). ' + ANSWER_SPEC}]})
        return a, obj, err, tries, transcript

    def _act_tools(self, st, user):
        if self.condition == 'toolstate_fc':
            return self._act_tools_fc(st, user)
        transcript, tries = [], []
        a = obj = None
        err = ''
        max_calls = getattr(self, 'max_calls', MAX_TOOL_CALLS)
        for i in range(max_calls + 2):
            u = user
            if transcript:
                u += '\n\nYOUR TOOL CALLS FOR THIS DECISION SO FAR:\n' + '\n'.join(transcript)
            if i >= max_calls:
                u += '\n\nNo tool calls left: answer now with your reveal. ' + ANSWER_SPEC
            if err:
                u += f'\n\nYour previous answer was invalid ({err}). ' + ANSWER_SPEC
            resp = self.llm.complete(self.system, u)
            tries.append(resp)
            objs = json_objects(resp['text'])
            last = objs[-1] if objs else {}
            if 'tool' in last and 'reveal' not in last and i < max_calls:
                res = self._run_tool(last, st)
                transcript.append(f"[{len(transcript) + 1}] {json.dumps(last)[:300]}\n=> {res}")
                err = ''
                continue
            a, obj, err = parse_action(resp['text'], st)
            if a is not None or i >= max_calls + 1:
                break
        return a, obj, err, tries, transcript

    def _opp_numbers(self, st, done) -> set:
        """Números possivelmente completáveis, calculados só do log (sem o rastreador)."""
        claimed = {ev['value'] for ev in done if ev['type'] == 'end' and ev['result'] == 'trio'}
        srcs: dict = {}
        for ev in done:
            if ev['type'] == 'reveal' and not (ev['kind'] != 'C' and ev['player'] == self.seat):
                srcs.setdefault(ev['value'], set()).add(src_text(ev))
        hand = st['my_hand']
        return {v for v in set(srcs) | set(hand) if v not in claimed and hand.count(v) + len(srcs.get(v, ())) >= 3}

    def _rag_text(self, st, done) -> str:
        docs = []   # (valor, índice, texto)
        t_idx, cur = 0, []
        for ev in done:
            if ev['type'] == 'reveal':
                cur.append(ev)
            else:
                for r in cur:
                    docs.append((r['value'], len(docs),
                                 f"Turn {ev['t'] + 1} (P{ev['p'] + 1}): {src_text(r)} -> {r['value']}"
                                 + (f"  [trio of {ev['value']} taken]" if ev['result'] == 'trio' else '')))
                cur = []
        query = set(st['my_hand'])
        if self.condition in ('rag_opp', 'rag_opp_hand'):
            # chave por oportunidade, calculada só do log: cópias na mão + fontes distintas (fora da própria mão) em que
            # o número já apareceu, para números ainda não fechados em trio
            claimed = {ev['value'] for ev in done if ev['type'] == 'end' and ev['result'] == 'trio'}
            srcs: dict = {}
            for ev in done:
                if ev['type'] == 'reveal' and not (ev['kind'] != 'C' and ev['player'] == self.seat):
                    srcs.setdefault(ev['value'], set()).add(src_text(ev))
            hand = st['my_hand']
            query = {v for v in set(srcs) | set(hand) if v not in claimed and hand.count(v) + len(srcs.get(v, ())) >= 3}
            if self.condition == 'rag_opp_hand':   # oportunidades ∪ números da mão
                query |= set(hand)
        if st['turn_revealed']:
            query = {st['turn_revealed'][-1][1]}
        hits = [d for d in docs if d[0] in query]
        hits = sorted(hits, key=lambda d: -d[1])[:self.rag_k]
        hits.sort(key=lambda d: d[1])
        q = ', '.join(map(str, sorted(query)))
        body = '\n'.join(h[2] for h in hits) if hits else '(nothing retrieved)'
        if self.condition == 'rag_opp_hand':
            return (f"RETRIEVED MEMORIES (all past reveals of the numbers in your hand and of those that may currently be "
                    f"completable, {{{q}}}; the rest of the history is not shown):\n{body}")
        if self.condition == 'rag_opp':
            return (f"RETRIEVED MEMORIES (all past reveals of the numbers that may currently be completable, {{{q}}}; "
                    f"the rest of the history is not shown):\n{body}")
        if self.condition == 'rag_all':
            return (f"RETRIEVED MEMORIES (all past reveals matching numbers {{{q}}}; the rest of the history is not "
                    f"shown):\n{body}")
        return (f"RETRIEVED MEMORIES (top {self.rag_k} past reveals matching numbers {{{q}}}, most recent first "
                f"selection; the rest of the history is not shown):\n{body}")

    def _store_memory(self, obj: dict):
        """Substitui a memória; só avança o marcador de eventos se a atualização veio válida."""
        if self.condition == 'notes' and isinstance(obj.get('notes'), str):
            self.notes = obj['notes'][:NOTES_LIMIT]
        elif self.condition in ('ledger', 'ledger_inc') and isinstance(obj.get('ledger'), dict):
            self.notes = json.dumps(obj['ledger'])
        else:
            return
        self.notes_seen = len(self._completed_events())

    # ------------------------------------------------------------------ só memória
    def update_notes_only(self, st):
        """Condição notes em replays: atualiza as notas sem jogar (o turno foi jogado por outro)."""
        prompt = self.build_prompt(st).rsplit('\n\n', 3)[0]
        if self.condition in ('ledger', 'ledger_inc'):
            prompt += ('\n\nDo NOT choose a reveal now. Only update your ledger. Answer with ONE JSON object: '
                       '{"ledger": {"center": {"C3": 5}, "hands": {"P2": {"lowest": [1, 2], "highest": [12]}}}}; '
                       'it REPLACES the old ledger.')
        else:
            prompt += ('\n\nDo NOT choose a reveal now. Only rewrite your notes. Answer with ONE JSON object: '
                       f'{{"notes": "..."}} (max {NOTES_LIMIT} characters); it REPLACES the old notes.')
        resp = self.llm.complete(self.system, prompt)
        self.cost += resp['cost']
        self.n_calls += 1
        objs = json_objects(resp['text'])
        obj = objs[-1] if objs else {}
        self._store_memory(obj)
        self.notes_seen = len(self._completed_events())

    def probe(self, st) -> tuple[dict, dict]:
        """Sondagem explícita: reconstruir o estado de memória (sem jogar)."""
        prompt = self.build_prompt(st).rsplit('\n\n', 3)[0]
        prompt += ('\n\nDo NOT choose a reveal now. Instead, list everything you currently know about cards that are '
                   'still in play outside your own hand: (a) every face-down center position whose number you know; '
                   '(b) for each opponent, their known lowest cards (from the lowest up) and known highest cards '
                   '(from the highest down), counting only cards still in their hand. Omit anything you do not know. '
                   'Answer with ONE JSON object, e.g. {"center": {"C3": 5}, "hands": {"P2": {"lowest": [1, 2], '
                   '"highest": [12]}}}')
        resp = self.llm.complete(self.system, prompt)
        self.cost += resp['cost']
        self.n_calls += 1
        objs = json_objects(resp['text'])
        return (objs[-1] if objs else {}), resp

    # ------------------------------------------------------------------ variante de times
    def choose_swap(self, st):
        q = self.cfg.partner(self.seat)
        parts = [table_text(st)]
        done = self._completed_events()
        if self.condition != 'none':
            lines = turn_lines(done, self.seat)
            parts.append("GAME HISTORY (every public event so far, oldest first):\n"
                         + ('\n'.join(lines) if lines else '(no turns played yet)'))
        parts.append(f"SECRET SWAP NOW: choose ONE card of your hand {st['my_hand']} to give face down to your partner "
                     f"P{q + 1}; at the same time P{q + 1} gives you one card. This swap is the only communication "
                     "allowed between partners. Answer with ONE JSON object on the last line: "
                     '{"give": <number from your hand>, "why": "..."} (why under 30 words).')
        user = '\n\n'.join(parts)
        resp = self.llm.complete(self.system, user)
        self.cost += resp['cost']
        self.n_calls += 1
        objs = [o for o in json_objects(resp['text']) if 'give' in o]
        v = None
        try:
            v = int(objs[-1]['give']) if objs else None
        except (TypeError, ValueError):
            v = None
        if v not in st['my_hand']:
            self.n_invalid += 1
            v = self.rng.choice(st['my_hand'])
        self.swap_log = getattr(self, 'swap_log', []) + [{'turn': st['turn'], 'hand': st['my_hand'], 'give': v,
                                                           'why': (objs[-1].get('why') if objs else None)}]
        return v

    # ------------------------------------------------------------------ decisão
    def act(self, st):
        user = self.build_prompt(st)
        transcript = None
        if self.condition in TOOL_CONDS:
            a, obj, err, tries, transcript = self._act_tools(st, user)
            resp = tries[-1]
        else:
            resp = self.llm.complete(self.system, user)
            a, obj, err = parse_action(resp['text'], st)
            tries = [resp]
        if a is None and transcript is None:
            user2 = user + f"\n\nYour previous answer was invalid ({err}). {ANSWER_SPEC}"
            resp2 = self.llm.complete(self.system, user2)
            tries.append(resp2)
            a, obj, err = parse_action(resp2['text'], st)
        invalid = a is None
        if invalid:
            self.n_invalid += 1
            a = self.rng.choice(st['legal'])
        if self.condition in ('notes', 'ledger', 'ledger_inc') and not st['turn_revealed'] and obj:
            self._store_memory(obj)
        cost = sum(r['cost'] for r in tries)
        self.cost += cost
        self.n_calls += len(tries)
        if self.log_path:
            rec = {'seed': self.game_seed, 'agent': self.name, 'turn': st['turn'],
                   'k': len(st['turn_revealed']) + 1, 'action': src_text(a), 'invalid': invalid,
                   'why': (obj or {}).get('why'), 'n_tries': len(tries), 'cost': cost,
                   'in_tok': sum(r['in_tok'] for r in tries), 'out_tok': sum(r['out_tok'] for r in tries),
                   'think_tok': sum(r.get('think_tok', 0) for r in tries),
                   'latency': sum(r['latency'] for r in tries), 'prompt_chars': len(user),
                   'response': tries[-1]['text'][-1500:]}
            if self.condition in ('notes', 'ledger', 'ledger_inc') + TOOL_CONDS:
                rec['notes'] = self.notes
            if transcript is not None:
                rec['tools'] = transcript
            with self.log_lock:
                with open(self.log_path, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
        return a
