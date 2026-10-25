"""Backends de LLM: Claude (CLI headless, assinatura do usuário) e Gemini (API key).

O gasto com Gemini é registrado num livro-caixa com trava de arquivo e há um
teto rígido (GEMINI_BUDGET_USD) acima do qual nenhuma chamada é feita.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'resultados' / 'ledger.json'
GEMINI_BUDGET_USD = 172.0  # teto de gasto da API do Gemini (US$)
# Teto de gasto da fase (Gemini API + Vertex AI), a partir do gasto Gemini já registrado.
PHASE_GEMINI_START = 155.2636
PHASE_BUDGET_USD = 1190

# US$ por 1M tokens (entrada, saída incl. raciocínio) — ai.google.dev/gemini-api/docs/pricing, out/2026
GEMINI_PRICES = {
    'gemini-3.8-flash': (0.75, 3.75), 'gemini-3.7-flash': (0.75, 3.75), 'gemini-3.6-flash': (0.75, 3.75),
    'gemini-3.5-flash': (1.50, 9.00), 'gemini-3.5-flash-lite': (0.30, 2.50),
    'gemini-3.1-flash-lite': (0.25, 1.50), 'gemini-3.1-pro-preview': (2.00, 12.00),
    'gemini-3-flash-preview': (0.50, 3.00), 'gemini-2.5-pro': (1.25, 10.00),
    'gemini-2.5-flash': (0.30, 2.50), 'gemini-2.5-flash-lite': (0.10, 0.40),
    'gemma-4-31b-it': (0.0, 0.0), 'gemma-4-26b-a4b-it': (0.0, 0.0),
}


class BudgetExceeded(RuntimeError):
    pass


def _ledger_update(provider: str, cost: float, check_only: bool = False) -> float:
    LEDGER.parent.mkdir(exist_ok=True)
    lock = open(str(LEDGER) + '.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        data = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
        spent = data.get(provider, 0.0)
        if not check_only:
            spent += cost
            data[provider] = spent
            data[provider + '_calls'] = data.get(provider + '_calls', 0) + 1
            LEDGER.write_text(json.dumps(data, indent=1))
        return spent
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def gemini_spent() -> float:
    return _ledger_update('gemini', 0.0, check_only=True)


def phase_spent() -> float:
    """Gasto da fase ICAART: Gemini acima do ponto de partida + Vertex."""
    return gemini_spent() - PHASE_GEMINI_START + _ledger_update('vertex', 0.0, check_only=True)


def _check_budget():
    if phase_spent() >= PHASE_BUDGET_USD:
        raise BudgetExceeded(f'teto da fase (US$ {PHASE_BUDGET_USD}) atingido')


def _google_key() -> str:
    if os.environ.get('GOOGLE_API_KEY'):
        return os.environ['GOOGLE_API_KEY']
    for line in (ROOT / '.env').read_text().splitlines():
        if line.startswith('GOOGLE_API_KEY'):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise RuntimeError('GOOGLE_API_KEY não encontrada')


class LLM:
    """Interface: complete(system, user) -> dict(text, in_tok, out_tok, think_tok, cost, latency)."""
    name = 'llm'


class ClaudeCLI(LLM):
    def __init__(self, model: str, effort: str = 'low', max_thinking: int | None = None, timeout: int = 900):
        self.model, self.effort, self.timeout = model, effort, timeout
        self.max_thinking = max_thinking
        self.name = f'claude-{model}-{effort}' + (f'-t{max_thinking}' if max_thinking is not None else '')

    def complete(self, system: str, user: str, retries: int = 4) -> dict:
        cmd = ['claude', '-p', '--model', self.model, '--effort', self.effort, '--system-prompt', system,
               '--tools', '', '--strict-mcp-config', '--no-session-persistence', '--disable-slash-commands',
               '--output-format', 'json']
        err = ''
        for attempt in range(retries):
            t0 = time.time()
            try:
                env = dict(os.environ)
                if self.max_thinking is not None:
                    env['MAX_THINKING_TOKENS'] = str(self.max_thinking)
                p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=self.timeout,
                                   cwd='/tmp', env=env)
                out = json.loads(p.stdout)
                if out.get('is_error') or out.get('subtype') != 'success':
                    raise RuntimeError(str(out.get('result'))[:300] or out.get('api_error_status'))
                u = out.get('usage', {})
                cost = float(out.get('total_cost_usd') or 0.0)
                _ledger_update('claude_list_price', cost)
                return {'text': out.get('result', ''), 'latency': time.time() - t0,
                        'in_tok': u.get('input_tokens', 0) + u.get('cache_read_input_tokens', 0)
                        + u.get('cache_creation_input_tokens', 0),
                        'out_tok': u.get('output_tokens', 0),
                        'think_tok': (u.get('output_tokens_details') or {}).get('thinking_tokens', 0),
                        'cost': cost}
            except Exception as e:  # noqa: BLE001
                err = f'{type(e).__name__}: {e}'
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f'claude CLI falhou: {err}')


class Gemini(LLM):
    def __init__(self, model: str, thinking: str | int | None = None, max_out: int = 8192, timeout: int = 300):
        self.model, self.thinking, self.max_out, self.timeout = model, thinking, max_out, timeout
        self.name = f'{model}-{thinking}' if thinking is not None else model
        self.key = _google_key()

    def complete(self, system: str, user: str, retries: int = 6) -> dict:
        _check_budget()
        gen = {'maxOutputTokens': self.max_out}
        if isinstance(self.thinking, int):
            gen['thinkingConfig'] = {'thinkingBudget': self.thinking}
        elif isinstance(self.thinking, str):
            gen['thinkingConfig'] = {'thinkingLevel': self.thinking}
        body = {'contents': [{'role': 'user', 'parts': [{'text': user}]}], 'generationConfig': gen}
        if self.model.startswith('gemma'):
            body['contents'][0]['parts'][0]['text'] = system + '\n\n' + user
        else:
            body['systemInstruction'] = {'parts': [{'text': system}]}
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent'
        data = json.dumps(body).encode()
        err = ''
        for attempt in range(retries):
            t0 = time.time()
            try:
                req = urllib.request.Request(url, data=data, headers={'x-goog-api-key': self.key,
                                                                     'Content-Type': 'application/json'})
                out = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                u = out.get('usageMetadata', {})
                pin, pout = GEMINI_PRICES.get(self.model, (2.0, 12.0))
                tin = u.get('promptTokenCount', 0)
                tout = u.get('candidatesTokenCount', 0)
                tth = u.get('thoughtsTokenCount', 0)
                cost = (tin * pin + (tout + tth) * pout) / 1e6
                _ledger_update('gemini', cost)
                cand = (out.get('candidates') or [{}])[0]
                parts = (cand.get('content') or {}).get('parts') or []
                text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
                return {'text': text, 'latency': time.time() - t0, 'in_tok': tin, 'out_tok': tout,
                        'think_tok': tth, 'cost': cost, 'finish': cand.get('finishReason')}
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}: {e.read()[:300]!r}'
                time.sleep(min(60, 4 * 2 ** attempt) if e.code in (429, 500, 503) else 2)
                if e.code in (400, 403, 404):
                    break
            except Exception as e:  # noqa: BLE001
                err = f'{type(e).__name__}: {e}'
                time.sleep(4 * (attempt + 1))
        raise RuntimeError(f'Gemini {self.model} falhou: {err}')

    def complete_fc(self, system: str, contents: list, tools: list, retries: int = 6) -> dict:
        """Function calling nativo: `contents` é a conversa (papéis user/model com partes text/functionCall/
        functionResponse) e `tools` a lista de functionDeclarations. Devolve as partes da resposta do modelo."""
        _check_budget()
        gen = {'maxOutputTokens': self.max_out}
        if isinstance(self.thinking, int):
            gen['thinkingConfig'] = {'thinkingBudget': self.thinking}
        elif isinstance(self.thinking, str):
            gen['thinkingConfig'] = {'thinkingLevel': self.thinking}
        body = {'contents': contents, 'generationConfig': gen, 'systemInstruction': {'parts': [{'text': system}]},
                'tools': [{'functionDeclarations': tools}]}
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent'
        data = json.dumps(body).encode()
        err = ''
        for attempt in range(retries):
            t0 = time.time()
            try:
                req = urllib.request.Request(url, data=data, headers={'x-goog-api-key': self.key,
                                                                     'Content-Type': 'application/json'})
                out = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                u = out.get('usageMetadata', {})
                pin, pout = GEMINI_PRICES.get(self.model, (2.0, 12.0))
                tin, tout, tth = u.get('promptTokenCount', 0), u.get('candidatesTokenCount', 0), u.get('thoughtsTokenCount', 0)
                cost = (tin * pin + (tout + tth) * pout) / 1e6
                _ledger_update('gemini', cost)
                cand = (out.get('candidates') or [{}])[0]
                parts = [p for p in ((cand.get('content') or {}).get('parts') or []) if not p.get('thought')]
                text = ''.join(p.get('text', '') for p in parts)
                calls = [p['functionCall'] for p in parts if 'functionCall' in p]
                return {'text': text, 'calls': calls, 'parts': parts, 'latency': time.time() - t0, 'in_tok': tin,
                        'out_tok': tout, 'think_tok': tth, 'cost': cost, 'finish': cand.get('finishReason')}
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}: {e.read()[:300]!r}'
                time.sleep(min(60, 4 * 2 ** attempt) if e.code in (429, 500, 503) else 2)
                if e.code in (400, 403, 404):
                    break
            except Exception as e:  # noqa: BLE001
                err = f'{type(e).__name__}: {e}'
                time.sleep(4 * (attempt + 1))
        raise RuntimeError(f'Gemini {self.model} (function calling) falhou: {err}')


# US$ por 1M tokens (entrada, saída) no Vertex AI (MaaS), estimativa conservadora (out/2026)
VERTEX_PRICES = {
    'openai/gpt-oss-120b-maas': (0.15, 0.60), 'qwen/qwen3-235b-a22b-instruct-2507-maas': (0.25, 1.00),
    'qwen/qwen3-coder-480b-a35b-instruct-maas': (1.00, 4.00), 'moonshotai/kimi-k2-thinking-maas': (0.60, 2.50),
    'minimaxai/minimax-m2-maas': (0.30, 1.20), 'xai/grok-4.6': (2.00, 6.00), 'zai-org/glm-5.2-maas': (1.40, 4.40),
    'deepseek-ai/deepseek-v3.2-maas': (0.56, 1.68),
    'qwen/qwen3-next-80b-a3b-instruct-maas': (0.30, 2.40), 'qwen/qwen3-next-80b-a3b-thinking-maas': (0.30, 2.40),
    'claude-haiku-4-5': (1.00, 5.00), 'claude-sonnet-4-6': (3.00, 15.00), 'claude-opus-5': (6.25, 25.00),
    # preços dos 5.5 no Vertex não confirmados; estimativa conservadora (para cima)
    'claude-opus-5-5': (6.25, 25.00), 'claude-sonnet-5-5': (3.75, 18.75),
}
VERTEX_PROJECT = os.environ.get('VERTEX_PROJECT', 'your-gcp-project')
_tok = {'t': 0.0, 'v': None}
_tok_lock = __import__('threading').Lock()


def _vertex_token() -> str:
    """Token do gcloud (login do usuário), renovado a cada 20 min."""
    with _tok_lock:
        if _tok['v'] is None or time.time() - _tok['t'] > 1200:
            for cmd in (['gcloud', 'auth', 'application-default', 'print-access-token'],
                        ['gcloud', 'auth', 'print-access-token']):
                p = subprocess.run(cmd, capture_output=True, text=True)
                if p.returncode == 0 and p.stdout.strip():
                    _tok['v'], _tok['t'] = p.stdout.strip(), time.time()
                    break
            else:
                raise RuntimeError('sem token do gcloud (refaça o login)')
        return _tok['v']


class Vertex(LLM):
    """Modelos do Model Garden do Vertex: abertos via endpoint compatível com OpenAI; Claude via rawPredict."""
    def __init__(self, model: str, effort: str | None = None, max_out: int = 8192, timeout: int = 600):
        self.model, self.effort, self.max_out, self.timeout = model, effort, max_out, timeout
        self.name = model.split('/')[-1] + (f'-{effort}' if effort else '')

    def complete(self, system: str, user: str, retries: int = 10) -> dict:
        _check_budget()
        if self.model.startswith('claude'):
            url = (f'https://aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT}/locations/global/publishers/'
                   f'anthropic/models/{self.model}:rawPredict')
            body = {'anthropic_version': 'vertex-2023-10-16', 'system': system, 'max_tokens': self.max_out,
                    'messages': [{'role': 'user', 'content': user}]}
            if self.effort and str(self.effort).isdigit():   # raciocínio estendido com orçamento de tokens
                body['thinking'] = {'type': 'enabled', 'budget_tokens': int(self.effort)}
                body['max_tokens'] = int(self.effort) + 4096
            elif self.effort in ('low', 'medium', 'high', 'max'):   # como o Claude Code (--effort): adaptativo
                body['thinking'] = {'type': 'adaptive'}
                body['output_config'] = {'effort': self.effort}
                body['max_tokens'] = max(self.max_out, 32000 if self.effort in ('high', 'max') else 16000)
        else:
            url = (f'https://aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT}/locations/global/endpoints/'
                   'openapi/chat/completions')
            body = {'model': self.model, 'max_tokens': self.max_out,
                    'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
            if self.effort:
                body['reasoning_effort'] = self.effort
        data = json.dumps(body).encode()
        err = ''
        for attempt in range(retries):
            t0 = time.time()
            try:
                req = urllib.request.Request(url, data=data, headers={'Authorization': f'Bearer {_vertex_token()}',
                                                                     'Content-Type': 'application/json'})
                out = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                pin, pout = VERTEX_PRICES.get(self.model, (3.0, 15.0))
                if self.model.startswith('claude'):
                    u = out.get('usage', {})
                    tin = u.get('input_tokens', 0) + u.get('cache_read_input_tokens', 0) \
                        + u.get('cache_creation_input_tokens', 0)
                    tout = u.get('output_tokens', 0)
                    text = ''.join(c.get('text', '') for c in out.get('content', []) if c.get('type') == 'text')
                    finish = out.get('stop_reason')
                else:
                    u = out.get('usage') or {}
                    tin, tout = u.get('prompt_tokens', 0), u.get('completion_tokens', 0)
                    # o xAI (Grok) não inclui o raciocínio em completion_tokens; cobra como saída
                    rt = (u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
                    if self.model.startswith('xai/') or rt > tout:
                        tout += rt
                    ch = (out.get('choices') or [{}])[0]
                    text = (ch.get('message') or {}).get('content') or ''
                    finish = ch.get('finish_reason')
                text = re.sub(r'<think>.*?</think>', '', text, flags=re.S)
                cost = (tin * pin + tout * pout) / 1e6
                _ledger_update('vertex', cost)
                return {'text': text, 'latency': time.time() - t0, 'in_tok': tin, 'out_tok': tout,
                        'think_tok': 0, 'cost': cost, 'finish': finish}
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}: {e.read()[:300]!r}'
                if e.code == 401:
                    _tok['v'] = None
                if e.code in (400, 403, 404):
                    break
                time.sleep(min(120, 5 * 2 ** attempt) * (0.75 + 0.5 * __import__('random').random()))
            except Exception as e:  # noqa: BLE001
                err = f'{type(e).__name__}: {e}'
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f'Vertex {self.model} falhou: {err}')


def make_llm(spec: str) -> LLM:
    """'claude:haiku:low', 'gemini:gemini-3.8-flash:low', 'gemini:gemini-2.5-flash-lite:0'."""
    parts = spec.split(':')
    if parts[0] == 'claude':
        return ClaudeCLI(parts[1], parts[2] if len(parts) > 2 else 'low',
                         int(parts[3]) if len(parts) > 3 else None)
    if parts[0] == 'gemini':
        th = parts[2] if len(parts) > 2 else None
        if th is not None and th.lstrip('-').isdigit():
            th = int(th)
        if th == 'none':
            th = None
        return Gemini(parts[1], th)
    if parts[0] == 'vertex':
        return Vertex(parts[1], parts[2] if len(parts) > 2 and parts[2] else None)
    raise ValueError(spec)
