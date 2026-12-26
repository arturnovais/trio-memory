"""Model backends: the Gemini API, Vertex AI and Claude Code without its tools. Sampling settings are the defaults."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

# US$ per million input and output tokens (thinking counts as output), used only to log an approximate cost per call.
PRICES = {
    'gemini-3.8-flash': (0.75, 3.75),
    'gemini-3.5-flash': (1.50, 9.00),
    'gemini-3.1-pro-preview': (2.00, 12.00),
    'gemini-3.1-flash-lite': (0.25, 1.50),
    'gemini-2.5-flash': (0.30, 2.50),
    'gemini-2.5-flash-lite': (0.10, 0.40),
    'gemma-4-31b-it': (0.0, 0.0),
    'claude-opus-5-5': (6.25, 25.00),
    'claude-sonnet-5-5': (3.75, 18.75),
    'claude-sonnet-4-6': (3.00, 15.00),
    'claude-haiku-4-5': (1.00, 5.00),
    'xai/grok-4.6': (2.00, 6.00),
    'openai/gpt-oss-120b-maas': (0.15, 0.60),
    'deepseek-ai/deepseek-v3.2-maas': (0.56, 1.68),
    'qwen/qwen3-235b-a22b-instruct-2507-maas': (0.25, 1.00),
    'qwen/qwen3-next-80b-a3b-instruct-maas': (0.30, 2.40),
    'qwen/qwen3-next-80b-a3b-thinking-maas': (0.30, 2.40),
}
MAX_OUTPUT_TOKENS = 8192
TOKEN_LIFETIME = 1200


@dataclass
class Reply:
    text: str
    in_tok: int = 0
    out_tok: int = 0
    think_tok: int = 0
    cost: float = 0.0
    latency: float = 0.0
    calls: list[dict] = field(default_factory=list)   # native tool calls
    parts: list[dict] = field(default_factory=list)   # the answer as the API returned it, for multi-step conversations


class Backend:
    name: str

    def complete(self, system: str, user: str) -> Reply:
        raise NotImplementedError

    def complete_with_tools(self, system: str, contents: list[dict], tools: list[dict]) -> Reply:
        raise NotImplementedError(f'{self.name} has no native tool calls here')


def make_backend(spec: str) -> Backend:
    """'gemini:gemini-3.8-flash:low', 'gemini:gemini-2.5-flash:4096', 'vertex:xai/grok-4.6', 'claude:opus:low'."""
    provider, model, *settings = spec.split(':')
    if provider == 'gemini':
        return Gemini(model, *settings)
    if provider == 'vertex':
        return Vertex(model, *settings)
    if provider == 'claude':
        return ClaudeCode(model, *settings)
    raise ValueError(f'unknown provider in {spec!r}')


class Gemini(Backend):
    """`thinking` is a level ('low', 'high') or a number of tokens."""

    def __init__(self, model: str, thinking: str | None = None):
        self.model = model
        self.thinking = thinking
        self.name = f'{model}-{thinking}' if thinking else model

    def complete(self, system: str, user: str) -> Reply:
        if self.model.startswith('gemma'):   # Gemma takes no system instruction
            return self._generate({'contents': [_user_content(f'{system}\n\n{user}')]})
        body: dict = {'contents': [_user_content(user)]}
        if system:
            body['systemInstruction'] = {'parts': [{'text': system}]}
        return self._generate(body)

    def complete_with_tools(self, system: str, contents: list[dict], tools: list[dict]) -> Reply:
        return self._generate({'contents': contents, 'systemInstruction': {'parts': [{'text': system}]},
                               'tools': [{'functionDeclarations': tools}]})

    def _generate(self, body: dict) -> Reply:
        config: dict = {'maxOutputTokens': MAX_OUTPUT_TOKENS}
        if self.thinking and self.thinking.isdigit():
            config['thinkingConfig'] = {'thinkingBudget': int(self.thinking)}
        elif self.thinking:
            config['thinkingConfig'] = {'thinkingLevel': self.thinking}
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent'
        headers = {'x-goog-api-key': os.environ['GOOGLE_API_KEY']}
        answer, latency = _with_retries(lambda: _post(url, {**body, 'generationConfig': config}, headers))
        usage = answer.get('usageMetadata', {})
        in_tok, out_tok, think_tok = (usage.get(key, 0) for key in
                                      ('promptTokenCount', 'candidatesTokenCount', 'thoughtsTokenCount'))
        candidate = (answer.get('candidates') or [{}])[0]
        parts = [part for part in (candidate.get('content') or {}).get('parts') or [] if not part.get('thought')]
        return Reply(text=''.join(part.get('text', '') for part in parts), in_tok=in_tok, out_tok=out_tok,
                     think_tok=think_tok, cost=_cost(self.model, in_tok, out_tok + think_tok), latency=latency,
                     calls=[part['functionCall'] for part in parts if 'functionCall' in part], parts=parts)


class Vertex(Backend):
    """Claude and open models on Vertex AI. `effort` is a level, or for Claude also a number of thinking tokens."""

    def __init__(self, model: str, effort: str | None = None):
        self.model = model
        self.effort = effort
        self.name = model.split('/')[-1] + (f'-{effort}' if effort else '')

    def complete(self, system: str, user: str) -> Reply:
        base = (f"https://aiplatform.googleapis.com/v1/projects/{os.environ['VERTEX_PROJECT']}/locations/global")
        if self.model.startswith('claude'):
            url = f'{base}/publishers/anthropic/models/{self.model}:rawPredict'
            body, read = self._claude_body(system, user), self._read_claude
        else:
            url = f'{base}/endpoints/openapi/chat/completions'
            body, read = self._chat_body(system, user), self._read_chat
        answer, latency = _with_retries(
            lambda: _post(url, body, {'Authorization': f'Bearer {_GOOGLE_CLOUD_TOKEN.get()}'}))
        text, in_tok, out_tok = read(answer)
        return Reply(text=re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL), in_tok=in_tok, out_tok=out_tok,
                     cost=_cost(self.model, in_tok, out_tok), latency=latency)

    def _claude_body(self, system: str, user: str) -> dict:
        body = {'anthropic_version': 'vertex-2023-10-16', 'system': system, 'max_tokens': MAX_OUTPUT_TOKENS,
                'messages': [{'role': 'user', 'content': user}]}
        if self.effort and self.effort.isdigit():
            body['thinking'] = {'type': 'enabled', 'budget_tokens': int(self.effort)}
            body['max_tokens'] = int(self.effort) + 4096
        elif self.effort:
            body['thinking'] = {'type': 'adaptive'}
            body['output_config'] = {'effort': self.effort}
            body['max_tokens'] = 32000 if self.effort == 'high' else 16000
        return body

    def _chat_body(self, system: str, user: str) -> dict:
        body = {'model': self.model, 'max_tokens': MAX_OUTPUT_TOKENS,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
        if self.effort:
            body['reasoning_effort'] = self.effort
        return body

    @staticmethod
    def _read_claude(answer: dict) -> tuple[str, int, int]:
        text = ''.join(block.get('text', '') for block in answer.get('content', []) if block.get('type') == 'text')
        usage = answer.get('usage', {})
        return text, _claude_input_tokens(usage), usage.get('output_tokens', 0)

    def _read_chat(self, answer: dict) -> tuple[str, int, int]:
        choice = (answer.get('choices') or [{}])[0]
        text = (choice.get('message') or {}).get('content') or ''
        usage = answer.get('usage') or {}
        out_tok = usage.get('completion_tokens', 0)
        reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
        if self.model.startswith('xai/') or reasoning > out_tok:   # reported apart from the completion tokens
            out_tok += reasoning
        return text, usage.get('prompt_tokens', 0), out_tok


class ClaudeCode(Backend):
    """Claude Code without its own tools. `max_thinking` limits the thinking tokens of models without effort levels."""

    def __init__(self, model: str, effort: str = 'low', max_thinking: str | None = None):
        self.model = model
        self.effort = effort
        self.max_thinking = max_thinking
        self.name = f'claude-{model}-{effort}' + (f'-t{max_thinking}' if max_thinking else '')

    def complete(self, system: str, user: str) -> Reply:
        answer, latency = _with_retries(lambda: self._run(system, user))
        usage = answer.get('usage', {})
        return Reply(text=answer.get('result', ''), in_tok=_claude_input_tokens(usage),
                     out_tok=usage.get('output_tokens', 0),
                     think_tok=(usage.get('output_tokens_details') or {}).get('thinking_tokens', 0),
                     cost=answer.get('total_cost_usd') or 0.0, latency=latency)

    def _run(self, system: str, user: str) -> dict:
        command = ['claude', '-p', '--model', self.model, '--effort', self.effort, '--system-prompt', system,
                   '--tools', '', '--strict-mcp-config', '--no-session-persistence', '--disable-slash-commands',
                   '--output-format', 'json']
        env = dict(os.environ)
        if self.max_thinking:
            env['MAX_THINKING_TOKENS'] = self.max_thinking
        # An empty folder, so that Claude Code finds no project files to read.
        with tempfile.TemporaryDirectory() as folder:
            run = subprocess.run(command, input=user, capture_output=True, text=True, timeout=900, cwd=folder, env=env,
                                 check=False)
        if not run.stdout:
            raise ConnectionError(run.stderr[:300])
        answer = json.loads(run.stdout)
        if answer.get('is_error'):
            raise ConnectionError(str(answer.get('result'))[:300])
        return answer


class _GoogleCloudToken:
    """The access token of the logged-in gcloud user, renewed when it gets old."""

    def __init__(self):
        self.lock = threading.Lock()
        self.token = ''
        self.obtained_at = 0.0

    def get(self) -> str:
        with self.lock:
            if not self.token or time.time() - self.obtained_at > TOKEN_LIFETIME:
                run = subprocess.run(['gcloud', 'auth', 'application-default', 'print-access-token'],
                                     capture_output=True, text=True, check=True)
                self.token, self.obtained_at = run.stdout.strip(), time.time()
            return self.token


_GOOGLE_CLOUD_TOKEN = _GoogleCloudToken()


def _with_retries(call: Callable[[], dict], attempts: int = 8) -> tuple[dict, float]:
    """Run a model call, waiting longer after each transient error. Returns the answer and its latency."""
    for attempt in range(1, attempts + 1):
        start = time.time()
        try:
            return call(), time.time() - start
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403, 404) or attempt == attempts:
                raise RuntimeError(f'HTTP {error.code}: {error.read()[:300]!r}') from error
        except (OSError, json.JSONDecodeError, subprocess.TimeoutExpired):
            if attempt == attempts:
                raise
        time.sleep(min(120, 4 * 2 ** (attempt - 1)) * random.uniform(0.75, 1.25))
    raise AssertionError('unreachable')


def _post(url: str, body: dict, headers: dict) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={**headers, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def _user_content(text: str) -> dict:
    return {'role': 'user', 'parts': [{'text': text}]}


def _claude_input_tokens(usage: dict) -> int:
    return sum(usage.get(key, 0) for key in ('input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))


def _cost(model: str, in_tok: int, out_tok: int) -> float:
    price_in, price_out = PRICES[model]
    return (in_tok * price_in + out_tok * price_out) / 1e6
