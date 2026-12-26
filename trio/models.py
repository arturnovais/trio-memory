"""The evaluated models: the spec that runs each one, as stored in the logs, and its name in tables and figures."""

NAMES = {
    'gemini:gemini-3.8-flash:low': 'Gemini 3.8 Flash',
    'gemini:gemini-3.8-flash:high': 'Gemini 3.8 Flash (high)',
    'gemini:gemini-3.1-pro-preview:low': 'Gemini 3.1 Pro',
    'gemini:gemini-3.1-pro-preview:high': 'Gemini 3.1 Pro (high)',
    'vertex:xai/grok-4.6': 'Grok 4.6',
    'gemini:gemma-4-31b-it': 'Gemma 4 31B',
    'claude:opus:low': 'Claude Opus 5.5',
    'claude:opus:high': 'Claude Opus 5.5 (high)',
    'vertex:claude-opus-5-5:low': 'Claude Opus 5.5 (API)',
    'vertex:claude-opus-5-5:high': 'Claude Opus 5.5 (API, high)',
    'gemini:gemini-3.5-flash:low': 'Gemini 3.5 Flash',
    'gemini:gemini-3.5-flash:high': 'Gemini 3.5 Flash (high)',
    'claude:sonnet:low': 'Claude Sonnet 5.5',
    'claude:sonnet:high': 'Claude Sonnet 5.5 (high)',
    'vertex:claude-sonnet-5-5:low': 'Claude Sonnet 5.5 (API)',
    'vertex:claude-sonnet-5-5:high': 'Claude Sonnet 5.5 (API, high)',
    'vertex:claude-sonnet-4-6': 'Claude Sonnet 4.6',
    'gemini:gemini-2.5-flash:0': 'Gemini 2.5 Flash',
    'gemini:gemini-2.5-flash:4096': 'Gemini 2.5 Flash (high)',
    'gemini:gemini-3.1-flash-lite:low': 'Gemini 3.1 Flash-Lite',
    'gemini:gemini-3.1-flash-lite:high': 'Gemini 3.1 Flash-Lite (high)',
    'vertex:openai/gpt-oss-120b-maas:low': 'gpt-oss-120b',
    'vertex:openai/gpt-oss-120b-maas:high': 'gpt-oss-120b (high)',
    'vertex:qwen/qwen3-next-80b-a3b-thinking-maas': 'Qwen3-Next Thinking',
    'vertex:qwen/qwen3-next-80b-a3b-instruct-maas': 'Qwen3-Next Instruct',
    'vertex:claude-haiku-4-5': 'Claude Haiku 4.5',
    'vertex:claude-haiku-4-5:4096': 'Claude Haiku 4.5 (high)',
    'claude:haiku:low:2048': 'Claude Haiku 4.5 (Claude Code)',
    'vertex:deepseek-ai/deepseek-v3.2-maas': 'DeepSeek V3.2',
    'vertex:qwen/qwen3-235b-a22b-instruct-2507-maas': 'Qwen3-235B',
    'gemini:gemini-2.5-flash-lite:0': 'Gemini 2.5 Flash-Lite',
    'gemini:gemini-2.5-flash-lite:4096': 'Gemini 2.5 Flash-Lite (high)',
}

# The agents of the paper in their main setting: at or above 90% with the history in the first run, and below.
STRONG = ['Gemini 3.8 Flash', 'Gemini 3.1 Pro', 'Grok 4.6', 'Gemma 4 31B', 'Claude Opus 5.5', 'Gemini 3.5 Flash',
          'Claude Sonnet 5.5']
WEAKER = ['Claude Sonnet 4.6', 'Gemini 2.5 Flash', 'Gemini 3.1 Flash-Lite', 'gpt-oss-120b', 'Qwen3-Next Thinking',
          'Claude Haiku 4.5', 'DeepSeek V3.2', 'Qwen3-235B', 'Qwen3-Next Instruct', 'Gemini 2.5 Flash-Lite']


def spec_of(name: str) -> str:
    return next(spec for spec, known in NAMES.items() if known == name)
