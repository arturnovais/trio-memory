#!/bin/zsh
# Fase ICAART: modelos do Vertex AI no exame de trio garantido (std4).
# Kimi K2 Thinking e MiniMax M2 ficaram de fora: na sondagem estouraram 16 mil tokens de saída sem resposta válida;
# GLM 5.2 ficou de fora pela latência (> 5 min por chamada).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SUB=0-11,25-36,50-61,75-86
$PY experimentos/e3_snapshots.py run --llm vertex:openai/gpt-oss-120b-maas:low --conds full,none,oracle,scratch,toolmem,toolall --workers 6 &
$PY experimentos/e3_snapshots.py run --llm vertex:deepseek-ai/deepseek-v3.2-maas --conds full,none,oracle,scratch,toolmem,toolall --workers 4 &
$PY experimentos/e3_snapshots.py run --llm vertex:qwen/qwen3-235b-a22b-instruct-2507-maas --conds full,none,oracle --workers 6 &
$PY experimentos/e3_snapshots.py run --llm vertex:claude-haiku-4-5 --conds full,none,oracle,scratch,toolmem,toolall --workers 6 &
$PY experimentos/e3_snapshots.py run --llm vertex:claude-sonnet-4-6 --conds full,none,oracle --ids $SUB --workers 6 &
$PY experimentos/e3_snapshots.py run --llm vertex:xai/grok-4.6 --conds full,none,oracle --ids $SUB --workers 8 &
wait
echo FIM
