#!/bin/zsh
# Fase ICAART: partidas completas (LLM no P1 contra 3 bots de memória perfeita), mesmas sementes 0-29 das fases anteriores.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY experimentos/e2_llm.py --llm gemini:gemini-3.8-flash:low --conds oracle_prob,toolmem --seeds 0-29 --workers 8 &
$PY experimentos/e2_llm.py --llm gemini:gemini-3.8-flash:high --conds full --seeds 0-29 --workers 8 &
$PY experimentos/e2_llm.py --llm gemini:gemini-3.1-flash-lite:low --conds oracle_prob,scratch,toolmem --seeds 0-29 --workers 8 &
$PY experimentos/e2_llm.py --llm vertex:openai/gpt-oss-120b-maas:low --conds full,oracle,none,oracle_prob --seeds 0-19 --workers 6 &
$PY experimentos/e2_llm.py --llm vertex:deepseek-ai/deepseek-v3.2-maas --conds full,oracle,none,oracle_prob --seeds 0-19 --workers 4 &
wait
echo FIM
