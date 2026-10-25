#!/bin/zsh
# Fase 10: a perda do lookup tool é política ou orçamento? Mesma ferramenta com 12 chamadas, sem instrução.
cd "$(dirname "$0")/.."
L=resultados/logs
R() { .venv/bin/python experimentos/e3_snapshots.py run "$@"; }
( R --llm gemini:gemini-3.8-flash:low --conds toolstate_12 --workers 8 ) > $L/f10_38f.log 2>&1 &
( R --llm gemini:gemini-3.5-flash:low --conds toolstate_12 --workers 6 ) > $L/f10_35f.log 2>&1 &
( R --llm gemini:gemma-4-31b-it --conds toolstate_12 --workers 4 ) > $L/f10_gemma.log 2>&1 &
( R --llm vertex:claude-opus-5-5:low --conds toolstate_12 --workers 4 ) > $L/f10_opus.log 2>&1 &
( R --llm vertex:claude-sonnet-5-5:low --conds toolstate_12 --workers 4 ) > $L/f10_sonnet.log 2>&1 &
wait
echo FIM $(date)
