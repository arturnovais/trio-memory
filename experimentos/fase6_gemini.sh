#!/bin/zsh
# Fase ICAART: grade de harness no exame de trio garantido (Gemini API).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FL=gemini:gemini-3.1-flash-lite:low
F=gemini:gemini-3.8-flash:low
$PY experimentos/e3_snapshots.py run --llm $FL --conds scratch,toolmem,toolall,oracle_prob --workers 10 &
$PY experimentos/e3_snapshots.py run --llm $F --conds toolmem,toolall --workers 10 &
$PY experimentos/e3_snapshots.py run --set long --llm $F --conds toolmem,toolall,scratch --workers 8 &
wait
$PY experimentos/e3_snapshots.py run --set long --llm $FL --conds oracle,toolmem,toolall,scratch,notes --workers 10 &
$PY experimentos/e3_snapshots.py run --llm gemini:gemini-3.8-flash:high --conds full --workers 10 &
$PY experimentos/e3_snapshots.py run --llm gemini:gemini-3.1-flash-lite:high --conds full,oracle --workers 10 &
wait
echo FIM
