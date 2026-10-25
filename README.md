# Trio as an exact memory ground truth for LLM agents

Code and data for the paper *Held but Not Used, Stored but Not Asked For: Locating the Memory Failures of LLM Agents
with an Exact Ground Truth* (under double-blind review).

In the card game Trio every reveal is public, so a per-player tracker (`trio/knowledge.py`) computes at every decision
what the player should remember and whether memory alone guarantees a trio. Agents are scored per decision.

## Layout

| Path | Content |
|---|---|
| `trio/engine.py` | Trio rules (simple mode; players, numbers, copies and centre size configurable) |
| `trio/knowledge.py` | Per-player exact knowledge state (the memory ground truth), certain sources, guaranteed trios |
| `trio/bots.py` | Scripted agents: perfect memory and memory window W (the ruler) |
| `trio/runner.py` | Games and per-decision metrics |
| `trio/render.py`, `trio/llm_agent.py` | Prompts and the LLM agent under each harness (condition) |
| `trio/llm.py` | Model backends (Gemini API, Vertex AI, Claude Code headless) |
| `experimentos/` | Experiments (`e*.py`), analyses (`an_*.py`), figures (`fig_icaart.py`) |
| `resultados/` | Raw results (`*.jsonl`) and tables (`tabelas/*.csv`) |
| `tests/` | Rules and tracker tests |

## Models and settings

- Gemini API: Gemini 3.8 Flash, 3.5 Flash, 3.1 Flash-Lite and 3.1 Pro at thinking level *low*; Gemini 2.5 Flash and
  2.5 Flash-Lite with thinking budget 0; Gemma 4 31B (thinking on, no lower level).
- Vertex AI: gpt-oss-120b (reasoning effort *low*), DeepSeek V3.2, Qwen3-235B-A22B-Instruct, Qwen3-Next-80B-A3B
  (Instruct and Thinking), Claude Haiku 4.5 and Sonnet 4.6 (no thinking), Grok 4.6 (default reasoning).
- Claude Opus 5.5 and Sonnet 5.5: through Claude Code, headless (effort *low*, tools disabled), and through the Vertex
  AI API (adaptive thinking, effort *low*).
- High effort: thinking level *high* (Gemini 3.x), 4,096 thinking tokens (Gemini 2.5 Flash and Flash-Lite, Claude
  Haiku 4.5), effort *high* (gpt-oss-120b, Claude Opus 5.5 and Sonnet 5.5).
- Sampling: provider defaults. Mem0 extracts memories with Gemini 3.8 Flash.

Model specs on the command line: `gemini:gemini-3.8-flash:low`, `gemini:gemma-4-31b-it`,
`gemini:gemini-2.5-flash:{0,4096}`, `vertex:<model>`, `claude:opus:low`, `claude:sonnet:low` (and `:high`).

## From result to script

| Result in the paper | Script → data |
|---|---|
| Ruler of scripted agents (Table 1) | `experimentos/e1_bots.py`, `e13_regua_exame.py` → `resultados/e1_bots.jsonl`, `e13_regua_exame.jsonl` |
| Exam, model × condition (Figs. 2–4) | `experimentos/e3_snapshots.py run --llm <spec> --conds <c>` → `resultados/snap_results.jsonl`; analysis `an_fase6.py` |
| Written state vs tracker (Table 3) | `experimentos/an_estado_escrito.py` → `resultados/tabelas/f7_estado_escrito.csv` |
| Parser validation (LLM judge, 120 states) | `experimentos/f11_valida_parser.py` → `resultados/f11_valida_parser.jsonl` |
| Lookup policy and interface controls (Table 7) | `experimentos/an_controles.py` → `resultados/tabelas/f8_controles.csv` |
| Twelve-call budget control | `experimentos/fase10_orcamento.sh` (condition `toolstate_12`) |
| Scripted perfect player with hand / random / opportunity lookups (Sec. 5.4, Table 6) | `experimentos/e16_lookup_bots.py` → `resultados/e16_lookup_bots.jsonl` |
| Scripted perfect player with an uncapped hand key | `experimentos/e15_chave_bots.py` → `resultados/e15_chave_bots.jsonl` |
| Mem0 retrieval replay | `experimentos/f9_mem0_recup.py` → `resultados/f9_mem0_recup*.jsonl` |
| Holm family (55 comparisons, 28 significant) | `experimentos/an_holm.py` → `resultados/tabelas/f8_holm.csv` |
| Complete games (Tables 9–10) | `experimentos/e2_llm.py`, `fase6_partidas.sh`, `an_partidas90.py` → `resultados/llm_games.jsonl` |
| Team variant (Table 12) | `experimentos/e10_times_llm.py`, `e10_times_bots.py`, `e11_convencao_bots.py`, `e12_troca_calibrada.py`, `an_times_pareado.py` |
| Figures | `experimentos/fig_icaart.py` |

Batch lookups, function calling, the sweep and the budget control on models other than Gemini 3.8 Flash are in
`resultados/snap_results.jsonl` (conditions `toolstate_batch`, `toolstate_fc`, `toolstate_all`, `toolstate_12`).

## Conditions (`--conds`)

`none`, `full` (history), `scratch`, `notes`, `ledger_inc` (ledger), `mem0`, `oracle`, `oracle_num`, `oracle_prob`,
`oracle_log`, `window` (last 8 turns), `rag` (hand key, 8 most recent reveals), `rag_all` (uncapped hand key),
`rag_opp` (opportunity key), `rag_opp_hand`, `toolmem` (retrieval tools), `toolstate` (lookup tool), and the lookup-tool
variants `toolstate_hand`, `toolstate_handlast`, `toolstate_nums12`, `toolstate_index`, `toolstate_no7`,
`toolstate_fc`, `toolstate_batch`, `toolstate_all`, `toolstate_12`. Item sets: `--set std4` (100-item exam),
`--set long` (long-game exam), `--set p8` (eight players); 48-item subset: `--ids 0-11,25-36,50-61,75-86`.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export GOOGLE_API_KEY=...            # Gemini API
export VERTEX_PROJECT=...            # Vertex AI models (gcloud auth required)
.venv/bin/python -m tests.test_engine
.venv/bin/python experimentos/e1_bots.py 600
.venv/bin/python experimentos/e3_snapshots.py gen --set std4
.venv/bin/python experimentos/e3_snapshots.py run --llm gemini:gemini-3.8-flash:low --conds full,oracle,rag,toolstate
.venv/bin/python experimentos/an_holm.py
.venv/bin/python experimentos/fig_icaart.py
```

Comments and some identifiers in the code are in Portuguese.
