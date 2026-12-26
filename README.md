# Trio as an exact memory ground truth for LLM agents

Code, exam items, prompts, logs and tables of the paper *Held but Not Used, Stored but Not Asked For: Locating the
Memory Failures of LLM Agents with an Exact Ground Truth* (ICAART 2027).

In the card game Trio every reveal is public. A tracker can therefore compute, at every decision, what a player should
remember and whether memory alone guarantees a trio. The repository has the game, the tracker, the agents under each
way of showing them the past (the *harness*), the logs of all runs, and one script per table or figure.

## Layout

| path | content |
|---|---|
| `trio/engine.py`, `trio/knowledge.py` | the rules, and the tracker with the guaranteed trios |
| `trio/bots.py`, `trio/runner.py` | the scripted agents, and complete games with their scores per decision |
| `trio/exam.py` | the exam: its six item sets, how items are drawn and replayed |
| `trio/prompts.py`, `trio/harnesses.py`, `trio/tools.py` | the text shown to the models, one class per condition, the tools |
| `trio/agent.py`, `trio/backends.py`, `trio/models.py` | the LLM agent, the model APIs, the names of the models |
| `trio/written_state.py` | the parser of the states that agents write |
| `experiments/` | scripts that create the logs, and the tables of runs (`*_runs.csv`) |
| `analysis/` | scripts that read the logs and write the tables and figures |
| `results/` | logs (`*.jsonl`), exam items (`exam_items*.json`), `tables/` and `figures/` |
| `docs/extended_results.pdf` | longer tables and figures than the paper has room for |
| `docs/src/` | its LaTeX source and figures |
| `tests/` | rules, tracker, statistics, prompts and run tables |

## Install

Python 3.12 or later, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/arturnovais/trio-memory.git
cd trio-memory
uv sync
uv run pytest
```

## Recompute the tables and figures

```bash
uv run python reproduce.py
```

This takes under a minute, reads only `results/`, and calls no model. It rewrites `results/tables/`, `results/figures/`
and the figures in `docs/src/`, and prints the claims of the text; tables of more than 60 rows are only written to
their file. Each script also runs alone. "Ext." is `docs/extended_results.pdf`.

| result | command (`uv run python -m ...`) | output |
|---|---|---|
| Figure 1, the example (item 37) | `analysis.example_decision` | printed |
| Figures 2 and 3 | `analysis.figures` | `figures/models.pdf`, `figures/harness.pdf` |
| Ext. Figures 1 to 3 | `analysis.extended_figures` | `docs/src/*.pdf` |
| Scores of every agent and condition (Figures 2 and 3, Sec. 5.1 to 5.3); invalid answers, also counted as failures (Sec. 4, Ext. Table 4); successes with other numbers (Sec. 3.2) | `analysis.exam_table` | `exam_scores.csv` |
| Scripted agents by memory (Sec. 3.3, Ext. Table 1) | `analysis.scripted_agents` | `scripted_exam.csv`, `scripted_games.csv` |
| Stability of single runs (Sec. 4) | `analysis.run_stability` | `run_stability.csv` |
| **The 55 main comparisons**, with Holm (Sec. 4, marks of Figure 3) | `analysis.holm_family` | `holm_family.csv` |
| Written states (Table 3, Ext. Table 3); wrong entries, first reveals, answers logged without their beginning, LLM judge (Sec. 5.2) | `analysis.written_state` | `written_states.csv`, `written_states_by_item.csv` |
| Low and high reasoning effort; first reveals (Sec. 5.2, Ext. Table 4) | `analysis.reasoning_effort` | `reasoning_effort.csv` |
| Success by number of facts needed (Ext. Table 5) | `analysis.facts_needed` | `facts_needed.csv` |
| Losses by hand, fact age and game length; scripted agent (Sec. 5.3, Ext. Table 6) | `analysis.selection` | `selection.csv`, `success_by_fact_age.csv` |
| Size of the Mem0 stores and what the search returns (Sec. 5.3) | `analysis.mem0_retrieval` | `mem0_retrieval.csv` |
| What the agents look up (Table 4, Ext. Table 7); numbers in hand and calls used (Sec. 5.3) | `analysis.lookup_behaviour` | `lookup_behaviour.csv` |
| Prompt, interface, budget and policy of the lookup tool (Sec. 5.3) | `analysis.lookup_variants` | `lookup_variants.csv` |
| Provider API, eight players, long games, high effort (Sec. 5.3, Ext. Table 8) | `analysis.robustness` | `robustness.csv` |
| Complete games (Table 5, Sec. 5.4, Ext. Tables 9 and 10), **with all other conditions** | `analysis.complete_games` | `complete_games.csv` |
| Team variant (Sec. 5.4, Ext. Table 12) | `analysis.team_games` | `team_games.csv`, `team_tests.csv` |

Tables 1 and 2 of the paper and Ext. Tables 2 and 11 have no computed numbers. The numbers in `docs/src/` are typed by
hand from the tables above. To build the PDF again (needs [Tectonic](https://tectonic-typesetting.github.io)):

```bash
tectonic -X compile --outdir docs docs/src/extended_results.tex
```

## Agents

Logs and commands name an agent by its *spec*, `provider:model:setting`. The names used in the paper are in
`trio/models.py`. Sampling settings are the defaults of each provider.

| agent | spec | low setting | high setting |
|---|---|---|---|
| Gemini 3.8 Flash | `gemini:gemini-3.8-flash:low` | thinking level low | `:high`, level high |
| Gemini 3.5 Flash | `gemini:gemini-3.5-flash:low` | thinking level low | `:high`, level high |
| Gemini 3.1 Pro | `gemini:gemini-3.1-pro-preview:low` | thinking level low | `:high`, level high |
| Gemini 3.1 Flash-Lite | `gemini:gemini-3.1-flash-lite:low` | thinking level low | `:high`, level high |
| Gemini 2.5 Flash | `gemini:gemini-2.5-flash:0` | thinking budget 0 | `:4096`, tokens |
| Gemini 2.5 Flash-Lite | `gemini:gemini-2.5-flash-lite:0` | thinking budget 0 | `:4096`, tokens |
| Gemma 4 31B | `gemini:gemma-4-31b-it` | default | |
| Claude Opus 5.5 | `claude:opus:low` | effort low | `:high`, effort high |
| Claude Sonnet 5.5 | `claude:sonnet:low` | effort low | `:high`, effort high |
| Claude Opus 5.5 (API) | `vertex:claude-opus-5-5:low` | adaptive thinking, effort low | `:high`, effort high |
| Claude Sonnet 5.5 (API) | `vertex:claude-sonnet-5-5:low` | adaptive thinking, effort low | `:high`, effort high |
| Claude Sonnet 4.6 | `vertex:claude-sonnet-4-6` | no thinking | |
| Claude Haiku 4.5 | `vertex:claude-haiku-4-5` | no thinking | `:4096`, tokens |
| Claude Haiku 4.5 (Claude Code), complete games only | `claude:haiku:low:2048` | at most 2048 thinking tokens | |
| gpt-oss-120b | `vertex:openai/gpt-oss-120b-maas:low` | reasoning effort low | `:high`, effort high |
| Grok 4.6 | `vertex:xai/grok-4.6` | default | |
| DeepSeek V3.2 | `vertex:deepseek-ai/deepseek-v3.2-maas` | default | |
| Qwen3-235B | `vertex:qwen/qwen3-235b-a22b-instruct-2507-maas` | default | |
| Qwen3-Next Instruct | `vertex:qwen/qwen3-next-80b-a3b-instruct-maas` | default | |
| Qwen3-Next Thinking | `vertex:qwen/qwen3-next-80b-a3b-thinking-maas` | default | |

The routes are the Gemini API (`gemini`), Vertex AI (`vertex`) and Claude Code without its tools (`claude`), where
`opus` and `sonnet` stood for Opus 5.5 and Sonnet 5.5.

## Conditions

Each condition is a small class in `trio/harnesses.py`; the table `HARNESSES` there maps the name in the logs to it.

| condition in the paper | name in the logs |
|---|---|
| no memory | `none` |
| history, scratch | `full`, `scratch` |
| notes, ledger, Mem0 | `notes`, `ledger_inc`, `mem0` |
| oracle; with probabilities | `oracle`; `oracle_prob` |
| last 8 turns | `window` |
| hand key; uncapped | `rag`; `rag_all` |
| opportunity key | `rag_opp` |
| retrieval tools | `toolmem` |
| lookup tool | `toolstate` |
| hand shown last | `toolstate_handlast` |
| list of numbers first | `toolstate_nums12` |
| several numbers per call | `toolstate_batch` |
| told to ask for all twelve | `toolstate_all` |
| twelve calls | `toolstate_12` |

The other names are variants described by their class. In complete games the ledger is `ledger`: it starts empty with
the game, while in the exam it is first rebuilt from the past of the item. To read a prompt as a model received it:

```bash
uv run python -m experiments.show_prompt toolstate --item 37
```

## Logs

- `exam_results.jsonl`: one record per agent, condition, item and run. `steps` scores each reveal against the tracker.
- `exam_calls.jsonl`, `game_calls.jsonl`, `team_calls.jsonl`: one record per decision, with the end of the answer, the
  tool calls with their results, the length of the prompt, tokens, latency and approximate cost in US$.
- `games.jsonl`, `team_games.jsonl`: one record per complete game.
- `scripted_*.jsonl`: the scripted agents. `mem0_replay*.jsonl`: Mem0 stores and searches.
  `state_parser_judge.jsonl`: labels of the LLM judge.

The less obvious fields:

| field | meaning |
|---|---|
| `k` | which reveal of the turn: 1, 2 or 3 |
| `kv` | the number of the revealed card, if a perfect memory knows it before the reveal |
| `target` | the number that the turn is after: that of its first card |
| `first_in_guaranteed` | the first card of the turn belongs to a guaranteed trio |
| `n_truth`, `n_claimed`, `tp` | in `probe`: cards a perfect memory knows, cards the agent listed, and those in both |
| `n_tries`, `invalid` | calls made for the decision, and whether the last answer was still invalid |
| `rep`, `set` | number of the repetition (missing: 0) and item set (missing: `std4`, the main exam) |
| `g_in_hand`, `asked_g` | a guaranteed number is in the hand; it is among the numbers the scripted agent sees |
| `key`, `pol` | retrieval key or lookup policy of the scripted agent |
| `mode` | who chooses the swaps in a team: the agents (`llm2`), or a rule that gives a number held once (`llm2_heur`) or a random card (`llm2_rand`); in `llm_bot` the partner is a scripted agent |
| `recall_*`, `stale_*`, `regret_*`, `certain_avail`, `missed_certain` | measures that no table uses; the code no longer writes them |

Notes on the data:

- An answer still invalid after a retry was replaced by a random legal card. Most invalid answers reached the output cap
  of 8,192 tokens. `exam_scores.csv` also has the scores with these answers counted as failures.
- `response` keeps the last 1,500 characters of the last reply. The written state of a long answer may therefore miss
  its beginning, and count as incomplete.
- The first prompt of an item can be rebuilt with `experiments.show_prompt`, except for `notes`, `ledger_inc` and
  `mem0`: the calls that wrote the notes, the ledger and the Mem0 store while the past was replayed were not logged.
- The parser of written states reads "Lowest" with a capital letter as the highest card. It is kept because the
  published labels and the sample of the judge come from it. Without this error, the notes of Gemini 3.1 Flash-Lite
  would have 61% of complete states instead of 58%, and 15 of its 40 failures with a complete state instead of 13.
- The first run of a cell is the first logged one with `rep` 0. In some runs the agent first listed every card it knew
  (`probe`), in a separate call that was not shown to it when it played. Three history cells (Gemini 3.1 Pro, Claude
  Opus 5.5 and Claude Sonnet 5.5) take 48 items from such a run and 52 from a run without it.
- Some attempts were interrupted and repeated, so `exam_calls.jsonl` has a few more attempts than there are results.
  The analyses of lookups and written states use the first attempt at each item.
- Grok 4.6 without memory ran on 9 items only and is not in Figure 2.
- The logs also have trial rows that no analysis reads: one exam item each of MiniMax M2 and Kimi K2 Thinking, and three
  complete games of Claude Haiku 4.5 with another setting (`claude:haiku:low`).

## Run the experiments again

The scripted agents and the exam items need no model:

```bash
uv run python -m experiments.generate_exam std4 --check
uv run python -m experiments.scripted exam
```

Drawing the items takes one or two minutes for `std4` and `long`, about ten for `p8`, `deep` and `q12x4`, and up to an
hour for `big30`. No table or figure needs this step, since the items are stored, and the paper does not use `deep`,
`q12x4` and `big30`.

The other scripts call paid APIs. They append to the logs in `results/` and skip what is already there, so move the
logs away first. The Gemini API needs `GOOGLE_API_KEY`; Vertex AI needs `VERTEX_PROJECT` and a `gcloud` login; Claude
Code needs the `claude` command; Mem0 needs `uv sync --extra mem0`.

```bash
uv run python -m experiments.run_exam --group main
uv run python -m experiments.run_games --group main
uv run python -m experiments.run_team_games --group main
uv run python -m experiments.mem0_replay
uv run python -m experiments.validate_state_parser
```

The published runs are listed in `exam_runs.csv`, `game_runs.csv` and `team_runs.csv` (agent, condition, items or deals,
repetition). The groups of the exam are `main`, `other_conditions`, `lookup_variants`, `api`, `high_effort`, `repeats`,
`eight_players`, `long_games` and `other_decks`; the last one is not used in the paper. Cells of fewer than five items
were trials and are not listed. A single run can also be given by hand:

```bash
uv run python -m experiments.run_exam --model gemini:gemini-3.8-flash:low --condition rag --items 0-11,25-36
```

## Cite

```bibtex
@inproceedings{novais2027held,
  title     = {Held but Not Used, Stored but Not Asked For: Locating the Memory Failures of {LLM} Agents with an Exact
               Ground Truth},
  author    = {Artur Novais and Daniel Pedrozo and Thiago Pedroso de Jesus and Gustavo Pereira and Victor Arantes and
               Vin{\'i}cius Aguiar and S{\'a}vio Teles de Oliveira and Anderson Soares},
  booktitle = {Proceedings of the 19th International Conference on Agents and Artificial Intelligence (ICAART)},
  year      = {2027},
  note      = {To appear}
}
```

## Licence

MIT, for the code and the data.
