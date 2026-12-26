"""Recompute every table (`results/tables`) and figure of the paper and of the extended results from the stored logs."""

from __future__ import annotations

from analysis import (
    complete_games,
    exam_table,
    example_decision,
    extended_figures,
    facts_needed,
    figures,
    holm_family,
    lookup_behaviour,
    lookup_variants,
    mem0_retrieval,
    reasoning_effort,
    robustness,
    run_stability,
    scripted_agents,
    selection,
    team_games,
    written_state,
)

ANALYSES = [example_decision, scripted_agents, exam_table, run_stability, holm_family, written_state, facts_needed,
            reasoning_effort, selection, mem0_retrieval, lookup_behaviour, lookup_variants, robustness, complete_games,
            team_games, figures, extended_figures]


def main() -> None:
    for analysis in ANALYSES:
        print(f'\n=== {analysis.__name__}: {analysis.__doc__.splitlines()[0]}')
        analysis.main()


if __name__ == '__main__':
    main()
