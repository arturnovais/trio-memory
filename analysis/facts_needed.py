"""Success with the history by the number of remembered facts that the easiest guaranteed trio needs."""

from __future__ import annotations

import pandas as pd

from trio.models import WEAKER
from trio.paths import SCRIPTED_EXAM

from .common import first_runs, main_items, save_table


def main() -> None:
    needed = pd.Series({number: item['n_mem_facts'] for number, item in main_items().items()})
    runs = first_runs()
    weaker = runs[(runs['set'] == 'std4') & (runs.cond == 'full') & runs.agent.isin(WEAKER)]
    scripted = pd.read_json(SCRIPTED_EXAM, lines=True)
    scripted = scripted[(scripted['set'] == 'std4') & (scripted.policy == '8')]
    table = pd.DataFrame({
        'items': needed.value_counts(),
        'weaker agents, pooled': 100 * weaker.groupby(weaker.id.map(needed)).success.mean(),
        'scripted, last 8 reveals': 100 * scripted.groupby(scripted.id.map(needed)).success.mean(),
    })
    save_table(table.rename_axis('facts needed').reset_index(), 'facts_needed')


if __name__ == '__main__':
    main()
