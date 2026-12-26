"""How much of its store Mem0 returns for the numbers in hand, from a replay of the exam without the agent."""

from __future__ import annotations

import pandas as pd

from trio.paths import MEM0_REPLAY, MEM0_REPLAY_FULL_STORE

from .common import save_table


def main() -> None:
    # The first replay kept at most 20 memories of each store, so the items with larger stores were replayed.
    first = pd.read_json(MEM0_REPLAY, lines=True).set_index('id')
    replay = pd.read_json(MEM0_REPLAY_FULL_STORE, lines=True).set_index('id').combine_first(first)
    returned = replay.retrieved.map(len)
    table = pd.DataFrame({'item': replay.index, 'memories in the store': replay.n_store, 'returned': returned,
                          'whole store returned': returned >= replay.n_store})
    save_table(table, 'mem0_retrieval')
    print(f'\nThe search returned the whole store in {table["whole store returned"].sum()} of {len(table)} items '
          f'(stores of {replay.n_store.min():.0f} to {replay.n_store.max():.0f} memories)')


if __name__ == '__main__':
    main()
