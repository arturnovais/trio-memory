"""Draw the items of an exam set from scripted games.

This takes one or two minutes for `std4` and `long`, about ten for the other sets, and up to an hour for `big30`.

    python -m experiments.generate_exam std4 --check     # compare with the stored items and write nothing
"""

from __future__ import annotations

import argparse
import json

from trio.exam import EXAM_SETS, generate_items, load_items


def same_items(items: list[dict], stored: list[dict]) -> bool:
    """Equality, except for the field `set`, which the stored items of the main exam do not have."""
    return [{**item, 'set': None} for item in items] == [{**item, 'set': None} for item in stored]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('set', choices=EXAM_SETS)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    items = generate_items(args.set)
    if args.check:
        if not same_items(items, load_items(args.set)):
            raise SystemExit(f'{args.set}: the new items differ from the stored ones')
        print(f'{args.set}: {len(items)} items, equal to the stored ones')
    else:
        EXAM_SETS[args.set].path.write_text(json.dumps(items))
        print(f'{args.set}: {len(items)} items written')


if __name__ == '__main__':
    main()
