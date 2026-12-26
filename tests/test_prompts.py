"""The prompts are part of the experiment: they must not change."""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.show_prompt import first_prompt
from trio.exam import load_items
from trio.harnesses import HARNESSES
from trio.paths import EXAM_CALLS

HASHES = json.loads((Path(__file__).parent / 'prompt_hashes.json').read_text())
CONDITIONS = [condition for condition in HARNESSES if condition != 'mem0']   # its prompts depend on a model


@pytest.mark.parametrize('condition', CONDITIONS)
def test_prompts_are_byte_identical_to_those_of_the_study(condition):
    digest = hashlib.sha256()
    for item in load_items('std4')[::10] + load_items('long')[::20]:
        digest.update('\n'.join(first_prompt(item, condition)).encode())
    assert digest.hexdigest() == HASHES[condition]


def test_rebuilt_prompts_have_the_logged_length():
    items = {(item['seed'], item['turn']): item for item in load_items('std4')[::10]}
    conditions = {'full', 'scratch', 'oracle', 'rag', 'toolmem', 'toolstate'}
    checked = 0
    with open(EXAM_CALLS) as log:
        for call in map(json.loads, log):
            model, condition = call['agent'].split('|')
            item = items.get((call['seed'], call['turn']))
            if item and call['k'] == 1 and model == 'gemini-3.8-flash-low' and condition in conditions:
                assert len(first_prompt(item, condition)[1]) == call['prompt_chars']
                checked += 1
    assert checked >= 10 * len(conditions)
