import pandas as pd
import pytest

from analysis.common import holm, mcnemar, wilson


def test_holm_multiplies_by_the_remaining_tests_and_never_decreases():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.6, 0.7]) == [1.0, 1.0]


def test_mcnemar_uses_the_common_items_and_only_the_discordant_ones():
    first = pd.Series([True] * 10)
    second = pd.Series([False] * 6 + [True] * 2)
    test = mcnemar(first, second)
    assert (test.n, test.first, test.second, test.difference) == (8, 100, 25, -75)
    assert test.p == pytest.approx(2 / 2 ** 6)


def test_wilson_interval():
    assert wilson(50, 100) == pytest.approx((40.38, 59.62), abs=0.01)
    assert wilson(0, 10)[0] == 0
