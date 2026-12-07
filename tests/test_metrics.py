import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hm_metrics import apk, mapk, ndcgk  # noqa: E402


def test_perfect_list():
    assert apk({1, 2}, [1, 2]) == 1.0
    assert ndcgk({1, 2}, [1, 2]) == 1.0


def test_hit_in_second_position():
    assert apk({1, 2}, [3, 1]) == 0.25            # (1/2) / min(2, 12)


def test_late_hit():
    assert apk({1}, [9, 8, 1]) == pytest.approx(1 / 3)


def test_repeated_item_scores_once():
    assert apk({1, 2}, [1, 1, 2]) == pytest.approx((1 + 2 / 3) / 2)


def test_only_first_k_count():
    assert apk({99}, list(range(12)) + [99]) == 0.0


def test_denominator_capped_at_k():
    actual = set(range(20))
    assert apk(actual, list(range(12))) == 1.0      # 12 hits out of min(20, 12)


def test_empty_cases():
    assert apk(set(), [1, 2]) == 0.0
    assert apk({1}, []) == 0.0
    assert ndcgk(set(), [1]) == 0.0


def test_ndcg_value():
    assert ndcgk({1}, [2, 1]) == pytest.approx(1 / math.log2(3))


def test_mapk_is_mean():
    assert mapk([{1}, {2}], [[1], [3, 2]]) == pytest.approx((1.0 + 0.5) / 2)
