import json

import pytest

from benchmarks.real.pair_review import review, supported_pair


def test_singleton_and_weak_support():
    samples = [
        (1.0, 5, [7, 4], []),
        (1.1, 4, [4, 7], [7]),
        (1.2, 1, [1, 2], []),
        (1.3, 2, [2, 1], []),
        (1.4, 4, [1, 5], []),
        (1.5, 0.4, [1, 5], []),
    ]
    assert supported_pair(reversed(samples)) == samples[3]
    assert supported_pair([*samples, (1.6, 1, [5, 1], [])]) is None


@pytest.mark.parametrize("dt", [0, 0.02, 0.42])
def test_duplicate_or_stale(dt):
    assert supported_pair([(0, 1, [1, 2], []), (dt, 1, [2, 1], [])]) is None


def line(ts, g=1):
    return json.dumps(
        {
            "generation": g,
            "time_s": ts,
            "alerts": [{"kind": "imminent_collision", "image_ids": [3, 1], "evidence": 1}],
        }
    )


def test_do_not_look_ahead_or_merge_generations():
    assert review([line(1), line(1.1), line(1.2)], 1.1) is None
    assert review([line(1), line(1.1, 2)], 1.2) is None
    assert review([line(1), line(1.1)], 2) is None
    assert review([line(1), line(1.1)], 1.2)["image_ids"] == [1, 3]
    with pytest.raises(ValueError):
        review([line(1), line(0.9)], 1.2)
