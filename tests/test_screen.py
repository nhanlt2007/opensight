"""Screening must not convert hidden or ambiguous evidence to a notification."""

from copy import deepcopy

import pytest
from opensight.alerts import COLLISION
from opensight.screen import Screen, select


def pair(**extra):
    return {
        "kind": COLLISION,
        "image_ids": [1, 2],
        "bridged_ids": [],
        "alert_grade": "early",
        **extra,
    }


def test_review_is_local_and_preserves_other_advisories():
    weak = pair(trigger_margin=3.49, projected_miss=0.2)
    other = {"kind": "other"}
    d = {"_path_vote": [pair(evidence=0.74, path_adjustment=0.1)]}
    assert Screen.finish(d, [weak, other], []) == [other]
    assert d == {"screen": True, "review_pairs": [weak]}
    assert "screen_basis" not in weak


def test_alternative_path_preserves_its_own_ids():
    weak = pair(trigger_margin=3.49, projected_miss=0.2)
    path = pair(image_ids=[4, 5], evidence=0.75, path_adjustment=0.1)
    d = {"_path_vote": [path]}
    assert Screen.finish(d, [weak], []) == [dict(path, screen_basis="path")]
    assert d["review_pairs"] == [weak]
    assert not select([], [], []) and not select([], [pair(evidence=10)], [])


@pytest.mark.parametrize("bad", [{"bridged_ids": [1]}, {"image_ids": [1, 1]}, {"image_ids": [1]}])
def test_no_fast_promotion_for_bridged_or_invalid_pairs(bad):
    a = pair(trigger_margin=10, projected_miss=0, path_adjustment=0.5, evidence=5, **bad)
    assert not select([a], [a], [])
    a["alert_grade"] = "verified"
    assert not select([a], [a], [])


def test_one_choice_with_verified_priority_and_immutable_reports():
    a = pair(trigger_margin=3.5, projected_miss=0.7)
    assert select([a], [], []) == [dict(a, screen_basis="turn")]
    assert not select([dict(a, projected_miss=0.701)], [], [])
    a["alert_grade"] = "verified"
    b = pair(path_adjustment=0.5, evidence=6)
    assert select([a], [b], []) == [dict(a, screen_basis="verified")]
    assert "screen_basis" not in a and "screen_basis" not in b


def transverse():
    return pair(
        transverse=True,
        repeated=True,
        gap_drop=0.25,
        alert_grade="verified",
        geometry={
            "crossing": True,
            "persistence": 0.2,
            "closing": 1.1,
            "miss_widths": 0.5,
            "alignment": 0.8,
        },
    )


@pytest.mark.parametrize(
    "key,bad",
    [
        ("crossing", False),
        ("persistence", 0.19),
        ("closing", 0.85),
        ("miss_widths", 0.8),
        ("alignment", 0.6),
    ],
)
def test_transverse_exception_requires_physical_evidence(key, bad):
    a = transverse()
    assert select([], [], [a]) == [dict(a, screen_basis="transverse")]
    b = deepcopy(a)
    b["geometry"][key] = bad
    assert not select([], [], [b])


@pytest.mark.parametrize(
    "invalid",
    [{"gap_drop": 0.15}, {"repeated": False}, {"bridged_ids": [1]}, {"transverse": False}],
)
def test_road_confirmation_is_not_bypassed_by_one_track(invalid):
    a = dict(transverse(), **invalid)
    assert not select([], [], [a])
    assert select([a], [], [a]) == [dict(a, screen_basis="road")]


@pytest.mark.parametrize(
    "flag", ["--check-paths", "--confirm-pair", "--confirm-road", "--arc", "--dashcam"]
)
def test_invalid_combinations(flag):
    pytest.importorskip("cv2")
    from opensight.guard import main
    from opensight.metric import MetricSession

    with pytest.raises(ValueError):
        MetricSession(25, screen=True, check_paths=True)
    with pytest.raises(SystemExit) as error:
        main(["guard", "--screen", "--source", "unused", flag])
    assert error.value.code == 2
