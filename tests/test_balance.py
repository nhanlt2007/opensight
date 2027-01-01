"""Contracts for the opt-in fixed-camera policy and its display-only patch matches."""

from math import isfinite
from types import SimpleNamespace

import numpy as np
import pytest
from opensight.alerts import COLLISION
from opensight.foresight import Foresight, balance_margin
from opensight.patch_bridge import PatchBridge, locate
from opensight.screen import Balance, Screen


def test_forest_is_packaged_and_opt_in():
    assert Screen(False).review.balance is None
    ranker = Balance(False)
    assert ranker.path is not None and ranker.approach.continuity
    assert isfinite(ranker.approach.balance.score([0.0] * 55))
    with pytest.raises(ValueError):
        Foresight(check_paths=True, balance=True)


def test_inferred_penalty_and_bounded_historical_miss():
    v = [0.0] * 55
    v[5], v[42] = 0.7, 2
    direct = balance_margin(v, (), 0.2, -1.0)
    assert direct - balance_margin(v, (12,), 0.2, -1.0) == pytest.approx(0.65)
    v[42] = 1e4
    assert balance_margin(v, (), 0.2, -1) == direct


def pair(a=2, b=7, score=0.45):
    return {"kind": COLLISION, "image_ids": [a, b], "alert_grade": "early", "evidence": score}


def test_unconfirmed_candidates_are_local():
    f = Balance(False)
    f.last = 1
    other = {"kind": "other"}
    d = {"approach_pairs": [pair()]}
    assert f.finish(d, [other], []) == [other]
    assert d["approach_pairs"] == [pair()] and d["balance"]
    assert f.confirm(1.45, [], [pair(7, 2)]) == [dict(pair(7, 2), screen_basis="repeat")]
    assert f.confirm(1.95, [], [pair(7, 4)]) == []
    assert f.confirm(2.75, [], [pair(7, 4)]) == []
    assert f.confirm(2.85, [pair(7, 4)], []) == [pair(7, 4)]
    assert f.finish({}, [other], []) == [other] and not f.history


def test_agreement_keeps_one_pair_and_ignores_bridges():
    f = Balance(False)
    assert not f.confirm(0.1, [], [dict(pair(), bridged_ids=[7])])
    assert not f.confirm(0.5, [], [pair()])
    assert f.confirm(0.9, [pair(8, 3, 2)], [pair()]) == [pair(8, 3, 2)]
    assert f.confirm(1.1, [], [pair(3, 8)]) == [dict(pair(3, 8), screen_basis="agreement")]
    f.last = 1.1
    f.path.step = f.approach.step = f.review.step = lambda *args: []
    f.step(1, {"circulating": True, "circulation_margin": 1, "camera_shift": 0}, [], 1.5)
    assert not f.history
    assert not f.confirm(1, [], [pair(3, 8)])
    assert not f.confirm(1.5, [], [pair(8, 3, 0.39)])


@pytest.mark.parametrize(
    "flag", ["--screen", "--continuity", "--check-paths", "--confirm-road", "--dashcam", "--arc"]
)
def test_mutually_exclusive_cli(flag):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as e:
        main(["guard", "--balance", flag, "--source", "unused"])
    assert e.value.code == 2


def test_masked_match_only_restores_a_recent_direct_id():
    pytest.importorskip("cv2")
    # A deterministic texture with a translating blocker covering its right edge.
    y, x = np.indices((100, 100))
    gray = ((x * x + 31 * y + 7 * x * y) % 251).astype("uint8")
    tracker = SimpleNamespace(history={7: [(t, 0.4, 0.5, 0.2, 0.2) for t in (0, 0.1, 0.2)]})
    matcher = PatchBridge()
    matcher.update(0.2, gray, tracker, {7: 0}, [("car", 0.8, 0.3, 0.4, 0.5, 0.6)], set(), [])
    gray[:, 44:64] = 0
    restored = []
    args = (gray, tracker, {8: 0}, [("car", 0.9, 0.44, 0.4, 0.64, 0.6)], set())
    matcher.update(0.3, *args, restored)
    (row,) = restored
    assert row["id"] == 7 and row["metric_id"] is None and row["bridged"]
    assert row["box"] == pytest.approx((0.3, 0.4, 0.5, 0.6)) and row["patch_score"] > 0.99
    assert tracker.history[7][-1][0] == 0.2
    matcher.update(0.5, *args, [])
    expired = []
    matcher.update(0.65, *args, expired)
    assert not expired and 7 not in matcher.samples


def test_patch_does_not_identify_uniform_or_repeated_texture():
    pytest.importorskip("cv2")
    gray = np.zeros((50, 50), dtype="uint8")
    mask = np.ones((20, 20), dtype="uint8")
    assert locate(gray, gray[:20, :20], mask, 10, 10) is None
    gray[::2, :] = 255
    assert locate(gray, gray[:20, :20], mask, 10, 10) is None
    assert locate(gray, gray[:20, :20], mask * 0, 10, 10) is None


def test_repeat_requires_a_previous_frame_and_both_direct_ids():
    from opensight.confirmation import RepeatPair

    f = RepeatPair()

    def tick(t, alerts=(), candidates=(), generation=1, shift=0):
        report = {
            "time_s": t,
            "generation": generation,
            "camera_shift": shift,
            "alerts": alerts,
            "approach_pairs": candidates,
        }
        f.apply(report)
        return report["alerts"]

    other = {"kind": "other"}
    hidden = dict(pair(), bridged_ids=[2])
    assert tick(0, [other, hidden], [hidden]) == [other]
    assert tick(0.1, [pair()], [pair()]) == []
    assert tick(0.12, [pair(7, 2)]) == []
    assert tick(0.15, [pair(7, 2)]) == [pair(7, 2)]
    assert tick(0.25, [pair(2, 3)]) == []
    assert tick(0.35, [pair()], generation=2) == []
    assert tick(0.45, [pair()], generation=2, shift=0.23) == []
    assert tick(0.9, [pair()], generation=2) == []
    assert tick(0.8, [pair(7, 2)]) == []


def test_prior_candidate_can_support_only_a_current_alert():
    from opensight.confirmation import RepeatPair

    f = RepeatPair()
    row = {"time_s": 0, "generation": 1, "alerts": [], "approach_pairs": [pair()]}
    f.apply(row)
    assert not row["alerts"]
    row.update(time_s=0.3, approach_pairs=[])
    f.apply(row)
    row.update(time_s=0.6, alerts=[pair(7, 2)])
    f.apply(row)
    assert row["alerts"] == [pair(7, 2)]


def test_repeat_cli_requires_balance():
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as e:
        main(["guard", "--repeat-pair", "--source", "unused"])
    assert e.value.code == 2
