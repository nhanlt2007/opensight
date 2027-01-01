"""Regression tests for opt-in continuity and causal pair ownership."""

from types import SimpleNamespace

import pytest
from opensight.continuity import hidden_box, maneuver_margin, pair_priority, retain
from opensight.foresight import Foresight


def path():
    return [(i / 10, 0.40 + 0.01 * i, 0.50, 0.10, 0.10) for i in range(4)]


BLOCKER = (0.46, 0.45, 0.56, 0.55)


def test_hidden_track_only_for_partial_overlap():
    assert hidden_box(0.4, path(), [BLOCKER]) == pytest.approx((0.39, 0.45, 0.49, 0.55))
    assert not hidden_box(0.4, path(), [])
    assert not hidden_box(0.4, path(), [(0.38, 0.44, 0.50, 0.56)])
    assert not hidden_box(0.4, path()[1:], [BLOCKER])
    assert not hidden_box(0.55, path(), [BLOCKER])
    assert not hidden_box(0.29, path(), [BLOCKER])
    unstable = path()
    unstable[1] = (0.1, 0.39, 0.32, 0.1, 0.1)
    assert not hidden_box(0.4, unstable, [BLOCKER])


def test_extrapolation_never_writes_a_measurement():
    tracker = SimpleNamespace(history={1: path()})
    rows = [("car", 0.8, *BLOCKER)]
    visible = {2: 0}
    args = (0.4, tracker, visible, rows)
    anchor = {1: ("car", 0.4)}
    assert not retain(*args, {2}, anchor)
    assert not retain(*args, set(), {})
    assert not retain(*args, set(), {1: ("car", 0.05)})
    (tr,) = retain(*args, set(), anchor)
    assert tr["extrapolated"] and tr["bridged"] and tr["metric_id"] is None
    assert tr["id"] == 1 and not tr["reacquired"]
    assert visible == {2: 0} and len(rows) == 1 and tracker.history == {1: path()}
    assert not retain(0.7, tracker, visible, rows, set(), anchor)
    visible[1] = 1
    rows.append(("car", 0.7, *tr["box"]))
    assert not retain(*args, set(), anchor)


def approach():
    v = [0.0] * 55
    v[:6] = [1.4, 1.2, 0.7, 0.45, 0.95, 0.75]
    v[14] = 0.3
    v[21:25] = [3, 0.4, 0.8, 0.05]
    v[39:41] = [0.45, 0.5]
    v[42], v[53], v[54] = 0.35, 0.9, 3
    return {"image_ids": (7, 11), "bridged_ids": (), "point": (0.45, 0.5)}, v


def test_maneuver_cap_camera_penalty_and_hidden_follower():
    _, v = approach()
    assert maneuver_margin(v, ()) - maneuver_margin(v, (7,)) == pytest.approx(2)
    v[16] = 0.6
    full = maneuver_margin(v, ())
    v[16] = 100
    assert maneuver_margin(v, ()) == full
    v[36] = 0.1
    assert maneuver_margin(v, ()) == pytest.approx(full - 0.5)
    v[41] = 0.5
    assert maneuver_margin(v, ()) == pytest.approx(full - 0.5 + 0.025)


@pytest.mark.parametrize("index,value", [(0, 2.5), (3, 0.9), (5, 0.25), (21, 0)])
def test_pair_priority_discounts_bystanders(index, value):
    _, v = approach()
    score = pair_priority(2, v)
    v[index] = value
    assert 0 < pair_priority(2, v) < score


class Constant:
    def score(self, v):
        return 1.0


def test_bridge_does_not_refresh_direct_pair_timestamp():
    f = Foresight(continuity=True)
    f.model = f.arc = f.forecast = Constant()
    f.active = True
    p, v = approach()
    best, _ = f.candidates(1, {}, [(p, v)], 0)
    assert best[0] == pytest.approx(pair_priority(best[1]["trigger_margin"], v))
    original = f.previous[(7, 11)]
    p.update(image_ids=(11, 7), bridged_ids=(11,))
    for t in (1.1, 1.2):
        v[0] -= 0.1
        assert f.candidates(t, {}, [(p, v)], 0)[0]
        assert f.previous[(7, 11)] == original
    assert not f.candidates(1.26, {}, [(p, v)], 0)[0] and not f.previous


def test_ambiguity_veto_and_motion_gate():
    f = Foresight(continuity=True)
    f.model = f.arc = f.forecast = Constant()
    f.active = True
    p, v = approach()
    assert not f.candidates(0, {}, [(p, v), (dict(p, image_ids=(7, 9)), v)], 0)[0]
    assert f.ambiguous
    v[1] = 0.01
    assert not f.candidates(0.1, {}, [(p, v)], 0)[0]
    with pytest.raises(ValueError):
        Foresight(check_paths=True, continuity=True)


@pytest.mark.parametrize(
    "flag", ["--check-paths", "--confirm-road", "--confirm-pair", "--dashcam", "--arc"]
)
def test_incompatible_options(flag):
    pytest.importorskip("cv2")
    from opensight.guard import main
    from opensight.metric import MetricSession

    with pytest.raises(ValueError):
        MetricSession(25, continuity=True, check_paths=True)
    with pytest.raises(SystemExit) as e:
        main(["guard", "--source", "unused", "--continuity", flag])
    assert e.value.code == 2


def test_low_frame_rate_checks_newest_residuals_first():
    # The oldest sample is outside the local fit window. It must not mask
    # a recent position jump or invalid measurement.
    q = path() + [(0.4, 0.44, 0.50, 0.10, 0.10)]
    assert hidden_box(0.5, q, [BLOCKER])
    for bad_y in (0.7, float("nan")):
        q[-2] = (0.3, 0.43, bad_y, 0.10, 0.10)
        assert hidden_box(0.5, q, [BLOCKER]) is None
