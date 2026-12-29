"""Tests for the optional early policy and its observed-only memory."""

import math

import pytest
from opensight.advance import Advance, eligible, stopped_leader
from opensight.alerts import COLLISION
from opensight.participants import ImageTracks, rank


def sample():
    v = [0.0] * 55
    v[:6] = [1.1, 0.7, 1.5, 0.12, 0.9, 0.5]
    v[10:12] = [0.6, 0.05]
    v[21:25] = [3, 0.2, 1, 0.05]
    v[49] = 0.26
    v[53:55] = [0.6, 3]
    return v


def scene(active=True):
    return {
        "circulating": active,
        "circulation_margin": 0.9 if active else -0.9,
        "camera_shift": 0.0,
        "image_tracks": [],
        "image_pairs": [],
        "approaches": [],
        "background_activity": 0.0,
    }


def pair(ids=(7, 12), hidden=()):
    return {"image_ids": ids, "bridged_ids": hidden, "point": (0.5, 0.5)}


def test_packaged_model_and_unused_coordinates():
    m = Advance()
    v = sample()
    prediction = rank(m.model, v)
    assert math.isfinite(prediction) and len(m.model["trees"]) == 300
    v[36:41] = [0.18, 20.0, 17.0, 0.2, 0.4]
    assert rank(m.model, v) == prediction


@pytest.mark.parametrize(
    "k,value",
    [
        (0, 2.6),
        (1, 0.15),
        (3, 0.42),
        (5, 0.13),
        (11, 0.35),
        (21, 1),
        (22, -0.1),
        (24, 0.3),
        (49, 0.1),
        (53, 0.1),
        (54, 1),
    ],
)
def test_leader_requires_sustained_closure(k, value):
    v = sample()
    assert eligible(v) and stopped_leader(v)
    v[k] = value
    assert not stopped_leader(v)


def test_stationary_queue_fails_before_inference():
    v = sample()
    v[1] = v[41] = v[53] = 0.0
    assert not eligible(v)


def test_projection_cannot_refresh_its_own_evidence():
    s = Advance()
    v = sample()
    hidden = (pair((12, 7), (7,)), v)
    assert not s.candidates(0, scene(False), [hidden], 0)[0]
    assert s.candidates(0.1, scene(False), [(pair(), v)], 0)[0]
    assert s.candidates(0.2, scene(False), [hidden], 0)[0]
    assert not s.previous
    assert not s.candidates(0.3, scene(False), [hidden], 0)[0]


def test_conflicting_equal_pairs_abstain():
    m = Advance()
    v = sample()
    assert not m.candidates(0, scene(False), [(pair(), v), (pair((7, 8)), v)], 0)[0]


def test_outside_roundabout_confirmation_restarts_on_seek_and_shift():
    s = Advance()
    d = scene(False)
    a = dict(pair(), kind=COLLISION)
    other = {"kind": "loitering"}
    assert s.step(0, d, [a, other], 1.5) == [other]
    assert not s.step(0.1, d, [a], 1.5)
    assert not s.step(0.05, d, [a], 1.5)
    assert not s.step(0.15, d, [a], 1.5)
    got = s.step(0.25, d, [a], 1.5)
    assert got[0]["confirmation_samples"] == 3
    assert s.step(0.35, dict(d, camera_shift=0.5), [a, other], 1.5) == [other]
    assert not s.step(0.45, d, [a], 1.5)


def test_oncoming_gap_does_not_steal_identity():
    t = ImageTracks(recover=True)
    t.direction_aware = True
    for ts, x in [(0, 0.1), (0.1, 0.12), (0.2, 0.14), (0.3, 0.16)]:
        assert t.update(ts, [("car", 0.9, x, 0.2, x + 0.1, 0.3)]) == {1: 0}
    # The replacement is retreating and cannot match the first track.
    assert t.update(0.5, [("car", 0.9, 0.13, 0.2, 0.23, 0.3)]) == {2: 0}


@pytest.mark.parametrize(
    "flag", ["--temporal", "--recovery", "--v12", "--dashcam", "--no-social", "--no-participants"]
)
def test_unsupported_combinations(flag, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "missing", "--advance", flag])
    assert "--advance" in capsys.readouterr().err


def test_only_known_roundabout_uses_sensitive_cut(monkeypatch):
    monkeypatch.setattr("opensight.advance.rank", lambda model, features: -0.4)
    v = sample()
    v[11] = 0.4
    v[4] = 0
    cases = [(pair(), v)]
    assert not Advance().candidates(0.2, scene(), cases, 0)[0]
    sensitive = Advance(roundabout=True)
    assert sensitive.candidates(0.2, scene(), cases, 0)[0]
    assert not sensitive.candidates(0.3, scene(False), cases, 0)[0]
    assert not sensitive.candidates(0.4, scene(), cases, 1.0)[0]


def test_two_direct_reports_can_confirm_a_stopped_leader():
    s = Advance()
    v = sample()
    v[49] = 0.45
    v[11] = 0.05
    p = pair()
    initial = s.candidates(0.1, scene(False), [(p, v)], 0)[0]
    assert initial and not initial[1]["sustained_rear"]
    next_pair = s.candidates(0.2, scene(False), [(p, v)], 0)[0]
    assert next_pair[1]["sustained_rear"]
    hidden = s.candidates(0.3, scene(False), [(pair(hidden=(7,)), v)], 0)[0]
    assert hidden and not hidden[1]["sustained_rear"]


def test_replayed_frame_does_not_preserve_stopped_leader_memory():
    s = Advance()
    v = sample()
    s.candidates(0.1, scene(False), [(pair(), v)], 0)
    assert s.previous
    s.step(0.1, scene(False), [], 1.5, reset=True)
    assert not s.previous
