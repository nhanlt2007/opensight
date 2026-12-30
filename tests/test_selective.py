"""Safety regressions for selective fixed-camera warnings."""

import math

import pytest
from opensight.alerts import COLLISION
from opensight.participants import rank
from opensight.selective import Selective, approach


def closure():
    v = [0.0] * 55
    v[:6] = [1.1, 1.0, 1.1, 0.1, 0.95, 0.6]
    v[10:12] = [0.7, 0.08]
    v[18:20] = [0.13, 0.16]
    v[21:25] = [4, 0.4, 1.2, 0.05]
    v[49] = 0.5
    v[53:55] = [1.1, 4]
    return v


def pair(ids=(1, 2), hidden=(), point=(0.4, 0.4)):
    return {"image_ids": ids, "bridged_ids": hidden, "point": point}


def scene():
    return {
        "camera_shift": 0,
        "circulation_margin": -1,
        "circulating": False,
        "image_tracks": [],
        "approaches": [],
        "image_pairs": [],
        "background_activity": 0,
    }


def test_frozen_ranker_excludes_camera_context():
    m = Selective()
    v = closure()
    score = rank(m.model, v)
    assert len(m.model["trees"]) == 700 and math.isfinite(score)
    v[36:41] = [0.13, 0.83, 7, 0.41, 0.94]
    assert rank(m.model, v) == score
    assert not Selective().previous


@pytest.mark.parametrize(
    "field,value",
    [
        (0, 2),
        (1, 0),
        (3, 0.8),
        (5, 0.25),
        (21, 1),
        (22, 0),
        (24, 0.23),
        (49, 0.2),
        (53, 0.4),
        (54, 0),
    ],
)
def test_inconsistent_approach(field, value):
    v = closure()
    assert approach(v)
    v[field] = value
    assert not approach(v)


def test_distant_queue_cannot_trigger_from_repeated_upstream_reports():
    s = Selective()
    s.upstream.add((1, 2))
    v = closure()
    v[18:20] = [0.04, 0.03]
    v[11] = 0.65
    for t in [0, 0.1, 0.2]:
        assert not s.candidates(t, scene(), [(pair(), v)], 0)[0]


def test_observed_then_brief_occlusion_then_abstain():
    s = Selective()
    v = closure()
    projected = [(pair((2, 1), (1,)), v)]
    assert not s.candidates(0, scene(), projected, 0)[0]
    assert not s.candidates(0.1, scene(), [(pair(), v)], 0)[0]
    _, p, rear = s.candidates(0.2, scene(), projected, 0)[0]
    assert p["bridged_ids"] == (1,) and p["repeated"] and rear
    assert not s.candidates(0.3, scene(), projected, 0)[0]


@pytest.mark.parametrize(
    "candidate",
    [pair((1, 1)), pair((1, 3)), pair(hidden=(7,)), pair(hidden=(1, 2)), pair(point=(0.6, 0.3))],
)
def test_no_borrowed_ids_or_displaced_location(candidate):
    s = Selective()
    s.candidates(0, scene(), [(pair(), closure())], 0)
    assert not s.candidates(0.1, scene(), [(candidate, closure())], 0)[0]


def test_equally_likely_alternatives_abstain():
    s = Selective()
    rows = [(pair(ids), closure()) for ids in ((1, 2), (2, 3))]
    s.candidates(0, scene(), rows, 0)
    assert not s.candidates(0.1, scene(), rows, 0)[0]


@pytest.mark.parametrize(
    "t,shift,reset", [(0.1, 0.3, False), (0.1, 0, True), (0.5, 0, False), (0, 0, False)]
)
def test_history_resets_and_preserves_noncollision(t, shift, reset):
    s = Selective()
    d = scene()
    s.step(0, d, [], 1.5)
    s.candidates(0, d, [(pair(), closure())], 0)
    history = s.paths
    other = {"kind": "wrong-way"}
    alerts = [dict(pair(), kind=COLLISION), other]
    assert s.step(t, dict(d, camera_shift=shift), alerts, 1.5, reset) == [other]
    assert s.paths is not history and not s.previous


def test_ranker_only_on_circulating_scene(monkeypatch):
    monkeypatch.setattr("opensight.selective.rank", lambda m, v: -3.3)
    s = Selective()
    rows = [(pair(), closure())]
    assert not s.candidates(0, scene(), rows, 0)[0]
    s.step(0.1, dict(scene(), circulating=True, circulation_margin=0.8), [], 1.5)
    assert not s.previous
    assert s.candidates(0.2, scene(), rows, 0)[0]
    assert not s.candidates(0.3, scene(), rows, 1)[0]


@pytest.mark.parametrize(
    "flag",
    [
        "--advance",
        "--roundabout",
        "--temporal",
        "--v12",
        "--recovery",
        "--dashcam",
        "--no-social",
        "--no-participants",
    ],
)
def test_reject_cli_mix(flag, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "missing", "--selective", flag])
    assert "--selective" in capsys.readouterr().err
