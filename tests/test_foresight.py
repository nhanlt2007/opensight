"""Ownership and measurement checks for sensitive fixed-camera inference."""

import pytest
from opensight.approach_history import features, incoming
from opensight.arc import corroborate
from opensight.foresight import Foresight, support
from opensight.vision import Detection


def approach():
    v = [0.0] * 55
    v[:6] = [1.4, 1.2, 0.7, 0.45, 0.6, 0.55]
    v[21:25] = [3, 0.4, 0.8, 0.05]
    v[39:41] = [0.45, 0.5]
    v[42], v[53], v[54] = 0.35, 0.9, 3
    return {"image_ids": (7, 11), "bridged_ids": (), "point": (0.45, 0.5)}, v


def test_history_uses_relative_time_and_unordered_identity():
    p, v = approach()
    old = (2, p["point"], 0, v[0], tuple(v))
    p["image_ids"] = (11, 7)
    v[0] -= 0.1
    v[2] -= 0.1
    v[39] += 0.05
    v[20] = 0.25
    key, hit = incoming(2.1, {(7, 11): old}, p, v)
    assert key == (7, 11)
    assert features(2.1, v, hit)[55:] == pytest.approx([0.1, 1, 0, 0, 0, 0.25, 0.05, 0])
    for t in (1.95, 2, 2.26):
        assert incoming(t, {(7, 11): old}, p, v)[1] is None
    p["point"] = (0.8, 0.5)
    assert incoming(2.1, {(7, 11): old}, p, v)[1] is None
    assert features(2.1, v, None)[55:] == [0.0] * 8


@pytest.mark.parametrize(
    "ids,hidden", [((7, 7), ()), ((7,), ()), ((7, 11), (12,)), ((7, 11), (7, 11))]
)
def test_ownership(ids, hidden):
    p, v = approach()
    p.update(image_ids=ids, bridged_ids=hidden)
    assert incoming(1, {}, p, v) is None


@pytest.mark.parametrize("index,x", [(1, 0.01), (3, 1.7), (5, 0.05), (36, 0.25)])
def test_queue_or_weak_approach(index, x):
    _, v = approach()
    v[index] = x
    assert support(v, None, ()) is None


def test_projection_cannot_establish_history():
    p, v = approach()
    p["bridged_ids"] = (7,)
    assert support(v, None, (7,)) is None
    assert incoming(1, {}, p, v)[1] is None
    v[18] = float("nan")
    assert incoming(1, {}, p, v) is None


def test_dim_box_needs_a_unique_direct_anchor():
    weak = Detection("car", 0.025, (10, 10, 40, 30))
    anchor = Detection("car", 0.35, (11, 10, 41, 30))

    def restored(old, strong=()):
        return corroborate([weak], old, strong, partial=True, anchored=True, partial_tracks=True)[0]

    assert restored([anchor]) == [weak]
    assert not restored([weak])
    assert not restored([anchor, anchor])
    assert not restored([anchor], [anchor])
    assert not restored([Detection("car", 0.9, (20, 10, 50, 30))])
    assert not corroborate([weak], [anchor], [], partial=True, anchored=True)[0]


def test_foreground_flow_cannot_move_a_hidden_vehicle(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    from opensight.pipeline import propagate

    def flow(before, after, p, *args, **kwargs):
        return p.copy(), np.ones((len(p), 1), np.uint8), None

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", flow)
    image = np.zeros((50, 60), np.uint8)
    d = Detection("car", 0.8, (10, 10, 40, 30))
    assert propagate(image, image, [d], occluders=[(15, 0, 60, 40)]) == []
    assert propagate(image, image, [d], occluders=[(30, 0, 60, 40)]) == [d]


@pytest.mark.parametrize(
    "flag",
    ["--persistence", "--sustained", "--arc", "--no-social", "--no-participants", "--dashcam"],
)
def test_cli_exclusive(flag):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as exc:
        main(["guard", "--source", "unused", "--foresight", flag])
    assert exc.value.code == 2


class Margin:
    def __init__(self, margin):
        self.margin = margin

    def score(self, row):
        return self.margin


@pytest.fixture
def policy(monkeypatch):
    guard = Foresight()
    guard.forecast = guard.arc = guard.model = Margin(1.0)
    rows = [approach()]
    scene = {"camera_shift": 0, "circulating": True, "circulation_margin": 0.95, "image_tracks": []}
    monkeypatch.setattr("opensight.recovery.Paths.step", lambda self, t, d: rows)
    return guard, rows, scene


def test_early_and_verified(policy):
    guard, rows, scene = policy
    (event,) = guard.step(0, scene, [], 1.5)
    assert event["foresight"] and event["alert_grade"] == "early" and not event["repeated"]
    assert not event["confirmed"]
    assert not any(scene.get(k) for k in ["anticipate", "persistence", "junction"])
    pair, v = rows[0]
    pair["image_ids"] = (11, 7)
    v[0] -= 0.2
    (event,) = guard.step(0.1, scene, [], 1.5)
    assert event["repeated"] and event["alert_grade"] == "verified"


@pytest.mark.parametrize("loss", ["shift", "time", "reset", "changed_pair", "jump"])
def test_projection_needs_same_direct_pair(policy, loss):
    guard, rows, scene = policy
    guard.step(0, scene, [], 1.5)
    pair, v = rows[0]
    v[0] -= 0.15
    pair["bridged_ids"] = (7,)
    if loss == "shift":
        scene["camera_shift"] = 0.4
    elif loss == "changed_pair":
        pair["image_ids"] = (7, 12)
    elif loss == "jump":
        pair["point"] = (0.1, 0.2)
    assert guard.step(0.5 if loss == "time" else 0.1, scene, [], 1.5, reset=loss == "reset") == []
    assert not guard.previous


def test_no_chained_occlusion(policy):
    guard, rows, scene = policy
    guard.verified_only = True
    assert not guard.step(0, scene, [], 1.5)
    guard.verified_only = False
    pair, v = rows[0]
    pair["bridged_ids"] = (7,)
    v[0] -= 0.15
    (result,) = guard.step(0.1, scene, [], 1.5)
    assert result["bridged_ids"] == (7,) and result["alert_grade"] == "early"
    assert not guard.previous
    assert guard.step(0.2, scene, [], 1.5) == []


def test_no_guess_in_a_tie(policy):
    guard, rows, scene = policy
    pair, v = approach()
    pair["image_ids"] = (7, 13)
    rows.append((pair, v))
    assert guard.step(0, scene, [], 1.5) == []
    assert guard.ambiguous


def test_real_model_is_loaded():
    import math

    from opensight.foresight import forecast_model

    _, v = approach()
    assert math.isfinite(forecast_model().score(features(0.2, v, None)))


def road(ts, ids=(1, 2), point=(0.5, 0.4), generation=0, **extra):
    from opensight.alerts import COLLISION

    return {
        "time_s": ts,
        "generation": generation,
        "alerts": [
            {"kind": COLLISION, "image_ids": ids, "point": point, "foresight": True, **extra}
        ],
    }


def test_road_confirmation_requires_distinct_measurements():
    from opensight.road_confirmation import RoadConfirmation

    gate = RoadConfirmation()
    for t in (0, 0.1, 0.2):
        r = road(t)
        r["alerts"] *= 2
        gate.apply(r)
        assert not r["alerts"]
    r = road(0.3, ids=(2, 1))
    gate.apply(r)
    assert r["alerts"][0]["confirmation_samples"] == 4
    assert r["alerts"][0]["confirmation_span_s"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    "kwargs", [{"generation": 2}, {"point": (0.75, 0.45)}, {"ids": (1, 3)}, {"bridged_ids": [1]}]
)
def test_road_gate_rejects_stale_or_unobserved_support(kwargs):
    from opensight.road_confirmation import RoadConfirmation

    gate = RoadConfirmation()
    for t in (0, 0.1, 0.2):
        gate.apply(road(t))
    r = road(0.3, **kwargs)
    gate.apply(r)
    assert not r["alerts"]


def test_road_gate_preserves_roundabout_crossing_and_other_alerts():
    from opensight.road_confirmation import RoadConfirmation

    gate = RoadConfirmation()
    r = road(0)
    r.update(circulating=True, circulation_margin=0.8)
    gate.apply(r)
    assert len(r["alerts"]) == 1
    r = road(0.1, crossing=True)
    r["alerts"].append({"kind": "other"})
    gate.apply(r)
    assert len(r["alerts"]) == 2
    assert not gate.history


@pytest.mark.parametrize("flags", [[], ["--foresight", "--confirm-pair"]])
def test_road_cli_requires_foresight_alone(flags):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as e:
        main(["guard", "--source", "unused", "--confirm-road", *flags])
    assert e.value.code == 2
