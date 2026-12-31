"""Causal evidence, pair ownership and partial detections for sustained mode."""

import pytest
from opensight._core import Forest
from opensight.arc import corroborate
from opensight.sustained import Sustained
from opensight.vision import Detection


def margin(value):
    return Forest(value, [[(0, 0.0, -1, -1, 0.0)]])


@pytest.fixture
def traffic(monkeypatch):
    model = Sustained()
    model.model = margin(0.4)
    model.second = margin(-0.9)
    v = [0.0] * 55
    v[:6] = [1.28, 1.1, 0.81, 0.54, 0.8, 0.5]
    v[21:25] = [3, 0.4, 0.8, 0.08]
    v[42], v[53], v[54] = 0.45, 0.8, 3
    pair = {"image_ids": (1, 3), "bridged_ids": (), "point": (0.35, 0.6)}
    rows = [(pair, v)]
    monkeypatch.setattr("opensight.recovery.Paths.step", lambda self, t, d: rows)
    scene = {
        "circulating": True,
        "circulation_margin": 0.8,
        "camera_shift": 0,
        "image_tracks": [],
        "image_pairs": [],
        "approaches": [],
    }
    assert not model.step(0, scene, [], 1.5)
    v[0] = 1.15
    return model, scene, rows


def test_sustained_closing_recovers_disagreement(traffic):
    policy, scene, rows = traffic
    rows[0][0]["image_ids"] = (3, 1)
    (event,) = policy.step(0.1, scene, [], 1.5)
    assert event["sustained_approach"] and event["alert_grade"] == "early"
    assert event["sustained"] and scene["sustained"] and "consensus" not in scene
    assert event["evidence"] == pytest.approx(0.58)
    rows[0][1][0] = 1.05
    assert not policy.step(0.2, scene, [], 1.5)


@pytest.mark.parametrize(
    "k,x",
    [
        (0, 1.28),
        (1, 0.1),
        (3, 1.1),
        (4, -0.97),
        (22, 0.3),
        (24, 0.10),
        (42, 0.65),
        (53, 0.5),
        (54, 2),
        (53, float("nan")),
    ],
)
def test_reject_inconsistent_history(traffic, k, x):
    policy, scene, rows = traffic
    rows[0][1][k] = x
    assert not policy.step(0.1, scene, [], 1.5)


@pytest.mark.parametrize(
    "change", [{"bridged_ids": (3,)}, {"image_ids": (1, 2)}, {"point": (0.5, 0.8)}]
)
def test_no_transfer_between_participants(traffic, change):
    policy, scene, rows = traffic
    rows[0][0].update(change)
    assert not policy.step(0.1, scene, [], 1.5)


@pytest.mark.parametrize(
    "ts,shift,reset", [(0.26, 0, False), (0.15, 0, True), (0.12, 0.25, False), (0, 0, False)]
)
def test_motion_discontinuity(traffic, ts, shift, reset):
    policy, scene, _ = traffic
    scene["camera_shift"] = shift
    assert not policy.step(ts, scene, [], 1.5, reset)


@pytest.mark.parametrize("second", [-0.9, 0.2])
def test_abstain_on_shared_vehicle(traffic, second):
    policy, scene, rows = traffic
    policy.second = margin(second)
    pair, v = rows[0]
    v[0] = 1.3
    rows.append((dict(pair, image_ids=(1, 4)), v))
    assert not policy.step(0.1, scene, [], 1.5, reset=True)
    v[0] = 1.15
    assert not policy.step(0.2, scene, [], 1.5)
    assert policy.ambiguous


def test_opposing_traffic_requires_direct_repeat(traffic):
    policy, scene, rows = traffic
    policy.second = margin(0.2)
    pair, v = rows[0]
    v[4] = -0.99
    assert not policy.step(0.1, scene, [], 1.5)
    pair["image_ids"] = (3, 1)
    (event,) = policy.step(0.2, scene, [], 1.5)
    assert event["opposed_confirmed"]
    pair["bridged_ids"] = (1,)
    v[0] = 1.0
    assert not policy.step(0.3, scene, [], 1.5)
    assert not policy.issued


def test_anchor_is_unique_and_cannot_chain():
    box = (10, 10, 40, 50)
    good = Detection("car", 0.65, box)
    faint = Detection("car", 0.035, box)
    assert corroborate([faint], [good], [], partial=True, anchored=True)[0] == [faint]
    assert not corroborate([faint], [good], [], partial=True)[0]
    for prior in (
        [],
        [faint],
        [good, good],
        [Detection("bus", 0.6, box)],
        [Detection("car", 0.6, (16, 10, 46, 50))],
    ):
        assert not corroborate([faint], prior, [], partial=True, anchored=True)[0]


def test_shared_flow_preserves_indices_after_loss(monkeypatch):
    pytest.importorskip("cv2")
    import numpy as np
    from opensight.pipeline import Keyframes

    strong = Detection("car", 0.65, (10, 10, 40, 50))
    other = Detection("car", 0.65, (55, 10, 85, 50))
    faint = Detection("car", 0.035, strong.xyxy)
    weak = Detection("car", 0.075, (95, 10, 125, 50))
    detections = iter([[strong], [other, weak, faint], [faint]])

    class Detector:
        threshold = 0.15

        def _detect(self, image, threshold):
            assert threshold == 0.03
            return next(detections)

    def move(a, b, boxes, indexed=False):
        if not indexed:
            return boxes
        assert boxes == [other, weak, faint]
        return [(2, faint)]

    monkeypatch.setattr("opensight.pipeline.propagate", move)
    flow = Keyframes(Detector(), interval=2)
    flow.sustained = flow.continue_weak = flow.confirm_weak = flow.recover_weak = True
    frame = np.zeros((80, 140, 3), dtype=np.uint8)
    assert flow(frame) == flow(frame) == [strong]
    assert flow(frame) == [other] and flow.supported == [faint]
    assert not flow(frame) and flow.supported == [faint] and not flow.weak
    assert not flow(frame) and not flow.supported and not flow.weak


@pytest.mark.parametrize(
    "flag", ["--verified-only", "--dashcam", "--no-social", "--consensus", "--arc", "--advance"]
)
def test_incompatible_flags(flag):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as exc:
        main(["guard", "--source", "unused", "--sustained", flag])
    assert exc.value.code == 2
