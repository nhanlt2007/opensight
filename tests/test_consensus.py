"""Decision and ID continuity regressions independent of downloaded models."""

import pytest
from opensight._core import Forest
from opensight.arc import corroborate
from opensight.consensus import Consensus
from opensight.vision import Detection


def margin(x):
    return Forest(x, [[(0, 0.0, -1, -1, 0.0)]])


@pytest.fixture
def traffic(monkeypatch):
    model = Consensus()
    model.model = margin(0.4)
    model.second = margin(0.2)
    v = [0.0] * 55
    v[:6] = [1.28, 1.1, 0.81, 0.54, 0.8, 0.5]
    v[21:25] = [3, 0.3, 0.8, 0.08]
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
    return model, scene, rows


def test_weaker_margin_controls_pair(traffic):
    policy, scene, rows = traffic
    rows[0][0]["image_ids"] = (3, 1)
    (result,) = policy.step(0.1, scene, [], 1.5)
    assert result["evidence"] == pytest.approx(0.85)
    assert result["alert_grade"] == "verified"
    assert scene["consensus"] and result["consensus"]
    assert not {"arc", "anticipate", "junction", "converge"}.intersection(result)
    assert not policy.step(0.2, scene, [], 2.5)


@pytest.mark.parametrize("which", ["model", "second"])
def test_one_high_margin_is_insufficient(traffic, which):
    policy, scene, _ = traffic
    setattr(policy, which, margin(-0.66))
    assert not policy.step(0.1, scene, [], 1.5)


@pytest.mark.parametrize(
    "feature,value", [(1, 0.4), (1, 0.01), (3, 0.9), (21, 1), (22, 0.12), (13, float("nan"))]
)
def test_no_alert_for_poor_geometry_or_invalid_motion(traffic, feature, value):
    policy, scene, rows = traffic
    rows[0][1][feature] = value
    assert not policy.step(0.1, scene, [], 1.5)


def test_overlap_cannot_chain(traffic):
    policy, scene, rows = traffic
    rows[0][0]["bridged_ids"] = (3,)
    rows[0][1][0] = 1.1
    (first,) = policy.step(0.1, scene, [], 1.5)
    assert first["alert_grade"] == "early"
    assert not policy.previous
    rows[0][1][0] = 0.9
    assert not policy.step(0.2, scene, [], 1.5)


@pytest.mark.parametrize("hidden", [(1, 3), (4,), (1,)])
def test_invalid_or_nonclosing_occlusion(traffic, hidden):
    policy, scene, rows = traffic
    rows[0][0]["bridged_ids"] = hidden
    assert not policy.step(0.1, scene, [], 1.5)


def test_abstain_on_competing_vehicle(traffic):
    policy, scene, rows = traffic
    pair, v = rows[0]
    rows.append((dict(pair, image_ids=(1, 2)), v))
    policy.step(0.1, scene, [], 1.5)
    assert not policy.step(0.2, scene, [], 1.5)


@pytest.mark.parametrize(
    "time,reset,shift", [(0.1, True, 0), (0.1, False, 0.25), (0.26, False, 0), (0.0, False, 0)]
)
def test_stale_or_discontinuous_identity(traffic, time, reset, shift):
    policy, scene, _ = traffic
    scene["camera_shift"] = shift
    assert not policy.step(time, scene, [], 1.5, reset)


def test_partial_requires_independent_evidence():
    weak = Detection("car", 0.05, (10, 10, 50, 50))
    good = Detection("car", 0.5, (11, 9, 51, 49))
    assert corroborate([weak], [good], [])[0] == []
    assert corroborate([weak], [good], [], partial=True)[0] == [weak]
    for prior in ([], [weak], [good, good]):
        assert not corroborate([weak], prior, [], partial=True)[0]
    assert not corroborate([weak], [good], [good], partial=True)[0]


def test_strong_to_partial_and_loss(monkeypatch):
    pytest.importorskip("cv2")
    import numpy as np
    from opensight.pipeline import Keyframes

    strong = Detection("car", 0.6, (10, 10, 40, 50))
    partial = Detection("car", 0.05, (11, 10, 41, 50))
    detections = iter([[strong], [partial], [], [strong], [partial]])

    class Detector:
        threshold = 0.15

        def _detect(self, image, threshold):
            assert threshold == 0.045
            return next(detections)

    monkeypatch.setattr("opensight.pipeline.propagate", lambda a, b, x: x)
    flow = Keyframes(Detector(), interval=1)
    flow.continue_weak = flow.confirm_weak = flow.recover_weak = True
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    assert flow(frame) == [strong]
    assert flow(frame) == [] and flow.supported == [partial]
    assert flow(frame) == [] and not flow.supported
    assert flow(frame) == [strong]
    assert flow(frame[:70]) == [] and not flow.supported


@pytest.mark.parametrize(
    "flag", ["--verified-only", "--dashcam", "--no-social", "--arc", "--temporal", "--converge"]
)
def test_cli_rejects_conflicting_modes(flag):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as err:
        main(["guard", "--source", "unused", "--consensus", flag])
    assert err.value.code == 2
