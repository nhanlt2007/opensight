"""Paired decision grades, association and reset invariants for Arc."""

import json
from pathlib import Path

import pytest
from opensight import arc
from opensight._core import Forest
from opensight.alerts import COLLISION
from opensight.arc import Arc, corroborate
from opensight.participants import rank
from opensight.vision import Detection


def test_native_forest():
    raw = json.loads(Path(arc.__file__).with_suffix(".json").read_text())
    assert len(raw["trees"]) == 600
    for shift in range(6):
        values = [((i + shift) % 15 - 6) / 5 for i in range(55)]
        assert arc.model().score(values) == rank(raw, values)


def vehicle(x=20, score=0.12, name="car"):
    return Detection(name, score, (x, 20, x + 40, 50))


def test_two_observations_and_mutual_uniqueness():
    new = vehicle()
    assert corroborate([new], [], []) == ([], [new])
    assert corroborate([new], [vehicle(21)], []) == ([new], [])
    assert corroborate([new], [vehicle(21), vehicle(22)], []) == ([], [new])
    assert not corroborate([new, vehicle(22)], [vehicle(21)], [])[0]
    assert not corroborate([new], [vehicle(21)], [vehicle(22, 0.7)])[0]


@pytest.mark.parametrize("prev", [vehicle(42), vehicle(20, 0.06), vehicle(name="bus")])
def test_no_support_on_bad_history(prev):
    assert not corroborate([vehicle()], [prev], [])[0]


@pytest.fixture
def decision(monkeypatch):
    m = Arc()
    m.model = Forest(0.8, [[(0, 0.0, -1, -1, 0.0)]])
    m.onset = Forest(-2.0, [[(0, 0.0, -1, -1, 0.0)]])
    p = {"image_ids": (1, 2), "bridged_ids": (), "point": (0.4, 0.6)}
    v = [0.0] * 55
    v[:6] = [1.25, 0.88, 0.78, 0.35, 0.43, 0.53]
    v[21:25] = [3, 0.29, 0.86, 0.03]
    rows = [(p, v)]
    monkeypatch.setattr("opensight.recovery.Paths.step", lambda self, t, d: rows)
    scene = {
        "image_tracks": [],
        "image_pairs": [],
        "approaches": [],
        "camera_shift": 0,
        "background_activity": 0,
        "circulating": True,
        "circulation_margin": 1.0,
    }
    return m, rows, scene


def test_pair_promotion_and_cooldown(decision):
    m, rows, d = decision
    (first,) = m.step(0, d, [], 1.5)
    assert d["arc"] and first["arc"] and first["alert_grade"] == "early"
    assert not first["repeated"] and first["kind"] == COLLISION
    assert not {"anticipate", "converge", "junction"}.intersection(d)
    rows[0][0]["image_ids"] = (2, 1)
    (event,) = m.step(0.1, d, [], 1.5)
    assert event["repeated"] and event["alert_grade"] == "verified"
    rows[0][0]["bridged_ids"] = (1,)
    assert not m.step(0.2, d, [], 1.5)
    assert not m.step(0.45, d, [], 1.5)


def test_verified_only_and_reset(decision):
    m, rows, d = decision
    m.verified_only = True
    assert not m.step(0, d, [], 1.5)
    assert m.step(0.1, d, [], 1.5)
    assert not m.step(0.2, d, [], 1.5, reset=True)
    assert not m.step(0.5, d, [], 1.5)
    assert not m.step(0.6, dict(d, camera_shift=0.4), [], 1.5)
    assert not m.step(0.7, d, [], 1.5)
    rows[0][0]["image_ids"] = (1, 3)
    assert not m.step(0.8, d, [], 1.5)
    rows[0][0]["point"] = (0.9, 0.8)
    assert not m.step(0.9, d, [], 1.5)


@pytest.mark.parametrize("hidden", [(1, 2), (8,), (1,)])
def test_missing_observations_never_seed_pair(decision, hidden):
    m, rows, d = decision
    rows[0][0]["bridged_ids"] = hidden
    assert not m.step(0, d, [], 1.5)
    assert not m.step(0.1, d, [], 1.5)


def test_competing_and_parallel_pairs(decision):
    m, rows, d = decision
    p, v = rows[0]
    rows.append((dict(p, image_ids=(2, 3)), v))
    assert not m.step(0, d, [], 1.5)
    rows.pop()
    v[1], v[4] = 0.28, 0.99
    assert not m.step(0.1, d, [], 1.5)


@pytest.mark.parametrize(
    "other",
    ["--dashcam", "--converge", "--anticipate", "--v12", "--junction", "--no-social", "--temporal"],
)
def test_cli_rejects_combinations(other):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as info:
        main(["guard", "--source", "unused", "--arc", other])
    assert info.value.code == 2


def test_flow_alone_cannot_promote_or_refresh_a_box(monkeypatch):
    pytest.importorskip("cv2")
    import numpy as np
    from opensight.pipeline import Keyframes

    class Detector:
        threshold = 0.16
        calls = 0

        def _detect(self, image, threshold):
            self.calls += 1
            return [vehicle()] if self.calls < 3 else []

    def track(before, after, boxes, *, indexed=False):
        return list(enumerate(boxes)) if indexed else boxes

    monkeypatch.setattr("opensight.pipeline.propagate", track)
    flow = Keyframes(Detector(), interval=2)
    flow.confirm_weak = flow.recover_weak = True
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    for expected in [False, False, True, True, False, False]:
        assert flow(image) == []
        assert bool(flow.supported) == expected
        assert not set(flow.weak).intersection(flow.supported)


def test_prior_margin_cannot_create_a_warning_by_itself(decision):
    m, _rows, scene = decision
    m.model = Forest(100.0, [[(0, 0.0, -1, -1, 0.0)]])
    m.onset = Forest(-5.0, [[(0, 0.0, -1, -1, 0.0)]])
    assert not m.step(0, scene, [], 1.5)
    assert not m.step(0.1, scene, [], 1.5)
