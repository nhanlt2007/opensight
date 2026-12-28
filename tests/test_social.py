"""Rust predictive interactions, the PyO3 boundary and the fixed-camera decision."""

import math

import numpy as np
import pytest
from opensight import ConformalTracker
from opensight.alerts import COLLISION
from opensight.conflict import flow_convergence, fuse
from opensight.social import PairEvidence, SocialConfig, project_pairs


def metric(enabled=True, calibrated=True):
    t = ConformalTracker.metric(dt=0.04, steps=50)
    SocialConfig(enabled=enabled).apply(t)
    if calibrated:
        t.calibrate([[0.4] * 50] * 100, gamma=0.02)
    return t


def head_on(t):
    for j in range(21):
        x = 16 - 0.32 * j
        f = t.update([(-x, 24), (x, 24)])
    return f


def test_early_head_on_and_legacy_api():
    f = head_on(metric())
    original = head_on(metric(False))
    assert original.social == []
    for name in ("tracks", "tubes", "matches", "modes", "risks", "overlaps"):
        assert getattr(f, name) == getattr(original, name)
    assert len(f.risks[0]) == 4
    i, j, eta, risk, fx, fz, closing, cosine, ttc = f.social[0]
    assert (i, j) == (1, 2)
    assert 0.5 < ttc <= eta <= 1.5
    assert closing > 14 and cosine < -0.99 and fx < 0 and abs(fz) < 0.001
    assert risk > 0.68
    peak = {
        "score": 1.8,
        "prior": 1.25,
        "point": (0.5, 0.5),
        "support": risk,
        "pair": {"ids": (i, j), "closing_mps": closing, "risk": risk, "ttc": ttc},
    }
    hit = fuse([peak], [], "guarded")[0]
    assert hit["kind"] == COLLISION and hit["ttc"] == ttc
    assert hit["source"] == "motion+social"
    assert not fuse([peak], [], "guarded", SocialConfig(enabled=False))
    assert not fuse([peak], [], "guarded", SocialConfig(alert_closing=30.0))
    assert fuse([peak], [], "review")[0]["ids"] == ()


@pytest.mark.parametrize("speed", [0.0, 1e-10, 4.0, 12.0])
def test_parallel_queue_even_when_tubes_overlap(speed):
    t = metric()
    for j in range(40):
        f = t.update([(0, z + j * 0.04 * speed) for z in (10.0, 13.0, 16.0, 19.0)])
        assert not f.social
    assert f.overlaps
    assert not fuse([{"point": (0.3, 0.4), "score": 2.8, "prior": 2.6}], [], "guarded")


def test_missing_depth_missing_track_and_uncalibrated():
    t = metric()
    assert head_on(t).social
    assert not t.update([(float("nan"), 24.0), (9.0, 24.0)]).social
    assert not t.update([]).social
    assert not head_on(metric(calibrated=False)).social
    assert project_pairs(None, {}, {}, None, [], (960, 540), 25) == []
    alert = fuse([{"point": (0.5, 0.6), "score": 4.1, "prior": 3.0}], [], "guarded")[0]
    assert alert["ids"] == () and "ttc" not in alert


def test_config_and_atomic_validation():
    with pytest.raises(ValueError):
        SocialConfig(min_closing=-1)
    with pytest.raises(ValueError):
        SocialConfig(enabled="false")
    with pytest.raises(ValueError):
        ConformalTracker().configure_social()
    t = metric()
    for kw in ({"threshold": math.nan}, {"margin": -1}, {"min_closing": math.inf}):
        with pytest.raises(ValueError):
            t.configure_social(**kw)
    assert head_on(t).social
    t.configure_social(threshold=1)
    assert t.update([(-9.28, 24.0), (9.28, 24.0)]).social == []


def test_no_stale_ids_and_no_invented_entry_time():
    state = PairEvidence()
    pair = {
        "ids": (3, 4),
        "point": (0.4, 0.5),
        "eta_s": 0.5,
        "risk": 0.85,
        "closing_mps": 8.0,
        "ttc": None,
    }

    def candidate():
        return {"score": 1.8, "point": (0.4, 0.5)}

    state.update(0.0, [candidate()], [pair], {3, 4})
    z = candidate()
    state.update(0.10, [z], [], {3, 4})
    assert z["pair"]["eta_s"] == pytest.approx(0.4)
    assert "ttc" not in fuse([z], [], "guarded")[0]
    for time, ids in [(0.12, {3}), (0.18, {3, 4}), (0.9, {3, 4})]:
        z = candidate()
        state.update(time, [z], [], ids)
        assert "pair" not in z


def test_image_flow_requires_actual_convergence():
    pytest.importorskip("cv2")
    flow = np.zeros((2, 144, 256), np.float32)
    flow[0, 68:76, 112:120] = 1.25
    flow[0, 68:76, 136:144] = 1.25
    assert flow_convergence(flow, 0.5, 0.5) == 0
    flow[0, 68:76, 136:144] *= -1
    assert flow_convergence(flow, 0.5, 0.5) > 2.5
    flow *= -1
    assert flow_convergence(flow, 0.5, 0.5) == 0


def test_weak_peak_needs_stronger_convergence_or_pair_alignment():
    weak = {"point": (0.4, 0.7), "score": 2.0, "prior": 1.5, "convergence": 3.0}
    assert not fuse([weak], [], "guarded")
    assert fuse([dict(weak, convergence=5.1)], [], "guarded")[0]["source"] == "motion+flow"
    pair = {"ids": (1, 2), "closing_mps": 9.0, "risk": 0.8, "ttc": 0.6}
    assert not fuse([dict(weak, pair=pair, support=0.6)], [], "guarded")
    assert fuse([dict(weak, pair=pair, support=0.75)], [], "guarded")[0]["ttc"] == 0.6


def test_example_config_is_the_default():
    import json
    from pathlib import Path

    config = Path(__file__).resolve().parents[1] / "examples" / "social.json"
    assert SocialConfig(**json.loads(config.read_text())) == SocialConfig()


def test_relative_speed_floor_can_exceed_radial_floor():
    tracker = metric()
    SocialConfig(min_closing=0.5, queue_speed=3.0, threshold=0.0).apply(tracker)
    for j in range(24):
        frame = tracker.update([(0, 10 + j * 0.4), (0, 15 + j * 0.32)])
    assert not frame.social
    SocialConfig(min_closing=0.5, queue_speed=1.0, threshold=0.0).apply(tracker)
    assert tracker.update([(0, 19.6), (0, 22.68)]).social
