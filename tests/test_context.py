"""Causal local motion verification, including the actual exported network."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from opensight.conflict import ConflictNet, fuse
from opensight.context import ContextVerifier, confirmation, patch
from opensight.social import SocialConfig


def candidate(**values):
    return dict(
        {
            "point": (0.35, 0.4),
            "prior": 0.5,
            "score": 1.0,
            "logit": 1.0,
            "context": 2.0,
            "context_prior": 1.0,
            "convergence": 6.0,
        },
        **values,
    )


def test_verifier_recovers_weak_motion_without_inventing_contact():
    point = candidate()
    previous = {k: v for k, v in point.items() if not k.startswith("context")}
    assert fuse([previous], [], "guarded") == []
    (event,) = fuse([point], [], "guarded")
    assert event["source"] == "motion+context"
    assert event["context_rank"] >= 1 and not event["ids"] and "ttc" not in event
    assert not fuse([point], [], "guarded", SocialConfig(enabled=False))
    assert confirmation(candidate(score=0.49)) == 0.0


def test_nonpositive_verification_veto_is_guarded_only():
    z = candidate(context=0.0, score=4.0, prior=3.0)
    assert not fuse([z], [], "guarded")
    for policy in ("balanced", "review"):
        assert fuse([z], [], policy)[0]["source"] == "motion"
    assert fuse([z], [], "guarded", SocialConfig(enabled=False))


def test_ablation_cannot_use_stale_support():
    point = candidate(convergence=0.0, support=0.95, context=4.0, pair={"ids": (1, 2)})
    assert confirmation(point) > 1
    assert confirmation(dict(point, pair=None)) < 1


def test_model_blob_matches_verified_release():
    import opensight.context as module

    graph = Path(module.__file__).with_suffix(".onnx")
    assert (
        hashlib.sha256(graph.read_bytes()).hexdigest()
        == "ffabf7d1ff93062b9fd0a6cea8a55d1462416daebf20a91b7a48059b1bcefc27"
    )


def test_boundary_preserves_center_and_zero_padding():
    pytest.importorskip("cv2")
    lo = np.ones((24, 72, 128), np.float32)
    hi = np.full((24, 144, 256), 2.0, np.float32)
    for point in ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)):
        p = patch(lo, hi, point)
        assert p.shape == (48, 24, 24)
        assert np.count_nonzero(p) == 48 * 12 * 12
        assert p[:24].max() == 1 and p[24:].max() == 2


def test_real_onnx_same_timestamp_isolation_and_expiry():
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    verifier = ContextVerifier()
    lo = np.ones((24, 72, 128), np.float32)
    hi = np.ones((24, 144, 256), np.float32)
    a, b = candidate(), candidate()
    verifier.update([a, b], lo, hi, 0.0)
    assert a["context_prior"] == b["context_prior"] == -4.0
    assert np.isfinite(a["context"])
    c = candidate()
    verifier.update([c], lo, hi, 0.1)
    assert c["context_prior"] == pytest.approx(a["context"])
    for timestamp in (0.6, 0.2):
        d = candidate()
        verifier.update([d], lo, hi, timestamp)
        assert d["context_prior"] == -4.0


def test_cut_clears_context_before_warmup():
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    net = ConflictNet(verify=True)
    net.step(np.zeros((32, 48, 3), np.uint8), 0.0)
    net.verifier.history.append((0.0, 0.5, 0.5, 7.0))
    assert not net.step(np.full((32, 48, 3), 255, np.uint8), 0.1)
    assert not net.verifier.history


@pytest.mark.parametrize(
    "options",
    [
        {"policy": "review"},
        {"policy": "balanced"},
        {"moving": True},
        {"social": SocialConfig(enabled=False)},
    ],
)
def test_context_requires_guarded_camera(options):
    pytest.importorskip("cv2")
    from opensight.metric import MetricSession

    with pytest.raises(ValueError, match="Context verification"):
        MetricSession(25, context=True, **options)


def test_real_guarded_matches_paired_scorer():
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    import cv2
    from opensight.alerts import COLLISION
    from opensight.bev_3d import cache
    from opensight.metric import MetricSession
    from opensight.realtime import world_path
    from opensight.sample import sample_video

    from benchmarks.real.context_audit import previous_peaks

    if not world_path().exists() or not (cache() / "metric-outdoor-s.onnx").exists():
        pytest.skip("Prepare both ONNX models")
    path = sample_video()
    cap = cv2.VideoCapture(str(path))
    baseline = MetricSession(cap.get(5), legacy=True)
    candidate = MetricSession(cap.get(5), baseline.flow.detector, context=True)
    try:
        checked = 0
        for i in range(45):
            ok, frame = cap.read()
            assert ok
            t = cap.get(0) / 1000
            a = baseline.step(frame, t)[0]
            b = candidate.step(frame, t)[0]
            assert not a["context_verification"] and b["context_verification"]
            assert a["motion_peaks"] == previous_peaks(b["motion_peaks"])
            alerts = fuse(previous_peaks(b["motion_peaks"]), b["metric_contacts"], "guarded")
            assert alerts == [e for e in a["alerts"] if e["kind"] == COLLISION]
            checked += sum("context" in z for z in b["motion_peaks"])
        assert checked
    finally:
        cap.release()
        baseline.close()
        candidate.close()
