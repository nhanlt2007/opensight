from types import SimpleNamespace

import pytest
from opensight import ConformalTracker
from opensight.alerts import COLLISION, OBSTACLE, AlertLogic, Notifications
from opensight.metric import error_bank
from opensight.vision import Detection


def test_model_transitions():
    t = ConformalTracker.metric(dt=0.04, steps=50)
    t.calibrate(error_bank(25), gamma=0.02)
    for i in range(80):
        f = t.update([(i * 0.2, 3), (10, i * 0.16)])
    assert all(sum(v) == pytest.approx(1.0) for v in f.modes)
    assert f.tubes[0][-1][2] > 0
    assert len(error_bank(30)[0]) == 60
    t.reset()
    assert t.update([]).modes == []


def test_static_queue_and_ego():
    rules = AlertLogic(25, moving=True)
    live = {2: 0}
    age = {2: 15}
    boxes = [Detection("truck", 0.7, (16, 3, 50, 65))]
    f = SimpleNamespace(tracks=[(2, 0, 8, 0, 0, 0, 0, 0)], risks=[])
    for _ in range(10):
        assert not rules.step(f, live, age, boxes, (100, 80), None)
    f.tracks = [(2, 0, 8, 0, -7, 0, 0, 0)]
    assert not rules.step(f, live, age, boxes, (100, 80), None)
    assert rules.step(f, live, age, boxes, (100, 80), None)[0]["kind"] == COLLISION
    f.tracks = [(2, 0, 8, 0, 0, 0, 0, 0)]
    boxes = [Detection("fallen cargo", 0.7, (17, 3, 65, 72))]
    for _ in range(2):
        result = rules.step(f, live, age, boxes, (100, 80), None)
    assert result[0]["kind"] == OBSTACLE


def test_cut_in_and_wrong_way():
    f = SimpleNamespace(tracks=[(4, 3, 15, -3, -4, 0, 0, 0)], risks=[])
    logic = AlertLogic(20, (0, 1), True)
    for _ in range(2):
        events = logic.step(
            f, {4: 0}, {4: 13}, [Detection("car", 0.8, (0, 0, 40, 40))], (80, 80), None
        )
    assert {e["kind"] for e in events} == {"wrong_way", "sudden_cut_in"}


def test_webhook_validation_and_cooldown(capsys):
    for url in ["http://example.com", "https://user:pass@example.com", "file:///etc"]:
        with pytest.raises(ValueError):
            Notifications(url)
    sink = Notifications(bell=True)
    for ts in [0.0, 0.5, 2.1]:
        sink.send({"time_s": ts, "alerts": [{"kind": COLLISION, "ids": [4, 5]}]})
    assert capsys.readouterr().err == "\a\a"


def test_metric_alert_needs_independent_motion():
    from opensight.alerts import MotionEvidence

    evidence = MotionEvidence(25)
    for _ in range(12):
        assert not evidence.step({1: 0}, [Detection("car", 1, (10, 10, 60, 60))])
    assert 1 in evidence.step({1: 0}, [Detection("car", 1, (25, 10, 75, 60))])
    evidence.step({}, [])
    assert not evidence.step({1: 0}, [Detection("car", 1, (70, 10, 120, 60))])


def test_guard_and_render(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from opensight.bev_3d import cache
    from opensight.realtime import world_path
    from opensight.sample import sample_video

    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    if not world_path().exists() or not (cache() / "metric-outdoor-s.onnx").exists():
        pytest.skip("Prepare both ONNX models")
    out = tmp_path / "live.jsonl"
    proc = [
        sys.executable,
        "-m",
        "opensight.guard",
        "guard",
        "--source",
        str(sample_video()),
        "--limit",
        "40",
        "--jsonl",
        str(out),
    ]
    subprocess.run(proc, check=True, timeout=120)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 40 and sum(r["keyframe"] for r in rows) == 8
    assert rows[-1]["tracks"] and rows[-1]["depth_status"] == "estimated"
    video = tmp_path / "test.mp4"
    demo = Path(__file__).resolve().parents[1] / "examples" / "demo_video.py"
    subprocess.run(
        [
            sys.executable,
            str(demo),
            "--backend",
            "metric",
            "--no-gif",
            "--output",
            str(video),
            "--limit",
            "40",
        ],
        check=True,
        timeout=120,
    )
    cap = cv2.VideoCapture(str(video))
    assert cap.get(7) == 40 and cap.read()[1].shape == (720, 1440, 3)
    cap.release()
