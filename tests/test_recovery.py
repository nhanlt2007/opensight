import pytest
from opensight.alerts import COLLISION
from opensight.recovery import Paths, Recovery, rear_approach, select_pair


def frame(x, y=0.45, hidden=()):
    def car(k, c, b):
        return {"id": k, "box": (c - 0.05, b - 0.04, c + 0.05, b + 0.04), "bridged": k in hidden}

    return {
        "image_tracks": [car(1, x, y), car(2, 0.6, 0.45)],
        "image_pairs": [],
        "approaches": [],
        "camera_shift": 0.0,
        "background_activity": 0.0,
        "circulating": True,
    }


def approach():
    p = Paths()
    for k in range(8):
        result = p.step(k * 0.1, frame(0.3 + k * 0.026))
    return p, result[0]


def test_stopped_leader_and_fast_follower():
    _, (p, x) = approach()
    assert len(x) == 55 and rear_approach(x)
    assert x[1] == pytest.approx(2.6)
    assert 0 < x[2] < 0.6 and x[3] < 1e-6
    assert select_pair([(p, x, 2.2)], False)[2]
    assert not select_pair([(p, x, 2.2)], False, 1.0)
    x[3] = 0.5
    assert not select_pair([(p, x, 3)], False)


def test_static_queue_and_camera_reset():
    r = Recovery()
    for i in range(12):
        assert r.step(i * 0.1, frame(0.48), [], 1.5) == []
    r.step(1.2, frame(0.5), [], 1.5, reset=True)
    assert len(r.paths.frames) == 1
    for t in (0.5, 2.0):
        assert not r.paths.step(t, frame(0.5)) and len(r.paths.frames) == 1


def test_occlusion_requires_two_observations():
    p = Paths()
    for k in range(4):
        assert not p.step(k * 0.1, frame(0.3 + k * 0.026, hidden=(1,)))
    p, _ = approach()
    assert not p.step(0.8, frame(0.508, hidden=(1, 2)))
    p, _ = approach()
    ((a, x),) = p.step(0.8, frame(0.508, hidden=(1,)))
    assert a["bridged_ids"] == (1,) and 1 not in p.frames[-1][1]
    assert select_pair([(a, x, 2.0)], True)
    x[21] = 1
    assert not select_pair([(a, x, 2.0)], True)


def test_shared_participant_abstains_and_duplicate_rejected():
    _, (a, x) = approach()
    b = dict(a, image_ids=(1, 3))
    assert not select_pair([(a, x, 4), (b, x, 3.9)], True)
    assert not select_pair([(dict(a, image_ids=(2, 2)), x, 4)], True)


def test_motion_only_never_invents_ids(monkeypatch):
    import opensight.participants as module

    monkeypatch.setattr(module, "rank", lambda m, x: 3.0)
    d = frame(0.49)
    d["approaches"] = [
        {
            "point": (0.5, 0.45),
            "support": 1.0,
            "margin": 1.0,
            "contact_margin": 1.0,
            "convergence": 1.0,
            "counterflow": 1.0,
        }
    ]
    r = Recovery()
    assert not r.step(0.0, d, [], 1.5)
    (a,) = r.step(0.1, d, [], 1.5)
    assert a["kind"] == COLLISION and not a["ids"] and "image_ids" not in a
    assert r.step(0.2, d, [a], 1.5) == [a]
    d["camera_shift"] = 0.5
    assert not r.step(0.3, d, [], 1.5)


@pytest.mark.parametrize(
    "flags", [["--v12"], ["--dashcam"], ["--no-social"], ["--policy", "review"]]
)
def test_recovery_incompatible_options(flags, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "missing.mp4", "--recovery", *flags])
    assert "Select --v12" in capsys.readouterr().err
