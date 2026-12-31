"""The same collision decision runs on every fixed camera."""

import json
from pathlib import Path

import numpy as np
import pytest
from opensight import converge
from opensight._core import Forest
from opensight.alerts import COLLISION
from opensight.anticipation import reconnect
from opensight.converge import Converge, merging, model
from opensight.participants import ImageTracks, rank
from opensight.vision import Detection


def test_exported_ranks():
    raw = json.loads(Path(converge.__file__).with_suffix(".json").read_text())
    assert len(raw["trees"]) == 480
    for start in range(7):
        x = [((i + start) % 11 - 3) * 0.25 for i in range(55)]
        assert model().score(x) == rank(raw, x)


def policy(score=0.9):
    m = Converge()
    m.model = Forest(score, [[(0, 0.0, -1, -1, 0.0)]])
    return m


def scene(active=True):
    return {
        "image_tracks": [],
        "image_pairs": [],
        "approaches": [],
        "background_activity": 0,
        "camera_shift": 0,
        "circulating": active,
        "circulation_margin": 0.9,
    }


def candidate(ids=(1, 2), hidden=()):
    p = {"image_ids": ids, "bridged_ids": hidden, "point": (0.45, 0.56)}
    v = [0.0] * 55
    v[:6] = [1.0, 0.6, 0.75, 0.35, 0.89, 0.45]
    v[11], v[21], v[22], v[25], v[28], v[31], v[53], v[54] = 0.5, 3, 0.2, 1.7, 0.8, 1.25, 0.45, 3
    return p, v


def test_temporal_evidence_has_to_match(monkeypatch):
    m = policy()
    pair, v = candidate()
    monkeypatch.setattr("opensight.recovery.Paths.step", lambda self, ts, d: [(pair, v)])
    d = scene()
    assert not m.step(0, d, [], 1.5)
    pair["image_ids"] = (2, 1)
    (report,) = m.step(0.1, d, [], 1.5)
    assert report["converge"] and report["repeated"] and report["kind"] == COLLISION
    assert "alert_grade" not in report and "junction" not in d
    pair["image_ids"] = (2, 4)
    assert not m.step(0.2, d, [], 1.5)
    pair["point"] = (0.8, 0.5)
    assert not m.step(0.3, d, [], 1.5)
    assert not m.step(0.4, d, [], 1.5, reset=True)
    assert not m.step(0.71, d, [], 1.5)
    assert not m.step(0.72, dict(d, camera_shift=0.4), [], 1.5)
    assert not m.step(0.73, d, [], 1.5)


def test_no_bridge_chain_or_unrelated_id():
    m = policy()
    m.active = True
    for i, hidden in enumerate([(1,), (), (1,), (2,), (), (3,), (), (1, 2)]):
        picked, _ = m.candidates(i * 0.1, {}, [candidate(hidden=hidden)], 0)
        assert bool(picked) == (i == 2)


@pytest.mark.parametrize("idx,value", [(1, 0.25), (3, 1.19), (21, 0), (22, 0.05), (36, 0.24)])
def test_high_rank_cannot_override_motion(idx, value):
    m = policy(10)
    m.active = True
    p, v = candidate()
    v[idx] = value
    assert m.candidates(0, {}, [(p, v)], 0) == (None, [])


def test_ambiguous_pair_and_threshold():
    m = policy(2)
    m.active = True
    assert not m.candidates(0, {}, [candidate(), candidate((2, 3))], 0)[0]
    assert not m.candidates(0.1, {}, [candidate()], 4)[0]


def test_merge_requires_independent_contact():
    p, v = candidate()
    m = policy()
    m.active = False
    assert merging(v, 0) and not merging(v, 1)
    best, _ = m.candidates(0, {}, [(p, v)], 0)
    assert best[1]["merging"]
    p["bridged_ids"] = (1,)
    assert not m.candidates(0.1, {}, [(p, v)], 0)[0]
    v[31] = 0
    assert not merging(v, 0)


def test_weak_box_must_agree_with_appearance():
    tracker = ImageTracks()
    for t in (0, 0.1):
        tracker.update(t, [("car", 0.6, 0.1, 0.2, 0.4, 0.5)], {0: (100.0, 110.0, 120.0)})
    im = np.full((100, 100, 3), 255, dtype=np.uint8)
    weak = [Detection("car", 0.09, (10, 20, 40, 50))]
    assert not reconnect(0.2, weak, im.shape[:2], tracker, {}, [], im)
    im[:] = (100, 110, 120)
    assert reconnect(0.2, weak, im.shape[:2], tracker, {}, [], im) == {1}
    assert tracker.history[1][-1][0] == 0.1
    tracker.colors.clear()
    assert not reconnect(0.2, weak, im.shape[:2], tracker, {}, [], im)


@pytest.mark.parametrize(
    "flag",
    ["--anticipate", "--junction", "--selective", "--dashcam", "--verified-only", "--no-social"],
)
def test_incompatible_cli(flag, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as error:
        main(["guard", "--source", "unused", "--converge", flag])
    assert error.value.code == 2
    assert "unused" not in capsys.readouterr().err
