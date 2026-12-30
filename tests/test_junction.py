"""Fixed-camera intersection safety checks, independent of optional video models."""

import pytest
from opensight.alerts import COLLISION
from opensight.junction import Junction, circulation_verified, resolve_overlap, transverse


def detection(ids=(8, 9), hidden=()):
    return {
        "image_ids": ids,
        "bridged_ids": hidden,
        "point": (0.42, 0.38),
        "kind": COLLISION,
        "source": "image_pair",
        "heading_cosine": 0.08,
        "slower_speed": 1.1,
        "gap_drop": 0.18,
        "local_support": 0.42,
        "pair_quality": 1.4,
        "geometry": {
            "crossing": True,
            "alignment": 0.9,
            "closing": 1.4,
            "miss_widths": 0.3,
            "size_ratio": 0.48,
            "drift": 0.03,
            "residual": 0.15,
            "approach_s": 0.4,
            "persistence": 0.18,
        },
    }


def scene(**kw):
    return dict(
        {
            "camera_shift": 0,
            "circulating": False,
            "circulation_margin": 0,
            "image_tracks": [],
            "image_pairs": [],
            "approaches": [],
            "background_activity": 0,
        },
        **kw,
    )


def test_crossing_bridge_expires_after_one_use():
    j = Junction()
    projected = detection((9, 8), (8,))
    assert not j.step(0, scene(), [projected], 1.5)
    assert not j.step(0.1, scene(), [detection()], 1.5)
    (alarm,) = j.step(0.2, scene(), [projected], 1.5)
    assert alarm["transverse"] and alarm["repeated"] and alarm["bridged_ids"] == (8,)
    assert not j.step(0.3, scene(), [projected], 1.5)


@pytest.mark.parametrize(
    "ids,hidden", [((8, 9), (7,)), ((8, 9), (8, 9)), ((9, 9), ()), ((8, 10), (8,))]
)
def test_no_ghost_pairs(ids, hidden):
    j = Junction()
    j.step(0, scene(), [detection()], 1.5)
    assert not j.step(0.1, scene(), [detection(ids, hidden)], 1.5)


@pytest.mark.parametrize(
    "field,value",
    [
        ("closing", 0),
        ("crossing", False),
        ("miss_widths", 1),
        ("residual", 0.6),
        ("approach_s", -1),
        ("approach_s", 1.6),
        ("size_ratio", 0.10),
    ],
)
def test_without_approach_abstain(field, value):
    p = detection()
    assert transverse(p)
    p["geometry"][field] = value
    assert not transverse(p)


def test_fast_crossing_competition_and_reacquisition():
    j = Junction()
    a, b = detection(), detection((7, 9))
    a["geometry"]["closing"] = b["geometry"]["closing"] = 1.8
    other = {"kind": "wrong-way"}
    assert j.step(0, scene(), [other, a, b], 1.5) == [other]
    assert not list(j.cross(0.1, [a], 1.5, {9}))
    assert j.step(0.2, scene(), [a], 1.5)[0]["transverse"]
    assert not j.step(0.3, scene(), [a], 4)


@pytest.mark.parametrize(
    "t,shift,reset", [(0, 0, False), (0.4, 0, False), (0.1, 0.3, False), (0.1, 0, True)]
)
def test_motion_discontinuity(t, shift, reset):
    j = Junction()
    j.step(0, scene(), [detection()], 1.5)
    assert not j.step(t, scene(camera_shift=shift), [detection()], 1.5, reset)


def test_circulating_candidate_cannot_alert_on_score_alone(monkeypatch):
    j = Junction()
    monkeypatch.setattr("opensight.selective.rank", lambda m, v: 1.5)
    v = [0.0] * 55
    v[:6] = [1, 1, 1, 0.12, 0.3, 0.5]
    v[21:25] = [3, 0.3, 1, 0.04]
    p = {"image_ids": (2, 3), "bridged_ids": (), "point": (0.4, 0.4)}
    monkeypatch.setattr("opensight.recovery.Paths.step", lambda self, t, d: [(p, v)])
    d = scene(circulating=True, circulation_margin=0.9)
    for ts in [0, 0.1]:
        assert not j.step(ts, d, [], 1.5)
        assert d["junction_candidate"]["image_ids"] == (2, 3)
    v[31] = 0.4
    assert j.step(0.2, d, [], 1.5)[0]["junction"]
    assert not circulation_verified(v, 4.9, 1)
    v[22] = 0
    assert not circulation_verified(v, 10)


def test_overlap_rescues_second_track_only_with_gated_edge():
    boxes = [(i, 0.9, (1, 0.5 + i * 0.04, 0.5, 0.1, 0.1)) for i in range(2)]
    history = {1: [0] * 3, 2: [0] * 3}
    costs = [(0.1, 1, 0), (0.2, 1, 1), (0.3, 2, 0)]
    match = {0: 1}
    resolve_overlap(match, costs[:2], boxes, history)
    assert match == {0: 1}
    resolve_overlap(match, costs, boxes, history)
    assert match == {1: 1, 0: 2}


def test_pair_swap_requires_better_cost_and_overlap():
    history = {1: [0] * 3, 2: [0] * 3}
    for x, expected in [(0.8, {0: 1, 1: 2}), (0.51, {0: 2, 1: 1})]:
        boxes = [(i, 0.9, (1, u, 0.5, 0.1, 0.1)) for i, u in enumerate((0.5, x))]
        match = {0: 1, 1: 2}
        resolve_overlap(
            match, [(0.1, 1, 0), (0.6, 2, 1), (0.2, 1, 1), (0.18, 2, 0)], boxes, history
        )
        assert match == expected


@pytest.mark.parametrize(
    "flag", ["--selective", "--dashcam", "--advance", "--v12", "--roundabout", "--no-participants"]
)
def test_exclusive_mode(flag, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "unused", "--junction", flag])
    assert "--junction" in capsys.readouterr().err
