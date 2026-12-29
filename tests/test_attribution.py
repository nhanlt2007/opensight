"""Guarded temporal attribution, queue suppression, resets and rollback."""

import pytest
from opensight.attribution import Attribution, Evidence, axis, candidates


def pair(ids=(2, 3), gap=0.12):
    return {
        "image_ids": ids,
        "point": (0.5, 0.5),
        "ids": (),
        "bridged_ids": (),
        "participant_boxes": [(0.39, 0.45, 0.49, 0.55), (0.39 + gap, 0.45, 0.49 + gap, 0.55)],
        "heading_cosine": 0.97,
        "slower_speed": 0.5,
        "approach_history_s": 0.4,
        "contact_margin": 2.0,
        "gap_drop": 0.23,
        "evidence": 0.4,
        "confirmed": False,
        "geometry": {
            "crossing": True,
            "closing": 2.0,
            "alignment": 0.96,
            "miss_widths": 0.12,
            "approach_s": 0.6,
            "residual": 0.1,
            "size_ratio": 0.8,
            "persistence": 0.2,
            "drift": 0.01,
        },
    }


def scene(*pairs):
    return {
        "camera_shift": 0.01,
        "background_activity": 0.0,
        "image_pairs": list(pairs),
        "image_tracks": [],
    }


def test_unordered_separation_and_time_reset():
    model = Evidence()
    t = pair()
    assert axis(t) == pytest.approx(axis(dict(t, participant_boxes=t["participant_boxes"][::-1])))
    model.step(1, scene(t), [], [])
    rows, _ = model.step(1.1, scene(pair((3, 2), 0.09)), [], [])
    assert rows[0][1][18] == pytest.approx(0.3)
    for ts in [1.1, 0.5, 1.8]:
        rows, _ = model.step(ts, scene(pair()), [], [])
        assert rows[0][1][18] == 0.0


def test_rear_approach_and_parked_leader():
    a = pair()
    assert candidates([(a, [])], 0, 0)
    a.update(heading_cosine=0.0, slower_speed=0.02)
    assert candidates([(a, [])], 0, 0)
    a["gap_drop"] = 0.0
    assert not candidates([(a, [])], 0, 0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("closing", 0),
        ("alignment", 0.4),
        ("miss_widths", 0.7),
        ("persistence", 0),
        ("residual", 0.9),
    ],
)
def test_weak_or_cross_lane_rejected(field, value):
    a = pair()
    a["geometry"][field] = value
    assert not candidates([(a, [])], 0, 0)


def test_competing_pair_ambiguity_and_camera_shift():
    a, b = pair(), pair((2, 4))
    assert not candidates([(a, []), (b, [])], 0, 0)
    assert not candidates([(a, [])], 0.4, 0)
    assert not candidates([(a, [])], 0, 4)
    assert not candidates([(dict(a, bridged_ids=(2, 3)), [])], 0, 0)


def attach(time=0.15, both=False, swapped=False, missing=False, used=None):
    model = Attribution()
    model.recent[(2, 3)] = (0, pair())
    tracks = [
        {"id": 2, "box": (0.41, 0.45, 0.51, 0.55), "bridged": both},
        {"id": 3, "box": (0.48, 0.45, 0.58, 0.55), "bridged": True, "reacquired": swapped},
    ]
    event = {"source": "localized_motion", "point": (0.5, 0.5)}
    model.attach(event, tracks[:1] if missing else tracks, set() if used is None else used, time)
    return event


def test_one_occluded_member_never_gets_metric_identity():
    event = attach()
    assert event["source"] == "image_pair"
    assert event["image_ids"] == (2, 3) and event["bridged_ids"] == (3,)
    assert event["ids"] == () and event["pair_age_s"] == 0.15
    assert event["participant_boxes"][0][0] == 0.41


@pytest.mark.parametrize(
    "kwargs",
    [
        {"both": True},
        {"time": 0.29},
        {"time": -0.1},
        {"swapped": True},
        {"used": {3}},
        {"missing": True},
    ],
)
def test_no_stale_or_ambiguous_identity(kwargs):
    assert "image_ids" not in attach(**kwargs)


def test_reset_clears_memory_and_model_runs():
    model = Attribution()
    model.recent[(2, 3)] = (1.0, pair())
    p = pair()
    model.step(1.1, scene(p), [], [], 1.5, reset=True)
    assert not model.recent and p["gap_drop"] == 0
    assert isinstance(p["contact_margin"], float)


@pytest.mark.parametrize("option", ["--v10", "--v09", "--dashcam", "--no-social"])
def test_rollback_conflicts(option, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "missing.mp4", "--v11", option])
    assert "--v11 requires" in capsys.readouterr().err


def test_original_pair_keeps_corroborated_contact_and_score(monkeypatch):
    from opensight import attribution, encounter
    from opensight.alerts import COLLISION

    candidate = pair()

    def confirmed(_alerts, details, _samples, _threshold):
        return [
            dict(
                details["image_pairs"][0],
                kind=COLLISION,
                source="image_pair",
                point=(0.51, 0.49),
                evidence=6.5,
            )
        ]

    monkeypatch.setattr(encounter, "resolve", confirmed)
    monkeypatch.setattr(attribution, "candidates", lambda *args: [(3.0, candidate)])
    monkeypatch.setattr(attribution, "rank", lambda *args: 2.0)
    candidate["cross_traffic"] = True
    out = Attribution().step(1.0, scene(candidate), [], [], 1.5)
    assert len(out) == 1 and out[0]["point"] == (0.51, 0.49) and out[0]["evidence"] == 6.5


def test_reject_temporal_only_high_score_on_parallel_traffic(monkeypatch):
    from opensight import attribution, encounter

    monkeypatch.setattr(encounter, "resolve", lambda *args: [])
    monkeypatch.setattr(attribution, "rank", lambda *args: 3.0)
    session = Attribution()
    assert not session.step(1.0, scene(pair(gap=0.18)), [], [], 1.5)
    assert not session.step(1.1, scene(pair(gap=0.12)), [], [], 1.5)


def test_static_retry_does_not_reuse_a_missing_plane():
    import numpy as np
    from opensight.bev_3d import AutoBEV

    bev = AutoBEV(lambda image: None, interval=50)
    bev.retry_interval = 10
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    for i in range(51):
        bev.index = i
        assert bev.needs_depth(image) == (i % 10 == 0)
