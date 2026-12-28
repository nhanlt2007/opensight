"""Identity, contact geometry, threshold behavior and holdout scoring."""

import json

import numpy as np
import pytest
from opensight.participants import (
    Focus,
    ImageTracks,
    PairHistory,
    Participants,
    confirmed,
    proposals,
    rank,
)
from opensight.vision import Detection

from benchmarks.real.pair_report import match, score


def car(x, y=0.5):
    return ("car", 0.91, x - 0.05, y - 0.05, x + 0.05, y + 0.05)


def replay(speed, offset=0):
    tracks = ImageTracks()
    for i in range(7):
        boxes = [car(0.2 + speed * i), car(0.5 + 0.005 * i, 0.5 + offset)]
        visible = tracks.update(i / 10, boxes)
    return proposals(tracks, visible, boxes, [])


def test_rear_sweep_and_queue():
    assert not replay(0.005)
    assert not replay(-0.01)
    (pair,) = replay(0.03)
    assert pair["features"][8] == 1
    assert 0.48 < pair["point"][0] < 0.58
    assert pair["point"][1] == pytest.approx(0.5)
    assert not replay(0.03, 0.2)


def test_crossing_and_one_to_one_assignment():
    tracker = ImageTracks()
    for i in range(5):
        rows = [car(0.2 + 0.025 * i), car(0.5, 0.2 + 0.025 * i)]
        if i % 2:
            rows.reverse()
        visible = tracker.update(i * 0.1, rows)
        assert len(visible) == 2
        assert visible[1] == i % 2
    (pair,) = proposals(tracker, visible, rows, [])
    assert pair["point"][0] == pytest.approx(pair["point"][1])
    visible = tracker.update(0.5, rows[:1])
    assert not proposals(tracker, visible, rows[:1], [])
    assert set(tracker.update(1.0, rows)).isdisjoint((1, 2))
    assert set(tracker.update(0.1, rows)).isdisjoint((3, 4))


def test_history_uses_both_ids_and_expires():
    memory = PairHistory()
    for t, ids, n in [(0, (1, 2), 0), (0.1, (2, 1), 1), (0.2, (1, 3), 0), (0.8, (1, 3), 0)]:
        item = dict(replay(0.03)[0], image_ids=ids)
        memory.extend(t, [item])
        assert len(item["features"]) == 36
        assert item["features"][29] == n


def test_gate_requires_motion_and_persistence():
    f = replay(0.03)[0]["features"] + [0] * 7
    assert not confirmed(f, 4.0, 1.5)
    f[23] = 0.6
    assert not confirmed(f, 1.3, 1.5)
    f[30] = 0.2
    assert confirmed(f, 1.3, 1.5)
    assert not confirmed(f, 0.99, 1.5)
    f[8] = 0
    assert not confirmed(f, 5, 1.5)


def test_focus_dedup_and_boundaries():
    def detector(crop):
        assert crop.shape[:2] == (90, 90)
        return [
            Detection("car", 0.9, (35, 35, 55, 55)),
            Detection("bus", 0.8, (60, 60, 80, 80)),
            Detection("truck", 0.7, (0, 5, 30, 40)),
        ]

    focus = Focus(detector)
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    peaks = [{"logit": 2, "point": (0.5, 0.5), "score": 2}]
    rows = focus.step(
        0.0, image, [Detection("car", 0.8, (90, 90, 110, 110))], peaks, image[:, :, 0]
    )
    assert [row[0] for row in rows] == ["car", "bus"]
    assert rows[1][2:] == (0.575, 0.575, 0.675, 0.675)
    assert not focus.step(0.5, image, [], [], image[:, :, 0])


def test_metric_ids_require_both_current_links():
    branch = Participants(lambda _: [])
    assert len(branch.model["trees"]) == 85
    assert np.isfinite(rank(branch.model, [0] * 36))
    branch.model = {"bias": 4.0, "trees": []}
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(7):
        boxes = [
            Detection("car", 0.9, tuple(v * 100 for v in a[2:]))
            for a in [car(0.2 + 0.03 * i), car(0.5 + 0.005 * i)]
        ]
        peaks = [{"logit": 2, "score": 2, "point": (0.52, 0.5)}]
        live = {11: 0, 12: 1} if i == 5 else {11: 0}
        data, event = branch.step(i / 10, image, image[:, :, 0], boxes, live, peaks, True, 1.5)
        if i >= 5:
            assert event["ids"] == ((11, 12) if i == 5 else ())
            assert event["image_ids"] == (1, 2) and "ttc" not in event
            assert len(event["participant_boxes"]) == 2
            json.dumps(data, allow_nan=False)
    info, event = branch.step(0.1, image, image[:, :, 0], boxes, {}, [], True, 1.5)
    assert not event and not info["image_pairs"]


def test_holdout_ranks_before_checking_truth():
    anchor = {"ax": 0.1, "ay": 0.1, "bx": 0.8, "by": 0.8}
    boxes = {1: (0, 0, 0.2, 0.2), 2: (0.7, 0.7, 0.9, 0.9), 3: (0.4, 0.4, 0.6, 0.6)}
    assert match(boxes, (2, 1), anchor) and not match(boxes, (1, 1), anchor)
    assert not match(boxes, (1, 4), anchor)
    label = {"x1": 0.15, "x2": 0.3, "y1": 0.2, "y2": 0.25}
    events = [
        (1.0, 0.2, 0.2, 8, (1, 2)),
        (1.5, 0.2, 0.2, 1, (1, 2)),
        (2.0, 0.7, 0.5, 5, (1, 3)),
        (3.0, 0.2, 0.2, 10, (1, 2)),
    ]
    r = score({"pair": events}, 3.0, label, {"pair": boxes}, anchor)
    assert r["pair_hit"] == 1 and r["pair_lead"] == 1.5 and r["pair_window"] == 2
    assert r["pair_match"] == r["pair_joint"] == 0 and r["pair_any_match"] == 1


def test_pair_cooldown_survives_metric_link_changes(capsys):
    from opensight.alerts import COLLISION, Notifications

    sink = Notifications(bell=True)
    for i, (image_ids, links) in enumerate([((4, 5), ()), ((5, 4), (7, 1)), ((4, 8), ())]):
        sink.send(
            {
                "time_s": i * 0.2,
                "alerts": [
                    {
                        "kind": COLLISION,
                        "ids": links,
                        "source": "image_pair",
                        "image_ids": image_ids,
                    }
                ],
            }
        )
    assert capsys.readouterr().err == "\a\a"


def test_unmarked_clips_stay_in_recall_and_negative_flags():
    event = (0.4, 0.3, 0.3, 4.0, (1, 2))
    result = score(
        {"pair": [event]}, 1.0, {"x1": 0.1, "x2": 0.7, "y1": 0.2, "y2": 0.4}, {}, {"ax": ""}
    )
    assert result["pair_hit"] == 1 and result["pair_match"] == ""
    assert score({"guarded": [event]}, 4.0, None, {}, None)["guarded_hit"] == 1
