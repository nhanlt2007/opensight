import pytest
from opensight.alerts import COLLISION
from opensight.circulation import Circulation, Interactions, bend, candidates, verify


def frame(gap, bridged=(), ids=(4, 7)):
    boxes = [(x - 0.05, 0.3, x + 0.05, 0.4) for x in (0.5 - 0.05 * gap, 0.5 + 0.05 * gap)]
    pair = {
        "image_ids": ids,
        "participant_boxes": boxes,
        "point": (0.5, 0.35),
        "ids": (),
        "evidence": 0.7,
        "bridged_ids": bridged,
        "contact_margin": 0.6,
        "gap_drop": 0.25,
        "following": True,
        "heading_cosine": 0.98,
        "slower_speed": 1.1,
        "approach_history_s": 0.45,
        "geometry": {
            "crossing": True,
            "closing": 2.0,
            "size_ratio": 0.94,
            "persistence": 0.25,
            "drift": 0.01,
            "residual": 0.08,
            "miss_widths": 0.05,
            "alignment": 0.98,
            "approach_s": 0.5,
        },
    }
    return {
        "image_pairs": [pair],
        "image_tracks": [{"id": i, "box": b, "bridged": i in bridged} for i, b in zip(ids, boxes)],
        "camera_shift": 0.0,
        "approaches": [],
        "background_activity": 0.04,
    }


def sample(gaps, bridged=()):
    model = Interactions()
    for n, gap in enumerate(gaps):
        d = frame(gap, bridged if n == len(gaps) - 1 else ())
        items = model.step(n * 0.1, d)
    return d, [(*items[0], 2.0)]


def test_steady_queue_cannot_be_confirmed_by_high_scores():
    d, rows = sample([1.1] * 5)
    event = {"kind": COLLISION, "point": (0.5, 0.35), "source": "localized_motion"}
    assert verify(d, [event], rows, True, {}, 0.0) == []
    assert verify(d, [event], rows, False, {}, 0.0) == [event]


def test_rear_closure_recovers_one_hidden_vehicle():
    d, rows = sample([1.8, 1.6, 1.4, 1.2, 1.0], (7,))
    seen = {}
    v, clear = sample([1.8, 1.6, 1.4, 1.2])
    assert not verify(v, [], clear, True, seen, 0.3)
    (event,) = verify(d, [], rows, True, seen, 0.4)
    assert event["image_ids"] == (4, 7)
    assert event["bridged_ids"] == (7,)
    assert event["kind"] == COLLISION and event["ids"] == ()
    assert "ttc" not in event


@pytest.mark.parametrize(
    "case", ["both_hidden", "missing", "reacquired", "camera_motion", "too_brief"]
)
def test_unreliable_contact_abstains(case):
    d, rows = sample([1.8, 1.6, 1.4, 1.2, 1.0], (4, 7) if case == "both_hidden" else ())
    if case == "missing":
        d["image_tracks"].pop()
    if case == "reacquired":
        d["image_tracks"][0]["reacquired"] = True
    if case == "camera_motion":
        d["camera_shift"] = 0.5
    if case == "too_brief":
        d, rows = sample([1.2, 1.0])
    assert not verify(d, [], rows, True, {(4, 7): (0.3, 2.0, (0.5, 0.35))}, 0.4)


def test_near_tie_is_not_resolved_by_iteration_order():
    d, rows = sample([1.8, 1.6, 1.4, 1.2, 1.0])
    other = frame(1.0, ids=(4, 8))
    tracks = d["image_tracks"] + other["image_tracks"][1:]
    rows.append((other["image_pairs"][0], rows[0][1], 1.8))
    for order in [rows, rows[::-1]]:
        assert not list(candidates(order, tracks, True))


def test_tracks_before_first_proposal_and_one_way_assignment():
    model = Interactions()
    for i, gap in enumerate([1.8, 1.6, 1.4]):
        d = frame(gap)
        d["image_pairs"] = []
        model.step(i * 0.1, d)
    d = frame(1.2)
    ((p, x),) = model.step(0.3, d)
    assert x[0] == 3
    a = {"kind": COLLISION, "source": "localized_motion", "point": (0.49, 0.35), "evidence": 1.5}
    (e,) = verify(d, [a], [(p, x, 1.9)], False, {}, 0.0)
    assert e["point"] == a["point"] and e["image_ids"] == (4, 7)
    assert model.step(0.1, d)[0][1][0] == 0


def test_projected_tracks_do_not_count_as_new_observations():
    m = Interactions()
    for i in range(4):
        m.step(i * 0.1, frame(2.0 - i * 0.2, (4,)))
    assert m.step(0.4, frame(1.2))[0][1][0] == 0


def test_recent_turn_increases_miss():
    p = frame(1.0)["image_pairs"][0]
    straight = bend([(0, -1.4, 0), (0.1, -1.2, 0)], 0.2, p)
    turning = bend([(0, -1.4, 0.3), (0.1, -1.2, 0.3)], 0.2, p)
    assert straight[-1] < 0.1 and turning[-1] > 1.0


def test_scene_scores_cached_until_cut(monkeypatch):
    import opensight.circulation as module

    guard = Circulation()
    monkeypatch.setattr(module, "descriptor", lambda im: im)
    monkeypatch.setattr(guard.scene, "score", lambda value: value)
    d = frame(1.0)
    a = {"kind": "obstacle"}
    assert guard.step(1.0, 0, d, [a]) == [a] and d["circulating"]
    guard.step(-1.0, 0.1, d, [])
    assert d["circulating"]
    guard.step(-1.0, 0.2, d, [], reset=True)
    assert not d["circulating"]


@pytest.mark.parametrize(
    "flags",
    [
        ["--v12", "--v11"],
        ["--roundabout", "--dashcam"],
        ["--roundabout", "--v12"],
        ["--roundabout", "--policy", "review"],
    ],
)
def test_compatibility_fails_before_camera(flags, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "missing.mp4", *flags])
    assert "Select --v12" in capsys.readouterr().err


def test_confirmation_expires_and_does_not_cross_id_changes():
    d, rows = sample([1.8, 1.6, 1.4, 1.2, 1.0])
    seen = {}
    assert not verify(d, [], rows, True, seen, 0)
    assert not verify(d, [], rows, True, seen, 0.3)
    other = frame(1.0, ids=(4, 8))
    assert not verify(other, [], [(other["image_pairs"][0], rows[0][1], 2.0)], True, seen, 0.4)
    assert verify(d, [], rows, True, seen, 0.5)
    d["camera_shift"] = 0.4
    assert not verify(d, [], rows, True, seen, 0.6) and not seen


def test_two_boxes_on_clear_miss_do_not_back_anonymous_alarm():
    d, rows = sample([1.8, 1.6, 1.4, 1.2, 1.0])
    p = rows[0][0]
    p["geometry"].update(crossing=False, miss_widths=1.6)
    a = {"kind": COLLISION, "source": "localized_motion", "point": (0.49, 0.35), "evidence": 1.5}
    assert not verify(d, [a], rows, False, {}, 0.0)
    d["image_tracks"].append({"id": 8})
    assert verify(d, [a], rows, False, {}, 0.0) == [a]
