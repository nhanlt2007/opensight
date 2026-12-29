"""Regression tests for joint pair attribution and view stability."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from opensight.alerts import COLLISION
from opensight.encounter import Encounter, Scene, camera_shift, choose_pair, describe, resolve


def pair(ids=(1, 2), at=(0.42, 0.5), score=2.0, **geometry):
    fields = {
        "crossing": True,
        "miss_widths": 0.1,
        "alignment": 0.98,
        "closing": 3.5,
        "size_ratio": 0.8,
        "persistence": 0.35,
        "drift": 0.02,
        "residual": 0.1,
        "approach_s": 0.4,
    }
    fields.update(geometry)
    return {
        "image_ids": ids,
        "point": at,
        "ids": (),
        "evidence": score,
        "geometry": fields,
        "confirmed": False,
    }


def sample(at=(0.40, 0.5), support=2.0, prior=True):
    return {
        "point": at,
        "support": support,
        "counterflow": 1.5,
        "prior": prior,
        "background_penalty": 0.0,
    }


@pytest.mark.parametrize(
    "geometry",
    [
        {"closing": 0.001},
        {"alignment": 0.1},
        {"crossing": False},
        {"miss_widths": 1.0},
        {"size_ratio": 0.03},
        {"residual": 1.0},
        {"persistence": 0, "closing": 1.0},
    ],
)
def test_queue_parallel_pass_or_unstable_geometry_is_rejected(geometry):
    row = pair(**geometry)
    assert choose_pair([row], row["point"]) is None
    assert not resolve([], {"camera_shift": 0, "image_pairs": [row]}, [], 1.5)


def test_confirmed_contact_uses_two_current_ids_and_blends_points():
    good = pair()
    wrong = pair((3, 4), at=(0.8, 0.8), score=5.0)
    other = {"kind": "obstacle", "ids": (45,)}
    items = resolve([other], {"image_pairs": [wrong, good]}, [sample()], 1.5)
    assert len(items) == 2 and items[1] == other
    alarm = items[0]
    assert alarm["kind"] == COLLISION and alarm["image_ids"] == (1, 2)
    assert alarm["point"] == pytest.approx((0.412, 0.5))
    assert alarm["ids"] == () and "ttc" not in alarm and not good["confirmed"]
    json.dumps(items, allow_nan=False)


def test_ambiguous_candidates_keep_identity_unknown():
    a = pair()
    b = pair((2, 3), score=1.95)
    assert choose_pair([a, b], a["point"]) is None
    assert choose_pair([pair((1, 1))], a["point"]) is None
    (event,) = resolve([], {"camera_shift": 0, "image_pairs": [a, b]}, [sample()], 1.5)
    assert event["source"] == "localized_motion" and "image_ids" not in event
    assert event["ids"] == ()


def test_same_vehicle_cannot_be_assigned_to_two_alerts():
    rows = [pair(), pair((3, 2), at=(0.72, 0.5))]
    (event,) = resolve(
        [], {"image_pairs": rows, "camera_shift": 0}, [sample(), sample((0.73, 0.5), 3.0)], 1.5
    )
    assert event["image_ids"] == (3, 2)


def test_fast_contact_requires_persistent_geometry_and_stable_view():
    details = {"image_pairs": [pair()], "camera_shift": 0.1}
    (alarm,) = resolve([], details, [], 1.5)
    assert alarm["geometry_only"] and alarm["source"] == "image_pair" and "ttc" not in alarm
    assert not resolve([], dict(details, camera_shift=0.5), [], 1.5)
    assert not resolve([], dict(details, image_pairs=[pair(drift=0.15)]), [], 1.5)
    assert not resolve([], details, [], 2.4)


def test_weak_motion_and_single_frame_spike_do_not_trigger():
    assert not resolve([], {"image_pairs": []}, [sample(support=0.5)], 1.5)
    assert not resolve([], {"image_pairs": []}, [sample(prior=False)], 1.5)


def test_feature_mapping_preserves_time_and_projected_distance():
    feature = list(range(36))
    g = describe(feature)
    assert g["persistence"] == 30 and g["drift"] == 31 and g["approach_s"] == 7
    assert g["closing"] == 4 and g["miss_widths"] == 6


def test_camera_shift_handles_no_features_and_coherent_translation():
    pytest.importorskip("cv2")
    a = np.zeros((144, 256), np.uint8)
    assert camera_shift(a, a) == 0
    for i in range(8, 140, 16):
        for j in range(8, 248, 16):
            a[i : i + 5, j : j + 5] = 255
    assert camera_shift(a, a) == 0
    assert camera_shift(a, np.roll(a, 2, axis=1)) > 0.9


def test_scene_cut_and_time_reset():
    pytest.importorskip("cv2")
    scene = Scene()
    a = np.zeros((144, 256), np.uint8)
    assert scene.step(a, 0) == [0.0] * 10
    assert scene.step(a + 10, 0.1)[0] == 10
    assert scene.step(a + 200, 0.2) == [0.0] * 10
    assert scene.step(a + 195, 0.05) == [0.0] * 10


def test_causal_history_never_uses_peaks_from_the_same_frame():
    pytest.importorskip("cv2")
    obs = Encounter()
    peak = {"point": (0.3, 0.4), "logit": 1.0, "score": 1.2}
    net = SimpleNamespace(
        history=SimpleNamespace(prev=np.zeros((144, 256), np.uint8)),
        zoom=SimpleNamespace(history=[np.zeros((3, 144, 256), np.float32)] * 8),
    )
    first = obs.measure(0, [peak, peak], net)[2]
    assert all(not p["prior"] for p in first)
    assert obs.measure(0.1, [peak], net)[2][0]["prior"]
    assert not obs.measure(0.6, [peak], net)[2][0]["prior"]
    net.zoom.history = []
    assert not obs.measure(0.7, [peak], net)[2] and not obs.memory


def test_guard_v09_incompatible_flags(capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    for option in ("--dashcam", "--legacy-pairs", "--no-social", "--context", "--no-participants"):
        with pytest.raises(SystemExit):
            main(["guard", "--source", "input.mp4", "--v09", option])
        assert "--v09 requires" in capsys.readouterr().err


def test_view_changes_support_continuously_and_keeps_unstable_camera_conservative():
    from opensight.viewpoint import adjustment

    assert adjustment(0.2, 0.1) < 0
    assert adjustment(0.2, 0.3) == 0
    assert adjustment(0.9, 0.2) > 0
    assert adjustment(0.64, 0.1) == 0
    assert adjustment(0.95, 0.0) <= 4.8


def test_viewpoint_uses_only_frames_available_and_resets_at_a_cut():
    pytest.importorskip("cv2")
    from opensight.viewpoint import Viewpoint, layout

    view = Viewpoint()
    black = np.zeros((144, 256, 3), np.uint8)
    bright = black + 195
    assert layout(bright).shape == (240,)
    score = view.update(black, 0)
    assert 0 <= score <= 1 and view.update(bright, 0.1) == score
    after = view.update(bright, 0.15, reset=True)
    assert after == Viewpoint().update(bright, 0)
    assert view.update(black, 0.01) == score


def test_scene_score_can_reject_a_weak_pair_but_preserves_other_alerts():
    from opensight.viewpoint import adjustment

    details = {"image_pairs": [pair()], "camera_shift": 0.1}
    obstacle = {"kind": "obstacle", "ids": [7]}
    assert len(resolve([obstacle], details, [sample()], 1.5 + adjustment(0.35, 0.1))) == 2
    assert resolve([obstacle], details, [sample()], 1.5 + adjustment(0.95, 0.1)) == [obstacle]
