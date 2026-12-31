"""Persistent pair scoring, ownership, reset and guard contract tests."""

import pytest
from opensight._core import Forest
from opensight.persistence import Persistence, rank_pair


def constant(x):
    return Forest(x, [[(0, 0.0, -1, -1, 0.0)]])


@pytest.fixture
def traffic(monkeypatch):
    policy = Persistence()
    policy.model = constant(0.5)
    policy.arc = constant(0.7)
    vector = [0.0] * 55
    vector[:6] = [1.4, 1.2, 0.7, 0.45, 0.6, 0.55]
    vector[21:25] = [3, 0.4, 0.8, 0.05]
    vector[42], vector[53], vector[54] = 0.35, 0.9, 3
    rows = [({"image_ids": (7, 11), "bridged_ids": (), "point": (0.45, 0.5)}, vector)]
    monkeypatch.setattr("opensight.recovery.Paths.step", lambda self, t, d: rows)
    scene = {
        "circulating": True,
        "circulation_margin": 0.9,
        "camera_shift": 0,
        "image_tracks": [],
        "image_pairs": [],
        "approaches": [],
    }
    policy.step(0, scene, [], 1.5)
    vector[0] = 1.15
    return policy, scene, rows


def test_same_pair_can_reverse_order(traffic):
    policy, scene, rows = traffic
    rows[0][0]["image_ids"] = (11, 7)
    (result,) = policy.step(0.1, scene, [], 1.5)
    assert result["repeated"] and result["persistence"] and scene["persistence"]
    assert result["control_margin"] == pytest.approx(0.5)
    assert result["alert_grade"] == "verified"
    assert not {"sustained", "anticipate", "consensus"}.intersection(result)


@pytest.mark.parametrize("k,x", [(1, 0.01), (3, 1.5), (5, 0.05), (9, float("nan")), (36, 0.25)])
def test_poor_evidence(traffic, k, x):
    policy, scene, rows = traffic
    rows[0][1][k] = x
    assert not policy.step(0.1, scene, [], 1.5)


def test_weak_control_fit_cannot_be_ignored(traffic):
    policy, scene, _ = traffic
    policy.model = constant(-12)
    assert not policy.step(0.1, scene, [], 1.5)


@pytest.mark.parametrize("bridge", [(9,), (11, 7), (11, 11)])
def test_bad_bridge(traffic, bridge):
    policy, scene, rows = traffic
    rows[0][0]["bridged_ids"] = bridge
    assert not policy.step(0.1, scene, [], 1.5)


def test_short_occlusion_cannot_chain(traffic):
    policy, scene, rows = traffic
    rows[0][0]["bridged_ids"] = (11,)
    (first,) = policy.step(0.1, scene, [], 1.5)
    assert first["alert_grade"] == "early" and not policy.previous
    assert not policy.step(0.2, scene, [], 1.5)


@pytest.mark.parametrize(
    "ts,shift,reset", [(0.26, 0, False), (0.1, 0.25, False), (0.1, 0, True), (0, 0, False)]
)
def test_no_identity_transfer_across_gap(traffic, ts, shift, reset):
    policy, scene, rows = traffic
    scene["camera_shift"] = shift
    rows[0][0]["bridged_ids"] = (7,)
    assert not policy.step(ts, scene, [], 1.5, reset)


def test_shared_vehicle_tie(traffic):
    policy, scene, rows = traffic
    pair, v = rows[0]
    rows.append((dict(pair, image_ids=(7, 2)), v))
    policy.step(0.1, scene, [], 1.5)
    v[0] = 0.95
    assert not policy.step(0.2, scene, [], 1.5)
    assert policy.ambiguous


@pytest.mark.parametrize("heading", [-0.99, 0.99])
def test_passing_or_following_needs_history(traffic, heading):
    _, _, rows = traffic
    v = rows[0][1]
    v[4] = heading
    assert rank_pair(v, 10, None, ()) is None


@pytest.mark.parametrize(
    "flag",
    [
        "--sustained",
        "--consensus",
        "--arc",
        "--dashcam",
        "--no-social",
        "--no-participants",
        "--verified-only",
    ],
)
def test_cli_exclusivity(flag):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit) as e:
        main(["guard", "--source", "unused", "--persistence", flag])
    assert e.value.code == 2
