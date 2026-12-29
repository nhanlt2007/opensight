import pytest
from opensight.temporal import Temporal, follow_through


def scene(x, shift=0.0):
    def vehicle(k, u):
        return {"id": k, "box": (u - 0.05, 0.4, u + 0.05, 0.48)}

    return {
        "image_tracks": [vehicle(7, x), vehicle(11, 0.65)],
        "camera_shift": shift,
        "circulating": False,
        "circulation_margin": -1.0,
        "image_pairs": [],
        "approaches": [],
        "background_activity": 0.0,
    }


def test_longitudinal_closure_and_single_hidden_track(monkeypatch):
    monkeypatch.setattr("opensight.temporal.rank", lambda model, x: 1.0)
    policy = Temporal()
    for i in range(8):
        alarms = policy.step(i / 10, scene(0.35 + i * 0.026), [], 1.5)
    (a,) = alarms
    assert a["temporal"] and a["longitudinal"] and set(a["image_ids"]) == {7, 11}
    assert not a["ids"]
    projected = scene(0.558)
    projected["image_tracks"][0]["bridged"] = True
    (alarm,) = policy.step(0.8, projected, [], 1.5)
    assert alarm["bridged_ids"] == (7,) and not policy.previous
    assert not policy.step(0.9, scene(0.58, 0.4), [], 1.5)
    assert not policy.paths.frames and not policy.previous


def test_no_old_evidence_after_seek(monkeypatch):
    monkeypatch.setattr("opensight.temporal.rank", lambda model, x: 2.0)
    m = Temporal()
    for i in range(8):
        m.step(i / 10, scene(0.35 + i * 0.026), [], 1.5)
    assert m.previous
    assert not m.step(0.2, scene(0.53), [], 1.5) and not m.previous


@pytest.mark.parametrize(
    "key,value", [(3, 0.6), (21, 1), (4, 0.5), (47, 0.1), (20, 0.8), (53, 0.2), (24, 0.3)]
)
def test_reject_wrong_lane_or_unconfirmed_braking(key, value):
    x = [0.0] * 55
    x[:6] = [1.0, 1.5, 0.6, 0.2, 0.94, 0.55]
    x[11], x[21], x[22], x[47], x[49], x[53], x[54] = 0.6, 3, 0.4, 0.5, 0.7, 1.0, 4
    assert follow_through(x)
    x[key] = value
    assert not follow_through(x)


def test_queue_is_rejected_even_with_strong_repeated_margin(monkeypatch):
    monkeypatch.setattr("opensight.temporal.rank", lambda model, x: 5.0)
    m = Temporal()
    d = scene(0.5)
    d.update(circulating=True, circulation_margin=1.0)
    p = {"image_ids": (1, 2), "bridged_ids": (), "point": (0.5, 0.5)}
    x = [0.0] * 55
    x[:6] = [1.0, 0.25, 0.6, 0.15, 0.98, 0.6]
    x[21:23] = [4, 0.1]
    for i in range(5):
        assert m.candidates(i / 10, d, [(p, x)], 0) == (None, [])


@pytest.mark.parametrize("flag", ["--recovery", "--v12", "--dashcam", "--no-social"])
def test_flag_conflicts(flag, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "missing", "--temporal", flag])
    assert "--temporal" in capsys.readouterr().err


def test_confirm_pair_counts_distinct_reports_and_preserves_other_alerts():
    from opensight.alerts import COLLISION
    from opensight.confirmation import PairConfirmation

    gate = PairConfirmation()
    a = {"kind": COLLISION, "image_ids": (1, 2)}
    b = {"kind": COLLISION, "image_ids": (2, 1), "bridged_ids": (1,)}
    warning = {"kind": "wrong_way"}
    assert gate.filter(0.0, [a, a, a, warning]) == [warning]
    assert not gate.filter(0.08, [b])
    assert not gate.filter(0.16, [b])
    (result,) = gate.filter(0.2, [a])
    assert result["confirmation_samples"] == 4 and result["confirmation_span_s"] == 0.2
    assert not gate.filter(0.3, [a], 1)


def test_confirmation_expires_at_cut_and_rejects_mixed_or_anonymous_ids():
    from opensight.alerts import COLLISION
    from opensight.confirmation import PairConfirmation

    gate = PairConfirmation()
    a = {"kind": COLLISION, "image_ids": (7, 9)}
    other = {"kind": COLLISION, "image_ids": (9, 10)}
    anonymous = {"kind": COLLISION}
    for t, alerts in [(0, [a]), (0.1, [a]), (0.2, [other, anonymous]), (0.5, [a]), (0.1, [a])]:
        assert not gate.filter(t, alerts)
    row = {"time_s": 1.0, "generation": 0, "alerts": [a]}
    gate.apply(row)
    assert row["confirm_pair"] and row["alerts"] == []


def test_review_candidate_keeps_follower_order_and_expires():
    from opensight.closing import ClosingPair

    policy = ClosingPair()
    for i in range(5):
        pair = policy.step(i / 10, scene(0.35 + 0.035 * i)["image_tracks"])
    assert pair["follower"] == 7 and pair["leader"] == 11
    assert not policy.step(1.2, scene(0.55)["image_tracks"])


def test_no_review_candidate_for_queue_or_two_hidden_tracks():
    from opensight.closing import ClosingPair

    policy = ClosingPair()
    for i in range(9):
        assert policy.step(i / 10, scene(0.52)["image_tracks"]) is None
    tracks = scene(0.59)["image_tracks"]
    for t in tracks:
        t["bridged"] = True
    assert policy.step(0.9, tracks) is None


def test_notification_ledger_matches_live_filter():
    import json

    from opensight.alerts import COLLISION
    from opensight.confirmation import PairConfirmation

    from benchmarks.real.temporal_report import ROOT, confirmed, rows

    for sample in rows(ROOT / "confirmation.csv"):
        events = json.loads(sample["events"])
        live = PairConfirmation()
        accepted = []
        offline = {}
        for k in range(125):
            alerts = []
            for frame, g, ids, bridges in events:
                if k != frame:
                    continue
                offline.setdefault(g, []).append([k / 25, 0, ids, bridges])
                alerts.append({"kind": COLLISION, "image_ids": ids, "bridged_ids": bridges})
                generation = g
            if alerts:
                accepted.extend(
                    [k / 25, a["image_ids"]] for a in live.filter(k / 25, alerts, generation)
                )
            else:
                live.filter(k / 25, [], live.generation)
        expected = [[t, ids] for segment in offline.values() for t, _, ids, _ in confirmed(segment)]
        assert accepted == expected


@pytest.mark.parametrize("prefetch", [False, True])
def test_reader_order_timestamps_and_bounded_shutdown(prefetch):
    pytest.importorskip("cv2")
    import numpy as np
    from opensight.reader import FileReader

    class Clip:
        n = 0

        def read(self):
            self.n += 1
            if self.n > 7:
                return False, None
            return True, np.full((20, 40, 3), self.n, dtype=np.uint8)

        def get(self, prop):
            return self.n * 40

    cap = Clip()
    reader = FileReader(cap, width=20, prefetch=prefetch)
    try:
        for i in range(1, 8):
            t, im = reader.read()
            assert im.shape == (10, 20, 3) and im[0, 0, 0] == i and t == pytest.approx(i * 0.04)
        assert reader.read() == reader.read() == (None, None) and cap.n == 8
    finally:
        reader.close()
    assert reader.read() == (None, None)
    cap = Clip()
    reader = FileReader(cap, prefetch=prefetch)
    reader.read()
    reader.close()
    assert cap.n <= 2


def test_fast_rejects_live_input_before_connecting(capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "0", "--fast"])
    assert "--fast requires a local video file" in capsys.readouterr().err
