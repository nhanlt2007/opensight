"""Offline audit of paired screening results, using the standard library."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .advance_report import indexed
from .pair_report import match, rows
from .path_report import events

ROOT = Path(__file__).parent
HERE = ROOT / "screen"
PLANS = {
    "holdout": "v14/holdout.csv",
    "carmel": "v24/carmel.csv",
    "controls": "paths/controls.csv",
    "tad": "v26/tad.csv",
    "cold": "screen/cold.csv",
    "fresh": "screen/fresh.csv",
    "street": "screen/street.csv",
}


def sources():
    old = [r for p in ROOT.rglob("*.csv") if HERE not in p.parents for r in rows(p)]
    seen = {r["sha256"] for r in old if r.get("sha256")}
    previous = [r for r in old if r.get("anchor_ms") and r.get("camera")]
    stems = {
        Path(value).stem
        for r in old
        for key, value in r.items()
        if value and key in ("name", "clip", "path", "video", "file")
    }
    prefixes = {s[:11] for s in stems}
    for g in ("cold", "fresh", "street"):
        for name, r in indexed(ROOT / PLANS[g]).items():
            h = r["sha256"]
            assert len(h) == 64 and int(h, 16) > 0 and h not in seen
            seen.add(h)
            if g == "cold":
                assert Path(name).stem not in stems
                assert int(r["known_prefix"]) == int(name[:11] in prefixes)
                assert 0 < float(r["start"]) < 1.5
            elif g == "fresh":
                assert r["label"] == "0" and int(r["last"]) - int(r["first"]) == 199
                assert all(
                    abs(int(r["anchor_ms"]) - int(q["anchor_ms"])) >= 90000
                    for q in previous
                    if q["camera"] == r["camera"]
                )
                previous.append(r)
            else:
                assert name.startswith("Train") and int(r["frames"]) == 75
    assert sorted(Counter(r["camera"] for r in rows(ROOT / PLANS["fresh"])).values()) == [20] * 3


def evaluate(group, n, timing=True):
    plan = indexed(ROOT / PLANS[group])
    batch = indexed(HERE / (group + "_results.csv"))
    assert batch.keys() == plan.keys() and len(plan) == n
    prior = (
        indexed(ROOT / "v26" / (group + "_results.csv"))
        if group in ("holdout", "tad", "controls", "carmel")
        else {}
    )
    if group == "holdout":
        marks = indexed(ROOT / "v14/anchors.csv")
        old = indexed(ROOT / "v25/holdout_v25.csv")
        if timing:
            speed = indexed(HERE / "speed.csv")
            assert speed.keys() == plan.keys()
    totals = defaultdict(Counter)
    basis = Counter()
    for name, item in plan.items():
        row = batch[name]
        frames = int(row["frames"])
        before, after = events(row, "before"), events(row, "after")
        reasons = json.loads(row["reasons"])
        assert len(reasons) == len(after)
        assert set(reasons) <= {"verified", "path", "turn", "road", "transverse"}
        for reason, report in zip(reasons, after):
            assert not report[3] or reason == "road"
        basis.update(reasons)
        if prior:
            assert (
                before == events(prior[name], "after") and row["frames"] == prior[name]["frames"]
            ), name
        if "camera" in item:
            assert frames == 200
        elif "frames" in item:
            assert abs(frames - int(item["frames"])) <= (2 if group == "cold" else 0), name
        for mode, seq in (("before", before), ("after", after)):
            c = Counter(n=1, frames=frames, flags=int(bool(seq)), reports=len(seq))
            if "start" in item:
                onset = float(item["start"])
                early = [e for e in seq if 0 < onset - e[0] <= 1.5]
                c.update(early=int(bool(early)), lead1=int(any(onset - e[0] >= 1 for e in early)))
                if group == "cold":
                    x, y, u, v = (float(item[k]) for k in ("x1", "y1", "x2", "y2"))
                    assert 0 <= x < u <= 1 and 0 <= y < v <= 1
                    points = json.loads(row["points"])[int(mode == "after")]
                    assert len(points) == len(seq)
                    localized = any(
                        0 < onset - a[0] <= 1.5 and x <= px <= u and y <= py <= v
                        for (px, py), a in zip(points, seq)
                    )
                    c.update(localized=int(localized))
                if group == "holdout":
                    if timing and mode == "after":
                        s = speed[name]
                        assert (
                            int(s["early"]) == c["early"]
                            and int(s["alarms"]) == len(seq)
                            and int(s["frames"]) == frames
                        ), name
                    if marks[name]["ax"]:
                        boxes = {int(k): v for k, v in json.loads(old[name]["boxes"]).items()}
                        hits = [
                            match(boxes, a[2], marks[name])
                            for a in sorted(early, key=lambda q: -q[1])
                        ]
                        c.update(
                            marked=1,
                            issued=int(bool(hits)),
                            correct=int(bool(hits) and hits[0]),
                            any_correct=int(any(hits)),
                        )
            totals["all", mode].update(c)
            if label := item.get("camera") or item.get("type"):
                totals[label, mode].update(c)
    for k, v in totals.items():
        print(group, *k, dict(v))
    print(group, "basis", dict(basis))
    if group == "holdout" and timing:
        elapsed = count = fast = late = 0
        for r in speed.values():
            fps = int(r["frames"]) * 1e9 / int(r["elapsed_ns"])
            assert fps == float(r["fps"])
            fast += fps > 60
            elapsed += int(r["elapsed_ns"])
            count += int(r["frames"])
            late += int(r["late"])
        print(
            "FPS", count * 1e9 / elapsed, "frames", count, "ns", elapsed, "fast", fast, "late", late
        )
    return totals


if __name__ == "__main__":
    sources()
    for group, n in zip(PLANS, (51, 90, 72, 17, 25, 60, 30), strict=True):
        evaluate(group, n)
