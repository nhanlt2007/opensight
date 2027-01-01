"""Recompute paired v0.26 video, timing and identity results with the standard library."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .advance_report import indexed
from .foresight_report import episodes
from .pair_report import match, rows
from .path_report import events

ROOT = Path(__file__).parent
HERE = ROOT / "v26"
HISTORY = {
    "holdout": "v14/holdout.csv",
    "carmel": "v24/carmel.csv",
    "controls": "paths/controls.csv",
}


def check_sources():
    old = [
        row
        for name in [*(f"v{n:02}" for n in range(6, 26)), "paths"]
        for path in (ROOT / name).rglob("*.csv")
        for row in rows(path)
        if row.get("sha256")
    ]
    seen = {row["sha256"] for row in old}
    paths = {r["path"] for r in old if "path" in r}
    for group, count in (("normal", 6), ("traffic", 10), ("tad", 17)):
        data = indexed(HERE / f"{group}.csv")
        assert len(data) == count
        for row in data.values():
            digest = row["sha256"]
            assert len(digest) == 64 and digest not in seen and int(digest, 16) > 0
            seen.add(digest)
            if group == "tad":
                assert row["path"] not in paths and Path(row["path"]).name == row["name"]


def evaluate(group, count, *, timing=True):
    items = indexed(ROOT / HISTORY.get(group, f"v26/{group}.csv"))
    batch = rows(HERE / f"{group}_results.csv")
    earlier = indexed(ROOT / "paths" / f"{group}_results.csv") if group in HISTORY else {}
    expected = set()
    for name, item in items.items():
        if group == "normal":
            size = round(float(item["fps"]) * 10)
            n = int(item["frames"])
            assert size * 10 <= n
            expected.update((name, round((n - size) * i / 9)) for i in range(10))
        else:
            expected.add((name, 0))
    assert len(batch) == len(expected) == count
    assert {(r["name"], int(r["start_frame"])) for r in batch} == expected
    if group == "holdout":
        marks = indexed(ROOT / "v14/anchors.csv")
        old = indexed(ROOT / "v25/holdout_v25.csv")
        if timing:
            speed = indexed(HERE / "speed.csv")
            assert speed.keys() == items.keys()
    totals = defaultdict(Counter)
    for r in batch:
        name = r["name"]
        item = items[name]
        frames = int(r["frames"])
        if earlier:
            assert events(r, "before") == events(earlier[name], "after"), name
            assert r["frames"] == earlier[name]["frames"]
        elif group == "normal":
            assert frames == round(float(item["fps"]) * 10)
        else:
            assert abs(frames - int(item["frames"])) <= 2
        if "camera" in item:
            assert frames == 200 and item["label"] == "0"
        for mode in ("before", "after"):
            flags = events(r, mode)
            c = Counter(n=1, frames=frames, flags=int(bool(flags)), reports=len(flags))
            if group == "holdout":
                start = float(item["start"])
                early = [a for a in flags if 0 < start - a[0] <= 1.5]
                c.update(early=int(bool(early)), lead1=int(any(start - a[0] >= 1 for a in early)))
                if marks[name]["ax"]:
                    boxes = {int(i): b for i, b in json.loads(old[name]["boxes"]).items()}
                    hits = [
                        match(boxes, a[2], marks[name]) for a in sorted(early, key=lambda a: -a[1])
                    ]
                    c.update(
                        marked=1,
                        issued=int(bool(hits)),
                        correct=int(bool(hits) and hits[0]),
                        any_correct=int(any(hits)),
                    )
                if timing and mode == "after":
                    row = speed[name]
                    assert int(row["frames"]) == frames and int(row["alarms"]) == len(flags), name
                    assert int(row["early"]) == c["early"]
            totals["all", mode].update(c)
            if group == "normal" or "camera" in item:
                totals[item.get("camera", name), mode].update(c)
    for key, c in totals.items():
        print(group, *key, dict(c))
    if group == "holdout" and timing:
        ns = frames = fast = late = 0
        for r in speed.values():
            fps = int(r["frames"]) * 1e9 / int(r["elapsed_ns"])
            assert float(r["fps"]) == fps
            ns += int(r["elapsed_ns"])
            frames += int(r["frames"])
            fast += fps > 60
            late += int(r["late"])
        print(
            "FPS", frames * 1e9 / ns, "elapsed ns", ns, "frames", frames, "fast", fast, "late", late
        )


def tracking():
    data = rows(HERE / "tracking.csv")
    baseline = [r for r in rows(ROOT / "v25/detrac.csv") if r["version"] == "v25"]
    assert len(data) == 16 and len(baseline) == 12
    fields = ("truth", "matched", "pairs", "both", "stable", "switches")
    totals = defaultdict(Counter)
    seen = {}
    for r in [*data, *baseline]:
        name, mode = r["name"], r.get("mode", "before")
        assert mode in ("before", "after") and (name, mode) not in seen
        seen[name, mode] = r
        c = Counter({k: int(r[k]) for k in fields})
        assert 0 <= c["stable"] <= c["both"] <= c["pairs"] and 0 <= c["matched"] <= c["truth"]
        c.update(episodes(json.loads(r["episodes"])))
        if name.startswith("detrac_"):
            group = "UA"
        else:
            assert int(r["frames"]) == {"VNTraffic": 500, "AICC22-Custom": 200}[name]
            c.update(inferred=int(r["inferred"]), inferred_hits=int(r["inferred_hits"]))
            assert 0 <= c["inferred_hits"] <= c["inferred"]
            totals[name, mode].update(c)
            group = "MOT"
        totals[group, mode].update(c)
    for (name, mode), r in seen.items():
        b = seen[name, "before" if mode == "after" else "after"]
        for key in ("sha256", "truth", "pairs"):
            assert r[key] == b[key]
        assert len(r["sha256"]) == 64
        assert [e[:3] for e in json.loads(r["episodes"])] == [
            e[:3] for e in json.loads(b["episodes"])
        ]
    for key, c in totals.items():
        print(*key, dict(c))


if __name__ == "__main__":
    check_sources()
    for g, n in [
        ("holdout", 51),
        ("carmel", 90),
        ("controls", 72),
        ("normal", 60),
        ("traffic", 10),
        ("tad", 17),
    ]:
        evaluate(g, n)
    tracking()
