"""Verify archived paired trials and recompute counts without the models or videos."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .advance_report import indexed
from .pair_report import match, rows

ROOT = Path(__file__).parent
HERE = ROOT / "paths"


def check_split():
    history = [
        row
        for n in range(6, 26)
        for file in (ROOT / f"v{n:02}").rglob("*.csv")
        for row in rows(file)
        if row.get("sha256")
    ]
    known = {r["sha256"] for r in history}
    paths = {r["path"] for r in history if "path" in r}
    training = {r["clip"] for r in rows(ROOT / "v08/train.csv")}
    for group in ("highway", "controls", "tad", "accident"):
        items = indexed(HERE / (group + ".csv"))
        digests = {r["sha256"] for r in items.values()}
        assert len(digests) == len(items) and all(len(k) == 64 for k in digests)
        if group == "highway":
            assert digests <= known
        elif group == "accident":
            # Older training ledgers store basenames without extensions or hashes.
            assert all(Path(n).stem in training for n in items)
        else:
            assert not digests & known
            known.update(digests)
        if group == "tad":
            assert all(r["path"] not in paths for r in items.values())
    old = [
        r
        for path in [*(ROOT / f"v{v}/carmel.csv" for v in range(17, 25)), ROOT / "v21/events.csv"]
        for r in rows(path)
    ]
    new = rows(HERE / "controls.csv")
    assert sorted(Counter(r["camera"] for r in new).values()) == [24] * 3
    for item in new:
        assert item["label"] == "0"
        assert all(
            abs(int(item["anchor_ms"]) - int(r["anchor_ms"])) >= 90000
            for r in old + new
            if r["camera"] == item["camera"] and r is not item
        )


def events(row, key):
    result = json.loads(row[key])
    last = -1
    for t, score, ids, hidden in result:
        assert t >= 0 and t > last and math.isfinite(t) and math.isfinite(score)
        assert len(ids) == len(set(ids)) == 2 and len(hidden) <= 1 and set(hidden) <= set(ids)
        last = t
    return result


def evaluate(group, count):
    plan = {"holdout": "v14/holdout.csv", "carmel": "v24/carmel.csv"}.get(
        group, f"paths/{group}.csv"
    )
    items = indexed(ROOT / plan)
    batch = indexed(HERE / (group + "_results.csv"))
    assert len(batch) == count and batch.keys() == items.keys()
    marks = indexed(ROOT / "v14/anchors.csv")
    previous = indexed(ROOT / "v25/holdout_v25.csv")
    previous_ota = indexed(ROOT / "v25/carmel_results.csv")
    speed = indexed(HERE / "speed.csv")
    if group == "holdout":
        assert batch.keys() == speed.keys() == previous.keys()
    totals = defaultdict(Counter)
    for name, item in items.items():
        r = batch[name]
        frames = int(r["frames"])
        before, after = events(r, "before"), events(r, "after")
        if group == "holdout":
            assert before == json.loads(previous[name]["alarms"]), name
            assert r["frames"] == previous[name]["frames"] == speed[name]["frames"]
            assert len(after) == int(speed[name]["alarms"])
        elif "shard" in item:
            assert frames == 200 and item["label"] == "0"
            if group == "carmel":
                assert [
                    [round(t * 1000), ids, hidden] for t, _, ids, hidden in before
                ] == json.loads(previous_ota[name]["alerts"])
        else:
            assert abs(frames - int(item["frames"])) <= 2
        for mode, reports in (("before", before), ("after", after)):
            c = Counter(n=1, frames=frames, flags=int(bool(reports)), reports=len(reports))
            if "start" in item:
                start = float(item["start"])
                early = [e for e in reports if 0 < start - e[0] <= 1.5]
                c.update(early=int(bool(early)), lead1=int(any(start - e[0] >= 1 for e in early)))
                if group == "holdout":
                    if mode == "after":
                        assert c["early"] == int(speed[name]["early"])
                    if marks[name]["ax"]:
                        boxes = {int(k): v for k, v in json.loads(previous[name]["boxes"]).items()}
                        ranked = sorted(early, key=lambda e: -e[1])
                        hits = [match(boxes, e[2], marks[name]) for e in ranked]
                        c.update(
                            marked=1,
                            issued=int(bool(hits)),
                            correct=int(bool(hits) and hits[0]),
                            any_correct=int(any(hits)),
                        )
            totals["all", mode].update(c)
            if label := item.get("camera") or item.get("type"):
                totals[label, mode].update(c)
    for k, c in totals.items():
        print(group, *k, dict(c))
    if group == "holdout":
        assert totals["all", "before"]["marked"] == 19
        ns = sum(int(r["elapsed_ns"]) for r in speed.values())
        fast = late = 0
        for r in speed.values():
            fps = int(r["frames"]) * 1e9 / int(r["elapsed_ns"])
            assert fps == float(r["fps"])
            fast += fps > 60
            late += int(r["late"])
        print(
            "pooled FPS",
            totals["all", "after"]["frames"] * 1e9 / ns,
            "elapsed ns",
            ns,
            "fast",
            fast,
            "late",
            late,
        )


if __name__ == "__main__":
    check_split()
    for g, n in [
        ("carmel", 90),
        ("highway", 9),
        ("controls", 72),
        ("accident", 20),
        ("tad", 12),
        ("holdout", 51),
    ]:
        evaluate(g, n)
