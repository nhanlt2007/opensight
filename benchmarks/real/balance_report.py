"""Verify versioned paired results without a detector or network."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .advance_report import indexed, interval
from .foresight_report import episodes
from .pair_report import match, rows
from .path_report import events

ROOT = Path(__file__).parent
HERE = ROOT / "v27"
PLANS = {
    "holdout": "v14/holdout.csv",
    "carmel": "v24/carmel.csv",
    "controls": "paths/controls.csv",
    "fresh": "screen/fresh.csv",
    "transfer": "v27/transfer.csv",
    "cuts": "v27/cuts.csv",
    "near": "v27/near.csv",
    "audit": "v27/audit.csv",
    "repeat": "v27/repeat.csv",
}


def sources():
    old = [r for p in ROOT.rglob("*.csv") if HERE not in p.parents for r in rows(p)]
    known = {r["sha256"] for r in old if r.get("sha256")}
    previous = [r for r in old if r.get("camera") and r.get("anchor_ms")]
    new = rows(HERE / "transfer.csv")
    assert sorted(Counter(r["camera"] for r in new).values()) == [30] * 3
    audit = rows(HERE / "audit.csv")
    assert Counter(r["camera"] for r in audit) == Counter(r["camera"] for r in new)
    repeat = rows(HERE / "repeat.csv")
    assert Counter(r["camera"] for r in repeat) == Counter(r["camera"] for r in new)
    near = rows(HERE / "near.csv")
    assert all(
        r["label"] == "17"
        and float(r["start"]) == (int(r["anchor_ms"]) - int(r["begin_ms"])) / 1000
        for r in near
    )
    for r in new + rows(HERE / "cuts.csv") + near + audit + repeat:
        h = r["sha256"]
        assert len(h) == 64 and int(h, 16) > 0 and h not in known
        known.add(h)
        gap = 90000 if r["label"] == "0" else 20000
        assert int(r["last"]) - int(r["first"]) == 199
        assert all(
            abs(int(r["anchor_ms"]) - int(q["anchor_ms"])) >= gap
            for q in previous
            if q["camera"] == r["camera"]
        )
        previous.append(r)
    assert all(r["label"] == "0" for r in new + audit + repeat)
    (cut,) = rows(HERE / "cuts.csv")
    assert (
        cut["label"] == "18"
        and float(cut["start"]) == (int(cut["anchor_ms"]) - int(cut["begin_ms"])) / 1000
    )


def evaluate(group, n):
    plan = indexed(ROOT / PLANS[group])
    batch = indexed(HERE / (group + "_results.csv"))
    assert len(batch) == n and batch.keys() == plan.keys()
    prior = (
        indexed(ROOT / "screen" / (group + "_results.csv"))
        if group not in ("cuts", "transfer", "near", "audit", "repeat")
        else {}
    )
    totals = defaultdict(Counter)
    if group == "holdout":
        marks = indexed(ROOT / "v14/anchors.csv")
        boxes = indexed(ROOT / "v25/holdout_v25.csv")
    timing_rows = indexed(HERE / "speed.csv") if group == "holdout" else {}
    for name, r in batch.items():
        item = plan[name]
        if prior:
            assert (
                events(r, "before") == events(prior[name], "after")
                and r["frames"] == prior[name]["frames"]
            ), name
        if "camera" in item:
            assert int(r["frames"]) == 200
        sources = events(r, "before") + events(r, "candidates")
        assert all(a in sources for a in events(r, "after")), name
        modes = ["before", "after", "candidates"]
        if group in ("holdout", "repeat"):
            modes.append("repeated")
        for mode in modes:
            if mode == "repeated":
                seq = events(timing_rows.get(name, r), mode)
                assert all(a in events(r, "after") for a in seq), name
                for a in seq:
                    assert not a[3] and any(
                        not b[3] and set(a[2]) == set(b[2]) and 0.03998 <= a[0] - b[0] <= 0.60002
                        for b in sources
                    ), name
            else:
                seq = events(r, mode)
            c = Counter(n=1, frames=int(r["frames"]), reports=len(seq), flags=int(bool(seq)))
            if "start" in item:
                onset = float(item["start"])
                early = [e for e in seq if 0 < onset - e[0] <= 1.5]
                c.update(early=int(bool(early)), lead1=int(any(onset - e[0] >= 1 for e in early)))
                if group == "holdout" and marks[name]["ax"]:
                    regions = {int(k): v for k, v in json.loads(boxes[name]["boxes"]).items()}
                    hits = [
                        match(regions, e[2], marks[name])
                        for e in sorted(early, key=lambda a: -a[1])
                    ]
                    c.update(
                        marked=1,
                        issued=int(bool(hits)),
                        correct=int(bool(hits) and hits[0]),
                        any_correct=int(any(hits)),
                    )
            totals["all", mode].update(c)
            if "camera" in item:
                totals[item["camera"], mode].update(c)
    for k, v in totals.items():
        print(group, *k, dict(v))
    return totals


def breakdown():
    plan = indexed(ROOT / PLANS["holdout"])
    groups = indexed(ROOT / "v14/strata.csv")
    totals = defaultdict(Counter)
    for r in rows(HERE / "holdout_results.csv"):
        name = r["name"]
        onset = float(plan[name]["start"])
        hits = {
            mode: any(0 < onset - t <= 1.5 for t, *_ in events(r, mode))
            for mode in ("before", "after", "candidates")
        }
        c = Counter(
            n=1,
            gained=int(hits["after"] and not hits["before"]),
            lost=int(hits["before"] and not hits["after"]),
        )
        c.update(hits)
        for group in ("all", groups[name]["description_group"]):
            totals[group].update(c)
    for group, c in totals.items():
        print("Roundabout", group, dict(c))


def tracking():
    totals = defaultdict(Counter)
    for file, first, count in (("tracking", 1551, 10), ("later", 2001, 1)):
        data = rows(HERE / (file + ".csv"))
        assert len(data) == count * 2 and len({r["name"] for r in data}) == count
        for a, b in zip(data[::2], data[1::2], strict=True):
            assert (a["policy"], b["policy"]) == ("screen", "balance")
            assert all(a[k] == b[k] for k in ("name", "first", "sha256", "truth", "pairs"))
            assert int(a["first"]) == first and len(a["sha256"]) == 64
            assert [q[:3] for q in json.loads(a["episodes"])] == [
                q[:3] for q in json.loads(b["episodes"])
            ]
            for r in (a, b):
                c = episodes(json.loads(r["episodes"]))
                c.update(
                    {
                        k: int(r[k])
                        for k in ("truth", "matched", "pairs", "both", "stable", "switches")
                    }
                )
                assert (
                    0 <= c["stable"] <= c["both"] <= c["pairs"] and 0 <= c["matched"] <= c["truth"]
                )
                totals[r["policy"]].update(c)
    for k, v in totals.items():
        print("UA-DETRAC", k, dict(v))


def timing(mode):
    path = HERE if mode == "after" else ROOT / "screen"
    speed = indexed(path / "speed.csv")
    plan = indexed(ROOT / PLANS["holdout"])
    batch = indexed(HERE / "holdout_results.csv")
    assert speed.keys() == plan.keys()
    frames = elapsed = fast = late = 0
    for name, s in speed.items():
        seq = events(batch[name], mode)
        onset = float(plan[name]["start"])
        assert s["frames"] == batch[name]["frames"] and int(s["alarms"]) == len(seq)
        assert int(s["early"]) == int(any(0 < onset - e[0] <= 1.5 for e in seq))
        assert float(s["fps"]) == int(s["frames"]) * 1e9 / int(s["elapsed_ns"])
        frames += int(s["frames"])
        elapsed += int(s["elapsed_ns"])
        fast += float(s["fps"]) > 60
        late += int(s["late"])
    print("CPU", mode, frames * 1e9 / elapsed, frames, elapsed, fast, late)
    return fast / len(speed)


if __name__ == "__main__":
    sources()
    tracking()
    breakdown()
    results = {
        g: evaluate(g, n) for g, n in zip(PLANS, (51, 90, 72, 60, 90, 1, 7, 90, 90), strict=True)
    }
    for mode in ("before", "after", "repeated"):
        c = results["holdout"]["all", mode]
        q = results["repeat"]["all", mode]
        rate = q["flags"] / q["n"]
        print("Audit Wilson interval", mode, interval(q["flags"], q["n"]))
        score = (
            4 * c["early"] / c["n"]
            + 3 * max(0, 1 - rate / 0.20)
            + 2 * c["correct"] / c["marked"]
            + timing("after" if mode == "repeated" else mode)
        )
        print("Diagnostic score", mode, score)
