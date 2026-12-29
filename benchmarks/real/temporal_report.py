"""Audit the 0.15 ledgers using only the Python standard library."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .attribution_report import count
from .encounter_report import check
from .occlusion_report import identity
from .pair_report import match, rows

ROOT = Path(__file__).parent / "v15"
OLD = ROOT.parent / "v14"


def confirmed(events):
    # Independent implementation of the three-distinct-samples notification rule.
    history = defaultdict(dict)
    out = []
    for event in events:
        t, _, ids, bridges = event
        if not ids:
            continue
        assert len(ids) == len(set(ids)) == 2 and len(bridges) <= 1 and set(bridges) <= set(ids)
        series = history[tuple(sorted(ids))]
        if t in series:
            continue
        series[t] = not bridges
        recent = [k for k in series if 0 <= t - k <= 0.4 + 1e-9]
        if (
            len(recent) >= 3
            and t - min(recent) >= 0.16 - 1e-9
            and sum(series[k] for k in recent) >= 2
        ):
            out.append(event)
    return out


def audit(group, version, filtered=False, *, folder=ROOT):
    marks = {a["name"]: a for a in rows(OLD / "anchors.csv") + rows(ROOT / "rear.csv")}
    data = rows(folder / f"{group}_{version}.csv")
    if group == "rear":
        ref = [a for a in rows(ROOT / "rear.csv") if a["group"] == "marked"]
    elif group == "normal":
        ref = [a for a in rows(ROOT.parent / "v13/round_plan.csv") if a["group"] == "A"]
    else:
        ref = rows(OLD / f"{group}.csv")
    baseline = (
        rows(ROOT / f"{group}_v14.csv")
        if group != "normal"
        else sorted(rows(OLD / "normal_v14.csv"), key=lambda r: r["name"])
    )
    tally = Counter()
    for r, q, base in zip(data, sorted(ref, key=lambda x: x["name"]), baseline, strict=True):
        assert (
            r["name"] == q["name"] == base["name"] and int(r["frames"]) == int(base["frames"]) > 0
        )
        a, b = float(r["start"]), float(r["end"])
        assert (a, b) == (float(q.get("start") or 0), float(q.get("end") or 0))
        events = json.loads(r["alarms"])
        assert all(t >= 0 and (not ids or len(set(ids)) == 2) for t, _, ids, _ in events)
        assert events == sorted(events, key=lambda z: z[0])
        if filtered:
            events = confirmed(events)
        tally.update(flagged=int(bool(events)))
        if group == "holdout":
            window = [e for e in events if a - 1.5 <= e[0] <= b]
            tally.update(
                window=int(bool(window)),
                early=int(any(e[0] < a for e in window)),
                pair=int(any(e[2] for e in window)),
                prefix=int(a >= 5 and any(e[0] < 3 for e in events)),
            )
        m = marks.get(r["name"])
        assert bool(r["anchor"]) == bool(m and m["ax"])
        if not r["anchor"]:
            continue
        ts = float(r["anchor"])
        assert r["anchor"] == base["anchor"]
        boxes = {int(i): v for i, v in json.loads(r["boxes"]).items()}
        compatible = any(match(boxes, ids, m) for ids in combinations(boxes, 2))
        pairs = [e for e in events if e[2] and ts - 0.75 <= e[0] <= ts + 0.35]
        best = max(pairs, key=lambda e: e[1], default=None)
        tally.update(
            marked=1,
            possible=int(compatible),
            issued=int(bool(best)),
            correct=int(bool(best and match(boxes, best[2], m))),
        )
    print(
        group,
        version,
        "confirmed" if filtered else "raw",
        len(data),
        count(data, "frames"),
        dict(tally),
    )
    return tally


def cameras():
    for g, n, h in [("hd", 4, 480), ("ua", 40, 125)]:
        baseline = rows(ROOT / f"{g}_v14.csv")
        for version in ("v14", "v15"):
            a = rows(ROOT / f"{g}_{version}.csv")
            assert len(a) == n * h and len({r["scene"] for r in a}) == n
            assert len({r["sha256"] for r in a if len(r["sha256"]) == 64}) == n
            for i, (r, b) in enumerate(zip(a, baseline, strict=True)):
                assert all(r[k] == b[k] for k in ("scene", "frame", "truth", "sha256", "pairs"))
                assert int(r["frame"]) == i % h + 1
                assert 0 <= int(r["stable"]) <= int(r["both"]) <= int(r["pairs"])
                assert 0 <= int(r["matched"]) <= int(r["truth"])
            print(
                g,
                version,
                "truth matched overlaps both stable switches alarms flagged",
                *(
                    count(a, k)
                    for k in ("truth", "matched", "pairs", "both", "stable", "switches", "alarms")
                ),
                len({r["scene"] for r in a if int(r["alarms"])}),
            )
    a = rows(ROOT / "confirmation.csv")
    assert len(a) == 80 and len({r["digest"] for r in a}) == 80
    counts = Counter()
    for r in rows(ROOT / "ua_v15.csv"):
        counts[r["scene"]] += int(r["alarms"])
    for start in ("1", "251"):
        sub = [r for r in a if r["start"] == start]
        assert len(sub) == 40 and {r["scene"] for r in sub} == set(counts)
        raw = accepted = 0
        for r in sub:
            events = json.loads(r["events"])
            assert int(r["frames"]) == 125 and all(0 <= k < 125 for k, *_ in events)
            if start == "1":
                assert len(events) == counts[r["scene"]]
            by_generation = defaultdict(list)
            for k, gen, ids, b in events:
                by_generation[gen].append([k / 25, 0, ids, b])
            raw += bool(events)
            accepted += any(confirmed(e) for e in by_generation.values())
        print("UA start", start, "raw confirmed", raw, accepted, "of", len(sub))


def side():
    marks = {r["clip"]: r for r in rows(ROOT.parent / "v13/anchors.csv")}
    for path in (OLD / "side.csv", ROOT / "side.csv"):
        data = rows(path)
        for r, q in zip(data, rows(ROOT.parent / "v13/manifest.csv"), strict=True):
            assert r["clip"] == Path(q["name"]).stem and r["group"] == q["group"]
            check(r, bool(r["type"]))
        for g in ("fresh", "rear-end", "control"):
            sub = [r for r in data if g in (r["group"], r["type"])]
            stats = sum((identity(r, marks[r["clip"]]) for r in sub if r["type"]), Counter())
            print(path.parent.name, g, len(sub), count(sub, "guarded_hit"), dict(stats))


def closing():
    marks = {a["name"]: a for a in rows(ROOT / "rear.csv") + rows(OLD / "anchors.csv") if a["ax"]}
    result = rows(ROOT / "closing.csv")
    assert len(result) == len({r["name"] for r in result}) == 14
    for group in ("marked", "rear"):
        stats = Counter()
        for r in result:
            m = marks[r["name"]]
            if m["group"] != group:
                continue
            assert m["frame"] == r["frame"]
            boxes = {int(i): v for i, v in json.loads(r["boxes"]).items()}
            candidate = json.loads(r["candidate"])
            stats["N"] += 1
            if candidate:
                ids = [candidate["follower"], candidate["leader"]]
                assert len(set(ids)) == 2 and set(ids) <= set(boxes)
                stats.update(issued=1, correct=int(match(boxes, ids, m)))
        assert stats["N"] == (9 if group == "marked" else 5)
        print("closing", group, dict(stats))


def timing(file):
    data = rows(ROOT / file)
    for a, b in zip(data, rows(ROOT / "speed.csv"), strict=True):
        assert all(a[k] == b[k] for k in b if k not in ("elapsed_ns", "late", "fps"))

    prior = {r["name"]: r for r in rows(ROOT / "holdout_v15.csv")}
    for r, q in zip(data, rows(OLD / "holdout.csv"), strict=True):
        assert q["name"] == r["name"]
        a = prior[r["name"]]
        assert int(r["frames"]) == int(a["frames"]) and 0 <= int(r["late"]) <= int(a["frames"])
        assert int(r["alarms"]) == len(json.loads(a["alarms"]))
        assert float(r["fps"]) == int(a["frames"]) * 1e9 / int(r["elapsed_ns"])
    print(
        file,
        "frames ns FPS over60 late",
        count(data, "frames"),
        count(data, "elapsed_ns"),
        count(data, "frames") * 1e9 / count(data, "elapsed_ns"),
        sum(float(r["fps"]) > 60 for r in data),
        count(data, "late"),
    )


if __name__ == "__main__":
    rear = rows(ROOT / "rear.csv")
    assert len(rear) == len({a["name"] for a in rear}) == 121
    counts = Counter(a["sha256"] for a in rear)
    duplicates = [a for a in rear if counts[a["sha256"]] > 1]
    assert len(counts) == 120
    assert {a["name"] for a in duplicates} == {"rear_collision_126.mp4", "rear_collision_127.mp4"}
    assert all(a["group"] == "other" for a in duplicates)
    assert sum(a["group"] == "marked" for a in rear) == 9
    assert {a["sha256"] for a in rear}.isdisjoint(a["sha256"] for a in rows(OLD / "rear.csv"))
    for g in ("holdout", "openings", "rear", "normal"):
        if g != "normal":
            audit(g, "v14")
        audit(g, "v15")
        audit(g, "v15", True)
    side()
    cameras()
    closing()
    timing("speed.csv")
    timing("fast.csv")
