"""Audit 0.16 clip-level labels and paired onset, localization and identity tests offline."""

import json
from collections import Counter
from itertools import combinations
from math import isfinite, sqrt
from pathlib import Path

from .attribution_report import count
from .encounter_report import check
from .occlusion_report import identity
from .pair_report import match, rows
from .temporal_report import audit

ROOT = Path(__file__).parent / "v16"
PRIOR = ROOT.parent / "v15"


def indexed(path, key="name"):
    data = rows(path)
    out = {r[key]: r for r in data}
    assert data and len(data) == len(out)
    return out


def interval(n, total):
    """Wilson binomial interval, descriptive only for potentially related clips."""
    z = 1.959963984540054
    p = n / total
    radius = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return tuple(
        (p + z * z / (2 * total) + sign * radius) / (1 + z * z / total) for sign in (-1, 1)
    )


def disjoint():
    train = [
        r
        for f in ("v13/round_plan", "v13/check")
        for r in rows(ROOT.parent / (f + ".csv"))
        if r["group"] in ("A", "C")
    ] + rows(ROOT.parent / "v14/openings.csv")
    groups = [
        train,
        rows(ROOT.parent / "v14/holdout.csv"),
        rows(ROOT / "tad.csv"),
        rows(ROOT / "screen.csv"),
    ]
    seen = set()
    for data, n in zip(groups, [162, 51, 143, 48], strict=True):
        keys = {r["sha256"] for r in data}
        assert len(data) == len(keys) == n and keys.isdisjoint(seen)
        seen.update(keys)
    print(
        "Pairwise disjoint SHA256 counts for ranker, development events, TAD and additional screen",
        *[len(g) for g in groups],
    )


def misses(version, folder):
    totals = Counter()
    for r in rows(folder / f"holdout_{version}.csv"):
        start, end = float(r["start"]), float(r["end"])
        times = [t for t, *_ in json.loads(r["alarms"])]
        if start == 0:
            group = "zero"
        elif any(start - 1.5 <= t < start for t in times):
            group = "early"
        elif any(start <= t <= end for t in times):
            group = "late only"
        elif times:
            group = "outside"
        else:
            group = "silent"
        totals[group] += 1
    assert sum(totals.values()) == 51
    print("onset breakdown", version, dict(totals))


def tad(runs=None):
    labels = rows(ROOT / "tad.csv")
    assert len(labels) == 143
    groups = {}
    for r in labels:
        _, subset, kind, name = r["path"].split("/")
        assert name not in groups and len(r["sha256"]) == 64
        groups[name] = (subset, kind, int(r["frames"]))
    assert len({r["sha256"] for r in labels}) == 143
    print("TAD file labels, any collision notification anywhere in a recording")
    prior = None
    for version, folder in runs or [("v15", ROOT), ("v16", ROOT)]:
        data = indexed(folder / f"tad_{version}.csv")
        assert data.keys() == groups.keys()
        hits = Counter()
        confirmed = Counter()
        total = Counter()
        for name, r in data.items():
            subset, kind, expected = groups[name]
            frames = int(r["frames"])
            if prior:
                assert r["frames"] == prior[name]["frames"]
            assert frames > 0 and abs(frames - expected) <= 2
            events = json.loads(r["events"])
            if version in ("v16", "v17"):
                accepted = json.loads(r["confirmed"])
                assert accepted == sorted(set(accepted))
                assert set(accepted) <= {e[0] for e in events}
                confirmed[subset, kind] += bool(accepted)
            last = -1
            for k, t, source, ids, point in events:
                assert last <= k < frames and k >= 0 and isfinite(t) and t >= 0 and source
                assert len(point) == 2 and all(isfinite(v) for v in point)
                assert not ids or len(set(ids)) == len(ids) == 2
                last = k
            total[subset, kind] += 1
            hits[subset, kind] += bool(events)
        assert total == {("test", "normal"): 16, ("train", "normal"): 111, ("test", "accident"): 16}
        fp = hits["train", "normal"] + hits["test", "normal"]
        print(
            version,
            count(list(data.values()), "frames"),
            dict(hits),
            "normal",
            fp,
            127,
            fp / 127,
            "Wilson",
            interval(fp, 127),
        )
        if confirmed:
            print("Additional --confirm-pair", dict(confirmed))
        prior = data


def fresh(runs=None):
    baseline = rows(ROOT / "fresh_v15.csv")
    for version, folder in runs or [("v15", ROOT), ("v16", ROOT)]:
        data = rows(folder / f"fresh_{version}.csv")
        assert len(data) == 4875
        assert Counter(r["scene"] for r in data) == {r["scene"]: 125 for r in baseline}
        assert len({r["sha256"] for r in data if len(r["sha256"]) == 64}) == 39
        for i, (r, b) in enumerate(zip(data, baseline, strict=True)):
            assert all(r[k] == b[k] for k in ("scene", "frame", "truth", "sha256", "pairs"))
            assert int(r["frame"]) == 376 + i % 125
            assert bool(r["sha256"]) == (i % 125 == 124)
            assert 0 <= int(r["stable"]) <= int(r["both"]) <= int(r["pairs"])
            assert 0 <= int(r["matched"]) <= int(r["truth"])
        print(
            version,
            "truth matched overlaps both stable switches alarms flagged",
            *(
                count(data, k)
                for k in ("truth", "matched", "pairs", "both", "stable", "switches", "alarms")
            ),
            len({r["scene"] for r in data if int(r["alarms"])}),
        )


def timed(folder=ROOT, runs=None):
    stats = {}
    split = indexed(ROOT.parent / "v14/strata.csv")
    for version, base in runs or [("v15", PRIOR), ("v16", ROOT), ("sensitive", ROOT)]:
        data = indexed(folder / f"speed_{version}.csv")
        recordings = indexed(base / f"holdout_{version}.csv")
        assert data.keys() == recordings.keys() == split.keys()
        early = set()
        leads = []
        for name, r in data.items():
            clip = recordings[name]
            assert r["frames"] == clip["frames"] and int(r["frames"]) > 0
            assert 0 <= int(r["late"]) <= int(r["frames"])
            assert float(r["fps"]) == int(r["frames"]) * 1e9 / int(r["elapsed_ns"])
            events = json.loads(clip["alarms"])
            assert len(events) == int(r["alarms"])
            start = float(clip["start"])
            before = [start - t for t, *_ in events if start - 1.5 <= t < start]
            assert bool(before) == bool(int(r["early"]))
            if before:
                early.add(name)
                leads.append(max(before))
        stats[version] = early
        print(version, "earliest lead times (s)", sorted(leads))
        for group in sorted({r["description_group"] for r in split.values()}):
            names = {k for k, v in split.items() if v["description_group"] == group}
            print(version, group, len(early & names), len(names))
        for width in ["all", "320", "1920", "3840"]:
            a = [r for k, r in data.items() if width == "all" or split[k]["width"] == width]
            n, ns = count(a, "frames"), count(a, "elapsed_ns")
            print(
                version,
                width,
                "frames ns FPS clips over60 late",
                n,
                ns,
                n * 1e9 / ns,
                len(a),
                sum(float(r["fps"]) > 60 for r in a),
                count(a, "late"),
            )
    before, after, *_ = stats.values()
    print("early gained", len(after - before), "lost", len(before - after))


def side(before=PRIOR, after=ROOT):
    marks = indexed(ROOT.parent / "v13/anchors.csv", "clip")
    for path in (before / "side.csv", after / "side.csv"):
        data = rows(path)
        for r, q in zip(data, rows(ROOT.parent / "v13/manifest.csv"), strict=True):
            assert r["clip"] == Path(q["name"]).stem and r["group"] == q["group"]
            check(r, bool(r["type"]))
        for group in ("fresh", "rear-end", "control"):
            sub = [r for r in data if group in (r["group"], r["type"])]
            stats = sum((identity(r, marks[r["clip"]]) for r in sub if r["type"]), Counter())
            print(path.parent.name, group, len(sub), count(sub, "guarded_hit"), dict(stats))


def screened(folder=ROOT, versions=("v15", "v16"), size=48):
    manifest = rows(folder / "screen.csv")
    assert [int(r["index"]) for r in manifest] == list(range(size))
    selected = {Path(r["path"]).name: r for r in manifest if r["ax"]}
    assert len(selected) == 7
    samples = rows(folder / "screened.csv")
    for version in versions:
        data = {r["name"]: r for r in samples if r["version"] == version}
        assert data.keys() == selected.keys() and len(samples) == 14
        result = Counter()
        for k, r in data.items():
            mark = selected[k]
            assert abs(int(r["frames"]) - int(mark["frames"])) <= 2
            anchor = float(r["anchor"])
            assert abs(anchor - int(mark["frame"]) / float(mark["fps"])) < 0.1
            boxes = {int(i): b for i, b in json.loads(r["boxes"]).items()}
            events = [
                e
                for e in json.loads(r["alarms"])
                if e[2] and anchor - 0.75 <= e[0] <= anchor + 0.35
            ]
            best = max(events, key=lambda e: e[1], default=None)
            result.update(
                possible=int(any(match(boxes, ids, mark) for ids in combinations(boxes, 2))),
                issued=int(bool(best)),
                correct=int(bool(best and match(boxes, best[2], mark))),
            )
        print("TAD exploratory", version, len(data), dict(result))


def early_pairs(version, folder):
    marks = indexed(ROOT.parent / "v14/anchors.csv")
    result = Counter()
    for r in rows(folder / f"holdout_{version}.csv"):
        if not r["anchor"]:
            continue
        start = float(r["start"])
        events = [e for e in json.loads(r["alarms"]) if start - 1.5 <= e[0] < start and e[2]]
        best = max(events, key=lambda e: e[1], default=None)
        boxes = {int(i): b for i, b in json.loads(r["boxes"]).items()}
        result.update(
            marked=1,
            issued=int(bool(best)),
            correct=int(bool(best and match(boxes, best[2], marks[r["name"]]))),
        )
    print("Roundabout early plus retrospective ID check", version, dict(result))


if __name__ == "__main__":
    disjoint()
    for g in ("holdout", "openings", "rear", "normal"):
        audit(g, "v15")
        audit(g, "v16", folder=ROOT)
        if g != "rear":
            audit(g, "sensitive", folder=ROOT)
    for v in ("v15", "v16", "sensitive"):
        misses(v, PRIOR if v == "v15" else ROOT)
        early_pairs(v, PRIOR if v == "v15" else ROOT)
    screened()
    fresh()
    side()
    tad()
    timed()
