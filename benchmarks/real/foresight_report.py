"""Reconstruct the paired 0.25 report from checked-in rows using the standard library."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .advance_report import indexed
from .consensus_report import tad, traffic
from .pair_report import rows
from .persistence_report import attribution

ROOT = Path(__file__).parent / "v25"
OLD = ROOT.parent / "v24"
VERSIONS = ("v24", "v25")


def controls():
    meta = indexed(OLD / "carmel.csv")
    first = {r["name"]: r for r in rows(OLD / "carmel_results.csv") if r["version"] == "v24"}
    last = indexed(ROOT / "carmel_results.csv")
    assert meta.keys() == first.keys() == last.keys() and len(last) == 90
    for v, batch in zip(VERSIONS, (first, last), strict=True):
        counts = defaultdict(Counter)
        for name, r in batch.items():
            assert r["last_ms"] == first[name]["last_ms"] and int(r["frames"]) == 200
            events = json.loads(r["alerts"])
            for ms, ids, hidden in events:
                assert 0 <= ms <= int(r["last_ms"]) and len(set(ids)) == len(ids) == 2
                assert len(hidden) <= 1 and set(hidden) <= set(ids)
            strict = json.loads(r.get("verified", "[]"))
            assert set(strict) <= {e[0] for e in events}
            for key in ("all", meta[name]["camera"]):
                counts[key].update(n=1, flag=int(bool(events)), reports=len(events))
                if v == "v25":
                    counts[key].update(verified=int(bool(strict)))
        for key, value in counts.items():
            print("Carmel", v, key, dict(value))


def episodes(records):
    c = Counter()
    for start, end, pair, trace in records:
        assert len(set(pair)) == 2 and end > start and len(trace) == end - start + 3
        assert all(len(k) == 2 and (None in k or k[0] != k[1]) for k in trace)
        entry = None not in trace[0]
        c.update(
            episodes=1,
            entry=int(entry),
            exit=int(entry and trace[0] == trace[-1]),
            continuous=int(entry and all(t == trace[0] for t in trace)),
        )
    return c


def scene(name):
    k = int(name.split("_")[1])
    assert 1 <= k <= 30
    return 1 + sum(k > end for end in (3, 12, 16, 21, 25))


def svmot():
    groups = defaultdict(Counter)
    data = rows(ROOT / "svmot.csv")
    prior = {}
    keys = ("frames", "truth", "matched", "pairs", "both", "stable", "switches", "missing")
    for r in data:
        name, v = r["name"], r["version"]
        assert v in VERSIONS and (name, v) not in prior
        prior[name, v] = r
        q = {k: int(r[k]) for k in keys}
        assert 0 <= q["stable"] <= q["both"] <= q["pairs"] and 0 <= q["matched"] <= q["truth"]
        events = json.loads(r["alerts"])
        assert all(0 < k <= q["frames"] for k in events)
        strict = json.loads(r["verified"])
        assert set(strict) <= set(events)
        assert len(r["sha256"]) == 64
        summary = episodes(json.loads(r["episodes"]))
        for key in ("all", scene(name), "official test" if scene(name) >= 5 else "official train"):
            c = groups[key, v]
            c.update(n=1, flag=int(bool(events)), reports=len(events), **q)
            if v == "v25":
                c.update(verified=int(bool(strict)))
            c.update(summary)
    names = {n for n, _ in prior}
    assert len(data) == 60 and len(names) == 30 and len({int(n.split("_")[1]) for n in names}) == 30
    assert len({r["sha256"] for r in data}) == 30
    for name in names:
        a, b = (prior[name, v] for v in VERSIONS)
        for key in ("frames", "fps", "width", "height", "truth", "pairs", "missing", "sha256"):
            assert a[key] == b[key]
        assert [e[:3] for e in json.loads(a["episodes"])] == [
            e[:3] for e in json.loads(b["episodes"])
        ]
    for k in ("all", "official test", "official train", *range(1, 7)):
        for v in VERSIONS:
            print("SVMOT", k, v, dict(groups[k, v]))
    assert groups["all", "v25"]["frames"] == 26900


def detrac():
    meta = indexed(ROOT.parent / "v20/later.csv")
    data = rows(ROOT / "detrac.csv")
    assert len(data) == 24
    for v in VERSIONS:
        batch = {r["name"]: r for r in data if r["version"] == v}
        assert batch.keys() == meta.keys() and len(batch) == 12
        c = Counter()
        for name, r in batch.items():
            assert r["sha256"] == meta[name]["sha256"] and r["pairs"] == meta[name]["pairs"]
            assert 0 <= int(r["stable"]) <= int(r["both"]) <= int(r["pairs"])
            c.update(
                {k: int(r[k]) for k in ("truth", "matched", "pairs", "both", "stable", "switches")}
            )
            c.update(episodes(json.loads(r["episodes"])))
        print("DETRAC", v, dict(c))


def grades():
    for group in ("holdout", "normal", "openings"):
        verified = early = 0
        for r in rows(ROOT / f"{group}_v25.csv"):
            times = json.loads(r["verified"])
            assert set(times) <= {e[0] for e in json.loads(r["alarms"])}
            verified += bool(times)
            early += any(0 < float(r["start"]) - t <= 1.5 for t in times)
        print("Verified subset", group, verified, "early", early)


def road():
    for group in ("holdout", "normal", "openings", "tad", "carmel", "svmot"):
        path = {"svmot": "svmot", "tad": "additional_results", "carmel": "carmel_results"}.get(
            group, group + "_v25"
        )
        refs = {
            r["name"]: r for r in rows(ROOT / (path + ".csv")) if r.get("version", "v25") == "v25"
        }
        batch = indexed(ROOT / ("road_" + group + ".csv"))
        assert refs.keys() == batch.keys()
        tally = defaultdict(Counter)
        for name, r in batch.items():
            q = refs[name]
            assert r["frames"] == q["frames"]
            if group in ("normal", "openings", "holdout"):
                base = [a[0] for a in json.loads(q["alarms"])]
            elif group == "tad":
                base = [a[0] for a in json.loads(q["events"])]
            elif group == "carmel":
                base = [a[0] for a in json.loads(q["alerts"])]
            else:
                base = json.loads(q["alerts"])
            raw = json.loads(r["raw"])
            after = json.loads(r["alerts"])
            assert raw == base and sorted(set(after)) == after and set(after) <= set(raw), name
            keys = ["all"]
            if group == "svmot":
                k = scene(name)
                keys += [k, "development views" if k in (2, 3) else "remaining views"]
            if group == "holdout":
                t = float(q["start"])
                early = [x for x in after if 0 < t - x <= 1.5]
                tally["all"].update(early=int(bool(early)))
            for k in keys:
                tally[k].update(n=1, raw=int(bool(raw)), flags=int(bool(after)), reports=len(after))
        for k, counts in tally.items():
            print("Road confirmation", group, k, dict(counts))


def road_speed():
    speed = indexed(ROOT / "speed_road.csv")
    primary = indexed(ROOT / "speed_v25.csv")
    filtered = indexed(ROOT / "road_holdout.csv")
    assert speed.keys() == primary.keys() == filtered.keys()
    c = Counter()
    for name, r in speed.items():
        assert r["frames"] == primary[name]["frames"]
        n = int(r["frames"])
        elapsed = int(r["elapsed_ns"])
        assert elapsed > 0 and 0 <= int(r["late"]) <= n
        assert float(r["fps"]) == n * 1e9 / elapsed
        assert int(r["alarms"]) == len(json.loads(filtered[name]["alerts"]))
        c.update(
            frames=n,
            elapsed=elapsed,
            early=int(r["early"]),
            fast=int(float(r["fps"]) > 60),
            late=int(r["late"]),
        )
    print("Road filter timing", dict(c), c["frames"] * 1e9 / c["elapsed"])


if __name__ == "__main__":
    controls()
    traffic(ROOT, OLD, VERSIONS, groups=("holdout", "normal", "openings"))
    for v, path in zip(VERSIONS, (OLD, ROOT), strict=True):
        attribution(v, path)
    grades()
    tad(ROOT, VERSIONS, exclude=("v22/additional", "v24/additional"))
    detrac()
    svmot()
    road()
    road_speed()
