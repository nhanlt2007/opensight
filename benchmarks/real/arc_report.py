"""Offline audit of 0.21 results. Only the standard library is needed."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from . import advance_report as prior
from .encounter_report import check
from .junction_audit import episodes
from .occlusion_report import identity
from .pair_report import rows
from .temporal_report import audit

ROOT = Path(__file__).parent / "v21"
OLD = ROOT.parent / "v20"
RUNS = (("v20", OLD), ("v21", ROOT))


def plan(name, n):
    records = prior.indexed(ROOT / f"{name}.csv")
    hashes = {r["sha256"] for r in records.values()}
    assert len(records) == len(hashes) == n and all(len(v) == 64 and int(v, 16) for v in hashes)
    return records


def modes(version, row, events):
    times = [e[0] for e in events]
    assert times == sorted(times)
    yield version, times
    if version == "v21":
        high = json.loads(row["verified"])
        assert high == sorted(high) and not (Counter(high) - Counter(times))
        yield "verified", high


def carmel():
    controls = plan("carmel", 55)
    events = plan("events", 39)
    assert Counter(r["camera"] for r in controls.values()) == {
        "MononElmStreetNB": 24,
        "RangelineS116thSt": 24,
        "RangelineSMedicalDr": 7,
    }
    assert all(r["label"] == "0" for r in controls.values())
    assert Counter(r["label"] for r in events.values()) == {"17": 20, "18": 19}
    earlier = [r for v in range(17, 21) for r in rows(ROOT.parent / f"v{v}/carmel.csv")]
    shards = {(r["camera"], r["shard"]) for r in controls.values()}
    assert len(shards) == 55 and shards.isdisjoint((r["camera"], r["shard"]) for r in earlier)
    manifest = controls | events
    assert len(manifest) == 94 and len({r["sha256"] for r in manifest.values()}) == 94
    for item in events.values():
        assert all(
            abs(int(item["anchor_ms"]) - int(p["anchor_ms"])) >= 30000
            for p in earlier + list(manifest.values())
            if p["camera"] == item["camera"] and p["name"] != item["name"]
        )
    nearest = prior.indexed(ROOT / "nearest.csv")
    assert nearest.keys() == manifest.keys()
    counts = defaultdict(Counter)
    flags = defaultdict(set)
    for version, _ in RUNS:
        data = prior.indexed(ROOT / f"new_{version}.csv")
        assert manifest.keys() == data.keys()
        for name, r in data.items():
            meta = manifest[name]
            duration = int(meta["end_ms"]) - int(meta["begin_ms"])
            center = int(meta["anchor_ms"]) - int(meta["begin_ms"])
            assert 0 < center < duration == int(r["last_ms"])
            assert int(r["frames"]) == int(meta["last"]) - int(meta["first"]) + 1 == 200
            alerts = json.loads(r["alerts"])
            for t, ids, hidden in alerts:
                assert 0 <= t <= duration and len(ids) == len(set(ids)) == 2
                assert len(hidden) <= 1 and set(hidden) <= set(ids)
            mad = float(nearest[name]["sequence_mad"])
            assert 0 <= mad <= 255
            views = ["all", meta["camera"]]
            if mad >= 2:
                views.append("screened")
            for policy, times in modes(version, r, alerts):
                if times and name in controls:
                    flags[policy].add(name)
                for view in views:
                    counts[policy, view, meta["label"]].update(
                        n=1,
                        flag=int(bool(times)),
                        reports=len(times),
                        early=int(any(0 < center - t <= 1500 for t in times)),
                    )
    for key, c in sorted(counts.items()):
        print("Carmel", *key, dict(c))
        if key[1:] == ("all", "0"):
            print("rate", c["flag"] / c["n"], "Wilson", prior.interval(c["flag"], c["n"]))
    for policy in ["v21", "verified"]:
        print(
            policy,
            "removed",
            len(flags["v20"] - flags[policy]),
            "added",
            len(flags[policy] - flags["v20"]),
        )


def timings():
    hits = defaultdict(set)
    for version, folder in RUNS:
        for group in ("holdout", "openings", "rear", "normal"):
            audit(group, version, folder=folder)
            summary = defaultdict(Counter)
            for r in rows(folder / f"{group}_{version}.csv"):
                start = float(r["start"])
                for mode, times in modes(version, r, json.loads(r["alarms"])):
                    lead = max((start - t for t in times if 0 < start - t <= 1.5), default=0)
                    if group == "holdout" and lead > 0:
                        hits[mode].add(r["name"])
                    summary[mode].update(
                        n=1,
                        flag=int(bool(times)),
                        early=int(lead > 0),
                        half=int(lead >= 0.5),
                        second=int(lead >= 1),
                        prefix=int(start >= 5 and any(t < 3 for t in times)),
                    )
            for mode, c in summary.items():
                print(group, mode, dict(c))
        prior.early_pairs(version, folder)
        prior.misses(version, folder)
    old = prior.indexed(ROOT.parent / "v19/holdout_v19.csv")
    earlier = {
        name
        for name, r in old.items()
        if any(0 < float(r["start"]) - a[0] <= 1.5 for a in json.loads(r["alarms"]))
    }
    lost = earlier - hits["v20"]
    print(
        "v19 early lost in v20",
        len(lost),
        "recovered",
        len(lost & hits["v21"]),
        "outside v19",
        len(hits["v21"] - earlier),
    )


def additional():
    files = plan("additional", 16)
    seen = [
        r
        for path in ("v16/screen.csv", "v17/screen.csv", "v20/additional.csv", "v16/tad.csv")
        for r in rows(ROOT.parent / path)
    ]
    assert {r["path"] for r in files.values()}.isdisjoint(r["path"] for r in seen)
    assert {r["sha256"] for r in files.values()}.isdisjoint(r["sha256"] for r in seen)
    data = rows(ROOT / "additional_results.csv")
    assert len(data) == 32
    ref = {}
    for version, _ in RUNS:
        results = {r["name"]: r for r in data if r["version"] == version}
        assert results.keys() == files.keys()
        counts = Counter()
        for name, r in results.items():
            n = int(r["frames"])
            assert ref.setdefault(name, n) == n and abs(n - int(files[name]["frames"])) <= 2
            alerts = json.loads(r["events"])
            for i, t, kind, ids, point in alerts:
                assert (
                    0 <= i < n
                    and t >= 0
                    and kind
                    and len(set(ids)) == len(ids) == 2
                    and len(point) == 2
                )
            counts.update(n=1, frames=n, flag=int(bool(alerts)))
        print("Additional TAD", version, dict(counts))


def side():
    marks = prior.indexed(OLD / "anchors.csv", "clip")
    reference = prior.indexed(OLD / "crash_v20.csv", "clip")
    for version, folder in RUNS:
        data = prior.indexed(folder / f"crash_{version}.csv", "clip")
        assert reference.keys() == data.keys()
        scores = Counter()
        for name, r in data.items():
            assert all(
                r[k] == reference[name][k]
                for k in ("frames", "width", "height", "impact_s", "type", "region", "anchor_s")
            )
            check(r, bool(r["type"]))
            if r["type"]:
                scores.update(identity(r, marks[name]))
                scores.update(impacts=1, localized=int(r["guarded_hit"]))
            else:
                scores.update(controls=1, flags=int(r["guarded_hit"]))
        print("Side regression", version, dict(scores))


def overlap():
    scene = plan("later", 12)
    records = rows(ROOT / "later_results.csv")
    assert len(records) == 24
    successes = defaultdict(set)
    reference = {}
    for version, _ in RUNS:
        data = {r["name"]: r for r in records if r["version"] == version}
        assert data.keys() == scene.keys()
        totals = Counter()
        for name, r in data.items():
            assert r["sha256"] == scene[name]["sha256"] and r["pairs"] == scene[name]["pairs"]
            assert 0 <= int(r["matched"]) <= int(r["truth"])
            assert 0 <= int(r["stable"]) <= int(r["both"]) <= int(r["pairs"])
            totals.update(
                {
                    k: int(r[k])
                    for k in ("truth", "matched", "pairs", "both", "stable", "switches", "alarms")
                }
            )
            trace = json.loads(r["episodes"])
            keys = [(a, b, i, j) for a, b, (i, j), _ in trace]
            assert len(set(keys)) == len(keys)
            assert reference.setdefault(name, (r["truth"], keys)) == (r["truth"], keys)
            for a, b, (i, j), links in trace:
                assert 1001 < a < b < 1125 and i < j and len(links) == b - a + 3
                assert all(len(ids) == 2 and (None in ids or ids[0] != ids[1]) for ids in links)
                enter = None not in links[0]
                same = enter and links[-1] == links[0]
                if same:
                    successes[version].add((name, a, b, i, j))
                totals.update(
                    episodes=1,
                    enter=int(enter),
                    same=int(same),
                    continuous=int(same and all(ids == links[0] for ids in links)),
                )
        print("UA-DETRAC 1001-1125", version, dict(totals))
    before, after = successes["v20"], successes["v21"]
    print(
        "Episode gains",
        len(after - before),
        "losses",
        len(before - after),
        "scenes improved",
        sum(sum(k[0] == n for k in after) > sum(k[0] == n for k in before) for n in scene),
    )


def episode_keys(folder, group):
    return {
        r["scene"]: [e[:3] for e in json.loads(r["episodes"])]
        for r in rows(folder / f"episodes_{group}.csv")
    }


def verification():
    source = prior.indexed(ROOT / "new_v21.csv")
    strict = prior.indexed(ROOT / "new_verified.csv")
    assert source.keys() == strict.keys()
    for name, row in strict.items():
        ref = source[name]
        assert row["frames"] == ref["frames"] and row["last_ms"] == ref["last_ms"]
        times = json.loads(ref["verified"])
        alerts = json.loads(row["alerts"])
        assert times == json.loads(row["verified"]) == [e[0] for e in alerts]
        assert alerts == [e for e in json.loads(ref["alerts"]) if e[0] in times]
    print("verified-only Carmel parity", len(source))
    baseline = prior.indexed(ROOT / "holdout_v21.csv")
    replay = prior.indexed(ROOT / "holdout_verified.csv")
    marks = prior.indexed(ROOT.parent / "v14/anchors.csv")
    assert baseline.keys() == replay.keys()
    counts = Counter()
    for name, row in replay.items():
        ref = baseline[name]
        times = json.loads(ref["verified"])
        alarms = json.loads(row["alarms"])
        assert row["frames"] == ref["frames"]
        assert times == [e[0] for e in alarms]
        assert alarms == [e for e in json.loads(ref["alarms"]) if e[0] in times]
        if not ref["anchor"]:
            continue
        start = float(ref["start"])
        top = max((e for e in alarms if 0 < start - e[0] <= 1.5), key=lambda e: e[1], default=None)
        boxes = {int(k): b for k, b in json.loads(ref["boxes"]).items()}
        counts.update(
            marked=1,
            issued=int(bool(top)),
            correct=int(bool(top and prior.match(boxes, top[2], marks[name]))),
        )
    print("verified-only roundabout parity", len(replay), dict(counts))


def main():
    carmel()
    timings()
    verification()
    overlap()
    additional()
    side()
    for g in ("hd", "fresh"):
        for version, folder in RUNS:
            episodes(g, folder, ((version, folder),))
        assert episode_keys(OLD, g) == episode_keys(ROOT, g)
    prior.side(OLD, ROOT)
    prior.fresh(RUNS)
    prior.tad(RUNS)
    prior.timed(ROOT, RUNS)


if __name__ == "__main__":
    main()
