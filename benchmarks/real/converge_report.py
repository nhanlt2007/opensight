"""Validate the v0.20 paired ledgers using the Python standard library."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from . import advance_report as prior
from .anticipation_report import grades
from .encounter_report import check, miss
from .junction_audit import episodes
from .occlusion_report import identity
from .pair_report import rows
from .temporal_report import audit

ROOT = Path(__file__).parent / "v20"
OLD = ROOT.parent / "v19"
RUNS = (("v19", OLD), ("v20", ROOT))


def plan(name, n):
    data = prior.indexed(ROOT / f"{name}.csv")
    hashes = {r["sha256"] for r in data.values()}
    assert len(hashes) == len(data) == n and all(len(k) == 64 and int(k, 16) for k in hashes)
    return data


def carmel(new):
    manifest = plan("carmel", 72) if new else prior.indexed(OLD / "carmel.csv")
    source = "new" if new else "old"
    if new:
        prior_shards = {
            (r["camera"], r["shard"])
            for g in ("v17", "v18", "v19")
            for r in rows(ROOT.parent / g / "carmel.csv")
        }
        shards = {(r["camera"], r["shard"]) for r in manifest.values()}
        assert len(shards) == 72 and not shards & prior_shards
        assert all(r["label"] == "0" for r in manifest.values())
        assert sorted(Counter(r["camera"] for r in manifest.values()).values()) == [24] * 3
    nearest = prior.indexed(ROOT / "nearest.csv") if new else {}
    if new:
        assert nearest.keys() == manifest.keys()
        assert all(0 <= float(r["sequence_mad"]) <= 255 for r in nearest.values())
        print(
            "new control duration ms",
            sum(int(r["end_ms"]) - int(r["begin_ms"]) for r in manifest.values()),
        )
    flagged = defaultdict(set)
    counts = defaultdict(Counter)
    for version, _ in RUNS:
        path = (
            OLD / "new_v19.csv"
            if not new and version == "v19"
            else ROOT / f"{source}_{version}.csv"
        )
        records = prior.indexed(path)
        assert manifest.keys() == records.keys()
        for name, r in records.items():
            label = manifest[name]
            start = int(label["begin_ms"])
            center = int(label["anchor_ms"]) - start
            assert int(r["frames"]) == int(label["last"]) - int(label["first"]) + 1 == 200
            assert int(r["last_ms"]) == int(label["end_ms"]) - start
            events = json.loads(r["alerts"])
            for t, ids, hidden in events:
                assert 0 <= t <= int(r["last_ms"]) and len(set(ids)) == len(ids) == 2
                assert len(hidden) <= 1 and set(hidden) <= set(ids)
            for mode, times in grades(version, r, events):
                if times and label["label"] == "0":
                    flagged[mode].add(name)
                views = ["all", label["camera"]]
                if new and float(nearest[name]["sequence_mad"]) >= 2:
                    views.append("screened")
                for camera in views:
                    counts[mode, camera, label["label"]].update(
                        n=1,
                        flag=int(bool(times)),
                        reports=len(times),
                        before=int(any(0 < center - t <= 1500 for t in times)),
                    )
    for key, c in sorted(counts.items()):
        print(source, *key, dict(c))
        if key[1:] == ("all", "0"):
            print("rate", c["flag"] / c["n"], "Wilson", prior.interval(c["flag"], c["n"]))
    print(
        source,
        "controls cleared",
        len(flagged["v19"] - flagged["v20"]),
        "new flags",
        sorted(flagged["v20"] - flagged["v19"]),
    )


def side():
    manifest = plan("manifest", 84)
    assert len({k[:11] for k in manifest}) == 84
    assert [(m["type"], m["source"]) for m in manifest.values()] == [
        ("sideswipe", "related")
    ] * 7 + [("t-bone", "related")] * 17 + [("single", "unused")] * 60
    names = set(manifest)
    hashes = {m["sha256"] for m in manifest.values()}
    for p in ROOT.parent.glob("v*/**/manifest.csv"):
        if p.relative_to(ROOT.parent).parts[0] not in {f"v{i:02d}" for i in range(1, 20)}:
            continue
        past = rows(p)
        assert hashes.isdisjoint(r.get("sha256") for r in past)
        assert names.isdisjoint(r.get("name") for r in past)
        assert {m["name"][:11] for m in manifest.values() if m["source"] == "unused"}.isdisjoint(
            r.get("name", "")[:11] for r in past
        )
    marks = prior.indexed(ROOT / "anchors.csv", "clip")
    assert set(marks) == {Path(n).stem for n in list(manifest)[:24]}
    reference = {}
    for version, _ in RUNS:
        records = prior.indexed(ROOT / f"crash_{version}.csv", "clip")
        counts = defaultdict(Counter)
        outcomes = Counter()
        assert len(records) == 84
        for name, m in manifest.items():
            clip = Path(name).stem
            r = records[clip]
            meta = tuple(
                r[k]
                for k in (
                    "frames",
                    "width",
                    "height",
                    "fps",
                    "type",
                    "impact_s",
                    "region",
                    "anchor_s",
                    "layout",
                )
            )
            assert reference.setdefault(clip, meta) == meta
            pos = m["type"] != "single"
            assert r["type"] == (m["type"] if pos else "")
            check(r, pos)
            labels = ["controls"]
            if pos:
                labels = ["all", m["type"], "full" if float(r["impact_s"]) >= 1.5 else "short"]
                outcomes[miss(r)] += 1
            for label in labels:
                c = counts[label]
                c.update(
                    n=1,
                    frames=int(r["frames"]),
                    hits=int(r["guarded_hit"]),
                    half=int(float(r["guarded_lead"] or 0) >= 0.5),
                )
                if pos:
                    c.update(identity(r, marks[clip]))
        for label, c in sorted(counts.items()):
            print("ACCIDENT", version, label, dict(c))
        print(version, dict(outcomes))


def additional():
    for dataset, count in (("hwid", 16), ("additional", 16)):
        manifest = plan(dataset, count)
        if dataset == "additional":
            earlier = {
                r["path"] for g in ("v16", "v17") for r in rows(ROOT.parent / g / "screen.csv")
            }
            assert all(
                r["path"] not in earlier and "/train/accident" in r["path"]
                for r in manifest.values()
            )
        else:
            assert set(manifest).isdisjoint(prior.indexed(OLD / "hwid.csv"))
        ref = {}
        for version, _ in RUNS:
            data = (
                rows(ROOT / f"hwid_{version}.csv")
                if dataset == "hwid"
                else [r for r in rows(ROOT / "additional_results.csv") if r["version"] == version]
            )
            assert len(data) == count and {r["name"] for r in data} == manifest.keys()
            c = Counter()
            for r in data:
                n = int(r["frames"])
                assert (
                    ref.setdefault(r["name"], n) == n
                    and abs(n - int(manifest[r["name"]]["frames"])) <= 2
                )
                events = json.loads(r["events"])
                for i, t, kind, ids, point in events:
                    assert (
                        0 <= i < n
                        and t >= 0
                        and kind
                        and len(set(ids)) == len(ids) == 2
                        and len(point) == 2
                    )
                c.update(frames=n, files=1, flags=int(bool(events)))
            print(dataset, version, dict(c))


def overlap():
    scene = plan("later", 12)
    records = rows(ROOT / "later_results.csv")
    assert len(records) == 24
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
                assert 751 < a < b < 875 and i < j and len(links) == b - a + 3
                assert all(len(ids) == 2 and (None in ids or ids[0] != ids[1]) for ids in links)
                enter = None not in links[0]
                same = enter and links[-1] == links[0]
                totals.update(
                    episodes=1,
                    enter=int(enter),
                    same=int(same),
                    continuous=int(same and all(ids == links[0] for ids in links)),
                )
        print("UA-DETRAC 751-875", version, dict(totals))


def roundabout():
    hits = defaultdict(set)
    for version, folder in RUNS:
        for group in ("holdout", "normal", "openings", "rear"):
            audit(group, version, folder=folder)
            counts = defaultdict(Counter)
            for r in rows(folder / f"{group}_{version}.csv"):
                start = float(r["start"])
                for mode, times in grades(version, r, json.loads(r["alarms"])):
                    lead = max((start - t for t in times if 0 < start - t <= 1.5), default=0)
                    if group == "holdout" and lead > 0:
                        hits[mode].add(r["name"])
                    counts[mode].update(
                        flag=int(bool(times)),
                        early=int(lead > 0),
                        half=int(lead >= 0.5),
                        second=int(lead >= 1),
                        prefix=int(start >= 5 and any(t < 3 for t in times)),
                    )
            for mode, c in counts.items():
                print(group, mode, dict(c))
        prior.early_pairs(version, folder)
        prior.misses(version, folder)
    print(
        "early events lost",
        len(hits["v19"] - hits["v20"]),
        "gained",
        len(hits["v20"] - hits["v19"]),
    )


def episode_keys(folder, group):
    return {
        r["scene"]: [e[:3] for e in json.loads(r["episodes"])]
        for r in rows(folder / f"episodes_{group}.csv")
    }


def confirmation():
    confirmed = prior.indexed(ROOT / "confirmed.csv")
    expected = set()
    manifest = prior.indexed(ROOT / "carmel.csv")
    for group in ("new", "holdout"):
        ota = group == "new"
        counts = Counter()
        for r in rows(ROOT / f"{group}_v20.csv"):
            counts["n"] += 1
            name = r["name"]
            events = json.loads(r["alerts" if ota else "alarms"])
            if not events:
                continue
            expected.add(name)
            row = confirmed[name]
            assert row["group"] == group and row["frames"] == r["frames"]
            assert int(row["raw"]) == len(events)
            alerts = json.loads(row["confirmed"])
            for t, ids, n, span in alerts:
                assert n >= 3 and 0.16 - 1e-9 <= span <= 0.4 + 1e-9
                assert any(e[0] == t and e[-2] == ids for e in events)
            counts.update(replayed=1, frames=int(r["frames"]), flags=int(bool(alerts)))
            if ota:
                counts[manifest[name]["camera"]] += int(bool(alerts))
            else:
                start = float(r["start"])
                counts["early"] += any(0 < start - e[0] <= 1.5 for e in alerts)
        print("confirmed", group, dict(counts))
    assert set(confirmed) == expected


def repeat():
    timing = prior.indexed(ROOT / "repeat.csv")
    reference = prior.indexed(ROOT / "speed_v20.csv")
    assert timing.keys() == reference.keys()
    counts = Counter()
    for name, r in timing.items():
        for field in set(r) - {"elapsed_ns", "late", "fps"}:
            assert r[field] == reference[name][field]
        n, ns = int(r["frames"]), int(r["elapsed_ns"])
        assert float(r["fps"]) == n * 1e9 / ns
        assert 0 <= int(r["late"]) <= n
        counts.update(frames=n, ns=ns, late=int(r["late"]), fast=int(n * 1e9 / ns > 60))
    print("repeat", dict(counts), counts["frames"] * 1e9 / counts["ns"])


def main():
    carmel(True)
    carmel(False)
    confirmation()
    side()
    additional()
    overlap()
    roundabout()
    for g in ("hd", "fresh"):
        for version, folder in RUNS:
            episodes(g, folder, ((version, folder),))
        assert episode_keys(OLD, g) == episode_keys(ROOT, g)
    prior.side(OLD, ROOT)
    prior.fresh(RUNS)
    prior.tad(RUNS)
    prior.timed(ROOT, RUNS)
    repeat()


if __name__ == "__main__":
    main()
