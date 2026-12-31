"""Offline audit for 0.22. Compare identical inputs, separating time, region and identity."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .advance_report import early_pairs, indexed, interval
from .encounter_report import check
from .occlusion_report import identity
from .pair_report import rows
from .temporal_report import audit

ROOT = Path(__file__).parent / "v22"
OLD = ROOT.parent / "v21"
VERSIONS = ("v21", "v22")


def manifest(path, n):
    plan = indexed(path)
    hashes = {r["sha256"] for r in plan.values()}
    assert len(plan) == len(hashes) == n and all(len(s) == 64 and int(s, 16) for s in hashes)
    return plan


def paired(plan, stem, root=ROOT, versions=VERSIONS):
    data = rows(root / f"{stem}_results.csv")
    assert len(data) == len(plan) * 2
    for version in versions:
        batch = {r["name"]: r for r in data if r["version"] == version}
        assert batch.keys() == plan.keys()
        yield version, batch


def controls():
    new = manifest(ROOT / "carmel.csv", 80)
    previous = manifest(OLD / "carmel.csv", 55)
    prior = [r for n in range(17, 22) for r in rows(ROOT.parent / f"v{n}/carmel.csv")] + rows(
        OLD / "events.csv"
    )
    assert Counter(r["label"] for r in new.values()) == {"0": 72, "17": 8}
    assert len({(r["camera"], r["shard"]) for r in new.values()}) == 80
    shards = {(r["camera"], r["shard"]) for r in prior}
    print("New shards", sum((r["camera"], r["shard"]) not in shards for r in new.values()))
    assert {r["sha256"] for r in new.values()}.isdisjoint(r["sha256"] for r in prior)
    for r in new.values():
        assert all(
            abs(int(r["anchor_ms"]) - int(q["anchor_ms"])) >= 60000
            for q in prior + list(new.values())
            if q["camera"] == r["camera"] and q is not r
        )
    nearest = indexed(ROOT / "nearest.csv")
    assert nearest.keys() == new.keys()
    for stem, plan in (("carmel", new), ("prior", previous)):
        control_stats(stem, plan, nearest, ROOT, VERSIONS)


def control_stats(stem, plan, nearest, root, versions):
    old, new = versions
    flags = {}
    for version, batch in paired(plan, stem, root, versions):
        stats = defaultdict(Counter)
        flags[version] = set()
        for name, r in batch.items():
            info = plan[name]
            center = int(info["anchor_ms"]) - int(info["begin_ms"])
            assert int(r["frames"]) == int(info["last"]) - int(info["first"]) + 1 == 200
            assert 0 < center < int(r["last_ms"]) == int(info["end_ms"]) - int(info["begin_ms"])
            reports = json.loads(r["alerts"])
            for t, ids, hidden in reports:
                assert 0 <= t <= int(r["last_ms"]) and len(set(ids)) == len(ids) == 2
                assert len(hidden) <= 1 and set(hidden) <= set(ids)
            times = [a[0] for a in reports]
            assert times == sorted(times)
            if info["label"] == "0" and times:
                flags[version].add(name)
            groups = ["all", info["camera"]]
            if stem == "carmel":
                mad = float(nearest[name]["sequence_mad"])
                assert 0 <= mad <= 255
                if mad >= 2:
                    groups.append("screened")
            for g in groups:
                stats[g, info["label"]].update(
                    n=1,
                    flag=int(bool(times)),
                    reports=len(times),
                    early=int(any(0 < center - t <= 1500 for t in times)),
                )
        for key, c in sorted(stats.items()):
            print(stem, version, *key, dict(c))
        c = stats["all", "0"]
        print("FAR", stem, version, c["flag"] / c["n"], "Wilson", interval(c["flag"], c["n"]))
    print(
        stem,
        "cleared",
        len(flags[old] - flags[new]),
        "added",
        len(flags[new] - flags[old]),
    )


def traffic(
    root=ROOT, old=OLD, versions=VERSIONS, groups=("holdout", "rear", "normal", "openings")
):
    for version, folder in zip(versions, (old, root), strict=True):
        for group in groups:
            audit(group, version, folder=folder)
        early_pairs(version, folder)
        full = indexed(folder / f"holdout_{version}.csv")
        timing = indexed(root / f"speed_{version}.csv")
        assert full.keys() == timing.keys()
        c = Counter()
        for name, r in full.items():
            start = float(r["start"])
            lead = max(
                (start - t for t, *_ in json.loads(r["alarms"]) if 0 < start - t <= 1.5), default=0
            )
            q = timing[name]
            n = int(q["frames"])
            ns = int(q["elapsed_ns"])
            assert n == int(r["frames"]) and ns > 0 and 0 <= int(q["late"]) <= n
            assert n * 1e9 / ns == float(q["fps"])
            assert bool(int(q["early"])) == bool(lead)
            c.update(
                early=int(lead > 0),
                half=int(lead >= 0.5),
                second=int(lead >= 1),
                frames=n,
                elapsed_ns=ns,
                fast=int(float(q["fps"]) > 60),
                late=int(q["late"]),
            )
        print("Timing", version, dict(c), "FPS", c["frames"] * 1e9 / c["elapsed_ns"])


def transfer():
    tad(ROOT, VERSIONS)
    accident(ROOT, ROOT, VERSIONS)
    side_regression()


def tad(root, versions, exclude=()):
    files = manifest(root / "additional.csv", 24)
    prior = [
        r
        for key in (
            "v16/screen",
            "v17/screen",
            "v16/tad",
            "v20/additional",
            "v21/additional",
            *exclude,
        )
        for r in rows(ROOT.parent / (key + ".csv"))
    ]
    for key in ("path", "sha256"):
        assert {r[key] for r in files.values()}.isdisjoint(r[key] for r in prior)
    ref = {}
    for version, batch in paired(files, "additional", root, versions):
        c = Counter()
        for name, r in batch.items():
            n = int(r["frames"])
            assert ref.setdefault(name, n) == n and abs(n - int(files[name]["frames"])) <= 2
            events = json.loads(r["events"])
            for i, t, kind, ids, point in events:
                assert (
                    0 <= i < n
                    and t >= 0
                    and kind
                    and len(set(ids)) == len(ids) == 2
                    and len(point) == 2
                )
            c.update(n=1, frames=n, flags=int(bool(events)))
        print("TAD", version, dict(c))


def accident(root, inputs, versions):
    files = manifest(inputs / "manifest.csv", 20)
    ref = {}
    for version, batch in paired(files, "accident", root, versions):
        c = defaultdict(Counter)
        for name, r in batch.items():
            n = int(r["frames"])
            assert ref.setdefault(name, (n, r["impact_s"])) == (n, r["impact_s"]) and n > 0
            assert r["type"] == files[name]["type"]
            hit = int(r["guarded_hit"])
            assert 0 <= hit <= int(r["guarded_window"]) <= int(r["guarded_events"])
            assert bool(hit) == bool(r["guarded_lead"])
            if hit:
                assert 0 < float(r["guarded_lead"]) <= 1.5
            c[r["type"]].update(
                n=1, frames=n, early=int(int(r["guarded_window"]) > 0), localized=hit
            )
        print("ACCIDENT", version, dict(c))


def side_regression():
    marks = indexed(ROOT.parent / "v20/anchors.csv", "clip")
    baseline = indexed(OLD / "crash_v21.csv", "clip")
    for version, batch in zip(
        VERSIONS, (baseline, indexed(ROOT / "regression_results.csv", "clip"))
    ):
        assert batch.keys() == baseline.keys()
        c = Counter()
        for name, r in batch.items():
            assert all(
                r[k] == baseline[name][k]
                for k in ("frames", "width", "height", "impact_s", "type", "region", "anchor_s")
            )
            check(r, bool(r["type"]))
            if r["type"]:
                c.update(identity(r, marks[name]))
                c.update(impacts=1, localized=int(r["guarded_hit"]))
            else:
                c.update(controls=1, flags=int(r["guarded_hit"]))
        print("Side regression", version, dict(c))


def overlap(root=ROOT, versions=VERSIONS, start=1251, *, earlier=True):
    windows = [("later", start, root)]
    if earlier:
        windows.append(("earlier", 751, root.parent / "v20"))
    for stem, first, folder in windows:
        plan = manifest(folder / "later.csv", 12)
        successes = defaultdict(set)
        ref = {}
        for version, batch in paired(plan, stem, root, versions):
            c = Counter()
            for name, r in batch.items():
                assert all(r[k] == plan[name][k] for k in ("sha256", "pairs"))
                assert 0 <= int(r["matched"]) <= int(r["truth"])
                assert 0 <= int(r["stable"]) <= int(r["both"]) <= int(r["pairs"])
                c.update(
                    {
                        k: int(r[k])
                        for k in (
                            "truth",
                            "matched",
                            "both",
                            "pairs",
                            "stable",
                            "switches",
                            "alarms",
                        )
                    }
                )
                episodes = json.loads(r["episodes"])
                keys = [(a, b, i, j) for a, b, (i, j), _ in episodes]
                assert len(keys) == len(set(keys))
                assert ref.setdefault(name, (r["truth"], keys)) == (r["truth"], keys)
                for a, b, (i, j), links in episodes:
                    assert first < a < b < first + 124 and i < j and len(links) == b - a + 3
                    assert all(
                        len(pair) == 2 and (None in pair or pair[0] != pair[1]) for pair in links
                    )
                    enter = None not in links[0]
                    same = enter and links[0] == links[-1]
                    if same:
                        successes[version].add((name, a, b, i, j))
                    c.update(
                        episodes=1,
                        enter=int(enter),
                        same=int(same),
                        continuous=int(same and all(pair == links[0] for pair in links)),
                    )
            print("Tracking", stem, version, dict(c))
        a, b = (successes[v] for v in versions)
        print(stem, "gains", len(b - a), "losses", len(a - b))


def confirmation(root=ROOT, version="v22"):
    confirmed = indexed(root / "confirmed.csv")
    expected = set()
    manifest = indexed(root / "carmel.csv")
    for group in ("new", "holdout"):
        ota = group == "new"
        counts = Counter()
        source = (
            [r for r in rows(root / "carmel_results.csv") if r["version"] == version]
            if ota
            else rows(root / f"holdout_{version}.csv")
        )
        for r in source:
            control = not ota or manifest[r["name"]]["label"] == "0"
            counts["n"] += int(control)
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
            counts.update(replayed=1, frames=int(r["frames"]), flags=int(control and bool(alerts)))
            if ota:
                counts[manifest[name]["camera"]] += int(control and bool(alerts))
            else:
                start = float(r["start"])
                counts["early"] += any(0 < start - e[0] <= 1.5 for e in alerts)
        print("confirmed", group, dict(counts))
    assert set(confirmed) == expected


if __name__ == "__main__":
    controls()
    traffic()
    transfer()
    overlap()
    confirmation()
