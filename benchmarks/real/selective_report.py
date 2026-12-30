"""Recompute selective policy comparisons from the public ledgers without any video libraries."""

import itertools
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from . import advance_report as prior
from .pair_report import rows
from .temporal_report import audit

ROOT = Path(__file__).parent / "v17"
RUNS = (("v16", prior.ROOT), ("v17", ROOT))


def inputs():
    seen = set()
    for path, n in [
        ("v16/tad", 143),
        ("v16/screen", 48),
        ("v17/extra", 80),
        ("v17/carmel", 101),
        ("v17/seattle", 275),
    ]:
        data = rows(ROOT.parent / (path + ".csv"))
        keys = {r["sha256"] for r in data}
        assert len(keys) == len(data) == n and keys.isdisjoint(seen)
        assert all(len(k) == 64 and int(k, 16) > 0 for k in keys)
        seen.update(keys)
    for item, r in zip(rows(ROOT / "extra.csv"), rows(ROOT / "screen.csv"), strict=True):
        assert item.items() <= r.items()
    print("Distinct input digests across TAD and new camera manifests", len(seen))


def onset():
    for version, folder in RUNS:
        data = rows(folder / f"holdout_{version}.csv")
        leads = []
        for r in data:
            start = float(r["start"])
            hits = [start - t for t, *_ in json.loads(r["alarms"]) if start - 1.5 <= t < start]
            if hits:
                leads.append(max(hits))
        print(
            version,
            "early, lead >=0.5, lead >=1.0",
            len(leads),
            sum(t >= 0.5 for t in leads),
            sum(t >= 1 for t in leads),
            "median lead",
            median(leads),
        )
        prior.early_pairs(version, folder)
        prior.misses(version, folder)


def cameras(group):
    plan = prior.indexed(ROOT / f"{group}.csv")
    data = prior.indexed(ROOT / f"{group}_results.csv")
    assert plan.keys() == data.keys()
    results = defaultdict(Counter)
    times = defaultdict(list)
    for name, r in data.items():
        q = plan[name]
        n, last = int(r["frames"]), int(r["last_ms"])
        if group == "seattle":
            assert n == int(q["frames"]) - 1 and int(q["start"]) == 1 and float(q["fps"]) == 10
            assert (
                last == int(q["last_ms"])
                and int(q["frames"]) <= int(q["header_frames"])
                and q["period"] in ("day", "night")
            )
            keys = [(q["period"], "all"), (q["period"], q["density"])]
        else:
            assert n == int(q["last"]) - int(q["first"]) + 1 == 200
            start = int(q["begin_ms"])
            anchor = int(q["anchor_ms"]) - start
            assert last == int(q["end_ms"]) - start and 1500 < anchor < last
            assert q["label"] in ("0", "18", "19")
            times[q["camera"]].append((start, start + last))
            keys = [(q["camera"], q["label"]), ("all", q["label"])]
        for key in keys:
            results[key].update(files=1, frames=n)
        for version, _ in RUNS:
            events = json.loads(r[version])
            previous = -1
            for t, ids in events:
                assert previous <= t <= last and t >= 0
                assert not ids or len(set(ids)) == len(ids) == 2
                previous = t
            for key in keys:
                results[key][version] += bool(events)
                results[key][version + "_reports"] += len(events)
                if group == "carmel":
                    results[key][version + "_before"] += any(
                        anchor - 1500 <= t < anchor for t, _ in events
                    )
                    results[key][version + "_after"] += any(
                        anchor <= t < anchor + 1500 for t, _ in events
                    )
    for spans in times.values():
        spans.sort()
        assert all(end < start for (_, end), (start, _) in itertools.pairwise(spans))
    for key, tally in sorted(results.items()):
        print(group, *key, dict(tally))
        if group == "carmel" and key[1] == "0":
            print(
                "Control rate and descriptive interval",
                key[0],
                tally["v17"] / tally["files"],
                prior.interval(tally["v17"], tally["files"]),
            )
    return results


def additional():
    data = prior.indexed(ROOT / "transfer.csv")
    plan = {Path(r["path"]).name: r for r in rows(ROOT / "extra.csv")}
    assert data.keys() == plan.keys() and len(data) == 80
    changed = Counter()
    for name, r in data.items():
        n = int(r["frames"])
        assert n > 0 and abs(n - int(plan[name]["frames"])) <= 2
        flags = []
        for v, _ in RUNS:
            events = json.loads(r[v])
            last = -1
            for frame, t, ids in events:
                assert 0 <= frame < n and last <= frame and isfinite(t) and t >= 0
                assert not ids or len(ids) == len(set(ids)) == 2
                last = frame
            flags.append(bool(events))
        changed[tuple(flags)] += 1
    print(
        "Additional TAD files",
        len(data),
        sum(int(r["frames"]) for r in data.values()),
        "v16 v17",
        dict(changed),
    )


def overlap():
    checks = prior.indexed(ROOT / "nearest.csv")
    inputs = prior.indexed(ROOT / "carmel.csv")
    assert checks.keys() == inputs.keys()
    old = {
        r["name"]
        for ref in ("v13/round_plan", "v13/check", "v14/holdout", "v14/openings")
        for r in rows(ROOT.parent / (ref + ".csv"))
        if r["name"].endswith(".mp4")
    }
    near = Counter()
    for name, r in checks.items():
        assert r["prior"] in old and int(r["index"]) >= 0
        assert all(0 <= float(r[k]) <= 255 for k in ("mad", "sequence_mad"))
        if float(r["sequence_mad"]) < 5:
            near[inputs[name]["camera"], inputs[name]["label"]] += 1
    print("OTA windows below 5 mean absolute grey levels from prior material", dict(near))


def main():
    inputs()
    for g in ("holdout", "openings", "rear", "normal"):
        for version, folder in RUNS:
            audit(g, version, folder=folder)
    onset()
    prior.tad(RUNS)
    prior.fresh(RUNS)
    prior.side(prior.ROOT, ROOT)
    prior.screened(ROOT, ("v16", "v17"), 80)
    prior.timed(ROOT, RUNS)
    additional()
    overlap()
    cameras("seattle")
    cameras("carmel")


if __name__ == "__main__":
    main()
