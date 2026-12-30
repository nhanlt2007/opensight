"""Audit the 0.18 paired evaluations from CSV with only the Python standard library."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from . import advance_report as prior
from .encounter_report import check, miss
from .occlusion_report import identity
from .pair_report import rows
from .temporal_report import audit

ROOT = Path(__file__).parent / "v18"
OLD = ROOT.parent / "v17"
RUNS = (("v17", OLD), ("v18", ROOT))


def crashes():
    manifest = rows(ROOT / "manifest.csv")
    assert [r["type"] for r in manifest] == ["t-bone"] * 24 + ["single"] * 80
    prefixes = {r["name"][:11] for r in manifest}
    digests = {r["sha256"] for r in manifest}
    assert len(prefixes) == len(digests) == 104
    assert all(len(k) == 64 and int(k, 16) for k in digests)
    for p in ROOT.parent.glob("v*/**/manifest.csv"):
        if p.relative_to(ROOT.parent).parts[0] not in {f"v{i:02d}" for i in range(1, 18)}:
            continue
        for r in rows(p):
            assert r.get("sha256") not in digests and r.get("name", "")[:11] not in prefixes
    marks = prior.indexed(ROOT / "anchors.csv", "clip")
    assert set(marks) == {Path(r["name"]).stem for r in manifest[:24]}
    assert sum(bool(m["ax"]) for m in marks.values()) == 14
    assert sum(bool(m["earlier_frame"]) for m in marks.values()) == 8
    before = None
    for version, _ in RUNS:
        data = rows(ROOT / f"crash_{version}.csv")
        scores = Counter()
        groups = defaultdict(Counter)
        misses = Counter()
        for i, (item, r) in enumerate(zip(manifest, data, strict=True)):
            assert Path(item["name"]).stem == r["clip"]
            pos = item["type"] == "t-bone"
            assert r["type"] == ("t-bone" if pos else "")
            check(r, pos)
            if before:
                assert all(
                    r[k] == before[i][k]
                    for k in (
                        "clip",
                        "layout",
                        "width",
                        "height",
                        "fps",
                        "frames",
                        "impact_s",
                        "anchor_s",
                        "region",
                    )
                )
            if pos:
                mark = marks[r["clip"]]
                stats = identity(r, mark)
                scores.update(stats)
                if mark["ax"] and json.loads(r["bridged"]):
                    scores.update(bridge_scene_matches=stats["joint"])
                misses[miss(r)] += 1
            key = "side" if pos else "control"
            labels = [key, key + " " + r["layout"]]
            if pos:
                labels.append("full history" if float(r["impact_s"]) >= 1.5 else "short history")
            for k in labels:
                groups[k].update(
                    n=1,
                    frames=int(r["frames"]),
                    alerts=int(r["guarded_hit"]),
                    lead_half=int(float(r["guarded_lead"] or 0) >= 0.5),
                    review=int(r["review_hit"]),
                )
        for k, stats in sorted(groups.items()):
            print(version, k, dict(stats))
            if k in {"side", "control"}:
                print(
                    "rate",
                    stats["alerts"] / stats["n"],
                    "Wilson",
                    prior.interval(stats["alerts"], stats["n"]),
                )
        print(version, "identity", dict(scores), "misses", dict(misses))
        before = data


def carmel(new):
    plan = prior.indexed((ROOT if new else OLD) / "carmel.csv")
    if new:
        old = {(r["camera"], r["shard"]) for r in rows(OLD / "carmel.csv")}
        shards = {(r["camera"], r["shard"]) for r in plan.values()}
        assert len(shards) == len(plan) == 72 and shards.isdisjoint(old)
        assert Counter(r["camera"] for r in plan.values()) == {
            "MononElmStreetNB": 24,
            "RangelineS116thSt": 24,
            "RangelineSMedicalDr": 24,
        }
        assert all(r["label"] == "0" for r in plan.values())
    else:
        assert len(plan) == 101
    label = "new" if new else "old"
    groups = defaultdict(Counter)
    for version, _ in RUNS:
        previous = not new and version == "v17"
        data = prior.indexed(
            OLD / "carmel_results.csv" if previous else ROOT / f"{label}_{version}.csv"
        )
        assert data.keys() == plan.keys()
        for name, r in data.items():
            q = plan[name]
            last = int(r["last_ms"])
            assert int(r["frames"]) == int(q["last"]) - int(q["first"]) + 1 == 200
            assert last == int(q["end_ms"]) - int(q["begin_ms"])
            center = int(q["anchor_ms"]) - int(q["begin_ms"])
            events = json.loads(r["v17" if previous else "alerts"])
            candidates = json.loads(r.get("candidates", "[]"))
            for series in (events, candidates):
                previous_ms = -1
                for ms, ids, *extra in series:
                    assert 0 <= ms <= last and ms >= previous_ms
                    assert not ids or len(set(ids)) == len(ids) == 2
                    if extra:
                        assert len(extra[0]) <= 1 and set(extra[0]) <= set(ids)
                    previous_ms = ms
            for view in (q["camera"], "all"):
                groups[version, view, q["label"]].update(
                    n=1,
                    flagged=int(bool(events)),
                    reports=len(events),
                    before=int(any(center - 1500 <= t < center for t, *_ in events)),
                )
                if version == "v18":
                    groups[version, view, q["label"]].update(
                        diagnostic_or_alarm=int(bool(events or candidates))
                    )
    for key, val in sorted(groups.items()):
        if key[2] == "0" or key[1] == "all":
            print(label, *key, dict(val))
            if new:
                print(
                    "rate",
                    val["flagged"] / val["n"],
                    "Wilson",
                    prior.interval(val["flagged"], val["n"]),
                )


def extra():
    plan = prior.indexed(ROOT / "external.csv")
    assert len(plan) == len({r["sha256"] for r in plan.values()}) == 4
    for version, _ in RUNS:
        data = prior.indexed(ROOT / f"external_{version}.csv")
        assert data.keys() == plan.keys()
        for name, r in data.items():
            assert r["frames"] == plan[name]["frames"]
            events = json.loads(r["events"])
            for k, t, source, ids, point in events:
                assert 0 <= k < int(r["frames"]) and t >= 0 and source and len(point) == 2
                assert not ids or len(set(ids)) == len(ids) == 2
            print(version, name, r["frames"], len(events))


def episodes(group, folder=ROOT, runs=RUNS):
    ref = ROOT.parent / "v15/hd_v15.csv" if group == "hd" else OLD / "fresh_v17.csv"
    reference = {r["scene"]: r["sha256"] for r in rows(ref) if r["sha256"]}
    data = rows(folder / f"episodes_{group}.csv")
    assert len(data) == len(runs) * len(reference)
    observed = {}
    for version, _ in runs:
        tally = Counter()
        samples = {r["scene"]: r for r in data if r["version"] == version}
        assert samples.keys() == reference.keys()
        for name, r in samples.items():
            assert reference[name] == r["sha256"]
            assert int(r["frames"]) == (480 if group == "hd" else 125)
            episodes = json.loads(r["episodes"])
            keys = [(a, b, i, j) for a, b, (i, j), _ in episodes]
            assert len(set(keys)) == len(keys)
            assert observed.setdefault(name, keys) == keys
            for a, b, (i, j), trace in episodes:
                assert i < j and b > a and len(trace) == b - a + 3
                assert 1 < a <= b < 480 if group == "hd" else 376 < a <= b < 500
                assert all(
                    len(pair) == 2 and (None in pair or pair[0] != pair[1]) for pair in trace
                )
                entry, exit_pair = trace[0], trace[-1]
                visible = None not in entry
                same = visible and entry == exit_pair
                tally.update(
                    n=1,
                    enter=int(visible),
                    same=int(same),
                    uninterrupted=int(same and all(pair == entry for pair in trace)),
                    swapped=int(visible and exit_pair == entry[::-1]),
                    recovered=int(same and any(None in pair for pair in trace)),
                )
        print(group, version, "overlap episodes", dict(tally))


def main():
    episodes("hd")
    episodes("fresh")
    crashes()
    carmel(True)
    carmel(False)
    extra()
    for version, folder in RUNS:
        for group in ("rear", "holdout", "normal", "openings"):
            audit(group, version, folder=folder)
        prior.early_pairs(version, folder)
        prior.misses(version, folder)
    data = rows(ROOT / "holdout_v18.csv")
    print(
        "Development early including diagnostic candidates",
        sum(
            any(
                float(r["start"]) - 1.5 <= t < float(r["start"])
                for t, *_ in json.loads(r["candidates"]) + json.loads(r["alarms"])
            )
            for r in data
        ),
    )
    prior.side(OLD, ROOT)
    prior.fresh(RUNS)
    prior.tad(RUNS)
    prior.timed(ROOT, RUNS)


if __name__ == "__main__":
    main()
