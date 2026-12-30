"""Recompute the 0.19 fixed-camera comparisons without media or external packages."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from . import advance_report as prior
from .encounter_report import check, miss
from .junction_audit import episodes
from .occlusion_report import identity
from .pair_report import rows
from .temporal_report import audit

ROOT = Path(__file__).parent / "v19"
OLD = ROOT.parent / "v18"
RUNS = (("v18", OLD), ("v19", ROOT))


def plan(name, size):
    data = prior.indexed(ROOT / f"{name}.csv")
    hashes = {r["sha256"] for r in data.values()}
    assert len(hashes) == len(data) == size and all(len(k) == 64 and int(k, 16) for k in hashes)
    return data


def grades(version, r, events):
    times = [e[0] for e in events]
    assert times == sorted(times)
    yield version, times
    if version == "v19":
        high = json.loads(r["verified"])
        assert high == sorted(high) and not (Counter(high) - Counter(times))
        yield "verified", high


def carmel(new):
    source = "new" if new else "old"
    manifest = plan("carmel", 93) if new else prior.indexed(OLD / "carmel.csv")
    if new:
        used = {
            (r["camera"], r["shard"])
            for f in (OLD, ROOT.parent / "v17")
            for r in rows(f / "carmel.csv")
        }
        shards = {(r["camera"], r["shard"]) for r in manifest.values()}
        assert len(shards) == 93 and used.isdisjoint(shards)
        assert Counter(r["label"] for r in manifest.values()) == {"0": 72, "18": 21}
        assert (
            sorted(Counter(r["camera"] for r in manifest.values() if r["label"] == "0").values())
            == [24] * 3
        )
    nearest = prior.indexed(ROOT / "nearest.csv") if new else {}
    if new:
        assert nearest.keys() == manifest.keys()
    scores = defaultdict(Counter)
    for version, _ in RUNS:
        ledger = (
            OLD / "new_v18.csv"
            if not new and version == "v18"
            else ROOT / f"{source}_{version}.csv"
        )
        results = prior.indexed(ledger)
        assert manifest.keys() == results.keys()
        for name, r in results.items():
            item = manifest[name]
            start = int(item["begin_ms"])
            center = int(item["anchor_ms"]) - start
            assert int(r["frames"]) == int(item["last"]) - int(item["first"]) + 1 == 200
            assert int(r["last_ms"]) == int(item["end_ms"]) - start
            events = json.loads(r["alerts"])
            for t, ids, bridged in events:
                assert 0 <= t <= int(r["last_ms"]) and len(ids) == len(set(ids)) == 2
                assert len(bridged) <= 1 and set(bridged) <= set(ids)
            for mode, times in grades(version, r, events):
                views = ["all", item["camera"]]
                if new and float(nearest[name]["sequence_mad"]) >= 2:
                    views.append("screened")
                for camera in views:
                    scores[mode, camera, item["label"]].update(
                        n=1,
                        flag=int(bool(times)),
                        frames=len(times),
                        before=int(any(0 < center - t <= 1500 for t in times)),
                    )
    for key, s in sorted(scores.items()):
        if new or key[1] == "all":
            print(source, *key, dict(s))
            if key[1] == "all" and key[2] == "0":
                print("flag rate", s["flag"] / s["n"], "Wilson", prior.interval(s["flag"], s["n"]))


def side():
    manifest = plan("manifest", 96)
    assert len({k[:11] for k in manifest}) == 96
    assert [(m["type"], m["source"]) for m in manifest.values()] == [
        ("sideswipe", "unused")
    ] * 4 + [("t-bone", "unused")] * 3 + [("t-bone", "related")] * 29 + [("single", "unused")] * 60
    for p in ROOT.parent.glob("v*/**/manifest.csv"):
        if p.relative_to(ROOT.parent).parts[0] not in {f"v{i:02d}" for i in range(1, 19)}:
            continue
        past = rows(p)
        assert {m["sha256"] for m in manifest.values()}.isdisjoint(r.get("sha256") for r in past)
        assert {m["name"][:11] for m in manifest.values() if m["source"] == "unused"}.isdisjoint(
            r.get("name", "")[:11] for r in past
        )
    marks = prior.indexed(ROOT / "anchors.csv", "clip")
    assert set(marks) == {Path(n).stem for n in list(manifest)[:36]}
    reference = {}
    for version, _ in RUNS:
        records = prior.indexed(ROOT / f"crash_{version}.csv", "clip")
        counts = defaultdict(Counter)
        outcomes = Counter()
        assert len(records) == 96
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
                assert (float(r["impact_s"]) >= 1.5) == (m["source"] == "related")
                labels = ["all", m["type"], m["source"]]
                outcomes[miss(r)] += 1
            for label in labels:
                s = counts[label]
                s.update(
                    n=1,
                    frames=int(r["frames"]),
                    hits=int(r["guarded_hit"]),
                    half=int(float(r["guarded_lead"] or 0) >= 0.5),
                )
                if pos:
                    s.update(identity(r, marks[clip]))
        for label, s in sorted(counts.items()):
            print("ACCIDENT", version, label, dict(s))
        print(version, dict(outcomes))


def video_files():
    hw = plan("hwid", 32)
    for version, _ in RUNS:
        seen = prior.indexed(ROOT / f"hwid_{version}.csv")
        assert hw.keys() == seen.keys()
        total = Counter()
        for name, r in seen.items():
            assert abs(int(r["frames"]) - int(hw[name]["frames"])) <= 2
            for mode, times in grades(version, r, json.loads(r["events"])):
                assert all(0 <= i < int(r["frames"]) for i in times)
                total[mode] += bool(times)
        print("HWID12 side clips", sum(int(r["frames"]) for r in seen.values()), dict(total))
    labels = {
        Path(r["path"]).name: r["path"].split("/")[-2] for r in rows(ROOT.parent / "v16/tad.csv")
    }
    verified = Counter()
    for r in rows(ROOT / "tad_v19.csv"):
        for mode, times in grades("v19", r, json.loads(r["events"])):
            if mode == "verified":
                verified[labels[r["name"]]] += bool(times)
    print("TAD verified", dict(verified))


def roundabout():
    for version, folder in RUNS:
        for group in ("rear", "holdout", "normal", "openings"):
            audit(group, version, folder=folder)
            count = defaultdict(Counter)
            for r in rows(folder / f"{group}_{version}.csv"):
                start = float(r["start"])
                for mode, times in grades(version, r, json.loads(r["alarms"])):
                    lead = max((start - t for t in times if 0 < start - t <= 1.5), default=0)
                    count[mode].update(
                        flag=int(bool(times)),
                        early=int(lead > 0),
                        half=int(lead >= 0.5),
                        second=int(lead >= 1),
                        prefix=int(start >= 5 and any(t < 3 for t in times)),
                    )
            for mode, s in count.items():
                print(group, mode, dict(s))
        prior.early_pairs(version, folder)
        prior.misses(version, folder)


def main():
    side()
    carmel(True)
    carmel(False)
    video_files()
    roundabout()
    for g in ("hd", "fresh"):
        episodes(g, ROOT, RUNS[1:])

        def keys(folder, version, g=g):
            return {
                r["scene"]: [e[:3] for e in json.loads(r["episodes"])]
                for r in rows(folder / f"episodes_{g}.csv")
                if r["version"] == version
            }

        assert keys(OLD, "v18") == keys(ROOT, "v19")
    prior.side(OLD, ROOT)
    prior.fresh(RUNS)
    prior.tad(RUNS)
    prior.timed(ROOT, RUNS)


if __name__ == "__main__":
    main()
