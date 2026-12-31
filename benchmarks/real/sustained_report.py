"""Recompute paired 0.23 results without videos, models or third-party packages."""

import json
from collections import Counter
from pathlib import Path

from .advance_report import indexed
from .consensus_report import (
    accident,
    confirmation,
    control_stats,
    manifest,
    overlap,
    paired,
    traffic,
)
from .encounter_report import check
from .occlusion_report import boxes, identity
from .pair_report import match, rows
from .pair_review import supported_pair

ROOT = Path(__file__).parent / "v23"
OLD = ROOT.parent / "v22"
VERSIONS = ("v22", "v23")


def controls():
    plan = manifest(ROOT / "carmel.csv", 106)
    prior = [r for n in range(17, 23) for r in rows(ROOT.parent / f"v{n}/carmel.csv")]
    prior.extend(rows(ROOT.parent / "v21/events.csv"))
    assert Counter(r["label"] for r in plan.values()) == {"0": 90, "17": 16}
    assert (
        sorted(Counter(r["camera"] for r in plan.values() if r["label"] == "0").values())
        == [30] * 3
    )
    assert {r["sha256"] for r in plan.values()}.isdisjoint(r["sha256"] for r in prior)
    shards = {(r["camera"], r["shard"]) for r in plan.values()}
    assert len(shards) == len(plan)
    print("New shards", len(shards - {(r["camera"], r["shard"]) for r in prior}))
    for r in plan.values():
        assert all(
            abs(int(r["anchor_ms"]) - int(q["anchor_ms"])) >= 60000
            for q in prior + list(plan.values())
            if q["camera"] == r["camera"] and q is not r
        )
    print(
        "Control ms",
        sum(int(r["end_ms"]) - int(r["begin_ms"]) for r in plan.values() if r["label"] == "0"),
    )
    nearest = indexed(ROOT / "nearest.csv")
    assert nearest.keys() == plan.keys()
    control_stats("carmel", plan, nearest, ROOT, VERSIONS)


def openings():
    files = manifest(ROOT / "manifest.csv", 19)
    previous = manifest(OLD / "manifest.csv", 20)
    assert files.keys().isdisjoint(previous)
    assert {r["sha256"] for r in files.values()}.isdisjoint(r["sha256"] for r in previous.values())
    assert all(r["type"] == "single" for r in files.values())
    ref = {}
    for version, batch in paired(files, "single", ROOT, VERSIONS):
        c = Counter()
        for name, r in batch.items():
            n = int(r["frames"])
            assert n > 0 and ref.setdefault(name, n) == n
            assert not r["impact_s"] and not r["type"]
            events = int(r["guarded_events"])
            assert events >= 0
            c.update(n=1, frames=n, flags=int(events > 0), reports=events)
        print("Single-vehicle prefixes", version, dict(c))


def changes():
    hits = []
    for folder, version in zip((OLD, ROOT), VERSIONS, strict=True):
        hits.append(
            {
                r["name"]
                for r in rows(folder / f"holdout_{version}.csv")
                if any(0 < float(r["start"]) - e[0] <= 1.5 for e in json.loads(r["alarms"]))
            }
        )
    print("Early gains", sorted(hits[1] - hits[0]), "losses", sorted(hits[0] - hits[1]))


def pair_audit(root=ROOT, old=OLD, versions=VERSIONS, baseline_file="regression_results.csv"):
    marks = indexed(ROOT.parent / "v20/anchors.csv", "clip")
    baseline = {r["clip"]: r for r in rows(old / baseline_file) if r["type"]}
    assert len(baseline) == 24
    tau = indexed(ROOT.parent / "v14/anchors.csv")
    for folder, version, batch in (
        (old, versions[0], baseline),
        (root, versions[1], indexed(root / "side_results.csv", "clip")),
    ):
        assert batch.keys() == baseline.keys() == marks.keys()
        c = Counter()
        for name, r in batch.items():
            assert all(
                r[k] == baseline[name][k]
                for k in ("frames", "width", "height", "impact_s", "type", "region", "anchor_s")
            )
            check(r, True)
            mark = marks[name]
            c.update(identity(r, mark))
            c.update(n=1, localized=int(r["guarded_hit"]))
            if mark["ax"]:
                chosen = supported_pair(json.loads(r["alarms"]))
                x, y, u, v = json.loads(r["region"])
                valid = bool(
                    chosen
                    and match(boxes(r["boxes"]), chosen[2], mark)
                    and x <= chosen[3][0] <= u
                    and y <= chosen[3][1] <= v
                )
                c.update(reviewed=int(bool(chosen)), review_joint=int(valid))
        print("Side regression", version, dict(c))
        c = Counter()
        for r in rows(folder / f"holdout_{version}.csv"):
            if not r["anchor"]:
                continue
            chosen = supported_pair(
                e for e in json.loads(r["alarms"]) if 0 < float(r["start"]) - e[0] <= 1.5
            )
            valid = bool(chosen and match(boxes(r["boxes"]), chosen[2], tau[r["name"]]))
            c.update(marked=1, reviewed=int(bool(chosen)), correct=int(valid))
        print("Roundabout offline review", version, dict(c))


if __name__ == "__main__":
    controls()
    traffic(ROOT, OLD, VERSIONS, ("holdout", "normal", "openings"))
    changes()
    accident(ROOT, OLD, VERSIONS)
    openings()
    overlap(ROOT, VERSIONS, 1401)
    pair_audit()
    confirmation(ROOT, "v23")
