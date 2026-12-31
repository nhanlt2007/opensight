"""Recompute paired 0.24 results without videos, models or third-party packages."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from .advance_report import indexed
from .consensus_report import (
    control_stats,
    manifest,
    overlap,
    tad,
    traffic,
)
from .pair_report import match, rows
from .sustained_report import pair_audit

ROOT = Path(__file__).parent / "v24"
OLD = ROOT.parent / "v23"
VERSIONS = ("v23", "v24")


def controls():
    plan = manifest(ROOT / "carmel.csv", 90)
    prior = [r for n in range(17, 24) for r in rows(ROOT.parent / f"v{n}/carmel.csv")]
    prior.extend(rows(ROOT.parent / "v21/events.csv"))
    assert Counter(r["label"] for r in plan.values()) == {"0": 90}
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


def previous():
    info = {r["name"]: r for r in rows(OLD / "carmel.csv") if r["label"] == "0"}
    before = {
        r["name"]: r
        for r in rows(OLD / "carmel_results.csv")
        if r["name"] in info and r["version"] == "v23"
    }
    after = indexed(ROOT / "prior_results.csv")
    assert before.keys() == after.keys() == info.keys() and len(info) == 90
    assert all(r["version"] == "v24" for r in after.values())
    sets = []
    for batch in (before, after):
        flags = set()
        for name, r in batch.items():
            assert int(r["frames"]) == 200 and r["last_ms"] == before[name]["last_ms"]
            events = json.loads(r["alerts"])
            for t, ids, hidden in events:
                assert (
                    0 <= t <= int(r["last_ms"])
                    and len(set(ids)) == len(ids) == 2
                    and set(hidden) <= set(ids)
                )
            if events:
                flags.add(name)
        sets.append(flags)
    a, b = sets
    print("Prior controls", len(a), len(b), "cleared", len(a - b), "added", len(b - a))
    for cam in sorted({r["camera"] for r in info.values()}):
        cohort = {k for k, v in info.items() if v["camera"] == cam}
        print(
            "Prior",
            cam,
            len(cohort),
            len(a & cohort),
            len(b & cohort),
            "cleared",
            len((a - b) & cohort),
        )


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


def attribution(version, folder):
    """Separate tracking misses from ranking errors. Marks never enter inference."""
    marks = indexed(ROOT.parent / "v14/anchors.csv")
    groups = indexed(ROOT.parent / "v14/strata.csv")
    outcomes = Counter()
    strata = Counter()
    for r in rows(folder / f"holdout_{version}.csv"):
        name = r["name"]
        start = float(r["start"])
        early = [a for a in json.loads(r["alarms"]) if 0 < start - a[0] <= 1.5]
        group = groups[name]["description_group"]
        strata[(group, "total")] += 1
        strata[(group, "early")] += int(bool(early))
        if not r["anchor"]:
            continue
        boxes = {int(k): b for k, b in json.loads(r["boxes"]).items()}
        mark = marks[name]
        ranked = sorted((a for a in early if a[2]), key=lambda a: -a[1])
        if not any(match(boxes, ids, mark) for ids in combinations(boxes, 2)):
            key = "no_matching_boxes"
        elif not ranked:
            key = "no_early_pair"
        elif match(boxes, ranked[0][2], mark):
            key = "top_correct"
        elif any(match(boxes, a[2], mark) for a in ranked):
            key = "lower_rank"
        else:
            key = "other_pair"
        outcomes[key] += 1
    assert sum(outcomes.values()) == 19
    print("Early attribution", version, dict(outcomes))
    print("Timing by description", version, dict(strata))


if __name__ == "__main__":
    controls()
    previous()
    traffic(ROOT, OLD, VERSIONS, ("holdout", "openings", "normal"))
    changes()
    for version, folder in zip(VERSIONS, (OLD, ROOT), strict=True):
        attribution(version, folder)
    pair_audit(ROOT, OLD, VERSIONS, "side_results.csv")
    overlap(ROOT, VERSIONS, 1526, earlier=False)
    tad(ROOT, VERSIONS, ("v22/additional",))
