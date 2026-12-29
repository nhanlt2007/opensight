"""Check the 0.10 paired ledgers without models or external dependencies."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

from .pair_report import match, rows

ROOT = Path(__file__).parent / "v10"
GROUPS = {"fresh": 64, "elevated": 18, "street": 68, "lowlight": 9}
HISTORY = ("v06", "v07", "v07/final", "v08", "v09", "v09/final", "v09/check")


def validate_plan(final=False):
    root = ROOT / "final" if final else ROOT
    plan = rows(root / "manifest.csv")
    assert Counter(r["group"] for r in plan) == (
        {"fresh": 64, "elevated": 22, "street": 71, "lowlight": 6} if final else GROUPS
    )
    prior = {k: rows(ROOT.parent / k / "manifest.csv") for k in HISTORY}
    if final:
        prior["v10"] = rows(ROOT / "manifest.csv")
    for field in ("sha256", "name"):
        current = {r[field] for r in plan}
        assert len(current) == len(plan)
        assert current.isdisjoint(r[field] for group in prior.values() for r in group)
    ids = {r["name"][:11] for r in plan if r["group"] == "fresh"}
    assert len(ids) == GROUPS["fresh"]
    assert ids.isdisjoint(
        r["name"][:11]
        for group in prior.values()
        for r in group
        if r["group"] in ("old", "fresh", "control")
    )
    fit = rows(ROOT / "fit.csv")
    assert len(fit) == len({r["clip"] for r in fit}) == 1009
    allowed = {(v, r["group"], r["name"]) for v in HISTORY[:4] for r in prior[v]}
    assert all((r["version"], r["group"], r["clip"]) in allowed for r in fit)
    anchors = rows(root / "anchors.csv")
    assert len(anchors) == len({r["clip"] for r in anchors}) == (24 if final else 32)
    assert sum(bool(a["ax"]) for a in anchors) == (18 if final else 21)
    assert {a["clip"] for a in anchors} <= {
        Path(r["name"]).stem for r in plan if r["group"] == "fresh"
    }
    for a in anchors:
        coords = [a[k] for k in ("ax", "ay", "bx", "by")]
        assert not any(coords) or all(0 <= float(c) <= 1 for c in coords)
    return plan, anchors


def check(row, positive):
    assert 0 < int(row["frames"]) <= int(row["declared_frames"]) + 2
    for policy in ("guarded", "ungated", "pair", "proposal", "review"):
        count = int(row[policy + "_events"])
        hit = int(row[policy + "_hit"])
        assert hit in (0, 1) and hit <= count
        if positive:
            assert hit <= int(row[policy + "_window"]) <= count
            lead = float(row[policy + "_lead"] or 0)
            assert hit == int(0 < lead <= 1.5)
        else:
            assert hit == int(count > 0)
    assert int(row["pair_events"]) <= int(row["guarded_events"]) <= int(row["ungated_events"])
    assert int(row["pair_hit"]) <= int(row["guarded_hit"]) <= int(row["ungated_hit"])


def miss(r):
    if int(r["guarded_hit"]):
        return "hit"
    if not int(r["proposal_window"]):
        return "no_proposal"
    return "unconfirmed" if int(r["proposal_hit"]) else "outside"


def audit_pairs(anchors, records, folder):
    count = Counter()
    audit = rows(folder / "audit.csv")
    for ref, item in zip(anchors, audit, strict=True):
        assert ref["clip"] == item["clip"]
        row = records[item["clip"]]
        assert row["proposal_window"] == item["proposals"] and row["pair_window"] == item["alarms"]
        assert item["guarded"] == miss(row)
        x, y, u, v = json.loads(item["impact_region"])
        assert 0 <= x < u <= 1 and 0 <= y < v <= 1
        if item["top_ids"]:
            i, j = float(item["top_x"]), float(item["top_y"])
            assert int(item["top_in_region"]) == int(x <= i <= u and y <= j <= v)
        else:
            assert item["top_x"] == item["top_y"] == item["top_in_region"] == ""
        if not ref["ax"]:
            assert row["pair_joint"] == row["compatible"] == ""
            continue
        boxes = {int(k): box for k, box in json.loads(item["tracked_boxes"]).items()}
        ids = [int(v) for v in item["top_ids"].split()]
        assert item["top_ids"] == row["pair_ids"]
        assert len(boxes) == int(item["anchor_boxes"])
        possible = any(match(boxes, p, ref) for p in combinations(boxes, 2))
        assert possible == bool(int(row["compatible"]))
        valid = match(boxes, ids, ref)
        assert valid == bool(int(row["pair_match"]))
        joint = valid and item["top_in_region"] == "1"
        assert joint == bool(int(row["pair_joint"]))
        if ids:
            assert len(set(ids)) == len(ids) == 2 and 0 < float(row["pair_top_lead"]) <= 1.5
            assert all(0 <= float(item[k]) <= 1 for k in ("top_x", "top_y"))
        count.update(
            {
                "marked": 1,
                "compatible": int(possible),
                "issued": int(bool(ids)),
                "match": int(valid),
                "joint": int(joint),
            }
        )
    print("attribution", dict(count))


def summary(name, data):
    print(
        name,
        len(data),
        "frames",
        sum(int(r["frames"]) for r in data),
        "guarded/pair/review",
        *(sum(int(r[k + "_hit"]) for r in data) for k in ("guarded", "pair", "review")),
    )


def report(folder=ROOT, timing=True, final=False):
    print("Release" if final else "Development")
    plan, anchors = validate_plan(final)
    baseline = {}
    for version in ("v09", "v10"):
        records = {}
        normals = []
        print(version)
        for g in GROUPS:
            data = rows(folder / version / (g + ".csv"))
            assert [r["clip"] for r in data] == [
                Path(r["name"]).stem for r in plan if r["group"] == g
            ]
            for r in data:
                check(r, g == "fresh")
                records[r["clip"]] = r
                if baseline:
                    ref = baseline[r["clip"]]
                    for field in (
                        "frames",
                        "impact_s",
                        "type",
                        "width",
                        "height",
                        "fps",
                        "anchor_s",
                        "compatible",
                        "review_hit",
                        "review_events",
                        "review_lead",
                    ):
                        assert ref[field] == r[field], (field, r["clip"])
            summary(g, data)
            if g != "fresh":
                normals.extend(data)
                continue
            types = Counter(r["type"] for r in data)
            assert types == (
                {"sideswipe": 8, "t-bone": 56}
                if final
                else {"rear-end": 2, "head-on": 2, "sideswipe": 16, "t-bone": 44}
            )
            for k in types:
                summary(k, [r for r in data if r["type"] == k])
            print(
                "lead >= 0.5 / early / any in window",
                sum(float(r["guarded_lead"] or 0) >= 0.5 for r in data),
                sum(int(r["guarded_early"]) for r in data),
                sum(int(r["guarded_window"]) > 0 for r in data),
            )
            print("outcomes", dict(Counter(map(miss, data))))
            audit_pairs(anchors, records, folder / version)
        summary("all normal", normals)
        if baseline:
            for positive in (True, False):
                print(
                    "paired",
                    "crash" if positive else "normal",
                    dict(
                        Counter(
                            (baseline[k]["guarded_hit"], r["guarded_hit"])
                            for k, r in records.items()
                            if bool(r["type"]) == positive
                        )
                    ),
                )
        else:
            baseline = records
    if not timing:
        return
    speeds = rows(folder / "speed.csv")
    assert len(speeds) == 9
    for name in sorted({r["sample"] for r in speeds}):
        runs = [r for r in speeds if r["sample"] == name]
        assert sorted(r["run"] for r in runs) == ["1", "2", "3"]
        for a in runs:
            assert int(a["frames"]) * 10**9 / int(a["ns"]) == float(a["fps"])
        print(name, median(float(a["fps"]) for a in runs))
    clips = rows(folder / "crash-speed.csv")
    for a, r in zip(clips, rows(folder / "v10/fresh.csv"), strict=True):
        assert (
            a["clip"] == r["clip"]
            and a["frames"] == r["frames"]
            and a["collision_events"] == r["guarded_events"]
        )
        assert int(a["frames"]) * 10**9 / int(a["elapsed_ns"]) == float(a["fps"])
    print(
        "pooled",
        sum(int(a["frames"]) for a in clips) * 10**9 / sum(int(a["elapsed_ns"]) for a in clips),
        "above 60",
        sum(float(a["fps"]) > 60 for a in clips),
        "late frames",
        sum(int(a["over_budget"]) for a in clips),
    )


def regression(folder):
    prior = rows(ROOT.parent / "v09/check/v09/fresh.csv")
    current = rows(folder / "regression/fresh.csv")
    print("Retrospective on 0.9 files")
    for old, new in zip(prior, current, strict=True):
        check(new, True)
        for key in ("clip", "frames", "type", "impact_s", "compatible", "review_hit"):
            assert old[key] == new[key]
    for v, data in [("v09", prior), ("v10", current)]:
        rear = [r for r in data if r["type"] == "rear-end"]
        marked = [r for r in rear if r["pair_joint"]]
        assert (len(data), len(rear), len(marked)) == (48, 16, 10)
        summary(v, data)
        summary(v + " rear-end", rear)
        print("rear-end marked", len(marked), "joint", sum(int(r["pair_joint"]) for r in marked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()
    report(args.folder, not args.skip_timing)
    report(args.folder / "final", not args.skip_timing, True)
    regression(args.folder)
