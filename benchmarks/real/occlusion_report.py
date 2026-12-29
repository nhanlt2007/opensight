"""Validate the 0.11 video evaluation using the Python standard library."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

from .encounter_report import HISTORY, check, miss
from .pair_report import match, rows

ROOT = Path(__file__).parent / "v11"
GROUPS = {"fresh": 77, "dim": 37, "elevated": 45, "roadside": 14}


def plan():
    items = rows(ROOT / "manifest.csv")
    prior = [
        r for d in (*HISTORY, "v10", "v10/final") for r in rows(ROOT.parent / d / "manifest.csv")
    ]
    assert Counter(r["group"] for r in items) == GROUPS
    for field in ("name", "sha256"):
        keys = {r[field] for r in items}
        assert len(keys) == len(items) and keys.isdisjoint(r[field] for r in prior)
    ids = {r["name"][:11] for r in items}
    assert len(ids) == len(items) and ids.isdisjoint(r["name"][:11] for r in prior)
    marks = rows(ROOT / "anchors.csv")
    assert [r["clip"] for r in marks] == [Path(r["name"]).stem for r in items[:32]]
    assert sum(bool(a["ax"]) for a in marks) == 18
    assert sum(bool(a["earlier_frame"]) for a in marks) == 8
    return items, {a["clip"]: a for a in marks}


def boxes(raw):
    return {int(k): v for k, v in json.loads(raw).items()}


def identity(r, mark):
    t = float(r["impact_s"])
    alarms = json.loads(r["alarms"])
    assert len(alarms) == int(r["pair_window"])
    for ts, _, ids, _, bridged in alarms:
        assert 0 < t - ts <= 1.5 and len(set(ids)) == len(ids) == 2
        assert len(bridged) <= 1 and set(bridged) <= set(ids)
    if not mark["ax"]:
        assert r["pair_joint"] == r["compatible"] == ""
        return Counter()
    x, y, u, v = json.loads(r["region"])
    current = boxes(r["boxes"])
    assert set(json.loads(r["bridged"])) <= set(current)
    possible = any(match(current, ids, mark) for ids in combinations(current, 2))
    assert possible == bool(int(r["compatible"]))
    best = max(alarms, key=lambda a: a[1], default=None)
    ids = best[2] if best else []
    assert " ".join(map(str, ids)) == r["pair_ids"]
    valid = match(current, ids, mark)
    joint = valid and x <= best[3][0] <= u and y <= best[3][1] <= v
    assert int(r["pair_match"]) == valid and int(r["pair_joint"]) == joint
    tally = Counter(
        marked=1,
        possible=int(possible),
        issued=int(bool(best)),
        joint=int(joint),
        bridged_alarm=int(bool(best and best[4])),
        with_bridge=int(bool(json.loads(r["bridged"]))),
    )
    if mark["earlier_frame"]:
        assert int(mark["earlier_frame"]) < int(mark["frame"])
        early = {k: mark["early_" + k] for k in ("ax", "ay", "bx", "by")}
        prev = boxes(r["early"])
        tally.update(two_marks=1, both_times=int(joint and match(prev, ids, early)))
    return tally


def score(data, items, marks):
    counts = Counter()
    for r, it in zip(data, items, strict=True):
        assert r["clip"] == Path(it["name"]).stem and it["group"] == r["group"]
        check(r, r["group"] == "fresh")
        if r["clip"] in marks:
            counts.update(identity(r, marks[r["clip"]]))
    crashes = [r for r in data if r["type"]]
    assert Counter(r["type"] for r in crashes) == {
        "t-bone": 64,
        "head-on": 2,
        "rear-end": 3,
        "sideswipe": 8,
    }
    for name in (*GROUPS, "t-bone", "sideswipe", "rear-end", "head-on", "controls"):
        group = [
            r
            for r in data
            if name in (r["group"], r["type"]) or name == "controls" and not r["type"]
        ]
        print(
            name,
            len(group),
            "frames",
            sum(int(r["frames"]) for r in group),
            "guarded/pair/review",
            *(sum(int(r[p + "_hit"]) for r in group) for p in ("guarded", "pair", "review")),
        )
    print("identity", dict(counts))
    leads = [float(r["guarded_lead"]) for r in crashes if r["guarded_lead"]]
    print(
        "lead >= 0.5",
        sum(a >= 0.5 for a in leads),
        "median",
        median(leads),
        "early",
        sum(int(r["guarded_early"]) for r in crashes),
    )
    print("outcomes", dict(Counter(map(miss, crashes))))


def overlap(folder):
    ref = rows(folder / "ua-v10.csv")
    assert len(ref) == 3000
    for v in ("v10", "v11"):
        data = rows(folder / ("ua-" + v + ".csv"))
        alarms = set()
        scenes = Counter()
        for a, b in zip(ref, data, strict=True):
            for key in ("scene", "frame", "truth", "pairs", "sha256"):
                assert a[key] == b[key]
            scenes[b["scene"]] += 1
            assert int(b["frame"]) == scenes[b["scene"]]
            assert (len(b["sha256"]) == 64) == (b["frame"] == "125")
            assert 0 <= int(b["stable"]) <= int(b["both"]) <= int(b["pairs"])
            assert 0 <= int(b["bridge_matches"]) <= int(b["bridged"]) <= int(b["predicted"])
            assert 0 <= int(b["matched"]) <= min(int(b["truth"]), int(b["predicted"]))
            assert 0 <= int(b["switches"]) <= int(b["links"])
            if int(b["alarms"]):
                alarms.add(b["scene"])
        assert len(scenes) == 24 and set(scenes.values()) == {125}
        new = [r for r in data if r["scene"].split("_")[1] not in ("12", "34")]
        assert len(new) == 2750
        print(v, "UA new", {k: sum(int(r[k]) for r in new) for k in list(new[0])[2:-1]})
        print(
            v,
            "UA",
            {k: sum(int(r[k]) for r in data) for k in list(data[0])[2:-1]},
            "flagged",
            sorted(alarms),
        )


def normal(folder):
    current = rows(folder / "regression.csv")
    assert len(current) == 99
    for group in ("elevated", "street", "lowlight"):
        base = {a["clip"]: a for a in rows(ROOT.parent / "v10/final/v10" / (group + ".csv"))}
        subset = [a for a in current if a["group"] == group]
        assert len(subset) == len(base) and {r["clip"] for r in subset} == set(base)
        for r in subset:
            check(r, False)
            assert base[r["clip"]]["frames"] == r["frames"]
        print(
            "previous normal",
            group,
            len(base),
            sum(int(r["guarded_hit"]) for r in base.values()),
            [r["clip"] for r in subset if int(r["guarded_hit"])],
        )


def timing(folder, data):
    runs = rows(folder / "speed.csv")
    assert len(runs) == 9
    for sample in sorted({r["sample"] for r in runs}):
        items = [r for r in runs if r["sample"] == sample]
        assert sorted(r["run"] for r in items) == ["1", "2", "3"]
        assert all(int(r["frames"]) * 10**9 / int(r["ns"]) == float(r["fps"]) for r in items)
        print(sample, median(float(r["fps"]) for r in items))
    for name in ("crash-speed.csv", "parallel-speed.csv", "repeat-speed.csv"):
        print(name)
        summarize_speed(rows(folder / name), data)


def summarize_speed(times, data):
    for a, b in zip(times, [r for r in data if r["type"]], strict=True):
        assert all(a[k] == b[k] for k in ("clip", "frames", "width", "height"))
        assert a["collision_events"] == b["guarded_events"]
        assert int(a["frames"]) * 10**9 / int(a["elapsed_ns"]) == float(a["fps"])
    fps = sum(int(a["frames"]) for a in times) * 10**9 / sum(int(a["elapsed_ns"]) for a in times)
    print(
        "pooled",
        fps,
        "above 60",
        sum(float(a["fps"]) > 60 for a in times),
        "late",
        sum(int(a["over_budget"]) for a in times),
    )


def report(folder, skip_timing=False):
    items, marks = plan()
    base = rows(folder / "v10.csv")
    data = rows(folder / "v11.csv")
    for version, results in [("v10", base), ("v11", data)]:
        print(version)
        score(results, items, marks)
    for old, new in zip(base, data, strict=True):
        for key in (
            "clip",
            "width",
            "height",
            "frames",
            "type",
            "anchor_s",
            "impact_s",
            "review_events",
            "review_hit",
            "region",
        ):
            assert old[key] == new[key]
    print(
        "paired outcomes",
        dict(
            Counter(
                (a["guarded_hit"], b["guarded_hit"])
                for a, b in zip(base, data, strict=True)
                if b["type"]
            )
        ),
    )
    overlap(folder)
    normal(folder)
    if not skip_timing:
        timing(folder, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT)
    p.add_argument("--skip-timing", action="store_true")
    args = p.parse_args()
    report(args.folder, args.skip_timing)
