"""Recompute the 0.14 release comparisons offline with the standard library."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from .attribution_report import count
from .encounter_report import check
from .occlusion_report import identity
from .pair_report import match, rows

ROOT = Path(__file__).parent / "v14"
OLD = ROOT.parent / "v13"


def flagged(items):
    return sum(int(r["alarms"]) > 0 for r in items)


def samples():
    previous = rows(OLD / "round_plan.csv") + rows(OLD / "check.csv")
    development = [
        a for a in previous if a["group"] in ("A", "C", "learn") and a.get("rear") != "1"
    ]
    assert len(development) == 159
    new = []
    for group, n in [("holdout", 51), ("openings", 34), ("controls", 10)]:
        files = rows(ROOT / (group + ".csv"))
        assert len(files) == n
        new.extend(files)
        versions = [rows(ROOT / f"{group}_{v}.csv") for v in ("v13", "v14")]
        for label, a, b in zip(files, *versions, strict=True):
            assert label["name"] == a["name"] == b["name"]
            assert all(a[k] == b[k] for k in ["frames", "last_s"])
            assert int(a["frames"]) > 0 and not int(a["added"])
            if group == "holdout":
                assert float(label["start"]) <= float(a["last_s"]) + 0.1
            else:
                assert float(a["last_s"]) < 3
            for r in (a, b):
                assert 0 <= int(r["early"]) <= int(r["window"]) <= min(1, int(r["alarms"]))
                assert 0 <= int(r["pair_window"]) <= min(int(r["window"]), int(r["pairs"]))
                assert 0 <= int(r["pairs"]) <= int(r["alarms"])
                assert 0 <= int(r["added"]) <= int(r["alarms"])
                assert (r["opening"] != "") == (float(label.get("start") or 0) >= 5)
        for v, data in zip(("default", "recovery"), versions):
            openings = [r for r in data if r["opening"] != ""]
            print(
                group,
                v,
                len(data),
                "frames",
                count(data, "frames"),
                "flagged",
                flagged(data),
                "window early pair_window",
                *(count(data, k) for k in ["window", "early", "pair_window"]),
                "opening",
                count(openings, "opening"),
                "of",
                len(openings),
            )
        if group == "holdout":
            strata = rows(ROOT / "strata.csv")
            assert [a["name"] for a in strata] == [b["name"] for b in files]
            for key in ["vehicle_contact", "single", "cyclist", "conflict"]:
                indices = [i for i, r in enumerate(strata) if r["description_group"] == key]
                print(
                    key,
                    len(indices),
                    "default/recovery early window",
                    *[
                        [sum(int(data[i][k]) for i in indices) for k in ["early", "window"]]
                        for data in versions
                    ],
                )
            for k in ("early", "window"):
                print(k, "default/recovery", dict(Counter(a[k] + b[k] for a, b in zip(*versions))))
    for k in ["name", "sha256"]:
        assert len({r[k] for r in new}) == len(new)
        assert {r[k] for r in new}.isdisjoint(r[k] for r in previous)
    assert all(float(x["start"]) >= 5 for x in rows(ROOT / "openings.csv"))


def audit_pairs():
    marks = rows(ROOT / "anchors.csv")
    rear = rows(ROOT / "rear.csv")
    assert len(rear) == len({a["sha256"] for a in rear}) == 32
    expected = {
        "holdout": rows(ROOT / "holdout.csv"),
        "prior": [r for r in rows(OLD / "round_plan.csv") if r["rear"] == "1"],
        "rear": [r for r in rear if r["group"] == "fixed"],
    }
    assert len(marks) == 66
    for g, group in expected.items():
        assert [m["name"] for m in marks if m["group"] == g] == [a["name"] for a in group]
    for m in marks:
        coords = [m[k] for k in ("ax", "ay", "bx", "by")]
        assert not any(coords) or all(0 <= float(c) <= 1 for c in coords)
    usable = [a for a in marks if a["ax"]]
    assert len(usable) == 29
    baseline = rows(ROOT / "identity_v13.csv")
    for v in ("v13", "v14"):
        data = rows(ROOT / f"identity_{v}.csv")
        stats = {g: Counter() for g in expected}
        for m, x, ref in zip(usable, data, baseline, strict=True):
            assert m["name"] == x["name"] == ref["name"]
            assert x["boxes"] == ref["boxes"] and x["bridged"] == ref["bridged"]
            boxes = {int(k): b for k, b in json.loads(x["boxes"]).items()}
            assert set(json.loads(x["bridged"])) <= set(boxes)
            ts = float(m["ts"])
            pairs = json.loads(x["pairs"])
            for t, _, a, b in pairs:
                assert ts - 0.75 <= t <= ts + 0.35 and a != b
            best = max(pairs, key=lambda r: r[1], default=[])
            stats[m["group"]].update(
                marked=1,
                possible=int(any(match(boxes, ids, m) for ids in combinations(boxes, 2))),
                issued=int(bool(best)),
                top=int(match(boxes, best[2:], m)),
                any_match=int(any(match(boxes, r[2:], m) for r in pairs)),
            )
        for g, tally in stats.items():
            print(v, g, "identity", dict(tally))


def crashes():
    marks = {r["clip"]: r for r in rows(OLD / "anchors.csv")}
    plan = rows(OLD / "manifest.csv")
    assert len(plan) == 59
    for path in (OLD / "v13.csv", ROOT / "side.csv"):
        data = rows(path)
        for a, b in zip(plan, data, strict=True):
            assert Path(a["name"]).stem == b["clip"] and a["group"] == b["group"]
            assert (a["group"] == "control") == (not b["type"])
            check(b, bool(b["type"]))
        for g in ("fresh", "rear-end", "related", "control"):
            sub = [r for r in data if g in (r["group"], r["type"])]
            tally = sum((identity(r, marks[r["clip"]]) for r in sub if r["type"]), Counter())
            print(
                path.stem,
                g,
                len(sub),
                count(sub, "guarded_hit"),
                count(sub, "pair_hit"),
                dict(tally),
            )


def regression():
    for g, base in [
        ("normal", rows(OLD / "round_auto.csv")[:66]),
        ("highway", rows(OLD / "regression.csv")),
    ]:
        data = rows(ROOT / f"{g}_v14.csv")
        for a, b in zip(base, data, strict=True):
            assert a["frames"] == b["frames"]
            assert a.get("name", a.get("clip")) in (b["name"], Path(b["name"]).stem)
        print(
            g,
            len(data),
            count(data, "frames"),
            "default",
            flagged(base) if g == "normal" else count(base, "guarded_hit"),
            "recovery",
            flagged(data),
        )
    ua = rows(ROOT / "ua.csv")
    assert len(ua) == 3000
    for old, new in zip(rows(OLD / "ua.csv"), ua, strict=True):
        assert all(old[k] == new[k] for k in old if k != "alarms")
    print("UA-DETRAC", *(count(ua, k) for k in ("pairs", "both", "stable", "switches", "alarms")))


def timing(version, file):
    speed = rows(ROOT / file)
    for a, b in zip(rows(ROOT / f"holdout_{version}.csv"), speed, strict=True):
        assert all(a[k] == b[k] for k in a)
        assert 0 <= int(b["late"]) <= int(b["frames"])
        assert float(b["fps"]) == int(b["frames"]) * 1e9 / int(b["elapsed_ns"])
    for width in [320, 1920, 3840]:
        subset = [
            a
            for a, b in zip(speed, rows(ROOT / "strata.csv"), strict=True)
            if int(b["width"]) == width
        ]
        print(
            version,
            "source width",
            width,
            len(subset),
            count(subset, "frames"),
            count(subset, "frames") * 1e9 / count(subset, "elapsed_ns"),
        )
    n = count(speed, "frames")
    elapsed = count(speed, "elapsed_ns")
    print(
        version,
        "frames ns FPS",
        n,
        elapsed,
        n * 1e9 / elapsed,
        "above 60",
        sum(float(a["fps"]) > 60 for a in speed),
        "late",
        count(speed, "late"),
    )


if __name__ == "__main__":
    samples()
    audit_pairs()
    crashes()
    regression()
    timing("v13", "default_speed.csv")
    timing("v14", "speed.csv")
