"""Audit v0.13 paired replays offline with the Python standard library."""

from collections import Counter
from pathlib import Path

from .attribution_report import count, measure
from .encounter_report import HISTORY, check, miss
from .occlusion_report import identity
from .pair_report import rows

ROOT = Path(__file__).parent / "v13"


def crashes():
    plan = rows(ROOT / "manifest.csv")
    old = [
        a
        for v in (*HISTORY, "v10", "v10/final", "v11", "v12", "v12/check")
        for a in rows(ROOT.parent / v / "manifest.csv")
    ]
    assert Counter(x["group"] for x in plan) == {"fresh": 32, "related": 11, "control": 16}
    for key, n in [("name", 11), ("sha256", 64)]:
        unique = {r[key][:n] for r in plan if r["group"] != "related"}
        assert len(unique) == 48 and unique.isdisjoint(a[key][:n] for a in old)
    assert len({p["sha256"] for p in plan}) == 59
    marks = {x["clip"]: x for x in rows(ROOT / "anchors.csv")}
    assert set(marks) == {Path(x["name"]).stem for x in plan if x["group"] != "control"}
    assert sum(bool(x["ax"]) for x in marks.values()) == 32
    result = []
    for version in ("v12", "v13"):
        data = rows(ROOT / (version + ".csv"))
        result.append(data)
        for a, b in zip(data, plan, strict=True):
            assert a["clip"] == Path(b["name"]).stem and a["group"] == b["group"]
            assert a["type"] == ("" if b["group"] == "control" else b["type"])
            check(a, bool(a["type"]))
            if a["type"]:
                assert int(marks[a["clip"]]["frame"]) < int(a["frames"])
        print(version, "N frames guarded pair review lead>=0.5s and pair audit")
        for group in ("fresh", "control", "related", "rear-end", "related-side"):
            sub = [
                a
                for a in data
                if group in (a["group"], a["type"])
                or (group == "related-side" and a["group"] == "related" and a["type"] == "t-bone")
            ]
            tally = sum((identity(r, marks[r["clip"]]) for r in sub if r["type"]), Counter())
            print(
                group,
                len(sub),
                *(count(sub, k) for k in ("frames", "guarded_hit", "pair_hit", "review_hit")),
                sum(float(a["guarded_lead"] or 0) >= 0.5 for a in sub),
                dict(tally),
            )
            if group in ("fresh", "rear-end"):
                print("location", dict(Counter(miss(r) for r in sub)))
    for a, b in zip(*result, strict=True):
        assert all(
            a[k] == b[k]
            for k in [
                "clip",
                "width",
                "height",
                "frames",
                "impact_s",
                "type",
                "boxes",
                "early",
                "region",
                "review_hit",
                "proposal_hit",
            ]
        )
    return [[r for r in data if r["group"] == "fresh"] for data in result]


def roundabouts():
    plan = rows(ROOT / "round_plan.csv")
    assert len({a["sha256"] for a in plan}) == len({a["name"] for a in plan}) == 160
    assert Counter(a["group"] for a in plan) == {"A": 66, "learn": 40, "B": 12, "C": 30, "D": 12}
    assert sum(int(a["rear"]) for a in plan if a["group"] == "C") == 9
    assert sum(int(a["dev"]) for a in plan if a["group"] == "A") == 28
    assert all(int(a["dev"]) == (a["group"] == "learn") for a in plan if a["group"] != "A")
    extra = rows(ROOT / "check.csv")
    combined = plan + extra
    assert len({r["name"] for r in combined}) == len({r["sha256"] for r in combined}) == 192
    assert all(r["group"] == "C" and float(r["start"]) >= 5 for r in extra)
    reference = rows(ROOT / "check_v12.csv")
    for version in ("v12", "auto"):
        data = rows(ROOT / f"check_{version}.csv")
        for a, b, c in zip(extra, data, reference, strict=True):
            assert a["name"] == b["name"] == c["name"]
            assert b["frames"] == c["frames"] and b["last_s"] == c["last_s"]
            assert float(a["start"]) <= float(b["last_s"]) + 0.1
            assert 0 <= int(b["early"]) <= int(b["window"]) <= min(1, int(b["alarms"]))
            assert 0 <= int(b["first_3s"]) <= min(1, int(b["alarms"]))
        print(
            version,
            "separate C N frames window early opening",
            len(data),
            *(count(data, k) for k in ["frames", "window", "early", "first_3s"]),
        )
    plan = [a for a in plan if a["group"] != "learn"]
    normal = rows(ROOT.parent / "v12/roundabout.csv")
    baseline = rows(ROOT / "round_v12.csv")
    for item, old, ref in zip(plan[:66], normal, baseline[:66], strict=True):
        assert item["sha256"] == old["sha256"]
        assert all(old[k] == ref[k] for k in ("frames", "name", "alarms", "pair_alarms"))
    for version in ["v12", "trial", "auto"]:
        data = rows(
            ROOT / ("trial/round_auto.csv" if version == "trial" else f"round_{version}.csv")
        )
        for a, b, r in zip(plan, data, baseline, strict=True):
            assert (
                a["name"] == b["name"] and b["frames"] == r["frames"] and b["last_s"] == r["last_s"]
            )
            assert 0 <= int(b["pair_alarms"]) <= int(b["alarms"])
            assert 0 <= int(b["early"]) <= int(b["window"]) <= min(1, int(b["alarms"]))
            if a["start"]:
                assert float(a["start"]) <= float(b["last_s"]) + 0.1
        print(version, "TAU N frames flagged alerts pairs window early")
        for g in ("A", "dev", "audit", "C", "rear", "B", "D"):
            sub = [
                r
                for a, r in zip(plan, data)
                if g == a["group"]
                or (a["group"] == "A" and g == ("dev" if int(a["dev"]) else "audit"))
                or (g == "rear" and a["group"] == "C" and int(a["rear"]))
            ]
            print(
                g,
                len(sub),
                count(sub, "frames"),
                sum(int(r["alarms"]) > 0 for r in sub),
                *(count(sub, k) for k in ["alarms", "pair_alarms", "window", "early"]),
            )


def regression():
    ua = rows(ROOT / "ua.csv")
    assert len(ua) == 3000
    for old, new in zip(rows(ROOT.parent / "v12/ua.csv"), ua, strict=True):
        assert all(old[k] == new[k] for k in old if k != "alarms")
    print("UA-DETRAC", *(count(ua, k) for k in ("pairs", "both", "stable", "switches", "alarms")))
    normal = rows(ROOT / "regression.csv")
    assert len(normal) == 99
    for a, b in zip(rows(ROOT.parent / "v12/regression.csv"), normal, strict=True):
        assert all(a[k] == b[k] for k in ["clip", "group", "frames"])
        check(b, False)
    print("HWID12", len(normal), count(normal, "frames"), count(normal, "guarded_hit"))


def round_timing():
    timings = rows(ROOT / "round_speed.csv")
    normal = rows(ROOT / "round_auto.csv")[:66:10]
    assert len(timings) == len(normal) == 7
    for ref, t in zip(normal, timings, strict=True):
        assert all(t[k] == ref[k] for k in ("name", "frames", "alarms"))
        assert float(t["fps"]) == int(t["frames"]) * 10**9 / int(t["elapsed_ns"])
        assert 0 <= int(t["over_budget"]) <= int(t["frames"])
    print(
        "Roundabout FPS",
        count(timings, "frames") * 10**9 / count(timings, "elapsed_ns"),
        "above 60",
        sum(float(t["fps"]) > 60 for t in timings),
        "late",
        count(timings, "over_budget"),
    )


if __name__ == "__main__":
    before, after = crashes()
    roundabouts()
    regression()
    for file, data in [("baseline", before), ("speed", after), ("repeat", after)]:
        measure(ROOT / (file + ".csv"), data)
    round_timing()
