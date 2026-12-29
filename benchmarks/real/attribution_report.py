"""Verify release ledgers, re-score visual identity and report paired outcomes offline."""

from collections import Counter
from pathlib import Path

from .encounter_report import HISTORY, check, miss
from .occlusion_report import identity
from .pair_report import rows

ROOT = Path(__file__).parent / "v12"


def count(items, field):
    return sum(int(r[field]) for r in items)


def verify_manifest():
    old = [
        r
        for k in (*HISTORY, "v10", "v10/final", "v11")
        for r in rows(ROOT.parent / k / "manifest.csv")
    ]
    dev = rows(ROOT / "development.csv")
    assert len(dev) == len({r["name"] for r in dev}) == 628
    assert {(r["name"], r["sha256"]) for r in dev} <= {(r["name"], r["sha256"]) for r in old}
    first = rows(ROOT / "manifest.csv")
    second = rows(ROOT / "check/manifest.csv")
    assert len(first) == 133 and len(second) == 56
    assert Counter(r["group"] for r in first) == {
        "fresh": 85,
        "elevated": 25,
        "roadside": 8,
        "dim": 15,
    }
    assert sum(r["group"] == "fresh" for r in second) == 32
    for key, n in [("name", 11), ("sha256", 64)]:
        current = {r[key][:n] for r in first + second}
        assert len(current) == 189 and current.isdisjoint(r[key][:n] for r in old)
    return first, second


def evaluate(folder, plan, filename):
    data = rows(folder / filename)
    anchors = rows(folder / "anchors.csv")
    assert [a["clip"] for a in anchors] == [Path(f["name"]).stem for f in plan[: len(anchors)]]
    marks = {r["clip"]: r for r in anchors}
    for r, item in zip(data, plan, strict=True):
        assert r["clip"] == Path(item["name"]).stem and r["group"] == item["group"]
        check(r, item["group"] == "fresh")
        if item["group"] == "fresh":
            assert r["type"] and float(r["impact_s"]) > 0
        else:
            assert not r["type"]
        if r["clip"] in marks:
            assert int(marks[r["clip"]]["frame"]) < int(r["frames"])
    print(folder.name, filename, "N frames guarded pair review lead>=0.5")
    for group in (
        "fresh",
        "rear-end",
        "head-on",
        "sideswipe",
        "t-bone",
        "short-rear",
        "controls",
        "elevated",
        "roadside",
        "dim",
    ):
        sub = [
            r
            for r in data
            if group in (r["type"], r["group"])
            or (group == "controls" and r["group"] != "fresh")
            or (group == "short-rear" and r["type"] == "rear-end" and float(r["impact_s"]) < 1.5)
        ]
        if not sub:
            continue
        ids = sum((identity(r, marks[r["clip"]]) for r in sub if r["clip"] in marks), Counter())
        print(
            group,
            len(sub),
            *(count(sub, k) for k in ["frames", "guarded_hit", "pair_hit", "review_hit"]),
            sum(float(r["guarded_lead"] or 0) >= 0.5 for r in sub),
            dict(ids),
        )
    print("location outcomes", dict(Counter(miss(r) for r in data if r["type"])))
    return data


def measure(path, records):
    timings = rows(path)
    for t, r in zip(timings, records, strict=True):
        assert all(t[k] == r[k] for k in ["clip", "width", "height", "frames"])
        assert t["collision_events"] == r["guarded_events"]
        assert float(t["fps"]) == int(t["frames"]) * 10**9 / int(t["elapsed_ns"])
        assert 0 <= int(t["over_budget"]) <= int(t["frames"])
    print(
        path.name,
        "FPS",
        count(timings, "frames") * 10**9 / count(timings, "elapsed_ns"),
        "above 60",
        sum(float(t["fps"]) > 60 for t in timings),
        "late",
        count(timings, "over_budget"),
    )


def main():
    first, second = verify_manifest()
    for folder, plan in [(ROOT, first), (ROOT / "check", second)]:
        before = evaluate(folder, plan, "v11.csv")
        if folder == ROOT:
            evaluate(folder, plan, "trial.csv")
        after = evaluate(folder, plan, "v12.csv")
        for a, b in zip(before, after, strict=True):
            assert all(
                a[k] == b[k]
                for k in (
                    "clip",
                    "frames",
                    "type",
                    "width",
                    "height",
                    "impact_s",
                    "region",
                    "boxes",
                    "early",
                )
            )
        print(
            "paired location",
            dict(
                Counter(
                    (a["guarded_hit"], b["guarded_hit"]) for a, b in zip(before, after) if a["type"]
                )
            ),
        )
        if folder == ROOT:
            measure(folder / "baseline.csv", [r for r in before if r["type"]])
        for name in ["speed.csv", "repeat.csv"] if folder == ROOT else ["speed.csv"]:
            measure(folder / name, [r for r in after if r["type"]])
    overlap = rows(ROOT / "ua.csv")
    assert len(overlap) == 3000
    for old, new in zip(rows(ROOT.parent / "v11/ua-v11.csv"), overlap, strict=True):
        assert all(old[k] == new[k] for k in old if k != "alarms")
    print(
        "UA-DETRAC", *(count(overlap, k) for k in ("pairs", "both", "stable", "switches", "alarms"))
    )
    before = rows(ROOT.parent / "v11/regression.csv")
    normal = rows(ROOT / "regression.csv")
    assert len(normal) == 99
    for a, b in zip(before, normal, strict=True):
        assert all(a[k] == b[k] for k in ["clip", "frames", "group"])
        check(b, False)
    for group in sorted({r["group"] for r in normal}):
        records = [r for r in normal if r["group"] == group]
        print("HWID12", group, len(records), count(records, "guarded_hit"))
    other = rows(ROOT / "roundabout.csv")
    assert len(other) == len({r["sha256"] for r in other}) == 66
    assert {r["name"][:-4]: r["frames"] for r in other} == {
        r["clip"]: r["frames"] for r in rows(ROOT.parent / "normal.csv")
    }
    print(
        "Roundabout-TAU",
        len(other),
        count(other, "frames"),
        sum(int(r["alarms"]) > 0 for r in other),
    )


if __name__ == "__main__":
    main()
