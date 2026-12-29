"""Audit paired clip counts without requiring models, videos or third-party libraries."""

import csv
from math import hypot
from pathlib import Path

ROOT = Path(__file__).parent / "v08"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def match(boxes, ids, anchor):
    if len(set(ids)) != 2 or any(k not in boxes for k in ids):
        return False

    def inside(k, letter):
        x, y, u, v = boxes[k]
        a, b = float(anchor[letter + "x"]), float(anchor[letter + "y"])
        return (
            x <= a <= u
            and y <= b <= v
            and u > x
            and v > y
            and hypot((a - (x + u) / 2) / (u - x), (b - (y + v) / 2) / (v - y)) <= 0.5
        )

    i, j = ids
    return (inside(i, "a") and inside(j, "b")) or (inside(i, "b") and inside(j, "a"))


def score(events, impact, row, snapshots, anchor):
    out = {}
    for name, points in events.items():
        out[name + "_events"] = len(points)
        window = [p for p in points if 0 < impact - p[0] <= 1.5] if row else []
        out[name + "_window"] = len(window) if row else ""
        if row:
            x, y, u, v = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
            leads = [impact - t for t, i, j, *_ in window if x <= i <= u and y <= j <= v]
            out[name + "_hit"] = int(bool(leads))
            out[name + "_lead"] = max(leads, default="")
            out[name + "_early"] = int(any(impact - p[0] > 1.5 for p in points))
        else:
            out[name + "_hit"] = int(bool(points))
            out[name + "_lead"] = out[name + "_early"] = ""
        if name not in ("v07", "proposal", "pair"):
            continue
        for field in ("ids", "visible", "match", "joint", "top_lead", "any_match"):
            out[name + "_" + field] = ""
        if not anchor or not anchor["ax"]:
            continue
        boxes = snapshots[name]
        ranked = sorted((p for p in window if len(p[4]) == 2), key=lambda p: -p[3])
        ids = ranked[0][4] if ranked else ()
        out[name + "_ids"] = " ".join(map(str, ids))
        out[name + "_visible"] = int(bool(ids) and all(k in boxes for k in ids))
        out[name + "_match"] = int(match(boxes, ids, anchor))
        out[name + "_any_match"] = int(any(match(boxes, p[4], anchor) for p in ranked))
        out[name + "_joint"] = int(
            bool(ranked)
            and x <= ranked[0][1] <= u
            and y <= ranked[0][2] <= v
            and match(boxes, ids, anchor)
        )
        out[name + "_top_lead"] = impact - ranked[0][0] if ranked else ""
    return out


def report(folder=ROOT):
    from collections import Counter

    plan = rows(ROOT / "manifest.csv")
    train = rows(ROOT / "train.csv")
    scored = [row for row in plan if row["group"] != "excluded"]
    old = [
        a
        for version in ("v06", "v07", "v07/final")
        for a in rows(ROOT.parent / version / "manifest.csv")
    ]
    assert len(train) == len({r["clip"] for r in train}) == 499
    assert len({r["sha256"] for r in plan}) == len(plan) == 289
    assert len(scored) == 128
    assert {r["sha256"] for r in plan}.isdisjoint(r["sha256"] for r in old)
    assert {Path(r["name"]).stem for r in plan}.isdisjoint(r["clip"] for r in train)
    sources = [r["name"][:11] for r in scored if r["group"] in ("fresh", "control")]
    assert len(set(sources)) == len(sources) == 80
    assert set(sources).isdisjoint(r["clip"][:11] for r in train)
    assert set(sources).isdisjoint(
        r["name"][:11] for r in old if r["group"] in ("old", "fresh", "control")
    )
    anchors = {r["clip"]: r for r in rows(ROOT / "anchors.csv")}
    assert len(anchors) == 32 and sum(bool(a["ax"]) for a in anchors.values()) == 20
    policies = ("v07", "guarded", "review", "pair", "proposal")
    print("group", "N", "frames", *policies)

    def summary(name, items):
        print(
            name,
            len(items),
            sum(int(r["frames"]) for r in items),
            *(sum(int(r[p + "_hit"]) for r in items) for p in policies),
        )

    groups = [("fresh", 64), ("control", 16), ("elevated", 48)]
    if folder == ROOT or (folder / "excluded.csv").exists():
        groups.append(("excluded", 161))
    highway = []
    for group, n in groups:
        items = rows(folder / (group + ".csv"))
        assert len(items) == n
        assert [r["clip"] for r in items] == [
            Path(r["name"]).stem for r in plan if r["group"] == group
        ]
        summary(group, items)
        if group in ("elevated", "excluded"):
            highway.extend(items)
        for r in items:
            assert int(r["frames"]) > 0 and 0 <= int(r["focus"]) <= int(r["frames"])
            assert int(r["guarded_events"]) == int(r["v07_events"]) + int(r["pair_events"])
            assert int(r["guarded_hit"]) == max(int(r["v07_hit"]), int(r["pair_hit"]))
            assert int(r["pair_hit"]) <= int(r["proposal_hit"])
            for key in policies:
                hit = int(r[key + "_hit"])
                events = int(r[key + "_events"])
                assert hit in (0, 1) and events >= hit
                if group == "fresh":
                    assert hit <= int(r[key + "_window"]) <= events
                    assert bool(hit) == bool(r[key + "_lead"])
                    if hit:
                        assert 0 < float(r[key + "_lead"]) <= 1.5
                else:
                    assert hit == int(events > 0)
        if group != "fresh":
            continue
        assert Counter(r["type"] for r in items) == {"rear-end": 32, "sideswipe": 16, "t-bone": 16}
        for kind in ("rear-end", "sideswipe", "t-bone"):
            summary(kind, [r for r in items if r["type"] == kind])
        rear = {r["clip"]: r for r in items if r["type"] == "rear-end"}
        assert rear.keys() == anchors.keys()
        marked = [r for k, r in rear.items() if anchors[k]["ax"]]
        for key in ("v07", "proposal", "pair"):
            for r in marked:
                assert (
                    0
                    <= int(r[key + "_joint"])
                    <= int(r[key + "_match"])
                    <= int(r[key + "_visible"])
                    <= bool(r[key + "_ids"])
                )
                assert int(r[key + "_joint"]) <= int(r[key + "_hit"])
                assert int(r[key + "_match"]) <= int(r[key + "_any_match"])
            print(
                key,
                "of",
                len(marked),
                "IDs, visible, matched, joint:",
                *(
                    sum(
                        int(bool(r[key + "_ids"])) if field == "ids" else int(r[key + "_" + field])
                        for r in marked
                    )
                    for field in ("ids", "visible", "match", "joint")
                ),
            )
        audit = rows(folder / "audit.csv")
        assert len(audit) == len(rear) and {r["clip"] for r in audit} == rear.keys()
        for r in audit:
            a = rear[r["clip"]]
            assert int(r["proposals"]) == int(a["proposal_window"])
            assert int(r["alarms"]) == int(a["pair_window"])
            assert bool(int(r["localized"])) == bool(int(a["proposal_hit"]))
            assert (r["guarded"] == "hit") == bool(int(a["guarded_hit"]))
            assert bool(r["anchor"]) == bool(anchors[r["clip"]]["ax"])
        print(Counter(r["guarded"] for r in audit))
        print(Counter(r["anchor"] for r in audit if r["anchor"]))

    if len(highway) == 209:
        summary("all HWID12", highway)
    timing = rows(ROOT / "speed.csv")
    assert len(timing) == 9
    for name in sorted({r["sample"] for r in timing}):
        samples = [r for r in timing if r["sample"] == name]
        assert sorted(r["run"] for r in samples) == ["1", "2", "3"]
        for r in samples:
            assert int(r["frames"]) * 10**9 / int(r["ns"]) == float(r["fps"])
            assert 0 <= int(r["over_budget"]) <= int(r["frames"])
        print(name, "median CPU FPS", sorted(float(r["fps"]) for r in samples)[1])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT)
    report(parser.parse_args().folder)
