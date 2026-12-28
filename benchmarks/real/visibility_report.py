"""Verify the v0.9 cohort, paired crash localization, visibility and CPU measurements."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from .pair_report import rows

ROOT = Path(__file__).parent / "v09"
GROUPS = {"fresh": 64, "elevated": 28, "street": 100, "lowlight": 10}
VERSIONS = ("v08", "v09")


FINAL = {"fresh": 64, "street": 73, "elevated": 18, "lowlight": 7}


CHECK = {"fresh": 48, "street": 44, "elevated": 16, "lowlight": 3}


def validate_plan(second=False, release=False):
    root = ROOT / "check" if release else ROOT / "final" if second else ROOT
    plan = rows(root / "manifest.csv")
    assert Counter(r["group"] for r in plan) == (CHECK if release else FINAL if second else GROUPS)
    assert len(plan) == len({r["sha256"] for r in plan}) == len({r["name"] for r in plan})
    past = [
        r
        for k in ("v06", "v07", "v07/final", "v08")
        for r in rows(ROOT.parent / k / "manifest.csv")
    ]
    if second:
        past.extend(rows(ROOT / "manifest.csv"))
    if release:
        past.extend(rows(ROOT / "final/manifest.csv"))
    assert {a["sha256"] for a in plan}.isdisjoint(a["sha256"] for a in past)
    assert {a["name"] for a in plan}.isdisjoint(a["name"] for a in past)
    fit = rows(ROOT / "fit.csv")
    assert len(fit) == len({r["clip"] for r in fit}) == 720
    assert {a["clip"] for a in fit} <= {a["name"] for a in past}
    ids = {r["name"][:11] for r in plan if r["group"] == "fresh"}
    assert len(ids) == (48 if release else 64)
    assert ids.isdisjoint(a["name"][:11] for a in past if a["group"] in ("old", "control", "fresh"))
    anchors = rows(root / "anchors.csv")
    assert len(anchors) == (16 if release else 20 if second else 28) and sum(
        bool(a["ax"]) for a in anchors
    ) == (10 if release else 13 if second else 16)
    for a in anchors:
        values = [a[k] for k in ("ax", "ay", "bx", "by")]
        assert not any(values) or all(0 <= float(x) <= 1 for x in values)
    return plan, {a["clip"]: a for a in anchors}


def check(row, positive):
    assert int(row["frames"]) > 0 and 0 <= int(row["focus"]) <= int(row["frames"])
    policies = ["guarded", "pair", "review", "proposal"]
    if "ungated_hit" in row:
        policies.append("ungated")
        for key in ("events", "hit"):
            assert int(row["guarded_" + key]) <= int(row["ungated_" + key])
    for policy in policies:
        n = int(row[policy + "_events"])
        hit = int(row[policy + "_hit"])
        assert hit in (0, 1) and hit <= n
        if positive:
            assert hit <= int(row[policy + "_window"]) <= n
            lead = float(row[policy + "_lead"] or 0)
            assert hit == int(0 < lead <= 1.5) and 0 <= lead <= 1.5
        else:
            assert hit == int(n > 0)
    for field in ("events", "hit"):
        assert int(row["pair_" + field]) <= min(
            int(row[k + "_" + field]) for k in ("guarded", "proposal")
        )


def summary(name, items):
    print(
        name,
        len(items),
        "frames",
        sum(int(r["frames"]) for r in items),
        "guarded / pair / any proposal / review",
        *(
            sum(int(r[key + "_hit"]) for r in items)
            for key in ("guarded", "pair", "proposal", "review")
        ),
    )


def trial(folder, second=False, release=False):
    plan, anchors = validate_plan(second, release)
    groups = CHECK if release else FINAL if second else GROUPS
    data = {}
    for version in VERSIONS:
        print(version)
        normals = []
        for group in groups:
            if second and version == "v08" and group != "fresh":
                continue
            group_rows = rows(folder / version / (group + ".csv"))
            assert [r["clip"] for r in group_rows] == [
                Path(a["name"]).stem for a in plan if a["group"] == group
            ]
            for r in group_rows:
                check(r, group == "fresh")
                if version == "v09" and (not second or group == "fresh"):
                    prior = data[r["clip"]]
                    for k in (
                        "frames",
                        "width",
                        "height",
                        "fps",
                        "type",
                        "impact_s",
                        "anchor_s",
                        "review_hit",
                        "review_events",
                        "review_lead",
                    ):
                        assert r[k] == prior[k], (r["clip"], k)
                else:
                    data[r["clip"]] = r
            summary(group, group_rows)
            if second and version == "v09":
                print("before dim check", sum(int(a["ungated_hit"]) for a in group_rows))
            if group != "fresh":
                normals.extend(group_rows)
                continue
            counts = (
                {"rear-end": 20, "sideswipe": 16, "t-bone": 16, "head-on": 12}
                if second
                else {
                    "rear-end": 28,
                    "sideswipe": 18,
                    "t-bone": 18,
                }
            )
            if release:
                counts = {"rear-end": 16, "head-on": 4, "sideswipe": 12, "t-bone": 16}
            assert Counter(r["type"] for r in group_rows) == counts
            for kind in counts:
                summary(kind, [a for a in group_rows if a["type"] == kind])
            print(
                "lead>=0.5 / early / any in window",
                sum(float(a["guarded_lead"] or 0) >= 0.5 for a in group_rows),
                sum(int(a["guarded_early"]) for a in group_rows),
                sum(int(a["guarded_window"]) > 0 for a in group_rows),
            )
            assert {a["clip"] for a in group_rows if a["type"] == "rear-end"} == anchors.keys()
            marked = [a for a in group_rows if anchors.get(a["clip"], {}).get("ax")]
            print("both boxes", sum(int(a["compatible"]) for a in marked), "of", len(marked))
            for k in ("pair", "proposal"):
                for a in marked:
                    assert (
                        0
                        <= int(a[k + "_joint"])
                        <= int(a[k + "_match"])
                        <= int(a["compatible"])
                        <= 1
                    )
                    assert int(a[k + "_match"]) <= int(a[k + "_visible"]) <= bool(a[k + "_ids"])
                    assert int(a[k + "_joint"]) <= int(a[k + "_hit"])
                print(
                    k,
                    "IDs / visible / match / joint",
                    sum(bool(a[k + "_ids"]) for a in marked),
                    *(
                        sum(int(a[k + "_" + f]) for a in marked)
                        for f in ("visible", "match", "joint")
                    ),
                )
        if normals:
            summary("all HWID12", normals)


def report(folder):
    print("Trial 1")
    trial(folder)
    print("Trial 2")
    trial(folder / "final", True)
    print("Release check")
    trial(folder / "check", True, True)
    release = folder / "check/v09"
    cases = rows(release / "fresh.csv")
    print(
        "paired hit matrix",
        Counter(
            (r["guarded_hit"], s["guarded_hit"])
            for r, s in zip(rows(folder / "check/v08/fresh.csv"), cases, strict=True)
        ),
    )

    def decision(row):
        if int(row["guarded_hit"]):
            return "hit"
        if not int(row["proposal_window"]):
            return "no_proposal"
        return "unconfirmed" if int(row["proposal_hit"]) else "outside"

    print("crash audit", Counter(map(decision, cases)))
    audit = rows(release / "audit.csv")
    for item, r in zip(audit, (a for a in cases if a["type"] == "rear-end"), strict=True):
        assert item["clip"] == r["clip"] and item["guarded"] == decision(r)
        assert item["proposals"] == r["proposal_window"] and item["alarms"] == r["pair_window"]
        assert bool(item["compatible_ids"]) == bool(int(r["compatible"] or 0))
    print("rear audit", Counter(a["guarded"] for a in audit))
    for base in (folder, folder / "final"):
        a = rows(base / "recheck/fresh.csv")
        for r, t in zip(a, rows(base / "v09/fresh.csv"), strict=True):
            check(r, True)
            for k in ("clip", "frames", "type", "review_hit", "proposal_events", "compatible"):
                assert r[k] == t[k], (k, r["clip"])
        summary("regression replay", a)
        print("pair joint", sum(int(r["pair_joint"] or 0) for r in a))
    gaps = rows(ROOT / "dropout.csv")
    assert (
        len({tuple(row[k] for k in ("scene", "last_frame", "target", "missing")) for row in gaps})
        == len(gaps)
        == 454
    )
    for delay in ("4", "8", "11"):
        for version in VERSIONS:
            counts = Counter(r[version] for r in gaps if r["missing"] == delay)
            assert set(counts) <= {"lost", "swapped", "recovered"}
            print(delay, version, counts)
    small = rows(ROOT / "small.csv")
    assert len(small) == 1200
    assert len({(r["scene"], r["frame"], r["model"]) for r in small}) == len(small)
    for a, b in zip(small[::2], small[1::2], strict=True):
        assert all(a[k] == b[k] for k in ("scene", "frame", "truth", "small", "overlap"))
        assert (a["model"], b["model"]) == VERSIONS
    for version in VERSIONS:
        group = [r for r in small if r["model"] == version]
        for a in group:
            assert 0 <= int(a["matched"]) <= min(int(a["truth"]), int(a["predicted"]))
            for k in ("small", "overlap"):
                assert 0 <= int(a[k + "_matched"]) <= min(int(a["matched"]), int(a[k]))
            assert 0 <= int(a["switches"]) <= int(a["links"]) <= int(a["matched"])
        print(
            version,
            "DETRAC",
            {
                k: sum(int(a[k]) for a in group)
                for k in group[0]
                if k not in ("scene", "frame", "model")
            },
        )
    speed = rows(ROOT / "speed.csv")
    assert len(speed) == 9
    for sample in sorted({r["sample"] for r in speed}):
        runs = [r for r in speed if r["sample"] == sample]
        assert sorted(r["run"] for r in runs) == ["1", "2", "3"]
        for r in runs:
            assert int(r["frames"]) * 10**9 / int(r["ns"]) == float(r["fps"])
        print(sample, "median FPS", median(float(r["fps"]) for r in runs))
    clips = rows(ROOT / "crash-speed.csv")
    for a, b in zip(clips, rows(folder / "check/v09/fresh.csv"), strict=True):
        assert (
            a["clip"] == b["clip"]
            and a["frames"] == b["frames"]
            and a["collision_events"] == b["guarded_events"]
        )
        assert int(a["frames"]) * 10**9 / int(a["elapsed_ns"]) == float(a["fps"])
    print(
        "crash FPS",
        sum(int(a["frames"]) for a in clips) * 10**9 / sum(int(a["elapsed_ns"]) for a in clips),
        "over 60",
        sum(float(a["fps"]) > 60 for a in clips),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT)
    report(parser.parse_args().folder)
