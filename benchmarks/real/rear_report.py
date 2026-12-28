"""Validate every v0.7 ledger and compare policies without any ML dependencies."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from .context_report import count, read

ROOT = Path(__file__).parent / "v07"
SIZES = {"fresh": 80, "elevated": 31, "control": 40, "highway": 109, "old": 112, "normal": 66}
POLICIES = ("v06", "guarded", "review", "rear")


def validate(root, *, final=False):
    sizes = {"fresh": 64, "control": 24, "elevated": 44} if final else SIZES
    base = ROOT / "final" if final else ROOT
    prior = ROOT.parent / "v06"
    plan = read(base / "manifest.csv")
    past = read(prior / "manifest.csv")
    if final:
        past += read(ROOT / "manifest.csv")
        if sum(r["group"] == "excluded" for r in plan) != 136:
            raise ValueError("Missing screened views")
    if Counter(r["group"] for r in plan if r["group"] != "excluded") != {
        k: v for k, v in sizes.items() if k not in ("old", "normal")
    }:
        raise ValueError("Holdout size mismatch")
    if len({r["sha256"] for r in past + plan}) != len(plan) + len(past):
        raise ValueError("Duplicate video digest")

    def sources(rows):
        return {
            r["name"].rsplit("_", 1)[0] for r in rows if r["group"] in ("fresh", "control", "old")
        }

    if len(sources(plan)) != (88 if final else 120) or sources(plan) & sources(past):
        raise ValueError("Overlapping ACCIDENT source")
    plan.extend(r for r in past if r["group"] in ("old", "normal"))
    data = {}
    for name, n in sizes.items():
        expected = [Path(r["name"]).stem for r in plan if r["group"] == name]
        rows = read(root / (name + ".csv"))
        if len(rows) != n or [r["clip"] for r in rows] != expected:
            raise ValueError(name)
        crash = name in ("old", "fresh")
        for r in rows:
            frames = int(r["frames"])
            if frames <= 0 or bool(r["type"]) != crash:
                raise ValueError(r["clip"])
            if (
                name not in ("fresh", "old", "control")
                and abs(frames - int(r["declared_frames"])) > 2
            ):
                raise ValueError(r["clip"])
            if (
                not 0
                <= int(r["recovered_frames"])
                <= int(r["rear_frames"])
                <= int(r["ground_frames"])
                <= frames
            ):
                raise ValueError(r["clip"])
            if not 0 <= int(r["brake_frames"]) <= int(r["ground_frames"]):
                raise ValueError(r["clip"])
            for p in POLICIES:
                hit = int(r[p + "_hit"])
                events = int(r[p + "_events"])
                early = r[p + "_early"]
                lead = float(r[p + "_lead"] or 0)
                if hit not in (0, 1) or events < hit:
                    raise ValueError(r["clip"])
                if crash:
                    if (
                        early not in ("0", "1")
                        or int(early) + hit > events
                        or not 0 <= lead <= 1.5
                        or hit != int(lead > 0)
                    ):
                        raise ValueError(r["clip"])
                elif hit != int(events > 0) or early or r[p + "_lead"]:
                    raise ValueError(r["clip"])
            for field in ["events", "hit", "early", "lead"]:
                if float(r["rear_" + field] or 0) > float(r["guarded_" + field] or 0):
                    raise ValueError(r["clip"])
        if name in ("old", "normal"):
            for old, current in zip(read(prior / (name + ".csv")), rows, strict=True):
                if (old["clip"], old["frames"]) != (current["clip"], current["frames"]):
                    raise ValueError(current["clip"])
                for p, q in (("guarded", "v06"), ("review", "review")):
                    for field in ("_events", "_hit", "_lead", "_early"):
                        if old[p + field] != current[q + field]:
                            raise ValueError((current["clip"], p, field))
        data[name] = rows
    if Counter(r["type"] for r in data["fresh"]) != {
        "head-on": 6 if final else 16,
        "rear-end": 32,
        "t-bone": 13 if final else 16,
        "sideswipe": 13 if final else 16,
    }:
        raise ValueError("Incorrect crash strata")
    if final:
        audit = read(root / "audit.csv")
        cases = [r for r in data["fresh"] if r["type"] == "rear-end"]
        for a, b in zip(audit, cases, strict=True):
            if a["clip"] != b["clip"] or (a["outcome"] == "hit") != (b["guarded_hit"] == "1"):
                raise ValueError("Audit mismatch")
            if not 0 <= int(a["with_rear"]) <= int(a["verified_inputs"]) <= int(a["in_box"]):
                raise ValueError(a["clip"])
            if (
                not 0
                <= int(a["dual_frames"])
                <= int(a["ground_frames"])
                <= int(a["window_frames"])
                <= int(b["frames"])
            ):
                raise ValueError(a["clip"])
        print("Rear audit", Counter(a["outcome"] for a in audit))
    return data


def show(title, rows):
    print(
        title,
        len(rows),
        count(rows, "frames"),
        *[str(count(rows, p + "_hit")) + "/" + str(len(rows)) for p in POLICIES],
    )
    print(
        "  brake / rear / reacquired frames",
        *[count(rows, k + "_frames") for k in ("brake", "rear", "recovered")],
    )
    print(
        "  gained / lost",
        sum(r["guarded_hit"] > r["v06_hit"] for r in rows),
        sum(r["guarded_hit"] < r["v06_hit"] for r in rows),
    )


def report(root, final):
    data = validate(root, final=final)
    print("FINAL" if final else "FIRST TRIAL")
    print("group clips frames v0.6 guarded review rear-only")
    for name, rows in data.items():
        show(name, rows)
        if name not in ("fresh", "old"):
            continue
        print(
            "  lead >= 0.5",
            *[sum(float(r[p + "_lead"] or 0) >= 0.5 for r in rows) for p in POLICIES],
        )
        print("  earlier than 1.5", *[count(rows, p + "_early") for p in POLICIES])
        for kind in sorted({r["type"] for r in rows}):
            show("  " + kind, [r for r in rows if r["type"] == kind])
    print("Total frames", sum(count(r, "frames") for r in data.values()))
    base = ROOT / "final" if final else ROOT
    print("Holdout manifest", hashlib.sha256((base / "manifest.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    root = parser.parse_args().root
    report(root, False)
    report(root / "final", True)
