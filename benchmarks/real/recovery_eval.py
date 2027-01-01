"""Paired video replay for the 0.14 release. Labels stay outside the session."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.reader import FileReader
from opensight.realtime import WorldDetector

from .pair_report import rows

ROOT = Path(__file__).parent / "v14"


def plan(group):
    if group == "normal":
        return [a for a in rows(ROOT.parent / "v13/round_plan.csv") if a["group"] == "A"]
    if group == "check":
        return rows(ROOT.parent / "v13/check.csv")
    if group == "highway":
        return [a for a in rows(ROOT.parent / "v10/final/manifest.csv") if a["group"] != "fresh"]
    return rows(ROOT / (group + ".csv"))


def replay(
    path,
    item,
    group,
    det,
    depth,
    baseline,
    temporal=False,
    fast=False,
    advance=False,
    sensitive=False,
    selective=False,
    junction=False,
    anticipate=False,
    converge=False,
    arc=False,
    consensus=False,
    sustained=False,
    persistence=False,
    foresight=False,
    confirm_road=False,
    check_paths=False,
    continuity=False,
    screen=False,
    balance=False,
):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    opts = (
        {"balance": True}
        if balance
        else {"screen": True}
        if screen
        else {"continuity": True}
        if continuity
        else {"foresight": True}
        if foresight
        else {"persistence": True}
        if persistence
        else {"sustained": True}
        if sustained
        else {"consensus": True}
        if consensus
        else {"arc": True}
        if arc
        else {"converge": True}
        if converge
        else {"anticipate": True}
        if anticipate
        else {"junction": True}
        if junction
        else {"selective": True}
        if selective
        else {"advance": True, "roundabout": True}
        if sensitive
        else {"advance": True}
        if advance
        else {"temporal": True}
        if temporal
        else {"recovery": not baseline}
    )
    session = MetricSession(
        cap.get(5), det, depth, parallel_depth=fast, check_paths=check_paths, **opts
    )
    start = float(item.get("start") or 0)
    end = float(item.get("end") or 0)
    incident = group in ("holdout", "check")
    from opensight.road_confirmation import RoadConfirmation

    gate = RoadConfirmation() if confirm_road else None
    n = late = 0
    times = []
    if balance:
        from opensight.confirmation import RepeatPair

        from .path_eval import collect

        repeat = RepeatPair()
        repeated = []
    reader = FileReader(cap, width=1280 if incident else 0, prefetch=fast)
    try:
        begin = time.perf_counter_ns()
        while True:
            t = time.perf_counter_ns()
            ts, image = reader.read()
            ok = image is not None
            if not ok:
                break
            if incident and ts > end + 0.5 or group in ("controls", "openings") and ts >= 3:
                break
            report = session.step(image, ts)[0]
            if gate is not None:
                gate.apply(report)
            for a in report["alerts"]:
                if a["kind"] == COLLISION:
                    times.append((ts, a["source"] == "image_pair", a.get("recovered", False)))
            if balance:
                repeat.apply(report)
                collect(repeated, report["alerts"], ts)
            n += 1
            late += int((time.perf_counter_ns() - t) * 60 > 10**9)
        reader.close()
        elapsed = time.perf_counter_ns() - begin
        if (
            not n
            or incident
            and report["time_s"] + 0.1 < start
            or group in ("controls", "openings")
            and not ok
            or group in ("normal", "highway")
            and abs(n - cap.get(7)) > 2
        ):
            raise ValueError(path)
    finally:
        reader.close()
        session.close()
        cap.release()
    return (
        {
            "name": path.name,
            **({"repeated": json.dumps(repeated)} if balance else {}),
            "frames": n,
            "last_s": report["time_s"],
            "alarms": len(times),
            "pairs": sum(p for _, p, _ in times),
            "added": sum(v for _, _, v in times),
            "window": int(incident and any(start - 1.5 <= t <= end for t, _, _ in times)),
            "early": int(incident and any(start - 1.5 <= t < start for t, _, _ in times)),
            "pair_window": int(
                incident and any(start - 1.5 <= t <= end and p for t, p, _ in times)
            ),
            "opening": int(any(t < 3 for t, _, _ in times)) if start >= 5 else "",
        },
        elapsed,
        late,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group", choices=["holdout", "check", "normal", "highway", "controls", "openings"]
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    policy = p.add_mutually_exclusive_group()
    policy.add_argument("--v13", action="store_true")
    policy.add_argument("--sensitive", action="store_true")
    policy.add_argument("--balance", action="store_true")
    policy.add_argument("--screen", action="store_true")
    policy.add_argument("--continuity", action="store_true")
    policy.add_argument("--foresight", action="store_true")
    policy.add_argument("--persistence", action="store_true")
    policy.add_argument("--sustained", action="store_true")
    policy.add_argument("--consensus", action="store_true")
    policy.add_argument("--arc", action="store_true")
    policy.add_argument("--converge", action="store_true")
    policy.add_argument("--anticipate", action="store_true")
    policy.add_argument("--junction", action="store_true")
    policy.add_argument("--selective", action="store_true")
    policy.add_argument("--advance", action="store_true")
    policy.add_argument("--temporal", action="store_true")
    p.add_argument(
        "--fast", action="store_true", help="Prefetch one frame and overlap depth with detection"
    )
    p.add_argument("--timing", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--confirm-road", action="store_true")
    p.add_argument("--check-paths", action="store_true")
    a = p.parse_args()
    if a.check_paths and not a.foresight:
        p.error("--check-paths requires --foresight")
    if a.confirm_road and not a.foresight:
        p.error("--confirm-road requires --foresight")
    if not 0 <= a.index < a.count or a.timing and a.count != 1:
        p.error("bad shard")
    cv2.setNumThreads(1)
    det = WorldDetector(threads=4 if a.timing else 2)
    depth = MetricDepth()
    with a.output.open("w") as stream:
        for i, item in enumerate(plan(a.group)[a.index :: a.count]):
            row, elapsed, late = replay(
                a.folder / item["name"],
                item,
                a.group,
                det,
                depth,
                a.v13,
                a.temporal,
                a.fast,
                a.advance,
                a.sensitive,
                a.selective,
                a.junction,
                a.anticipate,
                a.converge,
                a.arc,
                a.consensus,
                a.sustained,
                a.persistence,
                a.foresight,
                a.confirm_road,
                a.check_paths,
                a.continuity,
                a.screen,
                a.balance,
            )
            if a.timing:
                row.update(elapsed_ns=elapsed, late=late, fps=row["frames"] * 1e9 / elapsed)
            if not i:
                w = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            stream.flush()
            print(i, row["name"], row["frames"], flush=True)
