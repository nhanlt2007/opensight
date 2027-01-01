"""Evaluate frozen fixed-camera policies on unseen CCTV sources or separate OTA shards."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .accident_data import selection
from .advance_eval import evaluate
from .junction_transfer import ROOT as PREVIOUS
from .occlusion_eval import Trace
from .pair_eval import replay
from .pair_report import rows
from .selective_eval import carmel

ROOT = PREVIOUS.parent / "v19"


def windows(folder, item, det, depth, policy):
    s = MetricSession(10, det, depth, **policy)
    verified = []
    events = []
    candidates = []
    n = 0
    try:
        for ms, im in carmel(folder / item["name"], item):
            r = s.step(im, ms / 1000)[0]
            if candidate := r.get("junction_candidate"):
                candidates.append([ms, candidate["image_ids"]])
            for a in r["alerts"]:
                if a["kind"] == COLLISION:
                    if a.get("alert_grade") == "verified":
                        verified.append(ms)
                    events.append([ms, a.get("image_ids", ()), a.get("bridged_ids", ())])
            n += 1
    finally:
        s.close()
    return {
        "name": item["name"],
        "frames": n,
        **(
            {"candidates": json.dumps(candidates, separators=(",", ":"))}
            if policy.get("junction")
            else {}
        ),
        "last_ms": ms,
        **(
            {"verified": json.dumps(verified)}
            if policy.get("anticipate") or policy.get("arc") or policy.get("foresight")
            else {}
        ),
        "alerts": json.dumps(events, separators=(",", ":")),
    }


def run(args):
    root = ROOT.parent / "v20" if args.v20 else ROOT
    policy = {args.policy: True}
    if args.group == "crash":
        selection(args.metadata)
        labels = {Path(r["path"]).name: r for r in rows(args.metadata / "metadata-real.csv")}
        marks = {r["clip"]: r for r in rows(root / "anchors.csv")}
        plan = rows(root / "manifest.csv")
        if args.impacts_only:
            plan = [item for item in plan if item["type"] != "single"]
    elif args.group == "hwid":
        plan = rows(root / "hwid.csv")
    else:
        folder = {
            "old": ROOT if args.v20 else PREVIOUS,
            "prior": PREVIOUS,
            "first": PREVIOUS.parent / "v17",
            "new": root,
        }[args.group]
        plan = rows(folder / "carmel.csv")
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with args.output.open("w") as f:
        for i, r in enumerate(plan[args.index :: args.count]):
            path = args.folder / r["name"]
            if args.group == "crash":
                if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                    raise ValueError(path)
                label = labels[path.name]
                control = r["type"] == "single"
                if (
                    label["type"] != r["type"]
                    or control
                    and float(label["accident_time"]) < (3 if args.v20 else 4)
                ):
                    raise ValueError(path)
                mark = marks.get(path.stem)
                trace = Trace(mark)
                result = replay(
                    path,
                    det,
                    depth,
                    None if control else label,
                    control,
                    mark,
                    visibility=True,
                    final=True,
                    protect_pairs=True,
                    joint=True,
                    view_aware=True,
                    bridge=True,
                    attribution=True,
                    circulation=True,
                    control_duration=2,
                    observe=trace,
                    **policy,
                )
                row = {
                    "clip": path.stem,
                    "layout": label["scene_layout"],
                    **result,
                    **trace.audit(result, label),
                }
            elif args.group == "hwid":
                row = evaluate(path, r, det, depth, policy)
            else:
                row = windows(args.folder, r, det, depth, policy)
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(path.name, row["frames"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("prior", "old", "first", "new", "crash", "hwid"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--policy",
        choices=(
            "persistence",
            "sustained",
            "consensus",
            "arc",
            "converge",
            "anticipate",
            "junction",
        ),
        required=True,
    )
    p.add_argument("--v20", action="store_true", help="Use the v0.20 evaluation manifests")
    p.add_argument(
        "--impacts-only", action="store_true", help="Skip single-vehicle control openings"
    )
    p.add_argument("--metadata", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.index < args.count or args.group == "crash" and not args.metadata:
        p.error("Check shard or metadata")
    if args.impacts_only and args.group != "crash":
        p.error("--impacts-only requires crash")
    run(args)
