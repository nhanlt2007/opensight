"""Local, read-only camera observer. Never actuates a vehicle."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

from .alerts import COLLISION, Notifications
from .conflict import LEVELS
from .metric import MetricSession
from .social import SocialConfig


def require_pair(row):
    """Filter notification candidates without rewriting the detector or motion history."""
    row["require_pair"] = True
    row["alerts"] = [
        a
        for a in row["alerts"]
        if a["kind"] != COLLISION
        or (a.get("source") == "image_pair" and len(set(a.get("image_ids", ()))) == 2)
    ]


def capture(source):
    if source.isdecimal():
        return cv2.VideoCapture(int(source))
    if source.lower().startswith(("rtsp://", "rtsps://")):
        return cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000],
        )
    if not Path(source).is_file():
        raise ValueError("Source must be an existing video, webcam index or RTSP URL")
    return cv2.VideoCapture(source)


def overlay(image, row):
    hot = {i for e in row["alerts"] for i in e["ids"]}
    for t in row["tracks"]:
        l, y, r, b = map(round, t["box"])
        color = (60, 45, 241) if t["id"] in hot else (177, 224, 63)
        cv2.rectangle(image, (l, y), (r, b), color, 2)
        cv2.putText(
            image,
            f"{t['id']} {t['label']} ~{t['z_m']:.1f}m",
            (l, max(15, y - 3)),
            0,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )
    from .participants import draw_pair

    for alert in row["alerts"]:
        draw_pair(image, alert, 0, 0, image.shape[1], image.shape[0])
        if "point" in alert:
            u, v = alert["point"]
            cv2.drawMarker(
                image,
                (round(image.shape[1] * u), round(image.shape[0] * v)),
                (60, 45, 241),
                cv2.MARKER_CROSS,
                24,
                3,
            )
    text = "Estimated ground / research" if row["plane_support"] else "NO GROUND / 3D paused"
    if row["alerts"]:
        event = row["alerts"][0]
        text = event["kind"].upper().replace("_", " ")
        if "source" in event:
            text += " / " + event["source"].upper()
        if "ttc" in event:
            text += f"  {event['ttc']:.2f}s"
    cv2.rectangle(
        image, (0, 0), (image.shape[1], 36), (56, 30, 171) if row["alerts"] else (30, 23, 12), -1
    )
    cv2.putText(image, text, (10, 25), 0, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def main(argv=None):
    p = argparse.ArgumentParser(prog="opensight")
    sub = p.add_subparsers(required=True)
    g = sub.add_parser("guard", help=__doc__)
    g.add_argument(
        "--source",
        required=True,
        help="MP4, RTSP URL or webcam index. Use env:NAME for private URLs",
    )
    g.add_argument(
        "--policy",
        choices=tuple(LEVELS),
        default="guarded",
        help="Fixed CCTV only. Review is noisy and intended for offline inspection.",
    )
    g.add_argument(
        "--context",
        action="store_true",
        help="Experimental local verification for fixed-camera guarded",
    )
    g.add_argument("--no-social", action="store_true", help="Use the v0.5.0 collision rule")
    g.add_argument("--social-config", type=Path, help="Fixed-camera SocialConfig JSON")
    g.add_argument("--jsonl", type=Path)
    g.add_argument("--webhook-env", help="Environment variable holding HTTPS destination")
    g.add_argument("--bell", action="store_true")
    g.add_argument("--show", action="store_true")
    g.add_argument(
        "--dashcam",
        action="store_true",
        help="Also predict relative contact with the camera vehicle",
    )
    g.add_argument(
        "--direction",
        type=float,
        nargs=2,
        help="Allowed ground direction X Z for a single direction camera",
    )
    g.add_argument("--limit", type=int, default=0)
    g.add_argument(
        "--no-participants",
        action="store_true",
        help="Disable image pair verification (v0.7 guarded)",
    )
    g.add_argument(
        "--legacy-pairs", action="store_true", help="Reproduce v0.8 participant decisions"
    )
    g.add_argument(
        "--require-pair",
        action="store_true",
        help="Only emit collision alerts with two visual vehicle IDs",
    )
    g.add_argument(
        "--fast",
        action="store_true",
        help="Local files only: resize to at most 1280 pixels wide, prefetch one frame and run depth concurrently",
    )
    g.add_argument(
        "--parallel-depth",
        action="store_true",
        help="Run depth alongside keyframe detection on multicore CPUs",
    )
    g.add_argument(
        "--recovery",
        action="store_true",
        help="Experimental fixed-camera event recovery (more false alarms)",
    )
    g.add_argument(
        "--repeat-pair",
        action="store_true",
        help="With --balance, require earlier direct evidence for both IDs",
    )
    g.add_argument(
        "--balance",
        action="store_true",
        help="Experimental approach filter with partial-occlusion ID recovery",
    )
    g.add_argument(
        "--screen",
        action="store_true",
        help="Screen Continuity notifications and retain review_pairs in local JSONL",
    )
    p.add_argument(
        "--continuity",
        action="store_true",
        help="Experimental high-recall roundabout warnings with straight-road confirmation",
    )
    p.add_argument(
        "--check-paths",
        action="store_true",
        help="With --foresight, screen and rerank roundabout pairs by projected separation",
    )
    g.add_argument(
        "--foresight",
        action="store_true",
        help="Experimental sensitive fixed-camera warnings. Expect more false alarms",
    )
    g.add_argument(
        "--persistence",
        action="store_true",
        help="Experimental fixed-camera guard with hard-negative training and pair history",
    )
    g.add_argument(
        "--sustained",
        action="store_true",
        help="Experimental fixed-camera guard with sustained approach recovery",
    )
    g.add_argument(
        "--consensus",
        action="store_true",
        help="Experimental fixed-camera guard with a normal-traffic veto and partial vehicle tracking",
    )
    g.add_argument(
        "--arc",
        action="store_true",
        help="Experimental roundabout scoring with repeated partial detections",
    )
    g.add_argument(
        "--converge",
        action="store_true",
        help="Experimental fixed-camera guard with a motion ranker trained on ordinary traffic",
    )
    g.add_argument(
        "--anticipate",
        action="store_true",
        help="Experimental fixed-camera early and verified pair warnings",
    )
    g.add_argument(
        "--verified-only",
        action="store_true",
        help="Suppress early-grade warnings with --anticipate or --arc or --foresight",
    )
    g.add_argument(
        "--junction",
        action="store_true",
        help="Experimental fixed-camera guard with crossing and occlusion checks",
    )
    g.add_argument(
        "--selective",
        action="store_true",
        help="Experimental fixed-camera guard with a separate distant-traffic filter",
    )
    g.add_argument(
        "--advance",
        action="store_true",
        help="Experimental early fixed-camera pair warnings with a pre-onset ranker",
    )
    g.add_argument(
        "--temporal",
        action="store_true",
        help="Experimental pair confirmation across frames, including hard braking",
    )
    g.add_argument(
        "--confirm-road",
        action="store_true",
        help="With --foresight, require repeated evidence for straight-road reports",
    )
    g.add_argument(
        "--confirm-pair",
        action="store_true",
        help="Require three reports of the same image pair before notifying",
    )
    g.add_argument("--v12", action="store_true", help="Replay the 0.12 guarded policy")
    g.add_argument(
        "--roundabout",
        action="store_true",
        help="Known roundabout. With --advance, enable more sensitive scoring (more false alarms)",
    )
    g.add_argument("--v11", action="store_true", help="Replay the 0.11 guarded policy")
    g.add_argument("--v10", action="store_true", help="Replay the 0.10 guarded policy")
    g.add_argument("--v09", action="store_true", help="Replay the 0.9 guarded policy")
    g.add_argument("--fps", type=float, help="Override nominal frame rate")
    g.add_argument("--record", type=Path, help="Save HUD as MP4")
    a = p.parse_args(argv)
    if a.social_config and (a.dashcam or a.no_social):
        p.error("--social-config conflicts with --dashcam and --no-social")
    try:
        social = (
            SocialConfig(**json.loads(a.social_config.read_text()))
            if a.social_config
            else SocialConfig(enabled=not (a.dashcam or a.no_social))
        )
    except (ValueError, TypeError, OSError) as exc:
        p.error(str(exc))
    if a.repeat_pair and not a.balance:
        p.error("--repeat-pair requires --balance")
    if a.balance:
        if a.screen or a.continuity or a.check_paths or a.confirm_road or a.confirm_pair:
            p.error("--balance includes its own path and confirmation policy")
        a.foresight = True
    if a.screen:
        a.continuity = True
    if a.continuity:
        if a.check_paths or a.confirm_road or a.confirm_pair:
            p.error("--continuity includes its own path and confirmation policy")
        a.foresight = True
    if a.check_paths and not a.foresight:
        p.error("--check-paths requires --foresight")
    if a.confirm_road and (not a.foresight or a.confirm_pair):
        p.error("--confirm-road requires --foresight without --confirm-pair")
    if (a.require_pair or a.confirm_pair) and (
        a.dashcam or a.no_participants or not social.enabled or a.context or a.policy != "guarded"
    ):
        flag = "--confirm-pair" if a.confirm_pair else "--require-pair"
        p.error(f"{flag} requires fixed-camera guarded with social and participants enabled")
    if a.verified_only and not (a.anticipate or a.arc or a.foresight):
        p.error("--verified-only requires --anticipate or --arc or --foresight")
    fixed_modes = (
        a.foresight,
        a.persistence,
        a.sustained,
        a.consensus,
        a.arc,
        a.converge,
        a.junction,
        a.anticipate,
        a.selective,
    )
    historical = (a.advance, a.roundabout, a.temporal, a.recovery, a.v12)
    if (any(fixed_modes) or any(historical)) and (
        sum(fixed_modes) > 1
        or (any(fixed_modes) and any(historical))
        or (a.advance and (a.temporal or a.recovery or a.v12))
        or (a.temporal and (a.recovery or a.v12))
        or (a.recovery and a.v12)
        or (a.v12 and a.roundabout)
        or a.v11
        or a.v10
        or a.v09
        or a.legacy_pairs
        or a.no_participants
        or a.dashcam
        or a.context
        or not social.enabled
        or a.policy != "guarded"
    ):
        p.error(
            "Select --v12 or --roundabout or --recovery or --temporal or --advance or --selective or --junction or --anticipate or --converge or --arc or --consensus or --sustained or --persistence or --foresight with fixed-camera guarded and no other compatibility flags"
        )
    if a.v11 and (
        a.v10
        or a.v09
        or a.legacy_pairs
        or a.no_participants
        or a.dashcam
        or a.context
        or not social.enabled
        or a.policy != "guarded"
    ):
        p.error("--v11 requires fixed-camera guarded without other compatibility flags")
    if a.v10 and (
        a.v09
        or a.legacy_pairs
        or a.no_participants
        or a.dashcam
        or a.context
        or not social.enabled
        or a.policy != "guarded"
    ):
        p.error("--v10 requires fixed-camera guarded without other compatibility flags")
    if a.v09 and (
        a.legacy_pairs
        or a.no_participants
        or a.dashcam
        or a.context
        or not social.enabled
        or a.policy != "guarded"
    ):
        p.error("--v09 requires guarded with social and participants enabled and no --legacy-pairs")
    if a.legacy_pairs and (
        a.no_participants or a.dashcam or a.context or not social.enabled or a.policy != "guarded"
    ):
        p.error("--legacy-pairs requires fixed-camera guarded with social and participants enabled")
    if a.context and (a.dashcam or not social.enabled or a.policy != "guarded"):
        p.error("--context requires fixed-camera guarded with social enabled")
    if a.dashcam and a.policy != "guarded":
        p.error("Collision policies require a fixed camera")
    if a.direction and not 0 < sum(v * v for v in a.direction) < float("inf"):
        p.error("Choose a finite, nonzero direction")
    if a.limit < 0:
        p.error("Invalid limit")
    src = os.environ.get(a.source[4:]) if a.source.startswith("env:") else a.source
    if not src:
        p.error("Empty source")
    if a.record and a.record.suffix.lower() != ".mp4":
        p.error("Choose an MP4 file")
    targets = [v.resolve() for v in (a.record, a.jsonl) if v]
    if len(set(targets)) != len(targets) or ("://" not in src and Path(src).resolve() in targets):
        p.error("Conflicting file paths")
    url = os.environ.get(a.webhook_env) if a.webhook_env else None
    if a.webhook_env and not url:
        p.error("Webhook environment variable is empty")
    live = src.isdecimal() or "://" in src
    if a.fast and (live or not Path(src).is_file()):
        p.error("--fast requires a local video file")
    cv2.setNumThreads(1 if a.fast else 2)
    cap = capture(src)
    if not cap.isOpened():
        p.error("Cannot open camera or video")
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 120:
        p.error("Invalid stream rate, provide --fps")
    session = stream = writer = notifier = reader = None
    n = alerts = 0
    try:
        session = MetricSession(
            fps,
            direction=a.direction,
            moving=a.dashcam,
            policy=a.policy,
            social=social,
            context=a.context,
            participants=not a.no_participants,
            legacy_pairs=a.legacy_pairs,
            joint=not a.v09,
            bridge=not a.v10,
            attribution=not a.v11,
            circulation=not a.v12,
            recovery=a.recovery,
            temporal=a.temporal,
            advance=a.advance,
            selective=a.selective,
            junction=a.junction,
            arc=a.arc,
            consensus=a.consensus,
            sustained=a.sustained,
            persistence=a.persistence,
            foresight=a.foresight,
            check_paths=a.check_paths,
            continuity=a.continuity,
            screen=a.screen,
            balance=a.balance,
            converge=a.converge,
            anticipate=a.anticipate,
            verified_only=a.verified_only,
            roundabout=a.roundabout,
            parallel_depth=a.parallel_depth or a.fast,
        )
        from .confirmation import PairConfirmation

        if a.fast:
            from .reader import FileReader

            reader = FileReader(cap, width=1280, prefetch=True)
        if a.repeat_pair:
            from .confirmation import RepeatPair

            confirmation = RepeatPair()
        elif a.confirm_road:
            from .road_confirmation import RoadConfirmation

            confirmation = RoadConfirmation()
        else:
            confirmation = PairConfirmation() if a.confirm_pair else None
        notifier = Notifications(url, a.bell)
        for path in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
        stream = a.jsonl.open("w", encoding="utf8") if a.jsonl else sys.stdout
        start = time.monotonic()
        while not a.limit or n < a.limit:
            if reader is None:
                ok, im = cap.read()
                ts = time.monotonic() - start if live else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            else:
                ts, im = reader.read()
                ok = im is not None
            if not ok:
                if live or n == 0:
                    raise OSError("Input interrupted or empty")
                break
            row, *_ = session.step(im, ts)
            if a.require_pair:
                require_pair(row)
            if confirmation is not None:
                confirmation.apply(row)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
            notifier.send(row)
            n += 1
            alerts += bool(row["alerts"])
            if a.show or a.record:
                overlay(im, row)
            if a.record:
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(a.record), cv2.VideoWriter_fourcc(*"mp4v"), fps, im.shape[1::-1]
                    )
                    if not writer.isOpened():
                        raise OSError("Cannot write HUD")
                writer.write(im)
            if a.show:
                cv2.imshow("OpenSight / research only", im)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
        print(f"frames={n} alert_frames={alerts} ACI_updates={session.updates}", file=sys.stderr)
    finally:
        if reader is not None:
            reader.close()
        cap.release()
        if session:
            session.close()
        if writer is not None:
            writer.release()
        if stream is not None and stream is not sys.stdout:
            stream.close()
        if notifier:
            notifier.close()
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
