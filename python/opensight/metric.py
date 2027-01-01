"""Shared observation and forecast path for camera replay, guard and visualization."""

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import ConformalTracker
from .alerts import COLLISION, AlertLogic, ImageAdvisory
from .approach import LocalEvidence, combine, verify_visibility
from .bev_3d import AutoBEV
from .conflict import LEVELS, ConflictNet, fuse
from .encounter import Encounter, resolve
from .longitudinal import Longitudinal, associate
from .participants import Participants
from .pipeline import Keyframes
from .realtime import WORLD_LABELS, WorldDetector
from .social import PairEvidence, SocialConfig, project_pairs
from .viewpoint import Viewpoint, adjustment


def error_bank(fps, with_speed=False):
    rows = json.loads(Path(__file__).with_name("metric_bank.json").read_text())
    grid = np.arange(1, round(2 * fps) + 1) / fps
    errors = [np.interp(grid, np.arange(1, 51) / 25, row).tolist() for row in rows["errors"]]
    return (errors, rows["speeds"]) if with_speed else errors


class MetricSession:
    def __init__(
        self,
        fps,
        detector=None,
        depth=None,
        direction=None,
        moving=False,
        calibrated=True,
        policy="guarded",
        social=None,
        context=False,
        legacy=False,
        trial=False,
        participants=True,
        legacy_pairs=False,
        visibility_check=True,
        protect_pairs=True,
        joint=True,
        view_aware=True,
        bridge=True,
        parallel_depth=False,
        attribution=True,
        circulation=True,
        roundabout=False,
        recovery=False,
        temporal=False,
        advance=False,
        selective=False,
        junction=False,
        anticipate=False,
        verified_only=False,
        converge=False,
        arc=False,
        consensus=False,
        sustained=False,
        persistence=False,
        foresight=False,
        check_paths=False,
        continuity=False,
        screen=False,
        balance=False,
    ):
        if balance and (screen or continuity or check_paths):
            raise ValueError("Choose balance alone")
        screen = screen or balance
        self.screen = screen
        continuity = continuity or screen
        if continuity and check_paths:
            raise ValueError("Choose continuity or path checks")
        foresight = foresight or continuity
        self.road_gate = None
        if continuity:
            from .road_confirmation import RoadConfirmation

            self.road_gate = RoadConfirmation()
        if check_paths and not foresight:
            raise ValueError("Path checks require foresight")
        if sum((foresight, persistence, sustained, consensus)) > 1:
            raise ValueError("Choose one of foresight, persistence, sustained or consensus")
        consensus = consensus or sustained or persistence or foresight
        if consensus and (arc or (verified_only and not foresight)):
            raise ValueError("Choose consensus alone")
        arc = arc or consensus
        if arc and converge:
            raise ValueError("Choose arc alone")
        converge = converge or arc
        if converge and (anticipate or junction or (verified_only and not arc)):
            raise ValueError("Choose converge alone")
        junction = junction or converge
        if (anticipate and junction) or (verified_only and not (anticipate or arc)):
            raise ValueError("Choose anticipate alone for graded warnings")
        junction = junction or anticipate
        if junction and selective:
            raise ValueError("Choose junction or selective")
        if (junction or selective) and (advance or roundabout or temporal):
            raise ValueError("Selective has its own scene policy")
        if advance and temporal:
            raise ValueError("Choose either advance or temporal")
        if (junction or selective or advance or temporal) and (
            recovery
            or not circulation
            or not attribution
            or not bridge
            or not joint
            or legacy_pairs
            or legacy
            or trial
            or moving
            or not participants
            or context
            or policy != "guarded"
            or (social is not None and not social.enabled)
        ):
            raise ValueError("Temporal mode requires current fixed-camera guarded without recovery")
        if not 1 <= fps <= 120:
            raise ValueError("Require FPS in [1,120]")
        if policy not in LEVELS:
            raise ValueError("Unknown collision policy")
        self.policy = policy
        self.social = social if social is not None else SocialConfig(enabled=not moving)
        if self.social.enabled and moving:
            raise ValueError("Social scores require a fixed camera")
        if context and (moving or not self.social.enabled or policy != "guarded"):
            raise ValueError(
                "Context verification requires fixed-camera guarded with social enabled"
            )
        self.context = context
        self.rear = (
            not (legacy or context or moving) and policy == "guarded" and self.social.enabled
        )
        if trial and not self.rear:
            raise ValueError("First trial requires fixed-camera guarded")
        self.conflict = (
            None if moving else ConflictNet(verify=context, braking=self.rear, trial=trial)
        )
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="cctv") if self.conflict else None
        self.depth_worker = (
            ThreadPoolExecutor(1, thread_name_prefix="depth") if parallel_depth else None
        )
        self.fps = fps
        self.steps = round(2 * fps)
        self.direction = direction
        self.moving = moving
        self.flow = Keyframes(detector or WorldDetector())
        self.joint = joint and not legacy_pairs
        self.bridge = bridge and self.joint
        self.participants = (
            Participants(
                self.flow.detector, enhanced=not legacy_pairs, joint=self.joint, bridge=self.bridge
            )
            if self.rear and participants and not trial
            else None
        )
        self.viewpoint = Viewpoint() if self.joint and self.participants and view_aware else None
        self.protect_pairs = protect_pairs
        self.visibility_check = visibility_check
        self.local = (
            (Encounter() if self.joint else LocalEvidence())
            if self.participants and not legacy_pairs
            else None
        )
        self.bev = AutoBEV(depth, interval=max(5, round(fps / 5) * 5), moving=moving)
        self.attribution = None
        if attribution and self.bridge and self.participants:
            from .attribution import Attribution

            self.attribution = Attribution()
            self.bev.interval = max(10, round(2 * fps / 5) * 5)
            self.bev.retry_interval = max(5, round(fps / 10) * 5)
        self.circulation = None
        if circulation and self.attribution:
            from .circulation import Circulation

            self.circulation = Circulation(roundabout)
        elif roundabout or recovery:
            raise ValueError("Roundabout mode requires the current fixed-camera guard")
        self.recovery = None
        self.closing = None
        if advance or selective or junction:
            if converge:
                from .converge import Converge

                if arc:
                    from .arc import Arc

                    if consensus:
                        from .consensus import Consensus

                        if foresight:
                            if screen:
                                from .screen import Balance, Screen

                                self.recovery = (Balance if balance else Screen)(verified_only)
                            else:
                                from .foresight import Foresight

                                self.recovery = Foresight(
                                    verified_only, check_paths=check_paths, continuity=continuity
                                )
                            self.participants.continuity = continuity
                            if balance:
                                from .patch_bridge import PatchBridge

                                self.participants.patch_bridge = PatchBridge()
                            self.flow.sustained = True
                            self.flow.partial_tracks = True
                            self.participants.bridge.mask_occluders = True
                        elif persistence:
                            from .persistence import Persistence

                            self.recovery = Persistence()
                            self.flow.sustained = True
                        elif sustained:
                            from .sustained import Sustained

                            self.recovery = Sustained()
                            self.flow.sustained = True
                        else:
                            self.recovery = Consensus()
                        self.flow.continue_weak = True
                    else:
                        self.recovery = Arc(verified_only)
                    self.flow.confirm_weak = True
                else:
                    self.recovery = Converge()
                self.flow.recover_weak = True
                self.participants.tracks.resolve_overlap = True
                self.participants.check_appearance = True
            elif anticipate:
                from .anticipation import Anticipate

                self.recovery = Anticipate(verified_only)
                self.flow.recover_weak = True
                self.participants.tracks.resolve_overlap = True
            elif junction:
                from .junction import Junction

                self.recovery = Junction()
                self.participants.tracks.resolve_overlap = True
            elif selective:
                from .selective import Selective

                self.recovery = Selective()
            else:
                from .advance import Advance

                self.recovery = Advance(roundabout=roundabout)
            self.participants.bridge.extended = True
            self.participants.bridge.occluded = True
            self.participants.tracks.direction_aware = True
        elif temporal:
            from .closing import ClosingPair
            from .temporal import Temporal

            self.closing = ClosingPair()

            self.recovery = Temporal()
            self.participants.bridge.extended = True
        elif self.circulation and recovery:
            from .recovery import Recovery

            self.recovery = Recovery()
        self.bank = (
            error_bank(fps, with_speed=True)
            if calibrated and tuple(self.flow.detector.labels.values()) == WORLD_LABELS
            else None
        )
        self.generation = -1
        self.updates = 0
        self.last_time = None
        self.image = ImageAdvisory(fps)

    def reset(self):
        self.generation = self.bev.generation
        self.alerts = AlertLogic(self.fps, self.direction, self.moving)
        self.tracker = ConformalTracker.metric(
            dt=1 / self.fps,
            steps=self.steps,
            gate=1.5 + 30 / self.fps,
            radius=1.0,
            max_missing=max(2, round(0.2 * self.fps)),
        )
        self.social.apply(self.tracker)
        self.evidence = PairEvidence()
        self.longitudinal = Longitudinal(self.fps) if self.rear else None
        self.q = (
            self.tracker.calibrate(self.bank[0], gamma=0.02, speeds=self.bank[1])
            if self.bank
            else None
        )
        self.age = {}
        self.pending = {}
        self.used = set()

    def close(self):
        if self.depth_worker is not None:
            self.depth_worker.shutdown(wait=True)
            self.depth_worker = None
        if self.worker is not None:
            self.worker.shutdown(wait=True)
            self.worker = None

    def step(self, image, ts):
        # Both branches read the same frame. Never draw, issue or advance the
        # history until its score is available. There is no inter-frame backlog.
        if not self.worker:
            if self.conflict:
                raise RuntimeError("Session is closed")
            return self._step(image, ts, None)
        due = self.conflict.history.due
        if due is not None and ts + 1e-6 < due and (self.last_time is None or ts >= self.last_time):
            return self._step(image, ts, None)
        pending = self.worker.submit(self.conflict.step, image, ts)
        try:
            return self._step(image, ts, pending)
        finally:
            if not pending.done():
                pending.result()

    def _step(self, image, ts, pending):
        if self.last_time is not None and (
            ts < self.last_time or ts - self.last_time > max(0.5, 3 / self.fps)
        ):
            self.image = ImageAdvisory(self.fps)
            self.flow.previous = None
            self.bev.plane = None
            self.bev.index = 0
            self.bev.generation += 1
        if (
            self.flow.confirm_weak
            and self.last_time is not None
            and not 0 < ts - self.last_time <= 0.35
        ):
            self.flow.previous = None
        self.last_time = ts
        if self.depth_worker is not None and self.bev.needs_depth(image):
            # Both jobs read the same frame. Join even when detection fails so
            # callers can safely reuse the buffer on return.
            future = self.depth_worker.submit(self.bev.depth, image)
            try:
                boxes = self.flow(image)
            finally:
                prediction = future.result()
            plane = self.bev.step(image, boxes, prediction=prediction)
        else:
            boxes = self.flow(image)
            plane = self.bev.step(image, boxes)
        size = self.bev.size
        if self.generation != self.bev.generation:
            self.reset()
        valid = []
        pts = []
        for j, d in enumerate(boxes):
            p = plane.project(d.xyxy, size) if plane else None
            if p and p[1] > 0.1:
                valid.append(j)
                pts.append(p)
        f = self.tracker.update(pts)
        states = f.tracks
        live = {row[0]: valid[j] for row, j in zip(states, f.matches) if j is not None}
        self.age = {k: self.age.get(k, 0) + 1 for k in live}
        tubes = f.tubes
        if self.q is not None:
            self.used.intersection_update(row[0] for row in states)
            self.pending = {k: v for k, v in self.pending.items() if k in live}
            for s, tube, j in zip(states, tubes, f.matches):
                k = s[0]
                if j is None or k in self.used:
                    continue
                if k in self.pending:
                    path, miss = self.pending[k]
                    x, z, r = path.popleft()
                    miss |= (pts[j][0] - x) ** 2 + (pts[j][1] - z) ** 2 > r * r
                    if not path:
                        self.q = self.tracker.feedback(bool(miss))
                        del self.pending[k]
                        self.updates += 1
                        self.used.add(k)
                    else:
                        self.pending[k] = (path, miss)
                elif self.age[k] >= round(self.fps):
                    self.pending[k] = (deque(tube), False)
        alerts = self.alerts.step(f, live, self.age, boxes, size, plane)
        contacts = [a for a in alerts if a["kind"] == COLLISION]
        motion = pending.result() if pending else []
        pairs = []
        if self.social.enabled:
            pairs = project_pairs(f, live, self.age, plane, boxes, size, self.fps)
            self.evidence.update(ts, motion, pairs, live)
        rear_pairs, braking = [], []
        if self.longitudinal:
            rear_pairs, braking = self.longitudinal.step(f, live, boxes, plane, size, ts)
            associate(motion, rear_pairs)
        if self.conflict:
            alerts = fuse(motion, contacts, self.policy, self.social) + [
                a for a in alerts if a["kind"] != COLLISION
            ]
        details = {}
        if self.participants:
            self.participants.weak = self.flow.weak
            self.participants.supported = self.flow.supported
            details, event = self.participants.step(
                ts,
                image,
                self.flow.previous,
                boxes,
                live,
                motion,
                pending is not None,
                self.social.motion_threshold,
            )
            if self.local:
                if pending is not None:
                    if self.joint:
                        level, shift, measurements = self.local.measure(ts, motion, self.conflict)
                        details.update(camera_shift=shift, background_activity=level)
                        threshold = self.social.motion_threshold
                        if self.viewpoint:
                            score = self.viewpoint.update(
                                image, ts, reset=not self.conflict.zoom.history
                            )
                            change = adjustment(score, shift)
                            threshold += change
                            details.update(street_score=score, view_adjustment=change)
                        if self.bridge:
                            from .occlusion import adjust_pairs

                            adjust_pairs(details, measurements, shift)
                            threshold = self.social.motion_threshold + max(
                                -0.35, threshold - self.social.motion_threshold
                            )
                            details["view_adjustment"] = threshold - self.social.motion_threshold
                            details["occlusion_aware"] = True
                        if self.attribution:
                            alerts = self.attribution.step(
                                ts,
                                details,
                                measurements,
                                motion,
                                threshold,
                                reset=not self.conflict.zoom.history,
                            ) + [a for a in alerts if a["kind"] != COLLISION]
                        else:
                            alerts = resolve(alerts, details, measurements, threshold)
                    else:
                        level, measurements = self.local.measure(ts, motion, self.conflict)
                        alerts = combine(
                            alerts,
                            details,
                            level,
                            measurements,
                            self.social.motion_threshold,
                            protect_pairs=self.protect_pairs,
                        )
                    details.update(background_activity=level, approaches=measurements)
                    if self.visibility_check:
                        alerts, details["visibility_rejections"] = verify_visibility(
                            alerts, details["image_tracks"], self.conflict.history.prev
                        )
                    if self.circulation:
                        alerts = self.circulation.step(
                            image, ts, details, alerts, reset=not self.conflict.zoom.history
                        )
                        if self.recovery:
                            alerts = self.recovery.step(
                                ts,
                                details,
                                alerts,
                                self.social.motion_threshold,
                                reset=not self.conflict.zoom.history,
                            )
            elif event:
                alerts.insert(0, event)
        if self.closing is not None:
            details["closing_pair"] = self.closing.step(
                ts,
                details["image_tracks"],
                reset=bool(pending is not None and not self.conflict.zoom.history),
            )
        if self.road_gate is not None:
            gate_report = dict(
                details, time_s=round(ts, 5), generation=self.generation, alerts=alerts
            )
            self.road_gate.apply(gate_report)
            if self.screen:
                alerts = self.recovery.finish(details, gate_report["alerts"], alerts)
            else:
                alerts = gate_report["alerts"]
            details.update(continuity=True, confirm_road=True)
            # Display only. None of the estimators or alert gates see these boxes.
            details["image_tracks"].extend(self.participants.inferred)
        return (
            {
                **details,
                "collision_policy": self.policy if self.conflict else "dashcam",
                "motion_peaks": motion,
                "context_verification": self.context,
                "rear_verification": self.rear,
                "rear_pairs": rear_pairs,
                "braking_observations": braking,
                "social_pairs": pairs,
                "metric_contacts": contacts,
                "time_s": round(ts, 5),
                "frame": self.flow.count - 1,
                "generation": self.generation,
                "keyframe": self.flow.key,
                "plane_support": plane.support if plane else None,
                "height_est_m": plane.height if plane else None,
                "depth_status": "estimated" if plane else "unavailable",
                "camera": "moving" if self.moving else "fixed",
                "image_advisories": self.image.step(boxes, size, ts),
                "alerts": alerts,
                "tracks": [
                    {
                        "id": s[0],
                        "label": boxes[live[s[0]]].label,
                        "box": boxes[live[s[0]]].xyxy,
                        "x_m": s[1],
                        "z_m": s[2],
                        "vx_mps": s[3],
                        "vz_mps": s[4],
                        "modes": m,
                        "age": self.age[s[0]],
                        "end_radius_m": tube[-1][-1],
                    }
                    for s, m, tube in zip(states, f.modes, tubes)
                    if s[0] in live
                ],
            },
            boxes,
            f,
            live,
            tubes,
        )
