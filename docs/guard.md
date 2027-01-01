# Guard operation and failure modes

Install and prepare both models using the [quickstart](../README.md). Guard is a read-only research observer. Keep the output separate from vehicle controls and emergency notification systems.

```sh
opensight guard --source traffic.mp4 --jsonl runs/frames.jsonl --record runs/overlay.mp4
opensight guard --source dashcam.mp4 --dashcam --jsonl runs/ego.jsonl --bell
opensight guard --source 0 --show --limit 500
opensight guard --source env:CAMERA_URL --jsonl runs/live.jsonl --webhook-env ALERT_URL
```

Use your own trusted video or an authorized camera. The numeric source selects a local webcam. A direct RTSP URL is accepted. For private streams, pass the environment variable name as shown to keep passwords out of shell history. Native decoders may still log connection details. The reader uses TCP where negotiated, with an eight-second open timeout and four-second read timeout on FFmpeg streams. A dropped stream exits with an error. There is no automatic reconnection. Press Q or Escape in the display window to stop. Without a JSONL path, telemetry goes to standard output. The optional bell emits the terminal BEL character and depends on terminal settings.

## Balance on fixed cameras

Run `opensight guard --source circle.mp4 --balance --fast --jsonl runs/balance.jsonl` or use `MetricSession(fps, balance=True)`. Choose one of `--balance`, `--screen` and `--continuity`. The default guard is unchanged.

* `approach_pairs` stores sensitive candidates for review. In circulating scenes a motion forest trained with difficult negatives contributes 90% of the blended margin. The adjustment also uses prior projected separation, apparent scale ratio and a penalty for missing observations. These scores are uncalibrated. On ordinary roads the list mirrors screened collisions.
* `alerts` drives notifications. In circulating scenes the filter accepts a directly observed Screen pair that is verified, has evidence at least 1.0, or agrees with the approach model on both IDs. A direct approach candidate can also match a recent Screen pair or repeat with evidence of at least 0.4 on both observations. The pair order is immaterial. The history lasts 0.65 seconds and clears on scene changes, clock discontinuities and large camera motion. A qualifying Screen pair has priority. Only one collision can be emitted per frame. Ordinary roads retain the Screen policy.
* A partially hidden vehicle can appear in `image_tracks` with `bridged=true`, a `patch_score` and no metric ID. The system masks the blocking region and compares visible texture against the last measured crop for up to 0.4 seconds. It rejects ambiguous matches. These supplemental boxes are appended after alert evaluation and cannot refresh an ID or confirm a collision.

For stricter delivery use `opensight guard --source circle.mp4 --balance --repeat-pair --fast --jsonl runs/repeated.jsonl`. Before the CLI writes JSONL, it requires direct observations of the same two IDs on an earlier frame 40–600 ms ago, in either an alert or the local approach list. Only a current direct alert can pass. This extra filter can delay or lose genuine warnings. It clears history after a generation change, timestamp reversal, gap over 350 ms, change of road mode or excessive camera motion. For Python, initialize `RepeatPair` from `opensight.confirmation` once per stream and call `gate.apply(report)` on every frame before delivery.

Read [the paired benchmark](../benchmarks/RESULTS.md) before interpreting any warning. The filter still misses most early events.

## Screening notifications

`opensight guard --source circle.mp4 --screen --fast --jsonl runs/screen.jsonl` and `MetricSession(fps, screen=True)` run an optional fixed-camera decision rule. This mode can suppress genuine warnings. The default guard and the original Continuity behavior remain available.

* `review_pairs` records the Continuity collision list before screening. It is local to the frame report. The HUD, bell and webhook read only `alerts`. The candidate list does not count toward screened recall.
* `alerts` carries unrelated advisories and at most one screened collision per frame. A stricter path ranker can select a different pair from the review list. Both rankers share the input tracks and maintain independent histories and cooldowns. The field `screen_basis` explains the decision. Scores are uncalibrated.
* `road` retains a collision that passed the existing straight-road decision or explicit crossing rule. `verified` retains a directly observed verified turn. `path` requires a direct pair that passed projected path checks with at least 0.75 evidence. `turn` requires a direct Continuity pair with trigger margin at least 3.5 and a projected miss at most 0.7 normalized box units.
* `transverse` can admit a repeated crossing before the usual road confirmation window fills. Both image IDs must be present without bridges. The approach must have at least 0.2 s of persistence, closing greater than 0.85 in image-motion units, miss below 0.8 widths, alignment above 0.6 and gap reduction above 0.15. These quantities use image geometry. Do not interpret them as measured distances in metres.

The rule checks these routes in order and never grafts the IDs of one proposal onto another. `--screen` implies `--continuity` and has the same exclusions. See the [paired replay](../benchmarks/RESULTS.md) before selecting a mode.

## Reviewing turns and partial occlusions

Use `opensight guard --source circle.mp4 --continuity --fast --jsonl runs/circle.jsonl` for offline inspection of fixed-camera recordings. This experimental option enables Foresight, reranks circulating pairs and applies the straight-road confirmation rule. Do not combine it with `--check-paths`, `--confirm-road` or `--confirm-pair`. The ordinary guard stays unchanged.

This setting produces frequent false alarms in circulating traffic. Inspect the video and both image IDs before accepting a match. An image track with `extrapolated: true` is a display estimate with no metric ID. [Scoring and limitations](foresight.md#continuity) · [Paired results](../benchmarks/RESULTS.md)

## Fixed-camera collision policies

[Foresight](foresight.md) is an opt-in research policy for recorded, fixed-camera footage. `--foresight` favors early warnings and can flag many ordinary passes. Add `--check-paths` to screen projected roundabout paths before ranking. Add `--verified-only` to discard the early grade. A verified grade describes a model decision. It does not establish a collision. Compare [all operating points](../benchmarks/RESULTS.md) before using these options.

```sh
opensight guard --source cctv.mp4 --policy guarded --jsonl guarded.jsonl
opensight guard --source cctv.mp4 --policy balanced --jsonl balanced.jsonl
opensight guard --source cctv.mp4 --policy review --jsonl review.jsonl
```

The default **guarded** policy [recovers short gaps with pixel motion](occlusion.md) and checks [pair history and local motion](attribution.md). Use `--parallel-depth` to overlap depth prediction and keyframe detection on a multicore CPU. Both jobs finish before the current frame advances. Use `--require-pair` to suppress collision notifications without two visual IDs. This option reduces recall. The [roundabout check](circulation.md) requires repeated evidence from the same two vehicles when the camera looks like a circulating junction. Use `--roundabout` to force this stricter mode. It can substantially reduce incident detection. For comparisons, use `--v12` for [0.12](attribution.md), `--v11` for [0.11](occlusion.md), `--v10` for [0.10](encounter.md), `--v09` for [0.9](visibility.md) or `--legacy-pairs` for [0.8](participants.md). These compatibility flags require fixed-camera guarded with participants and social cues enabled. Use `--no-participants` to disable the participant pipeline. The new policy can issue an anonymous `localized_motion` alert. Rejected candidates in `visibility_rejections` are diagnostic only.

### Crossing and overlap checks

[Persistence](persistence.md) trains on difficult control examples and checks repeated pair observations on fixed cameras. Run with `--persistence`. Compare [earlier warnings and nuisance alerts](../benchmarks/RESULTS-0.24.0.md) on the same inputs.

[Sustained](sustained.md) adds a fallback for pairs that keep closing and delays isolated warnings for nearly opposite motion. Use `--sustained` on a fixed camera. Check the [per-camera results](../benchmarks/RESULTS-0.23.0.md) before comparing alert rates.

[Consensus](consensus.md) requires two motion models to support the same approaching pair in circulating traffic. Use `--consensus` alone for the 0.22 research policy, or add `--confirm-pair` for a second notification filter. This policy missed 37 of 51 development events before onset. See the [trade-off by camera](../benchmarks/RESULTS-0.22.0.md).

[Arc](arc.md) combines two motion scores on fixed cameras. Use `--arc` for all collision reports or `--arc --verified-only` for the stricter grade. Review the [per-camera counts](../benchmarks/RESULTS-0.21.0.md) before enabling notifications.

[Converge](converge.md) uses motion history to filter alerts from fixed cameras. Run `opensight guard --source traffic.mp4 --converge --fast --jsonl runs/converge.jsonl` on a recording. Omit `--fast` for a live source. The filter missed 40 of 51 development events before onset. See [paired measurements](../benchmarks/RESULTS-0.20.0.md).

[Anticipate](anticipation.md) is an opt-in alternative for fixed cameras. Use `--anticipate` for both grades or add `--verified-only` to suppress the early grade. The more sensitive setting flagged 25 of 72 new control windows in Carmel. The stricter setting missed 47 of 51 development events before onset. See [measurements](../benchmarks/RESULTS-0.19.0.md).

Use the [Junction policy](junction.md) to test crossing vehicles on a fixed camera. It rechecks ambiguous tracking assignments and requires stronger evidence in circulating traffic. This substantially reduces early roundabout warnings. Only entries in `alerts` trigger notifications. `junction_candidate` is a diagnostic record.

```sh
opensight guard --source traffic.mp4 --junction --fast --jsonl runs/junction.jsonl
```

### Selective pair warnings

Use [Selective](selective.md) for an experimental comparison on a fixed camera. It applies a separate approach test outside circulating views and can suppress genuine crossing conflicts. It keeps the default policy unchanged. Read the [observed tradeoffs](../benchmarks/RESULTS-0.17.0.md) before interpreting notifications.

```sh
opensight guard --source traffic.mp4 --selective --fast --jsonl runs/selective.jsonl
```

### Temporal evidence and confirmation

For local files, `--fast` limits width to 1280 pixels and overlaps decoding, detection and depth estimation. Omit it for live streams.

Use [early pair ranking](advance.md) with `--advance` to score motion before onset. Combining it with `--roundabout` lowers the early warning threshold and produces more alerts. Reserve this combination for offline inspection.

Use [temporal scoring](temporal.md) with `--temporal` for experimental fixed-camera pair detection. Add `--confirm-pair` to require repeated reports of the same two IDs. This removes anonymous and transient warnings and reduces recall. The optional `closing_pair` field is for inspection only. It never triggers a collision notification.

### Experimental recovery

Use `opensight guard --source cctv.mp4 --recovery --jsonl runs/recovery.jsonl` to add the [0.14 recovery models](recovery.md). Default guarded behavior stays at 0.13. This option requires the current fixed-camera guarded policy. On the held-out event files the option increased both early warnings and alerts in the opening seconds. Use `--require-pair` to suppress anonymous collision notifications. A pair can still be wrong. Combining recovery with `--roundabout` forces the scene classification and allows the recovery rules to add events after the strict check. The benchmark used automatic classification.

### Earlier decision rules

The underlying v0.7 route applies [local verification and rear contact checks](longitudinal.md) on fixed CCTV. Three inherited conditions below may support a decision when the local verifier agrees. The verifier can also admit weaker motion with sustained evidence or a confirmed rear approach. **Balanced** and **review** retain their previous logit thresholds of 2.25 and 0.50, with a 0.5 bonus for a nearby metric contact. Review is intended for offline inspection. It flags most normal clips. Keep external notifications off for review. Dashcams use camera-relative estimates and reject other policies.

* **Motion with a metric pair** requires both tracks to be live, at least 0.16 s old (minimum three frames), a projected conflict within 0.08 normalized image distance and support no older than 0.15 s. The default minimum closing speed is 4.5 m/s. The current motion score must reach 1.5 with a recent score of at least 1.0. Risk needs to reach 0.68, relaxed by 0.08 at a motion score of 3 or more. Support discounts risk by distance and elapsed time. Weak motion below 2.75 requires support of 0.70 instead of 0.45.
* **Motion with opposing flow** requires local motion vectors moving toward the same area, a score of 1.5, previous score of 0.5 and convergence of 2.5 (5 for weak motion). Flow uses the motion map in pixels per 100 ms.
* **Persistent motion** requires a score of 3.8 and a previous score of 2.75. The prior is the largest nearby peak 0.04–0.30 s earlier. The two motion-only routes leave event IDs empty and omit TTC. An unconfirmed pair can still appear in diagnostic fields.

These are heuristic scores. See [the full defaults](../examples/social.json) and [paired measurements](../benchmarks/RESULTS.md). Use a JSON object with any subset of the keys. Rust applies `min_closing` to radial speed and `queue_speed` to relative speed in m/s, `margin` to closest clearance in metres and `threshold` to the pair score. Remaining settings control the fixed-camera warning decision. Disabling the field restores the 0.5.0 decision rule with threshold 3.25.

```sh
opensight guard --source cctv.mp4 --social-config examples/social.json --jsonl social.jsonl
opensight guard --source cctv.mp4 --no-social --jsonl legacy.jsonl
```

A small supervised network processes eight past motion slices from two image resolutions, at up to 10 updates per second. Motion runs concurrently with detection. The caller waits for both branches on the current frame. A cut or time gap clears the motion history. A missing ground fit prevents metric contact estimation, while image motion can still produce a warning.

A fixed-view collision in `alerts` has a normalized image point, a score and a source field. The motion horizon is the positive training interval, 1.3 s on the new guarded path and 1.1 s on earlier paths. A geometric contact may supply an estimated TTC. A visual pair carries two image IDs and normalized participant boxes, plus both current metric IDs when available. This visual route omits TTC. A motion-only alert has an empty ID list and no TTC. The image marker locates that forecast. A score has no probability interpretation. `metric_contacts` and `motion_peaks` are intermediate evidence. Peaks occur only at inference updates. The webhook cooldown groups visual warnings by unordered image pair and motion-only alerts by kind for two seconds. Clip-level recall measures the raw JSONL stream before this cooldown.

### Experimental local verification

Pass `--context` with fixed-camera guarded to check spatial motion patterns before accepting a warning. This can both suppress and add warnings. This switches off the new rear model. The [0.6 evaluation](../benchmarks/RESULTS-0.6.0.md) showed no net gain in localized hits and more flagged high-angle negatives. It remains disabled by default. See [architecture and training](context.md) for score semantics and restrictions.

## What a warning means

* **Metric contact** requires positive predicted time to contact below 1.5 seconds. For pairs, use radius 1 m per object, closing speed ≥1.25 m/s, peak pair speed ≥2 m/s and a 30 ms exclusion for existing contact. For the legacy contact bonus in fixed views, at least one box center must move a quarter of a box dimension in normalized image coordinates over a window of up to 0.4 s. Two consecutive candidate frames are required. Balanced, review and legacy guarded can use this bonus. The new guarded policy uses the separate pair tests above. On dashcams this rule directly triggers collision warnings. A perspective error or identity switch can still produce an alert.
* **Cut-in** flags lateral convergence at short longitudinal separation, or movement toward a camera-relative corridor with `--dashcam`. It assumes approximately forward-facing axes. **Wrong-way** needs an explicit permitted direction in ground coordinates, for example `--direction 0 1` on a one-way view. The speed threshold against that direction is 2 m/s.
* **Unseen road obstacle** means a nonstandard prompt match at score ≥0.25 within a forward corridor. This includes animals or cargo in the default vocabulary. The name does not establish novelty, drivable space or danger. A custom label such as “white van” also falls outside the default vehicle allowlist. Inspect the vocabulary before enabling notifications.
* A separate `image_advisories` array records image-plane overlap candidates for analysis. These have separate IDs. They never trigger a bell, red metric warning or webhook. A rejected ground plane pauses metric alerts.

## Telemetry

Each frame carries time, frame number, track generation, keyframe status, ground support fraction, estimated camera height, tracks, projected social pairs, image advisories and confirmed rule alerts. Tracks include the full-resolution box, estimated position and velocity on the road, mode probabilities, age and forecast end radius. IDs can restart when the generation changes. The indicator `estimated` is never a survey certificate. The height and horizontal scale depend on an assumed 70-degree field of view, square pixels and a centered principal point.

Optional webhook delivery sends only time, a marker for estimated geometry and new alerts as JSON. The destination must use HTTPS, except for a local test receiver. A bounded eight-message queue, two-second per-event cooldown, short network timeouts and disabled redirects keep delivery off the inference thread. Failures or backlog are reported at shutdown. There is no persistent spool, signing, delivery guarantee or automatic retry. Restrict access to telemetry. No webhook is enabled by default.

The filter uses nominal FPS for dynamical time steps. File timestamps are used to score events. Variable frame rates, moving cameras, zoom and camera vibration degrade estimates. The dashcam option adds a camera-relative closing rule and smooths the fitted plane. There is no visual odometry, ego CAN input, lane segmentation or metric speed certification. A straight queue, an overpass or a bend can defeat these assumptions.
