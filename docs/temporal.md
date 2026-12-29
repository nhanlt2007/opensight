# Temporal evidence for a fixed camera

Use the two switches separately when comparing policies. The default guard and the [0.14 recovery option](recovery.md) remain available. Run on local footage before connecting a notification sink.

```sh
opensight guard --source traffic.mp4 --temporal --fast --jsonl runs/temporal.jsonl
opensight guard --source traffic.mp4 --temporal --confirm-pair --jsonl runs/confirmed.jsonl
```

## Processing local files

`--fast` reads one frame ahead, preserves file timestamps, uses one OpenCV thread and runs depth estimation alongside detection. It resizes frames wider than 1280 pixels to that width, preserving aspect ratio. Image coordinates and recorded video use the resized dimensions. This can affect small-object detection. Omit the flag for full-resolution playback, webcams or network streams.

## Candidate selection

`MetricSession(fps, temporal=True)` selects the new mode. The CLI rejects combining it with `--recovery`, historical policies, dashcam, context verification or disabled social and participant tracking. The Rust interface and the 0.14 ranker weights are unchanged.

* **Roundabouts.** The [temporal scorer](../python/opensight/temporal.py) evaluates a circulating scene with classifier margin at least 0.45. Forcing the older circulation check with `--roundabout` does not bypass this extra margin. A candidate needs repeated pair evidence, a stable point and shrinking gap, or local motion support. The repeated test compares the same two visual IDs in successive samples less than 0.25 s apart. Near-parallel vehicles with low relative motion are rejected.
* **Rear approaches.** Even outside a confident roundabout view, sustained closure on a slow or braking leader can qualify. Tests use earlier and recent velocities scaled by image box dimensions, projected miss, alignment, shrinking separation, size ratio and point stability. Image-space perspective can mimic closure or hide braking. Inspect `longitudinal`, `raw_margin` and `repeated` on extra pair alerts. Scores are margins, without probability calibration.
* **Occlusion.** Only one member of a proposed pair may be projected. In temporal mode the optical-flow bridge can continue beyond 0.28 s to 0.40 s when five earlier observations, confidence, continuous texture tracking, low drift and a partially overlapping visible box support it. A projected box does not update observed history or the Rust filter. Large camera shifts clear temporal evidence.
* **Inspection.** A separate [closing-pair estimate](../python/opensight/closing.py) uses up to 0.65 s of image observations. The optional `closing_pair` field contains follower and leader image IDs, projected IDs and a ranking score. It is null on insufficient or ambiguous evidence. It can be wrong and never triggers a warning. The benchmark scores the unordered identities only.

## Notification filter

`--confirm-pair` runs after guarded inference. It accepts a collision only on the third or later distinct report for the same two IDs within 0.4 s. Observations must span at least 0.16 s and at least two must show both vehicles directly. Identity order is ignored. A seek, time gap over 0.35 s or change of generation resets the history. A repeated entry for the same pair in a single report counts once. Other types of alerts pass through.

Confirmed alerts include `confirmation_samples` and `confirmation_span_s`. Filtering affects JSONL, the overlay and notifications. Keep an unfiltered replay to inspect suppressed events. The filter delays alerts and misses many short conflicts, especially if a car disappears. [Measured trade-offs](../benchmarks/RESULTS.md).
