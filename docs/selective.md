# Selective warnings for fixed cameras

Use this experimental option to compare warnings on a local recording with [Advance](advance.md). Run both commands with the same source, resolution and clock. The [benchmark](../benchmarks/RESULTS-0.17.0.md) separates early warnings from vehicle identification.

```sh
opensight guard --source traffic.mp4 --advance --fast --jsonl runs/advance.jsonl
opensight guard --source traffic.mp4 --selective --fast --jsonl runs/selective.jsonl
```

To use a live fixed camera, omit `--fast`. This policy requires guarded mode, social evidence, participant attribution and occlusion tracking. It cannot be combined with a forced roundabout, dashcam, temporal, recovery or compatibility policy. The Python entry point is `MetricSession(fps, selective=True)`. The default guard and Rust API remain unchanged.

## How the system chooses a pair

[Paths](../python/opensight/recovery.py) estimates motion from actual box observations. Features include separation and relative velocity in units of box dimensions, the gap over earlier frames, steering, overlap, estimated closest approach and motion around a possible conflict. The [decision](../python/opensight/selective.py) runs after association. It cannot split a merged box, restore a missing detection or correct a prior ID swap.

* At a circulation margin of 0.55 or more, a tree ensemble scores eligible pairs. A margin of −3.4 is the base cutoff. This is a sensitive operating point. One observed report can suffice.
* Elsewhere, two consecutive eligible reports of the same pair must agree within 250 ms and 0.16 normalized image units. A separate check looks for a stopped leader, sustained closure or crossing motion corroborated by the upstream guard. The main approach check rejects distant pairs unless the boxes are already close and overlapping. This costs some early and side-impact warnings.
* A prior positive margin contributes at most 0.2. A projected track requires a direct predecessor with nonnegative margin, a projected location within 0.11 normalized units, a shrinking gap and at least two earlier observations. Only one participant may be projected. A projected report cannot renew this evidence. Confidence is penalized by 0.35.
* The guard declines to choose when an alternative within 0.15 score units shares an ID or has a nearby conflict location. It emits at most one collision pair per decision. Independent hazards can compete. A timestamp reversal, a gap over 350 ms, a scene-mode change or a large camera shift clears the history.

On decision frames `selective` identifies the policy. Pair records include `image_ids`, `participant_boxes`, `bridged_ids`, `repeated`, `longitudinal`, `corroborated` and `selective_margin`. Corroboration means that the upstream guard nominated the same IDs. The margin has different scales across branches. It does not estimate probability or time to collision. A 1.5 second forecast horizon describes the evaluation window. It does not guarantee 1.5 seconds of advance notice.

## Refit the circulating-traffic ranker

Use the [Advance training layout](advance.md#train-the-ranker) and Python 3.13.14 with scikit-learn 1.10.0.

```sh
python -m train.train_advance runs/features --media data/training
python -m train.train_advance runs/features --selective --output runs/selective.json
```

The release reused the previously extracted hash-keyed features from 162 recordings. The input contains 16,462 eligible pairs, including 1,576 weak positives. Every eligible pair in the 1.5 seconds before a category C onset receives a positive label. This includes bystanders. The remaining event context has weight 0.28. Negative clips and openings have weight 2.0. Positive weight balances the classes. The fit uses 700 trees with at most 37 leaves and excludes absolute location, activity, camera shift and density from the fitted columns. Export checks all margins against scikit-learn. Runtime loads the [bundled JSON](../python/opensight/selective.json) once per process.

Model size and thresholds were selected using existing development recordings. An apparent improvement on these cameras can reflect selection bias. Establish independent local labels before interpreting any score. Keep the output separate from steering, braking and emergency dispatch.
