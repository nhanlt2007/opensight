# Following two vehicles through a short gap

Use the [installation steps](../README.md) first. These commands operate on a fixed camera recording.

```sh
opensight guard --source cctv.mp4 --jsonl runs/all.jsonl --record runs/hud.mp4
opensight guard --source cctv.mp4 --require-pair --jsonl runs/pairs.jsonl
opensight guard --source cctv.mp4 --v10 --jsonl runs/previous.jsonl
```

## Reading the evidence

An alert with `source=image_pair` names two `image_ids`. Find the same IDs in `image_tracks`. The pair's `bridged_ids` identifies which participant, if any, used short-term flow recovery. The overlay marks that image ID with a tilde. A track with `bridged=true` has no new metric observation. Image IDs and the metric `ids` are separate namespaces. When the detector returns, the tracker attempts to associate its box to the last observed track.

A `localized_motion` alert can be a valid location hit without any vehicle IDs. By default, this can still trigger a notification. The optional `--require-pair` filter removes collision alerts without two visual IDs before JSONL, overlay, bell and webhook delivery. It preserves other alert kinds and intermediate evidence. This filter sacrifices recall. Two IDs alone do not prove the vehicles will collide.

## Recovery and rejection rules

1. Keep the original full-frame detector and [one local crop](visibility.md) budget. For this crop only, the partial detector uses a lower score threshold (0.056 on the standard graph). Weak observations can start tracks but cannot start a bridge below 0.12.
2. An absent vehicle needs at least three samples covering 120 ms. Track a 3×3 grid from the preceding image with forward and backward Lucas–Kanade flow. At least three points must pass the round-trip check. Reject a predicted center more than 0.38 box units from the velocity extrapolation, an out-of-frame box or a likely duplicate.
3. Blend 70% of the flow center with 30% of the motion estimate, retaining the last observed size. After 160 ms require overlap with a current, non-bridged box. Stop after 280 ms. A time reversal, large gap, resolution change or broken flow chain cancels recovery. This branch never writes its estimates back into observation history or the metric filter.
4. Reject pairs with two recovered participants. A single recovered participant requires at least 80 ms of pair history and incurs a score penalty. Geometry alone cannot trigger an alert on such a pair. Distinct crossing headings and sustained convergence can strengthen a locally supported pair.
5. The [0.10 viewpoint penalty](encounter.md) can still make a decision stricter. Its downward adjustment is capped at 0.35. On a steady background, repeated strong local evidence can compensate for missing counterflow. Camera motion above the shift threshold reduces anonymous support.

The changes are in [occlusion.py](../python/opensight/occlusion.py), [participants.py](../python/opensight/participants.py) and [encounter.py](../python/opensight/encounter.py). The existing models, Rust core and PyO3 interface are unchanged.

## When it fails

Texture can follow the occluding object, especially when two cars share an edge. A faint duplicate detection can take a new ID. A prediction outside the frame cannot establish the identity of a car entering the scene. Strong braking and acceleration violate the short constant-velocity check. The [evaluation](../benchmarks/RESULTS.md) reports increased ID changes and additional unmatched boxes alongside higher simultaneous pair recovery.
