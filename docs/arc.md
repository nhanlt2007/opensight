# Arc for fixed cameras

Arc is an experimental guard option. It recovered all 23 early development warnings that Converge lost, but it also flagged 23/55 new Carmel controls. **Do not use it to make driving decisions.** See the [paired measurements](../benchmarks/RESULTS-0.21.0.md) for the separate results with only the stricter grade.

Prepare the [models](../README.md#run-the-radar) and use a separate process for each comparison.

```sh
opensight guard --source traffic.mp4 --arc --fast --jsonl runs/all.jsonl
opensight guard --source traffic.mp4 --arc --verified-only --fast --jsonl runs/strict.jsonl
opensight guard --source traffic.mp4 --converge --fast --jsonl runs/previous.jsonl
```

In Python use `MetricSession(fps, arc=True)` or `MetricSession(fps, arc=True, verified_only=True)`. Arc requires a fixed camera, the guarded policy, social cues and participant tracking. Omit `--fast` for live input. Neither flag changes the default guard.

## Inspect a report

On scheduled decisions, `arc` identifies the policy. Collision alerts include the normalized image location in `point`, the two local image track IDs in `image_ids`, and any temporarily projected participant in `bridged_ids`. IDs are valid only within one session. For circulating traffic the alert also includes the raw `arc_margin`, the motion-based `onset_margin` and whether the same pair appeared in the last decision. Neither score is a probability.

* `early` is a candidate that passed the alert threshold. Reports for the same unordered pair are spaced by at least 0.4 seconds. Both grades can reach notifications when `--verified-only` is absent.
* `verified` indicates additional motion evidence on a roundabout. For other scenes, Arc keeps the [Converge](converge.md) checks and their upstream grades. This flag gives no independent confirmation of a crash or its participants.
* `--verified-only` suppresses early reports after selecting a pair. It does not change tracking, substitute the next pair or require human verification.

## Occlusion and weak detections

The detector runs on keyframes. Between them the tracker propagates low-confidence vehicle boxes with forward and backward Lucas–Kanade checks. A new weak box can become an image observation if the previous keyframe produced a matching label, both scores are at least 0.07, the new box spans at least five pixels per side, and its motion and size agree with the propagated position. Reciprocal matching requires a normalized center residual below 0.36 and a margin of at least 0.10 over alternatives. Strong detections and local crop measurements take precedence. The extra boxes never enter the metric filter.

This gives partially visible vehicles a second opportunity to enter the tracker. It also allows persistent false detections to survive. The separate short-gap projection path can continue an existing ID but cannot create a new one. A projected participant in a circulating alert requires a directly observed pair in the preceding decision. Two projected IDs cannot trigger a warning.

## Roundabout scoring

At circulation margin ≥0.55 the [scorer](../python/opensight/arc.py) combines the [Anticipate](anticipation.md) motion margin with a 0.25 offset and 25% of the new tree margin clipped to [−2, 2]. A previous match within 250 ms and 0.12 normalized image distance contributes up to 0.20. Projecting one participant costs 0.55. A closing rate above 0.20 is required. A competing pair within 0.15 points sharing a vehicle or a nearby location suppresses the decision.

For the verified grade in circulating scenes both vehicles must be observed, the pair must recur, and its previous tree margin must be at least −1. The current margin must reach 0.5 at the standard threshold, closing rate must exceed 0.30, and projected miss must be below 1.25 vehicle widths in normalized coordinates. Discontinuities, scene changes and large camera shifts clear decision history.

## Training and reproducibility

The [trainer](../train/train_arc.py) fits 600 histogram gradient boosted trees using 55 pair features. These include normalized location and scene density, so a model can learn site-specific patterns. Training used 202 earlier TAU files or openings and 216 label-zero OTA windows from 0.17 through 0.19. We treated all eligible pairs in the final 1.5 seconds before onset as weak positives. Unrelated pairs can receive this label. The 51 development episodes and 0.20 controls influenced model or threshold selection. Neither entered the new fit. The 0.21 evaluations were held aside.

```sh
python -m pip install scikit-learn==1.10.0
python -m benchmarks.real.selective_data data/ota17 --archives data/ota
python -m benchmarks.real.selective_data data/ota17 --archives data/ota --v18
python -m benchmarks.real.selective_data data/ota17 --archives data/ota --v19
OMP_NUM_THREADS=4 python -m train.train_arc runs/cache --videos data/round --ota data/ota17 --output runs/arc.json
```

Put the TAU clips, ordinary traffic and opening clips in data/round for this command. The manifest order, hyperparameters and seed are fixed. The release used cached features. On the same cache, `python -m train.train_arc runs/cache --output runs/repeat.json` reproduced the model byte for byte. The trainer compares all native Rust scores to the fitted classifier with absolute tolerance 1e-10. Re-extracting features on other platforms may change results. Inference uses bundled weights without scikit-learn. The source dataset terms include OTA noncommercial restrictions.
