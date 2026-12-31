# Early and verified warnings on a fixed camera

Use this experimental mode for offline review. Prepare [both models](../README.md#run-the-radar) first.

```sh
opensight guard --source traffic.mp4 --anticipate --fast --jsonl runs/all.jsonl
opensight guard --source traffic.mp4 --anticipate --verified-only --fast --jsonl runs/verified.jsonl
```

Omit `--fast` for live input. In Python pass `anticipate=True` and optionally `verified_only=True` to `MetricSession`. The policy requires fixed-camera guarded mode, social cues and participants. Use `--junction` separately for 0.18 behavior.

A frame processed by this policy has `anticipate: true`. Inspect `alerts` for collision reports, their `image_ids`, normalized `point`, `bridged_ids` and `alert_grade`. Both grades can reach the overlay and notification system. Use separate files when comparing the commands. A webhook or bell may apply a further cooldown.

* **early** means a pair passed the motion and ranking checks. The same unordered pair can produce at most one early alert in 400 ms. Another pair can still trigger. Expect frequent false positives at busy sites.
* **verified** means a pair met the stronger circulation checks or passed an existing Junction path outside circulating views. This is an algorithmic label. It provides no independent confirmation of a crash. A verified report bypasses the early rate limit. `--verified-only` filters early collisions before the frame leaves the policy and keeps other alert types.

## How the decision works

[Anticipate](../python/opensight/anticipation.py) uses the existing [Selective](selective.md) model. The [Rust evaluator](../src/forest.rs) loads the immutable trees once, validates forward edges, and preserves the original comparison and summation order. No new weights were fitted for this release. In circulating views, both vehicles' previous motion can contribute up to 0.6 extra points to the ranking. An early warning requires a closing rate above 0.20 in normalized image units per second. A verified warning requires repeated evidence and the original [Junction](junction.md) checks without the extra ranking points. An uncertain winner causes abstention. Tracking interruptions, a branch change, large camera movement or a time discontinuity reset pair memory.

Elsewhere, if the existing approach checks have no winner and no near tie, a single observed transverse pair may qualify. The `intercept` check uses both vehicles' motion, relative heading, projected miss distance, gap history, local support and pair evidence. A projection alone cannot start it. Other crossing and rear checks remain available.

On full-frame keyframes the built-in detector retains up to 16 lower-confidence vehicle boxes from the same inference. Optical flow can move these boxes between keyframes. After ordinary assignment and checked flow, a weak observation may stand in for a missing track for up to 280 ms since the last regular observation. Both size and center residual must agree. Competing matches within 0.10 normalized residual disqualify the assignment. These observations are marked as bridged and cannot start an ID, refresh the observed history or enter the metric tracker.

## What to monitor

Check [the actual results](../benchmarks/RESULTS-0.19.0.md) before enabling alerts. Matching both vehicles more often also introduced more ID switches. Dense circulation, long occlusion, very short recordings and moving cameras remain difficult. The early alert count alone says little about which vehicles were involved.
