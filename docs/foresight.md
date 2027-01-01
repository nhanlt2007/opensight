# Foresight on a fixed camera

Foresight is an experimental policy for reviewing recordings. The training signal describes the time of a potential incident. It does not name the two vehicles involved. A correctly timed alert can identify the wrong pair. [Measured results](../benchmarks/RESULTS.md) include both checks.

## Compare alert grades

After [installing the models](../README.md#run-the-radar), run these commands on the same recording.

```sh
opensight guard --source traffic.mp4 --foresight --fast --jsonl runs/all.jsonl
opensight guard --source traffic.mp4 --foresight --verified-only --fast --jsonl runs/strict.jsonl
```

The Python equivalents are `MetricSession(fps, foresight=True)` and `MetricSession(fps, foresight=True, verified_only=True)`. Use the default guarded policy with participant tracking and social cues. The mode rejects moving-camera and legacy options. The default guard, `--persistence` and Rust API remain available unchanged.

The first command emits both grades. Its early alerts can be frequent on ordinary traffic. For those alerts `confirmed` is false. The second command suppresses early alerts without reranking. A verified alert still needs human review. The policy does not actuate a vehicle. Keep it separate from emergency notifications and driving decisions.

## Screen roundabout approaches

Run `opensight guard --source traffic.mp4 --foresight --check-paths --fast --jsonl runs/paths.jsonl` or use `MetricSession(fps, foresight=True, check_paths=True)`. The extra check applies only inside the circulating ranker. It runs after the usual motion and score requirements and before choosing the winning pair. A rejected pair can therefore make room for another candidate. The straight-road and crossing branches stay unchanged.

The filter projects the relative displacement of the box centres up to 1.5 seconds. The x and y offsets are divided by the pair's mean width and height respectively. A closest approach outside the resulting unit ellipse is discarded. This is an image-space approximation. It can reject real side impacts, especially with truncated boxes or different vehicle sizes.

For each surviving pair the adjustment is alignment clipped to [0, 1] plus the smaller-to-larger area ratio, minus projected miss, eight times camera shift and a 2.8 point offset. Add two points for possible braking only with two directly visible vehicles, two or more past pair samples, gap below 1.65, heading cosine over 0.85, area ratio over 0.65, miss below 0.8, mean closing rate over 0.2 and a decrease in either vehicle's normalized speed over 0.2. Earlier history can include bridged boxes. A currently hidden vehicle cannot receive this bonus. This heuristic cannot identify which driver braked.

The report includes `check_paths` on policy updates. Surviving circulating alerts expose `projected_miss` and `path_adjustment`. Neither value is a probability. The operating point was selected on the development sets and loses many early warnings. See [the paired replay](../benchmarks/RESULTS.md) before enabling it.

## Confirm straight-road alerts

`opensight guard --source traffic.mp4 --foresight --confirm-road --fast --jsonl runs/road.jsonl` applies a separate filter after inference. The Python equivalent is to create one `opensight.road_confirmation.RoadConfirmation` per recording and call `apply(report)` once per frame before sending notifications. It changes the alerts in place.

The filter requires four unbridged observations of the same unordered pair within 500 ms spanning at least 300 ms. The contact estimates must stay within 0.06 normalized image distance of the current point. Circulating scenes, the dedicated crossing path and unrelated alerts bypass the filter. Do not combine it with `--confirm-pair`. The extra confirmation can remove legitimate warnings, including seven of nine previously flagged TAD recordings. See [the separate transfer test](../benchmarks/RESULTS-0.25.0.md#optional-road-confirmation).

## How it follows a partially hidden vehicle

* On every fifth frame the detector considers a small number of faint vehicle boxes. A fresh box scoring from 0.02 up to 0.03 needs an unambiguous same-class match to a prior box scoring at least 0.25. The size and displacement checks use the prior propagated by Lucas–Kanade flow. The faint observation cannot authorize another such observation.
* A track that disappears can use a short bridge. The forward and reverse optical flow check drops points inside visible boxes in the new frame. A missing track needs three surviving points and a plausible displacement relative to its own velocity. This reduces drift toward the foreground vehicle. It can also discard genuine matches under heavy occlusion.
* The pair key is unordered. A history sample expires after 250 ms or a projected contact displacement of 0.12 in normalized image coordinates. A hidden participant must belong to the same pair and have a prior direct observation with sufficient evidence. Two hidden vehicles cannot trigger a warning. A projection cannot seed another pair observation.

## How it ranks a warning

The [shared feature builder](../python/opensight/approach_history.py) adds eight values to the existing 55 image-pair features. They measure elapsed time, closure over that interval, changes in speed, miss distance, heading alignment and overlap, movement of the projected contact point and disagreement in projected arrival time. Missing history uses zero elapsed time and zero deltas. Time and features come from current and earlier observations only.

For a scene with circulation margin at least 0.55, [the policy](../python/opensight/foresight.py) checks motion, size and projected separation. It combines 75% of the new model margin, 15% of the Persistence control margin and 10% of the Arc margin. Shrinking separation and sustained closure add support. A large projected miss or an occluded participant costs support. The operating threshold is −2.75 at the default motion setting. These scores are ranking values, not probabilities. A second candidate within 0.15 that shares an ID or projects nearby causes abstention.

The verified grade here also requires two direct observations, agreement between the rankers and the stricter Persistence approach checks. Elsewhere the existing straight-road logic remains in charge. If the scene classifier indicates possible circulation at a lower margin, a unique crossing with fast closure, a small projected miss and support from both older rankers can receive an early alert. A change in scene mode, large camera shift, non-increasing timestamp or time gap clears pair history.

## Refit from video

Install the realtime, evaluation and ranking extras. Supply the TAU recordings and 200-frame OTA windows from the [training manifests](../train/train_margin.py). Use an empty cache for a new extraction. Each file is named after the input digest. Changing the tracker or preprocessing requires a fresh cache.

```sh
python -m train.train_foresight runs/features --videos data/round --ota data/windows
python -m train.train_foresight runs/features --output runs/forecast.json
```

Extraction can be split with `--index 0 --count 4` through `--index 3 --count 4`. Finish all shards before fitting. The reference fit used scikit-learn 1.10.0. Python and Rust decision values must agree on every training row to absolute tolerance 1e-10 before export.

The 102 event recordings contribute positives during the 1.5 seconds before labeled onset. Earlier context has negative weight 0.01. The 66 ordinary videos, 34 three-second openings and 288 older control windows supply negatives. Controls with a drop in normalized separation above 0.08 receive four times the ordinary weight. The fit balances total positive and negative weight.

The 51 development events are excluded from fitting. They influenced model and threshold selection. The model can learn site-specific paths from projected contact points. The normal TAU set and the opening set are training checks. Neither provides an independent false alarm estimate.

## Continuity

`MetricSession(fps, continuity=True)` and `opensight guard --source roundabout.mp4 --continuity --fast --jsonl runs/turns.jsonl` opt into the same fixed-camera policy. It is intended for offline review. The change addresses two different problems.

* **When to warn.** In a circulating scene the ordinary Foresight support checks still reject weak approaches. A capped change in speed and transverse velocity can compensate for a deteriorating straight-line projection. The smaller of current and incoming miss distances contributes only when the incoming motion is closing. Braking support for close followers requires two visible vehicles. Camera movement reduces support. The score at this stage appears as `trigger_margin`. The threshold applies here, before ranking. A score in these units is not a probability.
* **Which pair to show.** Among eligible pairs, the priority is `(1 + trigger_margin) × sqrt(area_ratio) × (1 + direct_samples / 4) / ((0.5 + gap)² × (1 + projected_miss))`. Distances use projected box widths and heights. Direct samples count recent pair observations in the bounded history. A second proposal sharing a vehicle or a nearby contact point within 15% of the top priority causes abstention. The output field `evidence` carries this priority for circulating alerts. Scores from other branches use different scales.

A pair with one flow bridge may refer back to the last direct observation through multiple updates for at most 250 ms. Both IDs must agree, the contact point must stay within 0.12 normalized image units and the gap must shrink for a hidden alert. The bridge cannot refresh the timestamp. Scene changes, excessive camera shift and time discontinuities reset history.

Separately, an ID lost after at least four samples spanning 180 ms may remain in `image_tracks` for up to 240 ms if the projected box partially overlaps a visible vehicle. The method checks recent position and size residuals, displacement, bounds and duplicates. An extrapolation carries `bridged: true`, `extrapolated: true` and `metric_id: null`. It appears only after alert processing. It cannot sustain a warning, update motion history or establish a direct measurement. Full occlusion and multiple similar vehicles remain difficult.

Outside the circulating branch, the [road gate](../python/opensight/road_confirmation.py) requires four direct reports spanning at least 300 ms in a 500 ms window for ordinary Foresight alerts. Explicit crossing events bypass it. This reduces sensitivity on straight roads. `--verified-only` further suppresses early-grade warnings. The [evaluation](../benchmarks/RESULTS.md) uses both grades and counts every collision report before any notification cooldown.
