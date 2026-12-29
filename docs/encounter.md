# How guarded assigns a collision to two vehicles

The [fixed-camera guard](guard.md) answers two questions. Is there a plausible impact location? Can the image tracker support a specific pair there? A point alone cannot establish who collided.

## Inspect a decision

```sh
opensight guard --source cctv.mp4 --jsonl runs/guarded.jsonl
opensight guard --source cctv.mp4 --v09 --jsonl runs/previous.jsonl
```

Follow an alert back to the same frame in JSONL.

* For `source=image_pair`, look up both `image_ids` in `image_tracks`. Image IDs can survive changes to the estimated ground plane. The separate `ids` field contains metric IDs only where association succeeded. Treat a generation change as a break in the metric history.
* For `localized_motion`, the location has temporal support but no pair attribution. Empty IDs are intentional. Neither visual route supplies a metric TTC. A training horizon or extrapolation interval is not a countdown.
* Inspect `image_pairs` for candidates, including rejected pairs. Only entries in `alerts` trigger notifications. Inspect `approaches`, `camera_shift`, `street_score`, `view_adjustment` and `visibility_rejections` on motion updates. Evidence is an uncalibrated score.

## Decision path

1. Reuse the [small-object and short-gap tracker](visibility.md). Keep up to eight pairs ranked by the [pair model](participants.md). A candidate needs two distinct IDs, converging geometry, acceptable projection error and agreement with the motion peak within 0.072 in normalized image coordinates. Its rank also reflects persistence and the distance to the peak.
2. [Encounter](../python/opensight/encounter.py) combines local flow with ten scene statistics from up to eight frame differences pooled to 16×9. It checks for supporting peaks 40–550 ms earlier. Background corner displacement and widespread image changes penalize unstable views. Fewer than eight valid peripheral corners yield zero estimated shift, which can underestimate camera motion.
3. When two candidates differ by less than 0.18 in quality, abstain from assigning the pair. A supported pair contributes 60% of the location from extrapolated box contact and 40% from the motion peak. Each image ID can participate in at most one issued pair per update. Anonymous motion needs a nearby prior and stronger local support.
4. A fast pair with at least 250 ms of consistent history can qualify without a motion peak. This requires a projected approach in 0.10–0.65 s, strong alignment, low drift and low background shift. The event carries `geometry_only=true`. The visibility check can still reject a candidate.
5. The [view estimator](../python/opensight/viewpoint.py) pools brightness, saturation, local contrast and gradients into 8×6 cells. It refreshes on resets and at two-second intervals. A street-like score above 0.64 raises the required support by up to 4.8. Below that threshold, a stable view can lower it by up to 1.05. This can increase errors in elevated views. The model receives pixels, not camera identity or file metadata.

The viewpoint estimate is a learned appearance prior. It does not recover camera pose. Fixed-camera crash footage and normal clips differ in composition. A model may exploit that difference even on disjoint files. Performance on new sites, moving cameras and rear-end crashes remains uncertain.

## Rebuild the classifiers

Use the [quickstart](../README.md) environment and follow the source datasets' terms. The motion fit uses [1,009 earlier videos](../benchmarks/real/v10/fit.csv) from the 0.6–0.8 manifests. Of 172,270 examples, 1,733 positives fall inside the impact rectangle less than 1.3 s before contact. Nearby ambiguous samples are excluded. These are weak location labels. The model has no participant supervision from the new pair audit.

The view fit uses the first frames of 737 earlier HWID12 normal files, including 203 marked elevated. The remaining 534 include street, dim and previously excluded views. The target is a coarse visual grouping. The models are a 120-stage histogram gradient booster and a 96-tree Extra Trees classifier. Both trainers check exported tree predictions against scikit-learn. Inference uses the packaged JSON files without scikit-learn.

```sh
python -m pip install scikit-learn==1.10.0
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.context_data data --approach
python -m benchmarks.real.context_data data/v08 --v08 --other-views
python -m benchmarks.real.context_data data/views --viewpoint
python -m train.train_encounter data/features data/encounter.json --data data
python -m train.train_viewpoint data/views data/viewpoint.json
```

See [per-clip results and test protocol](../benchmarks/RESULTS.md). The Rust tracker and PyO3 API are unchanged.
