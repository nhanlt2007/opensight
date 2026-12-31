# Converge for fixed cameras

Converge is a research option for comparing collision filters on the same input. Its more selective roundabout policy **missed 40 of 51 events before onset** in development. Keep it separate from vehicle control and emergency systems.

Prepare the [models](../README.md#run-the-radar), then run each policy in a fresh process.

```sh
opensight guard --source traffic.mp4 --converge --fast --jsonl runs/converge.jsonl
opensight guard --source traffic.mp4 --anticipate --fast --jsonl runs/anticipate.jsonl
opensight guard --source traffic.mp4 --anticipate --verified-only --fast --jsonl runs/verified.jsonl
```

Use `MetricSession(fps, converge=True)` in Python. This option requires fixed-camera guarded mode with social cues and participants. Omit `--fast` for a live source. The default and previous modes remain available. Only emitted collision reports count in the [paired evaluation](../benchmarks/RESULTS-0.20.0.md).

## Reading an alert

Look for `converge` on scheduled reports and on individual collision alerts. Inspect `image_ids`, `bridged_ids` and the normalized image `point`. Image IDs are local to the session. An ID cannot be used to identify the same vehicle on a second camera. For circulating traffic, `convergence_margin` is a raw tree score, `repeated` indicates that the pair and location recurred, and `evidence` includes the prior observation. These values do not estimate collision probability. An additional shallow-angle approach may carry `merging`. This is a single decision policy with no `alert_grade`.

## Decision and tradeoffs

[Motion features](../python/opensight/recovery.py) measure relative position and velocity using each vehicle's image size. The bearing, projected miss and normalized gap describe the approach. A circulation margin of at least 0.55 selects the new branch. An eligible pair must be closing faster than 0.35 normalized units per second, have projected miss below 1.15, and have a measured gap decrease above 0.08.

The [scorer](../python/opensight/converge.py) adds 35% of the previous score, clipped to [−3, 3]. A match requires the same unordered pair in the preceding decision within 250 ms and a location shift below 0.12 normalized image units. Missing prior evidence incurs a 1.05 penalty. A projected participant costs an additional 0.55 and requires a nonnegative prior from a directly observed pair. Two projected participants cannot trigger an alert. A combined score of 0.55 passes at the standard threshold. Competing scores within 0.20 sharing a vehicle or close location suppress the decision. Time gaps, scene changes and camera movement reset the history.

Elsewhere the previous crossing and rear checks run first. A fallback covers a shallow angle between two directly observed moving vehicles with a shrinking gap, small projected miss, alignment, pair evidence and independent local support. Multiple plausible matches cause abstention.

For weak reacquisitions the last ordinary observation and checked flow take priority. The fallback samples body color from the current image. A normalized color distance above 0.22 or a center residual above 0.32 rejects the link. After 200 ms the color limit drops to 0.13. The original 280 ms expiry still applies. Weak boxes cannot renew their own history. Lighting changes, occlusion and nearby vehicles with similar colors remain failure modes.

## Refit the model

The [trainer](../train/train_converge.py) consumes the older Roundabout-TAU training clips and the label-zero windows in the 0.17 and 0.18 Carmel manifests. The two OTA folders can share a root because their names are distinct. The 0.19 and 0.20 windows and the 51 development filenames are excluded from the fit. Camera sites may recur across sources. The 0.19 controls and development trajectories influenced the choice of thresholds. Only pre-onset observations enter the positive video features. Every eligible pair in the final 1.5 s is weakly labeled, including unrelated vehicles. This can produce both early misses and incorrect identities.

```sh
python -m pip install scikit-learn==1.10.0
python -m benchmarks.real.selective_data data/train_ota --archives data/ota
python -m benchmarks.real.selective_data data/train_ota --archives data/ota --v18
OMP_NUM_THREADS=4 python -m train.train_converge runs/cache --videos data/round --ota data/train_ota --output runs/converge.json
```

Supply the ordinary TAU videos and openings in the same `data/round` folder as the event clips. The fit used Python 3.13.14, scikit-learn 1.10.0 and features cached during earlier releases. Use only `--output` with a populated cache to repeat the fit. Regenerating detections on another platform can change the features. Training checks Rust inference against the fitted classifier for every row with an absolute tolerance of 1e-10. The runtime uses the bundled 480 trees without scikit-learn.
