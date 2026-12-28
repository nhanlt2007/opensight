# OpenSight v0.5.0 · Fixed-camera evaluation

[Previous release](RESULTS-0.4.md) · [Model and training](../docs/conflict.md) · [Guard behavior](../docs/guard.md) · [Recompute the tables](real/report.py)

**No single threshold achieved both >70% timely localized crash recall and <5% false alerts.** The sensitive setting produced possible locations in almost all ordinary footage. The default reduces the number of alarms at a substantial cost in missed crashes. These are research results for fixed cameras. No dashcam safety claim follows.

## One row per operating point

| Policy | 48 reused crashes | 64 additional crashes | All 112 | Normal clips with a warning | Normal 1.5 s windows with a warning |
|---|---:|---:|---:|---:|---:|
| guarded (default) | 12/48 | 11/64 | 20.54% | 23/66 (34.85%) | 33/739 (4.47%) |
| balanced | 25/48 | 24/64 | 43.75% | 62/66 (93.94%) | 406/739 (54.94%) |
| review | 37/48 | 48/64 | 75.89% | 64/66 (96.97%) | 665/739 (89.99%) |

Every row uses the identical video streams, heatmaps, motion history and geometric evidence. Thresholds and scoring rules were fixed before the additional 64 crashes and 66 normal clips were evaluated. The original 48 have informed development, including scale selection. The original 0.4 metric rule localized [7/48](real/v04_crashes.csv). The new warning includes image-only motion evidence, so the increase to 12/48 is a system-level comparison. The sensitive mode should be used only for offline inspection.

### Crash protocol

The [ACCIDENT](https://accidentbench.github.io/) clips come from the [pinned metadata and selection](real/cohort.py) on [Kaggle](https://www.kaggle.com/datasets/picekl/accident). The [original group](real/metric_crashes.csv) contains 12 per crash type, and the [replication group](real/transfer.csv) contains 16 per type. The latter requires at least six seconds of pre-impact video and excludes original sources. Ground estimates were available on 7,828/10,236 and 9,852/11,241 pre-impact frames respectively. All clips remain in the denominators.

Replay begins at frame zero. The observer is never given impact time, location or future frames. The evaluator checks the annotated timestamp within 50 ms and never sends the impact frame to the observer. One hit requires at least one raw collision warning in (0, 1.5] seconds before impact with its point inside the annotated impact rectangle. Up to three peaks per motion update are possible. This is a permissive any-hit test. It does not verify participant identity, require that the first warning is correct or count a webhook as delivered. Warnings can be repeated. Especially in review mode, many opportunities for a chance match inflate this measure.

| Crash type | guarded hits | balanced hits | review hits |
|---|---:|---:|---:|
| Head-on | 11/28 | 21/28 | 25/28 |
| Rear-end | 1/28 | 5/28 | 16/28 |
| Sideswipe | 3/28 | 9/28 | 19/28 |
| T-bone | 8/28 | 14/28 | 25/28 |

| Policy | Earliest correct lead ≥0.5 s | Early control hits | Median earliest correct lead on 64, hits only | All candidate warnings on 112 |
|---|---:|---:|---:|---:|
| guarded | 13/112 | 4/112 | 0.533 s | 199 |
| balanced | 37/112 | 34/112 | 0.746 s | 1,453 |
| review | 72/112 | 109/112 | 1.092 s | 15,371 |

An early control hit is a warning 3 to 4.5 seconds before the labeled crash. These controls can already contain unusual motion. The normal clips below are a separate test. On the additional 64 clips, the 95% Wilson interval for review recall is 63.18–83.99%. The lower bound is below 70%. Intervals assume independent trials and are descriptive where footage is correlated.

### False alerts on labeled normal traffic

We replayed all 66 category A videos from [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536). We counted **any** imminent collision alert as a false positive on a normal clip, including its final partial window. Separately, we partitioned each clip from time zero into complete, non-overlapping 1.5 second windows. We checked the full decoded frame count for every video. No clips were excluded. [Per-video counts](real/normal.csv) include all 26,219 frames. Other alerts such as cut-ins have different targets and are excluded.

At the default threshold, 107/26,219 frames (0.41%) contained a collision warning. That modest frame fraction still affected 23 of 66 videos. The 95% Wilson interval for the affected clip fraction is 24.48–46.89%. Repeated windows from the same camera are correlated. The clip labels cover roundabouts, not all queue environments.

The two UA-DETRAC queue recordings lack independent incident labels. The [first](real/metric_queue.json) had 0/1,720 default warning frames versus 53 previously. The [second](real/metric_independent.json) had 28/1,820 versus 24 previously. These are warning counts only.

## Two-second uncertainty

We preserved the [174 calibration identities](../python/opensight/metric_bank.json) and paired each [baseline path](real/v04_paths.csv) to the [new forecast](real/metric_paths.csv) by scene, issuing frame and identity. Centers and average and final displacement errors are unchanged. The speed-normalized path score and bounded maneuver margin are documented in [the Rust API](../docs/core.md). The mean final radius shrank **51.1%**, from 64.164 to 31.354 estimated metres.

| UA-DETRAC | v0.4 covered | v0.5 covered | v0.5 mean final radius |
|---|---:|---:|---:|
| MVI_40191 | 106/106 | 105/106 | 24.48 m |
| MVI_40192 | 192/193 | 182/193 | 32.88 m |
| MVI_40204 | 52/53 | 53/53 | 39.71 m |
| MVI_40213 | 1/1 | 1/1 | 21.82 m |
| Total | 351/353 | 341/353 (96.60%) | 31.35 m |

The path must fit at all 50 future steps after 25 continuous observations and a one-to-one IoU ≥0.5 match. Each identity contributes at most once. Missing or unprojectable objects are excluded. The same estimated plane projects both predictions and future annotated footpoints. Scale error can cancel. The projection still assumes 70° field of view. The earlier [10-image depth check](RESULTS-0.4.md) measured 5.346 m MAE and has not been repeated. The radius can span several lanes. MVI_40192 is below 95%, and the overall Wilson interval is 94.15–98.04%. There is no guarantee for new cameras.

## CPU throughput

Apple M5 Pro, macOS arm64, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime CPU. Full MP4 stream includes decoding, YOLO-World every five frames, Lucas–Kanade propagation, metric depth, Rust IMM, ACI, two-scale motion network, policy, HUD, H.264 encoding and flush. Initialization and model downloads are excluded. The detector/depth and motion branches overlap on the same frame. There is no look-ahead. Percentiles stop at each encoder write. The separate GIF column includes postprocessing.

| Recording | MP4 FPS runs | Median FPS | Median p50 / p95 ms | Median incl. GIF |
|---|---|---:|---:|---:|
| Highway, 200 frames | 72.80, 72.31, 62.80 | 72.31 | 8.59 / 20.33 | 53.95 |
| Queue, 200 frames | 74.37, 75.13, 67.23 | 74.37 | 8.20 / 18.92 | 54.21 |
| Queue, 1,720 frames | 74.33 | 74.33 | 8.40 / 21.88 | omitted |

The long run had 488 frames over 16.67 ms, a 108.56 ms maximum and 19 peak IDs. Mean throughput exceeds 60 FPS on this machine. Frame deadlines and GIF generation do not meet that target. There were no collision alerts on the two short clips in the default mode. Playback is 25 Hz for video and 30 Hz for the six-second GIF.

## Reproduce

Use the [quickstart](../README.md) first. See [dataset layout and queue encoding](RESULTS-0.4.md#reproduce) and [model training](../docs/conflict.md). Commands below include real crash footage and normal video downloads. Do not commit raw footage.

```sh
python -m benchmarks.real.report
python -m benchmarks.real.accident_data data/accident --extended
python -m benchmarks.real.guard_eval data/accident original.csv
python -m benchmarks.real.guard_eval data/accident transfer.csv --cohort transfer
python -m benchmarks.real.normal data/normal
python -m benchmarks.real.normal_eval data/normal normal.csv
python -m benchmarks.real.metric_paths data/ua calibration.json --calibrate
python -m benchmarks.real.metric_paths data/ua paths.csv
python -m benchmarks.real.guard_eval data/queue.mp4 queue.json --queue
python -m benchmarks.real.guard_eval data/independent.mp4 independent.json --queue
python examples/demo_video.py --backend metric
python examples/demo_video.py --backend metric --dense --output queue.mp4 --gif queue.gif
python examples/demo_video.py --backend metric --input data/queue.mp4 --no-gif --output full.mp4
```
