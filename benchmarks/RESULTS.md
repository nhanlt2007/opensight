# OpenSight 0.25.1 · Projected path checks

[Previous results](RESULTS-0.25.0.md) · [Policy](../docs/foresight.md) · [Per-file results](real/paths) · [Offline checks](real/path_report.py)

**No tested setting met both targets.** The new option reduced frequent alerts but lost early detections. Both columns use opt-in Foresight in fixed-camera guarded mode. The default guard, detector, tracking and Rust API are unchanged. The second column of counts adds `--check-paths`. Both use the full alert stream before notification cooldown, without `--verified-only`, `--confirm-road` or `--confirm-pair`. These are research measurements. Do not use these alerts for driving decisions.

## Roundabout development

| Measure | Foresight | With path checks |
|---|---:|---:|
| Early timing | 31/51 | 20/51 |
| Lead of at least one second | 21/51 | 11/51 |
| Early top pair matched both points | 5/19 | 5/19 |
| Correct among marked cases with an early pair | 5/14 | 5/11 |
| All collision reports | 748 | 320 |

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. The [51 files](real/v14/holdout.csv) and the original 90 Carmel controls informed policy selection. We compared different weights for projected separation, camera shift and braking support. Neither set is an independent test.

A hit is any collision report in [onset − 1.5 s, onset). Timing can credit a different vehicle pair. For 19 cases the highest scoring early pair must match both approximate [point marks](real/v14/anchors.csv) at the later annotated frame in either order. The paired replay uses the same tracks for both policies and checks the original alarms against [0.25.0](real/v25/holdout_v25.csv). The offline audit reuses the archived anchor boxes. These retrospective marks do not establish accuracy on occluded crashes. See the [prior SVMOT identity test](RESULTS-0.25.0.md#svmot-camera-transfer-and-occlusion) for the unchanged tracker.

## False alarms by camera

One control counts once if any collision report fires in its 200 frames. The percentages below describe ordinary-traffic windows without a known anomaly, which may contain unmarked hazards. They are not per-frame rates.

| Carmel camera | Development before | After | Later evaluation before | After |
|---|---:|---:|---:|---:|
| Monon / Elm | 1/30 | 1/30 | 1/24 | 1/24 |
| Rangeline / 116th | 14/30 | 2/30 | 12/24 | 3/24 |
| Rangeline / Medical | 12/30 | 1/30 | 13/24 | 2/24 |
| All windows flagged | 27/90 | 4/90 | 26/72 | 6/72 |
| Individual reports | 116 | 9 | 101 | 11 |

On the [development controls](real/v24/carmel.csv), the five highest per-window candidate scores among circulating false positives all had projected misses above one normalized unit. The new policy rejects such paths and reranks the survivors. This is an image-plane heuristic. The unit is based on box dimensions, not meters.

For the [72 additional windows](real/paths/controls.csv), we selected 24 per site with seed 251, away from annotated anomalies by at least 20 seconds at the centre. Centres are separated by at least 90 seconds from the prior manifests checked in the audit. The exact compressed frame sequences are distinct by SHA-256. They reuse existing sites and shards. The policy was fixed before replaying these windows. Their 6/72 flag rate exceeds 5%. This test cannot establish a false alarm rate on new cameras.

Both cohorts use 320×180 frames at approximately 10 Hz from [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Additional video checks

* **TAD**. Both settings flagged 4/12 [accident files](real/paths/tad.csv), across 5,652 frames. We sampled 12 of 29 remaining [TAD](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) training-partition accident paths with seed 251 after excluding earlier screens. Paths and hashes are new to the recorded trials. The labels describe whole videos. A warning can follow the incident or point to unrelated traffic. This is not an early recall measurement. Camera independence is unknown.
* **ACCIDENT**. Both policies flagged 10/20 files and warned early on 6/20, including 0/6 rear impacts, 2/6 sideswipes, 1/2 T-bones and 3/6 head-on impacts. These [20 clips](real/paths/accident.csv) from [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) yielded 9,911 decoded frames. All 20 stems appear in [0.8 training](real/v08/train.csv) without file extensions. They count only as regression tests. We used the metadata accident time and checked decoded length within two frames of the manifest.
* **HWID12**. Ten candidate negative files from [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) had different names but matched previous hashes. One duplicate within the batch was removed. Neither policy fired on the [nine distinct regression files](real/paths/highway.csv), spanning 2,518 frames.

## CPU timing

The [single-policy timing run](real/paths/speed.csv) on Apple M5 Pro, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0 and ONNX Runtime 1.32.0 processed 11,558 frames in 125,117,712,335 ns, or **92.37700869285159 pooled FPS**. Only 28/51 files individually exceeded 60 FPS. There were 2,171 frame iterations over 1/60 second. The [prior run](real/v25/speed_v25.csv) measured 86.93808908188245 FPS. The runs took place at different times with uncontrolled background load. The difference does not establish a speedup.

The timed loop uses one OpenCV thread, four detector threads, prefetch and parallel depth. It covers decode, resize to at most 1280 pixels wide, vision, tracking and report generation through 0.5 seconds after the labeled interval. It excludes initialization, JSONL serialization, rendering, encoding and delivery. The separate paired comparison shares upstream measurements, uses two detector threads and maintains independent ranker histories.

## Reproduce

Run `python -m benchmarks.real.path_report` for an offline audit with the standard library. For video replay prepare the [models](../README.md#run-the-radar), [TAU files and OTA layout](RESULTS-0.25.0.md#reproduction). Put each source MP4 under the indicated folder with its manifest basename. Use separate sessions per input. Create the runs directory first.

```sh
python -m benchmarks.real.path_eval holdout data/round runs/holdout_results.csv
python -m benchmarks.real.path_eval carmel data/windows runs/carmel_results.csv
python -m benchmarks.real.path_eval controls data/windows runs/controls_results.csv
python -m benchmarks.real.path_eval tad data/tad runs/tad_results.csv
python -m benchmarks.real.path_eval accident data/accident runs/accident_results.csv
python -m benchmarks.real.path_eval highway data/highway runs/highway_results.csv
python -m benchmarks.real.recovery_eval holdout data/round runs/speed.csv --foresight --check-paths --fast --timing
```

Compare by filename. Tables in the repository are sorted after sharding, except for the timed run which follows manifest order.
