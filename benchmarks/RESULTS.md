# OpenSight 0.25.0 · Early warning and vehicle identity

[Previous results](RESULTS-0.24.0.md) · [Policy and training](../docs/foresight.md) · [Input tables](real/v25) · [Audit](real/foresight_report.py)

**Early timing improved at a substantial cost in nuisance alarms.** Foresight is opt-in. Persistence and Foresight both run in fixed-camera guarded mode with participants and social cues. These measurements do not describe the unchanged default guard. The primary comparison uses all collision reports before notification cooldown. All modes start a new session per recording.

## Roundabout development set

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. The 51 recordings were excluded from fitting but informed threshold and model selection. There was no independent labeled roundabout crash set in this evaluation.

An early timing hit is any report in [onset − 1.5 seconds, onset). Lead time is measured from the first qualifying report. This metric can credit the wrong pair. A warning at or after onset never counts as early. For 19 events with [approximate point marks](real/v14/anchors.csv), the highest-scoring early pair must match both marked vehicles in either order at a later annotated frame. Missing tracks count against the total.

| Measure | Persistence | Foresight |
|---|---:|---:|
| Early warning | 12/51 | 31/51 |
| Lead ≥0.5 s | 8/51 | 26/51 |
| Lead ≥1 s | 4/51 | 21/51 |
| Any report from 1.5 s before onset through end | 28/51 | 43/51 |
| Vehicle contact descriptions | 8/17 | 13/17 |
| Conflict descriptions | 4/28 | 16/28 |
| Single-vehicle descriptions | 0/5 | 1/5 |
| Cyclist description | 0/1 | 1/1 |
| First three seconds flagged when onset ≥5 s | 6/24 | 10/24 |
| Early pair issued on marked cases | 8/19 | 14/19 |
| Correct top early pair | 3/19 | 5/19 |

Timing recall rose from 23.53% to 60.78%, just one event above 30/51. The rate of correct top pairs among issued marked reports fell from 3/8 to 5/14. In four marked events the tracker lacked matching boxes, four had compatible boxes but no early warning, five warned on another pair, and one ranked the right pair lower. The point marks are retrospective and lack independent human verification. They do not identify who caused an incident or isolate occluded crashes.

## False alarm checks and operating points

Count one flag if a control receives any collision report. The 90 [Carmel windows](real/v24/carmel.csv) from [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8) are 200 frames each, 320×180 at about 10 Hz. The recording sites are familiar. The windows were used for model selection. These controls exclude known anomalies but can contain unlabeled hazards. H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

| Measure | Persistence | Foresight | Foresight verified only |
|---|---:|---:|---:|
| Early TAU timing | 12/51 | 31/51 | 8/51 |
| Monon / Elm | 1/30 | 1/30 | 1/30 |
| Rangeline / 116th | 3/30 | 14/30 | 0/30 |
| Rangeline / Medical | 0/30 | 12/30 | 0/30 |
| Carmel combined | 4/90 | 27/90 | 1/90 |
| Normal TAU training clips | 3/66 | 0/66 | 0/66 |
| Three-second training openings | 2/34 | 0/34 | 0/34 |

The sensitive mode generated 116 individual reports on Carmel. The verified subset is the existing grade filter on the same reports. It reduces nuisance alarms and misses 23 of the 31 early timing hits. The normal and opening TAU sets are part of training. Their zero counts do not establish performance on new cameras. These policies are research tools. Do not rely on them for vehicle control or emergency response.

## Independent files and tracking regression

We sampled 24 [TAD](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) accident videos from the remaining 53 training-partition paths with seed 2525. The [manifest](real/v25/additional.csv) is disjoint by path and SHA-256 from earlier screens and evaluations. Both policies issued reports on 9/24 files over 11,080 frames. These are file-level labels. A warning can follow the accident or refer to another pair. Edits or overlapping source videos cannot be excluded.

The [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) regression reuses frames 751–875 from [12 earlier sequences](real/v20/later.csv). Both vehicles were matched in 5,874 versus 5,917 of 16,784 overlapping pair frames. Stable pairs rose from 5,672 to 5,710. ID switches fell from 25 to 24. Of 164 episodes, both IDs were preserved at exit in 53 versus 55, and uninterrupted in 47 versus 49. These recordings informed development.

## SVMOT camera transfer and occlusion

We used M. Parshikov et al., [SVMOT v1.0](https://doi.org/10.5281/zenodo.19468203), 30 sequences from six scenes. The archive SHA-256 matched the publisher's manifest. All 26,900 annotated frames were retained in both passes. These scenes were new to this evaluation, with no SVMOT data in the OpenSight fit. We cannot rule out prior exposure through external model pretraining.

The original 1920×1080 frames were resized to 1280×720. Each sequence uses its supplied frame rate. Hungarian matching requires IoU of at least 0.5. An occlusion pair is a pair of distinct vehicle IDs linked by a positive occluded area in the annotations, counted once per frame. Stable requires both IDs to agree with the immediately preceding frame. A switch is an ID change within 0.5 seconds for a matched ground-truth vehicle. Episodes require at least two consecutive occlusion frames and both labels immediately before and after. Failure at entry counts against the total. The identity test does not identify crash participants.

| Metric | Persistence | Foresight |
|---|---:|---:|
| Vehicle matches | 183,639/243,462 | 183,856/243,462 |
| Occlusion frames with both vehicles matched | 110,173/183,624 | 110,320/183,624 |
| Stable occluded pair frames | 106,525/183,624 | 106,664/183,624 |
| ID switches | 393 | 397 |
| Episodes with both IDs preserved at exit | 1,164/2,269 | 1,168/2,269 |
| Uninterrupted through occlusion | 899/2,269 | 902/2,269 |
| Official test stable pair frames | 36,897/62,223 | 36,971/62,223 |
| Official test uninterrupted episodes | 177/356 | 175/356 |

The pooled change is small and mixed. The official test split (scenes 5 and 6) had 209/356 correct exits with each model and 69 versus 68 switches. Neither result demonstrates reliable identity recovery under severe occlusion.

### Optional road confirmation

The core policies were fixed before SVMOT inference. The additional `--confirm-road` filter was developed after seeing results for sequences 11–13. Scenes 2 and 3 are therefore development views for this filter. We froze the filter separately before its other scene checks. It accepts a direct pair after at least four consistent reports spanning 0.30 to 0.50 seconds. It passes through circulating and special crossing warnings. It cannot correct a wrong pair upstream.

| SVMOT scene | Raw Foresight | With road confirmation |
|---|---:|---:|
| 1 | 3/3 | 1/3 |
| 2 | 8/9 | 2/9 |
| 3 | 1/4 | 0/4 |
| 4 | 5/5 | 0/5 |
| 5 | 2/4 | 0/4 |
| 6 | 4/5 | 1/5 |
| Scenes 1, 4, 5 and 6 only | 14/17 | 2/17 |
| All six scenes | 23/30 | 4/30 |

The 17 recordings on the four remaining views had an **11.76% clip flag rate** after filtering. SVMOT annotates tracking and occlusion without certifying collision-free clips. This is a warning frequency proxy. A false alarm rate below 5% on new cameras remains unverified. The official test scenes had one flagged sequence out of nine. Both unfiltered versions emitted 112 reports across SVMOT. All Foresight reports there had the verified grade.

The filter reduced individual SVMOT reports from 112 to five. On a separate replay it preserved 31/51 early TAU hits but also preserved 27/90 Carmel flags. TAD files with any report dropped from 9/24 to 2/24. Use the [road tables](real/v25/road_tad.csv) to inspect the trade-off. The audit checks that all prefilter report times match the original run.

## Model selection

Foresight used 74,036 direct pair observations from 490 inputs, with 3,127 weak positives assigned by onset time. The [trainer](../train/train_foresight.py) checked all Rust scores against the Python fit. The 800-tree model was selected after comparing multiple tree counts, sample weights, blends and thresholds on development data. An initial sensitivity trial produced 30/51 early hits, 23/66 normal flags and 27/90 Carmel flags. The additional model improved the development results without solving the high Carmel alarm rate. No file name, future observation or annotation is an inference input.
## CPU performance

The Apple M5 Pro host had 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0.95 and ONNX Runtime 1.32.0. Each timed pass ran without other video inference jobs. The two main passes ran hours apart. Power mode, downloads and background load were uncontrolled.

| Metric | Persistence | Foresight |
|---|---:|---:|
| Frames | 11,558 | 11,558 |
| Elapsed ns | 124376403003 | 132945181129 |
| Pooled FPS | 92.92759495321003 | 86.93808908188245 |
| Files over 60 FPS | 31/51 | 24/51 |
| Steps above 16⅔ ms | 2,095 | 2,467 |
| Foresight with road confirmation | 11,558 | 168505425373 | 68.59126330452244 | 21/51 | 3,741 |
| Rust metric tracker, 128 objects, median FPS | 7454.8339566195755 | 4828.4438606247795 |

Pooled FPS divides total frames by total elapsed time. These separate runs include decoding, resize to at most 1280 pixels wide, detection, optical flow, depth, tracking and report generation. They use one OpenCV thread, four detector threads, frame prefetch and parallel depth. Model startup, drawing, encoding, file output, webhooks and notification cooldown are excluded. The core-only measurement is the median of three 600-step runs. No Rust source changed. These runs cannot isolate the cause of timing differences.

## Reproduction

Run `python -m benchmarks.real.foresight_report` in a checkout for an offline audit using only the standard library. The report reads the committed tables and checks denominators, timing, identity and cohort consistency. The release includes checksums, run logs and a macOS arm64 wheel.

To rerun inference, prepare the [models](../README.md#run-the-radar) and install the evaluation extra. Use [the 0.24 inputs](RESULTS-0.24.0.md#training-and-reproduction) for TAU and Carmel. The 0.24 per-input alarm records are retained for the accuracy comparison. The speed baseline was measured again before changing the code. Supply the 0.20 UA-DETRAC windows in data/later, the TAD archive in data/tad.zip and the SVMOT v1.0 archive in data/svmot.zip. No test footage is distributed. Dataset and weight licenses apply separately.

```sh
mkdir -p runs
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_v25.csv --version v25
python -m benchmarks.real.temporal_eval normal data/round runs/normal_v25.csv --version v25
python -m benchmarks.real.temporal_eval openings data/round runs/openings_v25.csv --version v25
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v24.csv --persistence --timing --fast
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v25.csv --foresight --timing --fast
python -m benchmarks.real.foresight_eval carmel data/windows runs/carmel_results.csv
python -m benchmarks.real.foresight_eval prepare data/tad.zip runs/additional.csv --folder data/extra
python -m benchmarks.real.foresight_eval tad data/extra runs/additional_results.csv
python -m benchmarks.real.foresight_eval detrac data/later runs/detrac.csv
python -m benchmarks.real.foresight_eval svmot data/svmot.zip runs/svmot.csv
python -m benchmarks.social runs
```

Compare rows by name and version. Sharded execution can change row order. Use `--version v24` for an additional TAU baseline run. Decoder builds, execution providers and model exports can change marginal detections.

To replay the secondary filter, use the following commands. The independent passes record the raw alert times again and apply the filter only to the output. The tests compare both sets of timestamps.

```sh
python -m benchmarks.real.road_eval holdout data/round runs/road_holdout.csv
python -m benchmarks.real.road_eval normal data/round runs/road_normal.csv
python -m benchmarks.real.road_eval openings data/round runs/road_openings.csv
python -m benchmarks.real.road_eval tad data/extra runs/road_tad.csv
python -m benchmarks.real.road_eval carmel data/windows runs/road_carmel.csv
python -m benchmarks.real.road_eval svmot data/svmot.zip runs/road_svmot.csv
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_road.csv --foresight --confirm-road --timing --fast
```
