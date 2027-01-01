# OpenSight 0.26.1 · Optional screening of collision notifications

[Previous results](RESULTS-0.26.0.md) · [Guard options](../docs/guard.md#screening-notifications) · [Measurements](real/screen) · [Offline checks](real/screen_report.py)

**A lower alert rate costs early warnings.** Screening cuts flags on newly sampled Carmel controls from 20/60 to 6/60. This is still 10%. It also misses 34 of the 51 development events at roundabouts. Neither tested mode simultaneously meets the early recall and false alarm targets. Screening is experimental and off by default. Do not use this system for driving decisions.

## Which outputs count

We compare fixed-camera guarded `--continuity` with `--screen` on identical frames. Two rankers share upstream measurements and maintain separate histories. The screened policy consults projected path checks and allows a short route for strongly supported repeated transverse approaches. It may select a different pair. We used both alert grades. We count every collision report in `alerts` before notification cooldown. Silent `review_pairs` never count toward screened recall. The [audit](real/screen_report.py) checks that this diagnostic list matches archived 0.26.0 reports on all 230 previously measured inputs. The original guard and Continuity mode have unchanged defaults.

## Roundabout development

| Metric | Continuity | Screened |
|---|---:|---:|
| Early warnings | 32/51 | 17/51 |
| At least one second of lead in the early window | 22/51 | 10/51 |
| Correct top early pair | 5/19 | 4/19 |
| Correct top pair among marked events with early warnings | 5/14 | 4/10 |
| Any correct early pair | 6/19 | 4/19 |
| Collision reports across 11,558 frames | 748 | 289 |

[Roundabout-TAU category C](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) includes near misses. We count one hit per clip with any collision report at `0 < onset − timestamp ≤ 1.5 seconds`. The time test can credit the wrong pair. We separately check the two IDs from the highest-evidence early report against the [two approximate point marks](real/v14/anchors.csv), in either order, using the same [archived boxes](real/v25/holdout_v25.csv). Scores from different decision routes are not calibrated against each other. No claim of improved identity recovery under occlusion is supported here.

The 51 files retain the historical name “holdout”. They informed development along with both previous Carmel cohorts and the 17 TAD clips. We explored single-score gates and combinations of approach speed, miss distance, apparent scale, turning evidence and path score. The final gates were set before examining the new camera, new control windows and short-lead accident outputs. We left them fixed when those results missed targets.

## False alarms on ordinary traffic

| Camera and cohort | Continuity | Screened |
|---|---:|---:|
| Monon / Elm (carmel) | 1/30 | 1/30 |
| Rangeline / 116th (carmel) | 14/30 | 1/30 |
| Rangeline / Medical (carmel) | 16/30 | 0/30 |
| All sites (carmel) | 31/90 | 2/90 |
| Monon / Elm (controls) | 1/24 | 1/24 |
| Rangeline / 116th (controls) | 13/24 | 1/24 |
| Rangeline / Medical (controls) | 13/24 | 1/24 |
| All sites (controls) | 27/72 | 3/72 |
| Monon / Elm (fresh) | 0/20 | 0/20 |
| Rangeline / 116th (fresh) | 12/20 | 4/20 |
| Rangeline / Medical (fresh) | 8/20 | 2/20 |
| All sites (fresh) | 20/60 | 6/60 |
| MERL Street Scene (new camera) | 0/30 | 0/30 |

**Carmel.** The two earlier cohorts moved from 58/162 to 5/162 flagged windows. The new time windows moved from 20/60 to 6/60. The [60 new windows](real/screen/fresh.csv) reuse three cameras. The earlier two cohorts supplied [90](real/v24/carmel.csv) and [72](real/paths/controls.csv) windows. Each one contains 200 frames at 320×180, approximately 10 Hz. An alert anywhere in a window counts once. An unmarked hazard could be scored as a false alarm. The new centres are at least 90 seconds away from earlier recorded centres for that camera and each other. They are also more than 20 seconds from any labeled anomaly. We shuffled candidate indices starting at 300 with a stride of 500 using seed 261 per camera. We retained 20 qualifying windows per camera within single archives and without frame gaps above 250 ms. Source [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

**New fixed camera.** The two policies flagged 0/30 and 0/30 windows respectively. [Street Scene](https://www.merl.com/research/downloads/StreetScene), B. Ramachandra and M. Jones, MERL, [Zenodo 10870471](https://zenodo.org/records/10870471), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We sampled 30 distinct normal training sequences from the publisher's corrected archive. We drew one contiguous five-second interval in each, totaling 2,250 original 1280×720 JPEG frames at 15 Hz. We used a fresh session per interval. Python `random.Random(261)` sampled sorted eligible sequence names without replacement, then drew each start with `randrange(len(sequence) - 74)` in sorted selected-name order. Use the [manifest](real/screen/street.csv) to replay the exact frame numbers. These 150 seconds come from one camera. They establish neither the false alarm rate at other sites nor sensitivity to crashes.

## Accidents and location

The [25 ACCIDENT files](real/screen/cold.csv) test what happens when tracking starts just before an impact. We filtered [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) multi-vehicle records against older manifest stems and SHA-256 hashes. The exact stems are new, but 23 share an eleven-character prefix with previously recorded sources. Treat the results as an exploratory test with possible source overlap. The archive contains 18 train and seven test entries in this subset. All impacts occur less than 1.5 seconds after the clip begins and only 12 allow even one second of lead. All 2,874 decoded frames were evaluated. We allowed up to two frames of difference from source metadata.

| ACCIDENT clips | Continuity | Screened |
|---|---:|---:|
| Any warning, including after impact | 3/25 | 6/25 |
| Early warning | 1/25 | 3/25 |
| Early T-bone | 1/19 | 3/19 |
| Early sideswipe | 0/2 | 0/2 |
| Early head-on | 0/4 | 0/4 |
| At least one second of lead | 0/25 | 0/25 |

A separate replay recorded the predicted contact points. It reproduced the original timings, evidence and IDs. Every early hit also placed a forecast point inside the annotated accident rectangle, yielding 1/25 for Continuity and 3/25 for Screen. The earliest screened leads were 0.2002, 0.266933 and 0.36 seconds. Two clips share the same source prefix. The rectangles cannot validate both vehicle identities.

On the [17 TAD regression files](real/v26/tad.csv) the number of files with any warning increased from 1 to 2 across 7,340 frames. These [TAD](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) labels cover whole files. An alert can follow impact or involve other vehicles. This measure cannot establish early recall.

## CPU timing

The screened loop took 122,370,071,374 ns to process 11,558 frames, giving **94.45119930244424 pooled FPS**. 28/51 files exceeded 60 FPS individually. 2,034 frame iterations took longer than 1/60 second.

The [single-policy pass](real/screen/speed.csv) used Apple M5 Pro, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0 and ONNX Runtime 1.32.0. Timing includes file decode, resizing to at most 1280 pixels wide, detection, depth, tracking, both rankers and report construction through 0.5 seconds after the labeled interval. It excludes model setup, serialization, delivery, rendering and encoding. We use one OpenCV thread, four detector threads, prefetch and concurrent depth inference. The comparison pass uses two detector threads. The audit cross-checks report counts and early outcomes. The [historical 0.26.0 run](real/v26/speed.csv) measured 92.43020486546347 pooled FPS in a separate trial. Background load was uncontrolled.

The separate 128-center Rust microbenchmark measured median throughput of 5377.66604740452 FPS in the legacy update and 8826.714557673768 FPS in the 50-step metric workload. Each uses three runs of 600 timed updates after 60 warm-up frames. Neither microbenchmark includes detection or video processing.

## Reproduce

Run `python -m benchmarks.real.screen_report` to recompute results from manifests and measurement rows without models or footage. Prepare the [model dependencies](../README.md#run-the-radar) and [earlier video inputs](RESULTS-0.26.0.md#reproduce) for inference. Each MP4 uses its manifest basename. For Carmel provide JPEGs named by frame index and a headerless times.csv with index and timestamp in milliseconds per window directory. For Street Scene use the archive's Train directory with TrainNNN subdirectories and five-digit JPEG numbers. No source footage is included. Dataset and model licenses apply separately.

```sh
mkdir -p runs
python -m benchmarks.real.notification_eval holdout data/round runs/holdout_results.csv
python -m benchmarks.real.notification_eval carmel data/windows runs/carmel_results.csv
python -m benchmarks.real.notification_eval controls data/windows runs/controls_results.csv
python -m benchmarks.real.notification_eval fresh data/windows runs/fresh_results.csv
python -m benchmarks.real.notification_eval tad data/tad runs/tad_results.csv
python -m benchmarks.real.notification_eval cold data/accident runs/cold_results.csv
python -m benchmarks.real.notification_eval street data/StreetScene/Train runs/street_results.csv
python -m benchmarks.real.recovery_eval holdout data/round runs/speed.csv --screen --fast --timing
```
