# OpenSight 0.26.0 · Roundabout warnings and pair identity

[Previous results](RESULTS-0.25.1.md) · [Scoring](../docs/foresight.md#continuity) · [Per-input results](real/v26) · [Offline audit](real/continuity_report.py)

**Continuity recovered early warnings on development footage at a high cost on familiar roundabouts.** Treat this as an opt-in tool for reviewing recordings. The default guarded policy, older flags, trained weights and Rust API are unchanged. No independent test here establishes 60% early roundabout recall and a false alarm rate below 5% across new cameras.

The comparison uses fixed-camera guarded mode with `--foresight --check-paths` (0.25.1) and `--continuity` (0.26.0). Both include early and verified reports. We count any collision report before notification cooldown, with no user-supplied pair or grade filter. The new option includes straight-road confirmation. It relaxes the rigid path rejection for turns, then ranks accepted pairs by distance, projected miss, apparent size agreement and recent observations. The comparison below compares entire policies. It cannot isolate individual changes.

## Roundabout development

| Metric | Path checks | Continuity |
|---|---:|---:|
| Report in the 1.5 seconds before onset | 20/51 | 32/51 |
| At least one second of lead within that window | 11/51 | 22/51 |
| Top early pair matched both marks | 5/19 | 5/19 |
| Correct top pair among marked cases with early reports | 5/11 | 5/14 |
| At least one correct early pair | 5/19 | 6/19 |
| Individual collision reports in 11,558 frames | 320 | 748 |

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. Count a file once if any report has `0 < onset − timestamp ≤ 1.5 s`. A timing hit can involve other vehicles. On the 19 cases with [approximate point marks](real/v14/anchors.csv), we sort reports in that window by decreasing evidence and check both IDs against the same [archived boxes](real/v25/holdout_v25.csv) at the marked frame, in either order. Scores differ in scale across branches. We exclude display extrapolations from this check.

The [51 files](real/v14/holdout.csv) and both historical Carmel cohorts informed score and threshold selection. The filenames retain the old split name “holdout” for replay compatibility. They are development data. We explored candidate classifiers and weights for approach, braking, turns, path separation, scale and camera shift. Using motion salience alone put the right pair first in 4/19 cases. The separate priority recovered one case. With only 19 marked cases, the additional lower-ranked match is weak evidence.

## False alarms and transfer

One flagged window counts once regardless of repeated alarms. Windows from the same view can be correlated.

| Ordinary traffic | Path checks | Continuity |
|---|---:|---:|
| USF campus, new view | 5/60 | 0/60 |
| Monon / Elm, earlier | 1/30 | 1/30 |
| Rangeline / 116th, earlier | 2/30 | 14/30 |
| Rangeline / Medical, earlier | 1/30 | 16/30 |
| All Carmel, earlier | 4/90 | 31/90 |
| Monon / Elm, later | 1/24 | 1/24 |
| Rangeline / 116th, later | 3/24 | 13/24 |
| Rangeline / Medical, later | 2/24 | 13/24 |
| All Carmel, later | 6/72 | 27/72 |

**ComplexVAD.** [F. Mumcu, M. Jones, A. Cherian and Y. Yilmaz](https://zenodo.org/records/15707073), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We sampled six names with Python `random.Random(2600).sample(sorted(names), 6)` over MP4 entries in Train.zip. The publisher describes training sequences as normal activity. These [files](real/v26/normal.csv) were new to the evaluated system. All show **one** static USF campus street camera. The alert policy was fixed before replay. For each 1920×1080, 30 Hz file of length N we opened ten fresh sessions of 300 frames at zero-based offsets `round(j × (N − 300) / 9)` for j from 0 through 9. This gives 18,000 frames, ten minutes, without overlap. The baseline produced eight alerts across five windows in two files. Continuity produced zero in all six files. A single campus camera cannot establish transfer to roundabouts. The split has no independent roundabout incident labels.

**Carmel.** Each [earlier](real/v24/carmel.csv) and [later](real/paths/controls.csv) control contains 200 frames at roughly 10 Hz, 320×180, without a known anomaly. Interpret any alert as a possible false alarm. Unmarked conflicts can occur. [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Across both cohorts the flag count increased from 10/162 to 58/162. This is a major regression.

**Other road videos.** Path checks flagged 5/10 files and Continuity flagged 2/10 across 11,235 frames. The [ten recordings](real/v26/traffic.csv) include six monitored-road videos by [T. Silva](https://zenodo.org/records/14041920) at 1280×720 and four 3840×2160 sequences (Sc2, Sc4, Sc6 and Sc10) by [L. Sevcik](https://zenodo.org/records/10663664), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Without incident adjudication these are file flag counts only.

**TAD.** Path checks flagged 3/17 files and Continuity flagged 1/17 across 7,340 frames. The [17 accident videos](real/v26/tad.csv) are the remaining training-partition accident paths from [TAD](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) after prior screens. The audit checks paths and exact hashes against earlier manifests. We have file-level labels only. An alert can occur after impact. Different hashes do not establish independent cameras or rule out re-encoding.

## Identity under partial occlusion

We replayed the original [Vehicle Tracking Dataset](https://zenodo.org/records/18195750) videos by Thi-Nhung Le ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The 700 frames cover AICC22-Custom (1280×720, 10 Hz, frames 1–200) and VNTraffic in Hanoi (1920×1080, 30 Hz, frames 1–500). These files were separate from score development. A low-frame-rate history check was corrected during verification and both tracking passes repeated. We aligned one-based frames against the publisher's annotated videos, excluded frame zero and removed ambiguous repeated VNTraffic keys (frame 2 ID 31, frame 208 ID 49). Unlabeled frames contribute no ground truth.

| Source | Mode | Boxes matched | Both matched | Stable pairs | Switches | Exit | Continuous |
|---|---|---:|---:|---:|---:|---:|---:|
| AICC22 + VN | Path checks | 10569/17180 | 887/2330 | 827/2330 | 34 | 13/70 | 12/70 |
| AICC22 + VN | Continuity | 10572/17180 | 887/2330 | 827/2330 | 34 | 13/70 | 12/70 |
| UA-DETRAC | Path checks | 20911/30881 | 5917/16784 | 5710/16784 | 24 | 55/164 | 49/164 |
| UA-DETRAC | Continuity | 20936/30881 | 5941/16784 | 5735/16784 | 25 | 55/164 | 49/164 |

Across the two new files, 3/6 extrapolated boxes matched an annotation. The extra matches did not improve the count of pairs retaining both IDs through an entire overlap.

Hungarian matching uses IoU ≥0.5. Overlap means that the intersection covers at least 20% of the smaller annotated box. A stable pair has both ground truth IDs matched to their respective same tracker IDs in the preceding frame. A switch counts if an ID changes within 0.5 seconds. An episode has at least two consecutive overlap frames with both vehicles labeled immediately before and after. Exit requires both original IDs at the end. Continuous requires both throughout. Misses remain in the denominator. These labels measure identity continuity under box overlap. They do not identify crash participants.

The [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) regression reuses frames 751–875 of [12 views](real/v20/later.csv) at 960×540 and 25 Hz. The audit verifies input digests and episode boundaries against [0.25 tracking](real/v25/detrac.csv), unchanged in 0.25.1.

## CPU timing

Continuity processed 11,558 frames in 125,045,703,586 ns for **92.43020486546347 pooled FPS**. Only 25/51 files exceeded 60 FPS individually and 2,080 iterations took longer than 1/60 second. The earlier path-check run measured 92.37700869285159 pooled FPS.

The [timed pass](real/v26/speed.csv) uses one OpenCV thread, four detector threads, prefetch and concurrent depth inference on Apple M5 Pro, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0 and ONNX Runtime 1.32.0. Time includes decode, downscaling to at most 1280 pixels wide, inference, tracking and report construction through 0.5 seconds past the annotated interval. Initialization, rendering, encoding, serialization and delivery are excluded. Each file has its own timer. Pool by total frames divided by total elapsed seconds. The historical baseline used a different run under uncontrolled background load.

The independent Rust update microbenchmark processed 128 centers with a median of **5338.438968910408 FPS** in the legacy workload and **8750.611594828715 FPS** in the calibrated 50-step metric workload. Each median covers three 600-frame trials after 60 warm-up frames per trial. These runs exclude the video pipeline.

## Reproduce

Run `python -m benchmarks.real.continuity_report` offline with Python 3.10+ for counts, file hashes and cross-checks using the archived tables. For video inference, install the [models and evaluation dependencies](../README.md#run-the-radar). Prepare [TAU, Carmel and UA-DETRAC inputs](RESULTS-0.25.0.md#reproduction). Store each MP4 under its exact manifest basename in a separate directory for its cohort. Place Vehicle_Tracking.zip in data/mot. Video rights remain with the respective owners. No benchmark footage is packaged.

```sh
mkdir -p runs
python -m benchmarks.real.continuity_eval holdout data/round runs/holdout_results.csv
python -m benchmarks.real.continuity_eval carmel data/windows runs/carmel_results.csv
python -m benchmarks.real.continuity_eval controls data/windows runs/controls_results.csv
python -m benchmarks.real.continuity_eval normal data/normal runs/normal_results.csv
python -m benchmarks.real.continuity_eval traffic data/traffic runs/traffic_results.csv
python -m benchmarks.real.continuity_eval tad data/tad runs/tad_results.csv
python -m benchmarks.real.continuity_tracking data/mot data/later runs/tracking.csv
python -m benchmarks.real.recovery_eval holdout data/round runs/speed.csv --continuity --fast --timing
python -m benchmarks.social runs/core
```

The comparison shares upstream measurements with two independent alert histories and two detector threads. File execution order can differ under sharding. Compare by filename and start frame. The audit checks identical baseline reports against 0.25.1 on all three historical cohorts and verifies the single-policy timing run against the paired early hits and report counts.
