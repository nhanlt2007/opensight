# OpenSight 0.18.0 · Which warnings disappeared?

[Previous release](RESULTS-0.17.0.md) · [Decision rules](../docs/junction.md) · [Per-recording results](real/v18)

**The three targets were not met together.** Junction suppressed most repeated warnings at two busy sites. It also missed most early roundabout events. On new side impacts, one additional location matched and the number of correctly identified pairs stayed the same. The option remains experimental.

All comparisons below use fixed-camera guarded mode with either `--selective` (0.17) or `--junction` (0.18). Each recording starts with a fresh session. We count any collision notification before cooldown, without `--confirm-pair`. No filenames, impact times, class labels or point marks enter the decision. The unchanged default guard is a separate configuration.

## New inputs scored after choosing thresholds

### Side impacts and control openings

The [ACCIDENT dataset](https://www.kaggle.com/datasets/picekl/accident) supplies real crash times, types and regions. The [manifest](real/v18/manifest.csv) contains 104 distinct file hashes and 104 source keys (first 11 filename characters). Selection excluded keys from earlier local videos and benchmark ledgers. We shuffled metadata with Python seed 1818, took the 24 remaining T-bones with at least 0.45 seconds to impact and sampled 80 other sources with a single-vehicle event at least four seconds into the video. Source keys do not certify unique camera sites or distinct real-world incidents.

We decoded 1,016 frames up to but excluding the impact frame, at source resolution and presentation times. A hit needs a point inside the annotated region at a time in **[impact − 1.5 s, impact)**. Lead time is the interval from the earliest such report to impact. For each control we processed only the first two seconds (2,518 frames total). A flag anywhere counts. These are short pre-event controls and may contain hazards. They do not establish a long-run false alarm rate on normal footage.

| Measure | Selective | Junction |
|---|---:|---:|
| Localized warning before impact | 2/24 | 3/24 |
| At least 0.5 seconds of lead | 0/24 | 1/24 |
| Less than 1.5 seconds of history available | 1/19 | 1/19 |
| Full 1.5 seconds of history available | 1/5 | 2/5 |
| Both marked vehicles representable | 7/14 | 7/14 |
| Top pair matched and warning inside region | 2/14 | 2/14 |
| Correct pair at both marks and warning inside region | 2/8 | 2/8 |
| Control openings flagged | 0/80 | 0/80 |

The assistant estimated [point marks](real/v18/anchors.csv) visually from image crops before scoring, about 0.23 seconds before impact and for eight cases also about 0.60 seconds before impact. Ten ambiguous cases stay in the localization denominator. No independent human annotator confirmed these marks. The highest-scoring alarm in the warning interval must name two distinct tracks. Each participant point must be inside its corresponding box within a normalized radius of 0.5 from center, allowing either ordering. The two-mark check requires the same assignment of track IDs to the unordered pair at both times. It cannot rule out a swap within the pair. None of the five marked scenes containing any projected track at the later mark had a correct joint warning. This is not a participant occlusion label.

Of the 21 misses, 13 had no image pair proposed in the interval, seven had an in-region proposal without a matching warning and one had proposals only outside the region. The additional localized case, `hQJqYD_MpRw_00`, had 0.791666666666667 s of lead and no reliable pair mark. A more permissive threshold alone cannot recover missing tracks. The separate review calculation localized 15/24 but flagged 75/80 controls. It is unsuitable for estimating guarded performance.

### Three Carmel cameras

[Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [New windows](real/v18/carmel.csv) use original timestamps and 200 JPEG frames each at 320×180, approximately 10 Hz. We verified the source indices, labels, timestamps and compressed frame hashes. The archive contains results only.

**These are new time ranges at known sites.** Selection holds out entire camera-shard combinations from the 0.17 OTA sample. It does not exclude possible overlap with different releases of footage from the same sites. Within each camera we shuffled every thousandth index row starting at 700 with seed 1818. We chose one window per new shard, at most 250 ms between adjacent frames, no overlapping anomaly label within 16 seconds either side of the center. The denominator counts roughly 20-second windows. Missing labels are possible.

| Control windows with at least one warning | Selective | Junction |
|---|---:|---:|
| Monon / Elm Street | 0/24 | 1/24 |
| Rangeline / 116th | 16/24 | 1/24 |
| Rangeline / Medical | 16/24 | 0/24 |
| Pooled | 32/72 | 2/72 |
| Raw notification frames | 1,069 | 2 |

The two flagged windows were `MononElmStreetNB_1012600` at 16,432 ms and `RangelineS116thSt_183600` at 12,827 ms. Each had a single warning. Monon regressed. The pooled observed rate is below 5%. Even a descriptive 95% Wilson interval extends to 0.09574175221438225. Correlation within sites further limits generalization. Including offline proposals would flag 33/72 windows.

### Additional source

The four traffic MP4s in [Small Crowd and Traffic Video Footages](https://huggingface.co/datasets/parsafaramarzi/Small-Crowd-and-Traffic-Video-Footages/tree/bb5dd5c1055dabcb87a3c6cb6edfdad25043ecf9) were selected after freezing the policy. We replayed all 5,769 frames at source timestamps with a 1280-pixel width cap. [Dimensions and hashes](real/v18/external.csv) include a portrait video. Selective flagged 0/4 files and Junction flagged 0/4. These files lack crash and camera labels. Treat them as a transfer check only.

## Previously used footage

The following recordings influenced development or have been examined before. We reused 0.17 accuracy ledgers and replayed 0.18. File durations differ, so we report each dataset separately.

| Regression test | Selective | Junction |
|---|---:|---:|
| ACCIDENT side impacts localized | 8/32 | 15/32 |
| Side warning with correct top pair and location | 7/24 | 11/24 |
| Same side pair at both marks and correct location | 3/13 | 5/13 |
| ACCIDENT rear impacts localized | 2/9 | 2/9 |
| Rear pair and location | 2/7 | 2/7 |
| HWID12 rear pair near mark | 4/9 | 4/9 |
| ACCIDENT three-second openings flagged | 0/16 | 0/16 |
| TAD normal files flagged | 6/127 | 6/127 |
| TAD accident files flagged anywhere | 1/16 | 1/16 |
| Earlier Carmel controls flagged | 35/72 | 4/72 |
| Earlier Carmel near-collision windows flagged anywhere | 7/7 | 1/7 |
| Earlier Carmel strong-cutoff windows flagged anywhere | 20/22 | 4/22 |

The earlier Carmel controls still exceeded 5% in aggregate. Rangeline / 116th accounted for 3/24 flags, Monon for 1/24 and Rangeline / Medical for 0/24. The [TAD highway test](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) used 56,752 frames from the [same 143 files](real/v16/tad.csv). TAD labels apply to whole files. OTA near-collision intervals are also unsuitable for scoring time to impact. The [0.15 protocol](RESULTS-0.15.0.md) describes the rear and side point tests.

### Early warnings at roundabouts

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. An early hit counts any collision notification in [start − 1.5 s, start). Even a very short lead qualifies. These development videos and the negative samples are unsuitable for an independent recall claim.

| Event timing | Selective | Junction |
|---|---:|---:|
| Early | 33/51 | 4/51 |
| Early by at least 0.5 s | 26/51 | 2/51 |
| Early by at least 1 s | 15/51 | 1/51 |
| Early and correct pair at mark | 5/19 | 1/19 |
| Any warning from 1.5 s before start through end | 43/51 | 9/51 |
| Warning in first three seconds when onset ≥5 s | 13/24 | 0/24 |
| Separate B/D openings flagged | 1/34 | 0/34 |
| Category A normal recordings flagged | 1/66 | 0/66 |

Among the other 47 recordings, five only warned at or after onset, 40 were silent and two started at time zero. Counting `junction_candidate` together with actual alarms would recover 33/51 early timestamps. This figure measures inspection workload. It is excluded from warning recall.

### Identity through overlap

[UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) supplied frames 376–500 from 39 known scenes at 960×540. In both versions 42,761/62,105 vehicle boxes matched at IoU ≥0.5. Both vehicles matched in 6,838/22,783 overlapping observations, with both IDs stable from the preceding frame in 6,578. Both had 49 switches within 0.5 s. Collision reports rose from three across two scenes to four across three. The labels cover tracking.

The new [episode audit](real/episodes_eval.py) pairs each ground-truth ID with its own tracker ID immediately before and after an overlap covering at least 20% of the smaller reference box for two or more consecutive frames. Both truth IDs must exist at both boundaries. Failed detections stay in the denominator. [RoundaboutHD](https://researchdata.bath.ac.uk/1574/) adds frames 1–480 from four views of one site, resized from 3840×2160 to 1280×720. Overlap is a proxy for occlusion. Neither set establishes which vehicles crashed.

| Dataset and policy | Episodes | Both matched at entry | Same IDs at exit | Uninterrupted | Same IDs after missing matches |
|---|---:|---:|---:|---:|---:|
| RoundaboutHD, Selective | 14 | 3 | 0 | 0 | 0 |
| RoundaboutHD, Junction | 14 | 3 | 0 | 0 | 0 |
| UA-DETRAC, Selective | 135 | 53 | 34 | 32 | 2 |
| UA-DETRAC, Junction | 135 | 53 | 34 | 32 | 2 |

Continuity did not improve. Only 3/14 RoundaboutHD episodes and 53/135 UA-DETRAC episodes had two matched vehicles at entry. Local assignment repair depends on detections already being available.

## CPU timing

Apple M5 Pro, 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0, Rust 1.101.0. We retimed both versions on the same 51 files, one sequential pass each. Source resolutions were 320×180 (25 files), 1920×1080 (3) and 3840×2160 (23). Four detector threads, one OpenCV thread, one-frame prefetch, parallel depth, width capped at 1280. Timed from decode through resizing, inference, tracking and generation of the report, through event end + 0.5 s. Initialization, rendering, encoding, JSONL and notification delivery were excluded. Pooled throughput divides total frames by summed wall time. Individual frame latency can exceed a 60 Hz budget.

| Policy | Frames | Elapsed ns | Pooled FPS | Files above 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Selective | 11558 | 127070015872 | 90.95772846713571 | 27/51 | 2375 |
| Junction | 11558 | 143515638542 | 80.53477737631735 | 23/51 | 3054 |

The 320×180 subgroup processed 1,533 frames at 45.38131046256954 FPS and only 2/25 files exceeded 60 FPS. Sources originally at 1920 and 3840 pixels wide processed at 84.9643993176815 and 92.65848218110179 FPS respectively after resizing. Scene content, source cadence and host load can differ. The pooled result cannot establish a per-camera guarantee.

Rust-only median throughput for 128 metric centers over three runs of 600 steps was 6938.06367431064 FPS before and 7318.628111450704 FPS after. The Rust implementation did not change. The review demo encoded 200 frames at 18.250010660652478 FPS under concurrent load. Its playback rate is 25 Hz.

## Reproduce

`python -m benchmarks.real.junction_audit` checks the committed ledgers without video dependencies. The [previous protocol](RESULTS-0.17.0.md) describes the models and source layouts. Obtain videos under their original terms. Store the [104 listed MP4s](real/v18/manifest.csv) under data/unseen, the pinned metadata-real.csv under data/metadata and the four traffic files under data/external. Use the 0.17 OTA layout with the additional listed shards. Keep the new windows in a separate directory.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/new --archives data/ota --v18
python -m benchmarks.real.junction_transfer crash data/unseen runs/crash_v18.csv --metadata data/metadata --policy junction
python -m benchmarks.real.junction_transfer new data/new runs/new_v18.csv --policy junction
python -m benchmarks.real.junction_transfer old data/windows runs/old_v18.csv --policy junction
python -m benchmarks.real.advance_eval data/external runs/external_v18.csv --version v18 --external
python -m benchmarks.real.advance_eval data/tad runs/tad_v18.csv --version v18
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_v18.csv --version v18
python -m benchmarks.real.temporal_eval normal data/normal runs/normal_v18.csv --version v18
python -m benchmarks.real.temporal_eval openings data/round runs/openings_v18.csv --version v18
python -m benchmarks.real.temporal_eval rear data/rear runs/rear_v18.csv --version v18
python -m benchmarks.real.temporal_eval fresh data/fresh runs/fresh_v18.csv --version v18
python -m benchmarks.real.episodes_eval fresh data/fresh runs/episodes_fresh.csv
python -m benchmarks.real.episodes_eval hd data/hd runs/episodes_hd.csv
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v18
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v18.csv --junction --timing --fast
python -m benchmarks.social runs
```

For the new-input baseline use `--policy selective` or `--version v17` and separate output paths. CI reruns the audit and unit tests. Third-party recordings stay outside the repository.
