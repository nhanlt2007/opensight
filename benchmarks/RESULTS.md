# OpenSight 0.20.0 · Which alerts survived the filter?

[0.19 results](RESULTS-0.19.0.md) · [Policy and training](../docs/converge.md) · [Per-file measurements](real/v20) · [Offline audit](real/converge_report.py)

**No tested policy met all targets.** Converge removed 22 of 29 flags on new Carmel controls and introduced none. It also lost 23 of 34 early warnings in development. The more restrictive pair confirmation filter kept only five early warnings.

The columns below are separate fixed-camera guarded configurations. Anticipate uses both grades of `--anticipate`. Verified adds `--verified-only` and is computed from the same reports. Converge uses `--converge` alone. The default guard is unchanged. A file or window counts once if any collision report qualifies, before notification cooldown. Candidates do not count. Each recording starts a new session. The scorer uses event labels, locations and marks after inference.

## Carmel controls

[Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The new [72 windows](real/v20/carmel.csv) exclude camera and archive shard combinations from 0.17–0.19. The three sites recur. Each window contains 200 JPEG images at 320×180 with original timestamps, approximately 10 Hz and gaps ≤250 ms. The summed time from first to last frames was 1,454,587 ms across 14,400 frames.

For each camera we shuffled every thousandth index row starting at 500 with seed 2020, selecting one window per shard. Each has 100 preceding frames and 100 starting at the center. No labeled anomaly intersects the 16 seconds on either side of the center. A flag is a proxy for a false alarm since an unlabeled hazard is possible. No additional positive windows qualified under the same shard exclusion and selection order.

| Measure | Anticipate | Verified | Converge |
|---|---:|---:|---:|
| Monon / Elm | 1/24 | 1/24 | 1/24 |
| Rangeline / 116th | 13/24 | 1/24 | 4/24 |
| Rangeline / Medical | 15/24 | 0/24 | 2/24 |
| Any warning on new controls | 29/72 | 2/72 | 7/72 |
| Individual collision reports | 623 | 2 | 10 |
| Warning in 1.5 s before arbitrary control center | 19/72 | 0/72 | 0/72 |
| Controls excluding possible visual repeats | 29/66 | 2/66 | 7/66 |
| Older 0.19 controls used during development | 25/72 | 3/72 | 2/72 |
| Older 0.19 strong cutoff, before label onset | 18/21 | 0/21 | 0/21 |

The pooled new control rate for Converge was 0.09722222222222222 with a descriptive 95% Wilson interval of 0.047896319973655774 to 0.18735045795126856. The development rate of 2/72 failed to transfer. Even the Verified interval extends to 0.09574175221438225. Repeated cameras limit statistical independence. A strong cutoff marks the start of an object's anomalous interval and cannot establish crash recall.

The [similarity screen](real/v20/nearest.csv) matched the central frame to its nearest grayscale thumbnail among 270 previous Roundabout-TAU files. Six windows had mean absolute difference below 2 at 48×27 over up to five aligned thumbnails. Removing them did not remove any flags. The screen cannot rule out other shared footage.

## Roundabout warning time

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. The [51 files](real/v14/holdout.csv) have influenced development since 0.14. No unused category C set was available. An early warning falls in **[start − 1.5 s, start)**. Lead is the time between the earliest qualifying report and onset. A hit can be unrelated to the event and can have a very short lead.

| Measure | Anticipate | Verified | Converge |
|---|---:|---:|---:|
| Any early warning | 34/51 | 4/51 | 11/51 |
| At least 0.5 s early | 28/51 | 2/51 | 6/51 |
| At least 1 s early | 18/51 | 1/51 | 5/51 |
| First 3 s flagged when onset ≥5 s | 13/24 | 0/24 | 2/24 |
| Separate B/D first 3 s flagged | 1/34 | 0/34 | 0/34 |
| Whole normal category A files flagged | 3/66 | 0/66 | 0/66 |

Of the 40 Converge misses, 25 were silent, nine warned only at or after onset within the event, four warned outside the interval and two events started at time zero. Vehicle-contact descriptions fell from 12/17 to 6/17 early hits and conflicts from 20/28 to 5/28. Anticipate flagged the cyclist event and one of five single-vehicle events early. Converge missed all six. Requiring the highest-scoring early pair to match both later point marks reduced the result from 5/19 to 2/19.

**Follow-up after viewing the results.** We replayed all 31 files with Converge alerts from the two primary sets through the existing [pair confirmation filter](../python/opensight/confirmation.py). The 7,927 reprocessed frames reproduced all original alert times and IDs. The filter can only remove reports, so silent files retain their original denominator. It needs three observations spanning at least 160 ms within 400 ms, two with both vehicles observed. With `--converge --confirm-pair`, only 1/72 new controls flagged (Rangeline / 116th) and only 5/51 development events warned early. This exploratory comparison needs independent replication.

### What entered the fit

The [trainer](../train/train_converge.py) used 346 files or windows, including category A, B/D openings, earlier category C examples and 144 controls from 0.17 and 0.18. Of 39,985 candidate pairs, 2,531 received weak positive labels based on time. Unrelated vehicles near onset can receive a positive label. The 51 development events and 0.19 controls informed threshold choices. They were excluded from the tree fit. The model and decision code were frozen before the new Converge replays. Re-extracting five cached feature files reproduced their rows exactly. A second fit on the cache reproduced the same 480 trees byte for byte.

## Side impacts and correct vehicle pairs

The [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) [manifest](real/v20/manifest.csv) contains 84 new filenames and distinct hashes. After a seed 2020 shuffle, we selected one file per 11-character source key. All 24 side impacts had at least 0.60 s of history and **previously encountered source keys**. They may show related incidents. Sixty unused keys supplied two-second openings of single-vehicle crashes with onset at least three seconds into the video. These are short proxy controls.

We decoded 1,478 pre-impact and 1,949 control frames at source resolution. A localized warning must fall in the annotated region during **[impact − 1.5 s, impact)**. For joint credit, the highest-scoring warning must also match both vehicles. The assistant visually estimated [points](real/v20/anchors.csv) on crops near 0.23 s and, when usable, 0.60 s before impact, before scoring. No independent annotator verified these points. The [matcher](real/pair_report.py) allows either order at each mark, so a swap within the pair can pass.

| Measure | Anticipate | Converge |
|---|---:|---:|
| New side impacts localized | 8/24 | 8/24 |
| T-bone | 6/17 | 6/17 |
| Sideswipe | 2/7 | 2/7 |
| Localized with ≥0.5 s lead | 4/24 | 4/24 |
| Both vehicles represented | 12/15 | 12/15 |
| Top pair and location correct | 3/15 | 3/15 |
| Both marks and location correct | 2/13 | 2/13 |
| Control openings flagged | 0/60 | 0/60 |
| Previous side regression localized | 16/32 | 17/32 |
| Previous side pair and location correct | 12/24 | 13/24 |
| Previous rear impacts localized | 2/9 | 2/9 |

Both policies missed four impacts without proposals, four with proposals outside the region and eight with an unconfirmed proposal inside the region. No top alarm on marked cases used a projected ID. The small gain on earlier data did not transfer.

### Additional video checks

Both policies flagged 4/16 additional [TAD](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) accident files across 5,374 frames. We sampled 16 of 133 remaining training paths with seed 2020, excluding both previous screens. In the older 56,752-frame regression each policy flagged 6/127 normal files and 1/16 accident files. All six normal flags came from the 111 training files. Both policies were silent on 16 additional [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) side-collision files over 2,394 frames. These tests count any warning anywhere in a file. Camera motion, edits and file-level labels limit interpretation.

## Identity through overlap

We selected the 12 most crowded of 38 eligible [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac) scenes by ground-truth overlap count on frames 751–875. These are later frames from familiar views. Overlap means at least 20% of the smaller box. An episode requires at least two overlapping frames and both vehicles labeled just before and after. Missing detections count against the score. Overlap approximates occlusion and does not imply a crash.

| 1,500 frames at 960×540 | Anticipate | Converge |
|---|---:|---:|
| Vehicles matched at IoU ≥0.5 | 18808/30881 | 18799/30881 |
| Both overlapping vehicles matched | 5104/16784 | 5105/16784 |
| Both IDs stable from preceding frame | 4938/16784 | 4938/16784 |
| ID switches within 0.5 s | 27 | 28 |
| Both IDs present at entry | 65/164 | 65/164 |
| Both IDs preserved at exit | 42/164 | 42/164 |
| Both IDs uninterrupted | 38/164 | 38/164 |

On the previous 39 scenes, switches fell from 64 to 62, but stable pair observations fell from 6,674 to 6,672 of 22,783. Both policies retained 35/135 pairs at exit and 33/135 without interruption. Neither preserved a pair through any of 14 RoundaboutHD episodes across four views at 1280×720.

## CPU measurements

Apple M5 Pro, 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0, Rust 1.101.0. Each timed replay covers the same 51 development files through event end + 0.5 s. Four detector threads, one OpenCV thread, width capped at 1280, one-frame prefetch and parallel depth. Pooled FPS divides total frames by total wall time, including decode, resize, inference, tracking and report generation. Initialization, rendering, encoding, writing and alert delivery are excluded.

| Policy | Frames | Elapsed ns | Pooled FPS | Files above 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Anticipate | 11558 | 139961671041 | 82.57975139932581 | 25/51 | 2781 |
| Converge during similarity screening | 11558 | 163167133251 | 70.8353439183143 | 21/51 | 4194 |
| Converge after screening | 11558 | 133101413118 | 86.83604275300479 | 26/51 | 2430 |

The concurrent run pooled 46.73409333757065 FPS on 25 recordings at 320×180, 79.51992925345112 on three 1920×1080 sources and 76.42929687199303 on 23 3840×2160 sources after resizing. Workloads and system load vary. These runs cannot isolate the latency cost of a policy change. The review demo rendered and encoded 200 frames at 17.09375320007079 FPS under load. The Rust metric-center microbenchmark used 128 tracks and three 600-step passes. The median was 7229.958605956495 FPS before, 4442.827354017079 under load and 7043.306379695444 after screening. This exercises the tracker alone. The Rust code did not change.

## Reproduce

Run `python -m benchmarks.real.converge_report` with the standard library to check the committed ledgers. CI includes this audit. For full inference, prepare the [models](../README.md#run-the-radar) and [previous layouts](RESULTS-0.18.0.md#reproduce). Use original media under the respective terms. MIT covers project code. Check upstream restrictions on training data and derived models, including the noncommercial OTA terms.

Use the 84 ACCIDENT files in data/unseen, metadata-real.csv in data/metadata, HWID12 files in data/hwid and the 0.19 windows in data/old. Each data/later subdirectory named in [later.csv](real/v20/later.csv) needs annotations.csv and img00751.jpg through img00875.jpg. Use training and development TAU event clips in data/round and category A files in data/normal.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/new --archives data/ota --v20
python -m benchmarks.real.selective_data data/new --v20 --prior data/round data/normal --output runs/nearest.csv
python -m benchmarks.real.anticipation_eval new data/new runs/new.csv --policy converge --v20
python -m benchmarks.real.anticipation_eval old data/old runs/old.csv --policy converge --v20
python -m benchmarks.real.anticipation_eval crash data/unseen runs/crash.csv --policy converge --v20 --metadata data/metadata
python -m benchmarks.real.anticipation_eval hwid data/hwid runs/hwid.csv --policy converge --v20
python -m benchmarks.real.converge_confirm data/new data/round runs/confirmed.csv
python -m benchmarks.real.converge_overlap data/later runs/later.csv
python -m benchmarks.real.converge_transfer data/extra runs/additional.csv --prepare data/tad.zip
python -m benchmarks.real.converge_transfer data/extra runs/additional_results.csv
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout.csv --version v20
python -m benchmarks.real.temporal_eval normal data/normal runs/normal.csv --version v20
python -m benchmarks.real.temporal_eval openings data/round runs/openings.csv --version v20
python -m benchmarks.real.temporal_eval rear data/rear runs/rear.csv --version v20
python -m benchmarks.real.temporal_eval fresh data/fresh runs/fresh.csv --version v20
python -m benchmarks.real.advance_eval data/tad runs/tad.csv --version v20
python -m benchmarks.real.episodes_eval fresh data/fresh runs/episodes_fresh.csv --v20
python -m benchmarks.real.episodes_eval hd data/hd runs/episodes_hd.csv --v20
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v20
python -m benchmarks.real.recovery_eval holdout data/round runs/speed.csv --converge --timing --fast
python -m benchmarks.social runs
```

To compare with Anticipate, keep the same new inputs and `--v20` for anticipation_eval, changing only `--policy converge` to `--policy anticipate`. Use `--version v19` in temporal_eval and advance_eval, `--v19` in episodes_eval and junction_eval, and `--anticipate` for timing. Earlier regression ledgers were reused for Anticipate. Both policies ran on the additional files.
