# OpenSight 0.21.0 · Early warning and vehicle identity

[0.20 results](RESULTS-0.20.0.md) · [Arc decisions and training](../docs/arc.md) · [Per-video results](real/v21) · [Offline audit](real/arc_report.py)

**No tested setting achieved more than 60% early recall and fewer than 5% flagged Carmel controls at the same time.** Arc recovered all 23 early warnings lost between 0.19 and 0.20 and added three more. It also flagged 23 of 55 new control windows. The stricter grade reduced that to one, losing 26 early events.

We compare three settings of the fixed-camera guarded policy. Converge uses `--converge`, Arc uses `--arc`, and Verified adds `--verified-only` to Arc. The default guard is unchanged. A file or window counts once if any collision report qualifies, before delivery cooldown and without `--confirm-pair`. Each input starts a new session. Only the scorer sees event times and point marks. We fixed the model, policy, manifests and evaluation code before the Arc replay. [File hashes and test logs](https://github.com/nhanlt2007/opensight/releases/tag/v0.21.0) accompany the release.

## Roundabout warning time

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. The [51 events](real/v14/holdout.csv) have influenced development since 0.14. We found no previously unused category C set. A hit requires a collision report in **[start − 1.5 s, start)**. Lead is the time from the earliest qualifying warning to onset. This permits short leads and unrelated alerts.

| Measure | Converge | Arc | Verified |
|---|---:|---:|---:|
| Early warning | 11/51 | 37/51 | 11/51 |
| At least 0.5 s early | 6/51 | 29/51 | 7/51 |
| At least 1 s early | 5/51 | 20/51 | 3/51 |
| Early top pair matches later marks | 2/19 | 4/19 | 3/19 |
| Flags in first 3 s when onset ≥5 s | 2/24 | 14/24 | 3/24 |
| Flags in separate B/D openings | 0/34 | 12/34 | 0/34 |
| Flags on whole normal A videos | 0/66 | 19/66 | 1/66 |

Vehicle-contact descriptions rose from 6/17 to 13/17 early hits and conflicts from 5/28 to 22/28. Arc warned early for the cyclist and one of five single-vehicle events. Of 14 missed early windows, seven were silent, four had only late reports during the event, one had reports outside the interval and two events started at zero. A separate verified-only run matched the filtered collision times and IDs on all 51 files. Fourteen nuisance flags in the first three seconds and the low correct-pair count show the limits of a timing-only score.

### Training and exposure

The [trainer](../train/train_arc.py) used 418 earlier inputs with 45,766 pairs. It marked 2,531 rows positive based on time proximity, potentially labeling unrelated vehicles. Features include projected position and density. The model can learn familiar camera geometry. The 51 development files and 0.20 control windows were excluded from the new fit but influenced threshold choices. Six raw video checks reproduced the cached features exactly. Refitting the 600 trees on the cache reproduced the model byte for byte. The trainer compared native Rust scores to the fitted model on every row with absolute tolerance 1e-10.

## Carmel transfer and false alarms

[Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Both versions processed the same 18,800 JPEG frames in 94 new windows at three familiar sites. Each contains 200 images at 320×180 with original timestamps, approximately 10 Hz and gaps ≤250 ms. The digest covers timestamps and compressed image bytes.

For the [55 controls](real/v21/carmel.csv), we shuffled every thousandth index row starting at 700 per camera with seed 2121. The 100 frames before and 100 starting at each center stay in one shard. We excluded all previous camera/shard combinations from 0.17–0.20 and selected at most one control per shard. Only seven new Medical shards qualified. No labeled anomaly intersects the 16 seconds on either side of each center. The summed first-to-last duration is 1,104,460 ms. A flagged window is a false alarm proxy since unlabeled hazards are possible.

| Control windows flagged | Converge | Arc | Verified |
|---|---:|---:|---:|
| Monon / Elm | 1/24 | 1/24 | 1/24 |
| Rangeline / 116th | 2/24 | 17/24 | 0/24 |
| Rangeline / Medical | 0/7 | 5/7 | 0/7 |
| Pooled | 3/55 | 23/55 | 1/55 |
| Excluding possible visual repeats | 3/48 | 19/48 | 1/48 |
| Individual reports on all controls | 6 | 418 | 4 |
| Warning in 1.5 s before arbitrary control center | 0/55 | 12/55 | 0/55 |

Arc added 20 flagged windows and cleared none. The descriptive 95% Wilson interval for Verified on controls is 0.003216780454841075 to 0.09605776062162397. The sample is small and cameras repeat. One observed flag does not establish a true false alarm rate below 5%.

A separate verified-only replay of all 94 windows reproduced the filtered timestamps and participant IDs.

The [39 additional events](real/v21/events.csv) have centers at least 30 seconds away from prior sampled centers on the same camera, including the new controls and each other. Archive shards can recur for events. We shuffled label starts with the same per-camera generator after selecting controls. No eligible label 19 near-collision center remained. Labels 17 and 18 denote a near cutoff and a strong cutoff. The start refers to an anomaly interval and can precede the actual maneuver.

| Warning in the 1.5 seconds before the label | Converge | Arc | Verified |
|---|---:|---:|---:|
| Near cutoff | 0/20 | 13/20 | 0/20 |
| Strong cutoff | 2/19 | 17/19 | 1/19 |
| Strong cutoff excluding possible repeats | 0/7 | 6/7 | 0/7 |

The [screen](real/arc_screen.py) compared each center with 48×27 grayscale thumbnails from 270 previous TAU files and checked up to five aligned frames around the nearest match. A mean absolute difference below 2 flagged seven controls and twelve strong cutoffs for potential overlap. After their exclusion Arc warned early in 19/27 events, but it also warned in 12/48 comparable control intervals. The screen cannot establish independence. **These results do not measure independent crash recall.**

## Vehicle identity during overlap

We ranked 30 eligible [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac) sequences by ground-truth overlap count on frames 1001–1125 and tested the [top 12](real/v21/later.csv) in both modes. These are later frames in previously seen camera views. Overlap starts when the intersection covers at least 20% of the smaller labeled box. Episodes require at least two consecutive overlapping frames with both vehicles labeled immediately before and after. A miss counts against performance. An overlap is only a proxy for occlusion.

| 1,500 new frames at 960×540 | Converge | Arc |
|---|---:|---:|
| Vehicles matched at IoU ≥0.5 | 15681/25302 | 17042/25302 |
| Both vehicles matched during overlap | 4445/14362 | 5129/14362 |
| Both IDs stable from previous frame | 4299/14362 | 4971/14362 |
| ID switches within 0.5 s | 25 | 23 |
| Episodes with both IDs at entry | 34/81 | 38/81 |
| Both IDs preserved at exit | 17/81 | 24/81 |
| Both IDs uninterrupted | 15/81 | 17/81 |
| Collision reports on these tracking sequences | 1 | 3 |

Arc retained all 17 successful episodes from Converge and added seven across four sequences. On the previous 39 UA-DETRAC sequences at frames 376–500, stable overlapping pair observations increased from 6,672 to 7,587 of 22,783. ID switches also increased from 62 to 67. Both IDs survived at exit in 35/135 episodes with Converge and 37/135 with Arc. Across four RoundaboutHD views at 1280×720, the number of pairs preserved at exit rose from zero to one of 14. Neither policy kept both IDs uninterrupted there. A tracking match cannot establish which vehicles actually collided.


### Collision pair regressions

We replayed the [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) clips from [0.20](RESULTS-0.20.0.md#side-impacts-and-correct-vehicle-pairs) with the same impact regions and pre-impact point estimates. The top-scoring alert must fall in the region during the last 1.5 seconds before impact and match both marks for joint credit. Point estimates were made by the assistant without independent human verification. The matcher allows either order, so an ID swap within the pair can pass.

| Earlier clips | Converge | Arc |
|---|---:|---:|
| Both vehicles represented on 0.20 marked clips | 12/15 | 13/15 |
| Localized side impacts | 8/24 | 8/24 |
| Top pair and location correct | 3/15 | 3/15 |
| Same pair and location correct at two marks | 2/13 | 2/13 |
| Single-vehicle control openings flagged | 0/60 | 0/60 |
| Older side regression localized | 17/32 | 17/32 |
| Older side regression top pair and location correct | 13/24 | 13/24 |
| Older rear regression localized | 2/9 | 2/9 |

The extra observations improved visibility on one marked case but yielded no gain in correct side-impact pairs. Both policies matched the correct pair near the mark on four of the nine previous HWID12 rear clips.

### TAD transfer

We sampled 16 [additional TAD files](real/v21/additional.csv) with seed 2121 from the 117 remaining accident paths in the [TAD](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) training partition. We excluded the earlier screening and 0.20 paths. Hashes are distinct from the prior screens and TAD regression. These 5,972 frames provide a separate file-level check. Any collision report anywhere in a file counts. File labels alone cannot measure lead time, event location or vehicle identity.

| Files flagged | Converge | Arc |
|---|---:|---:|
| Additional accident files | 4/16 | 4/16 |
| Previous accident files | 1/16 | 1/16 |
| Previous normal files | 6/127 | 6/127 |

## CPU throughput

Apple M5 Pro with 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0, Rust 1.101.0. Each policy ran one sequential pass on the 51 development files through event end + 0.5 s, with four detector threads, one OpenCV thread, input width capped at 1280, one-frame prefetch and parallel depth. The time includes decoding, resizing, inference, tracking and report generation. Model setup, overlay, encoding, output and alert delivery are excluded. Pooled FPS divides total frames by total elapsed time. The beginning of the Arc pass overlapped the end of the verified-only check by a few seconds.

| Policy | Frames | Elapsed ns | Pooled FPS | Files above 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Converge | 11558 | 127291420665 | 90.79952081309423 | 29/51 | 2089 |
| Arc | 11558 | 126475476706 | 91.38530489090213 | 31/51 | 2101 |

The 25 files at 320×180 pooled 56.23926374433243 FPS with Arc. The three 1920×1080 and 23 3840×2160 sources pooled 104.11769883205372 and 100.48653235788777 FPS after resizing. Scene content and host load vary. The measured averages do not guarantee a frame deadline. The review demo rendered and encoded at 21.2943878853672 FPS under load. The Rust metric tracker on 128 tracks had a median of 7102.888512730436 FPS before and 5580.986093829045 after across three 600-step passes. Rust sources were unchanged. This microbenchmark excludes vision and decision scoring.

## Reproduce

Use `python -m benchmarks.real.arc_report` with the standard library for the offline checks run by CI. For full replay, prepare the [models](../README.md#run-the-radar) and [previous input layouts](RESULTS-0.20.0.md#reproduce). Supply original media under the respective terms. MIT covers code. Check upstream model and data restrictions including the noncommercial OTA license.

Place the TAU training and development clips in data/round, including the openings, with category A videos in data/normal. For each [later sequence](real/v21/later.csv) supply annotations.csv and img01001.jpg through img01125.jpg under data/later/SEQUENCE_NAME. The 0.20 ACCIDENT regression uses its [previous manifest](real/v20/manifest.csv) under data/unseen. Use separate run directories for outputs from different policies.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/windows --archives data/ota --v21
python -m benchmarks.real.arc_screen data/windows runs/thumbs runs/nearest.csv --prior data/round data/normal
python -m benchmarks.real.arc_eval data/windows runs/new_v20.csv --policy v20
python -m benchmarks.real.arc_eval data/windows runs/new_v21.csv --policy v21
python -m benchmarks.real.arc_eval data/windows runs/new_verified.csv --policy verified
python -m benchmarks.real.arc_overlap data/later runs/later_results.csv
python -m benchmarks.real.arc_transfer data/extra runs/additional.csv --prepare data/tad.zip
python -m benchmarks.real.arc_transfer data/extra runs/additional_results.csv
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_v21.csv --version v21
python -m benchmarks.real.arc_verified data/round runs/holdout_verified.csv
python -m benchmarks.real.temporal_eval normal data/normal runs/normal_v21.csv --version v21
python -m benchmarks.real.temporal_eval openings data/round runs/openings_v21.csv --version v21
python -m benchmarks.real.temporal_eval rear data/rear runs/rear_v21.csv --version v21
python -m benchmarks.real.temporal_eval fresh data/fresh runs/fresh_v21.csv --version v21
python -m benchmarks.real.advance_eval data/tad runs/tad_v21.csv --version v21
python -m benchmarks.real.episodes_eval fresh data/fresh runs/episodes_fresh.csv --v21
python -m benchmarks.real.episodes_eval hd data/hd runs/episodes_hd.csv --v21
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v21
python -m benchmarks.real.anticipation_eval crash data/unseen runs/crash_v21.csv --policy arc --v20 --metadata data/metadata
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v21.csv --arc --timing --fast
python -m benchmarks.social runs
```

Use `--version v20` for temporal_eval and advance_eval, `--v20` for episodes_eval and junction_eval, `--policy converge` for anticipation_eval and `--converge` for timing to reproduce the previous policy. The older regression ledgers were reused for Converge. Both policies ran on the new windows, crowd sequences and additional TAD files.
