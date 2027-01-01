# OpenSight 0.24.0 · Persistent pair ranking

[Previous results](RESULTS-0.23.0.md) · [Policy and training](../docs/persistence.md) · [Per-input tables](real/v24) · [Offline audit](real/persistence_report.py)

**A better top pair did not translate to more early warnings.** On 51 development events Persistence missed 39 before onset. It lost four hits and gained none. On the 19 marked events, one correct pair moved into first place. The new policy is opt-in. Default guard behavior and the Rust API are unchanged.

Both columns use fixed-camera guarded mode with participants and social cues. We compare `--sustained` and `--persistence` before notification cooldown and without `--confirm-pair`. Each input starts a fresh session. The code, models and evaluation manifests were hashed before the new replays. No policy met all the targets.

## Carmel control windows

| Control windows flagged | Sustained | Persistence |
|---|---:|---:|
| Monon / Elm | 1/30 | 1/30 |
| Rangeline / 116th | 5/30 | 3/30 |
| Rangeline / Medical | 0/30 | 0/30 |
| All new windows | 6/90 | 4/90 |
| Excluding possible visual repeats | 6/80 | 4/80 |
| Individual reports on all new windows | 12 | 9 |
| Earlier control windows replayed | 9/90 | 3/90 |

The sample rate fell from 6.67% to **4.44%**. Persistence cleared four previous flags and added two. The 95% Wilson interval for 4/90 is 1.74%–10.88%. The result reaches the pooled target only before screening. Removing ten possible repeats gives exactly 5%, and Rangeline / 116th remains at 10%. On the separate prior cohort the policy cleared five flags at Rangeline / 116th and one at Rangeline / Medical, with no new flags.

The primary test uses 90 additional 200-frame intervals totaling 1,830,791 ms from [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Frames are 320×180 at approximately 10 Hz with original timestamps. A control counts once if it receives any collision report. Unlabeled hazards remain possible. Fewer than 5% permits at most four flags in 90 windows, or one per site in 30. The descriptive intervals assume independent trials, which repeated sites may violate.

The [manifest](real/v24/carmel.csv) fixes the windows. At each camera shuffle every thousandth index starting at 550 with seed 2424. Prefer unused shards, exclude anomalies within 16 seconds and keep centers at least 60 seconds from each other and all 0.17–0.23 centers. Take 100 frames before and 100 starting at the center from a single shard. Reject gaps over 250 ms. The SHA-256 digest covers timestamps and compressed JPEGs.

All three cameras and all 90 camera/shard combinations have been used before. The test intervals have new timestamps. A [repeat screen](real/arc_screen.py) compared 48×27 grayscale thumbnails with 270 earlier TAU recordings. A mean absolute difference below two over up to five aligned frames marks a possible repeat. This check cannot rule out all shared footage. **These results do not establish performance on new cameras.**

The new [paired runner](real/persistence_eval.py) decodes each frame once and shares the identical vision and tracking stage. Decision histories remain separate. Three windows also ran in two independent full sessions to check notification times and participant IDs. The earlier 90 inputs ran again with Persistence and use saved Sustained results. We inspected nine earlier false alarms while designing the policy. The earlier cohort is a regression check.

## Early warnings on Roundabout-TAU

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. The [51 development events](real/v14/holdout.csv) have informed model selection and thresholds across releases. They were excluded from forest training. They cannot measure independent crash recall. The data available for this release did not provide another labeled roundabout crash cohort.

An early hit counts any collision report in **[onset − 1.5 s, onset)**. Lead is onset minus the first qualifying report time. It is possible to count a timing hit for the wrong pair. The separate pair score requires the two IDs with the highest early evidence to match [later point marks](real/v14/anchors.csv) in either order. Missing predictions count against the total.

| Measure | Sustained | Persistence |
|---|---:|---:|
| Early hit | 16/51 | 12/51 |
| At least 0.5 s lead | 11/51 | 8/51 |
| At least 1 s lead | 5/51 | 4/51 |
| Report from 1.5 s before onset through event end | 27/51 | 28/51 |
| Vehicle contact description subset | 9/17 | 8/17 |
| Conflict description subset | 6/28 | 4/28 |
| First 3 s flagged when onset ≥5 s | 4/24 | 6/24 |
| B/D opening flagged | 0/34 | 2/34 |
| A recording flagged | 3/66 | 3/66 |

The remaining descriptions are five single-vehicle events (1/5 to 0/5) and one cyclist event (0/1 in both). The four losses were Car-Car-PE-Gray-96TH-10-31-25, Car-Rndbt-Rangeline-136TH-1-2-26, RangelineS116thSt_av_277_18_3 and RangelineSMedicalDr_av_293_18_3. A later alert cannot recover a lost early hit.

### What went wrong on the 19 marked events

| Mutually exclusive outcome | Sustained | Persistence |
|---|---:|---:|
| No pair of tracked boxes matches both marks | 4 | 4 |
| Matching boxes available, no early pair | 9 | 9 |
| Early pairs miss the marks | 3 | 3 |
| Correct early pair ranked below another pair | 1 | 0 |
| Correct early pair ranked first | 2 | 3 |

The 19 marks are approximate and retrospective. The test checks consistency with those marks and cannot establish who caused a crash. The forest was trained with **event-level** supervision. A pair near onset can be unrelated to the labeled event. Better direct pair labels and continuity across occlusion remain open problems.

## Independent file sample and side-impact regression

| Check | Sustained | Persistence |
|---|---:|---:|
| New TAD accident files with any report, 12,101 frames | 9/24 | 7/24 |
| Earlier side impacts localized before impact | 8/24 | 8/24 |
| Correct pair and region at the later marks | 4/15 | 4/15 |
| Correct at both marks with region | 3/13 | 3/13 |

The [TAD benchmark](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) includes video-level labels. We sampled 24 files using seed 2424 from 77 remaining accident videos in its training partition. Paths and SHA-256 digests are disjoint from all earlier TAD screens and evaluations. We count any report anywhere in the recording. A report could follow the crash or refer to another vehicle. No impact time or participant identity is inferred from this file label.

For the [24 earlier ACCIDENT side impacts](real/v20/manifest.csv), processing stopped before the [annotated impact frame](https://www.kaggle.com/datasets/picekl/accident). A localized warning must fall inside the supplied rectangle in the final 1.5 seconds. Seventeen clips show T-bones and seven show sideswipes. We use the [existing point marks](real/v20/anchors.csv) for pair identity, including a second time on 13 clips. The marks lack independent human verification. Sustained uses the published 0.23 side results.

## Tracking through overlap

Both policies processed [1,500 more frames](real/v24/later.csv) from [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) at 960×540. Frames 1526–1650 were new time ranges on known cameras. We selected the 12 highest overlap counts from 13 eligible test sequences by annotations. An overlap covers at least 20% of the smaller marked box. Matching requires IoU ≥0.5. An episode spans at least two consecutive overlapping frames with both vehicles labeled immediately before and after.

The underlying tracker is unchanged. Both versions matched 12,547/15,693 vehicle boxes and 2,333/3,938 overlapping pairs. Both maintained stable IDs on 2,256/3,938 overlapping pair frames and incurred 17 ID switches within 0.5 seconds. Of 33 episodes, 22 had both participants at entry, 17 preserved both IDs at exit and 12 kept them uninterrupted. Collision reports fell from three to one on these tracking sequences. This is a tracking check without crash labels.

## CPU throughput

Apple M5 Pro, 15 physical cores, macOS 27.3.1, CPython 3.13.14. The runs used one OpenCV thread, four detector threads, one-frame prefetch and parallel depth. Inputs were resized to at most 1280 pixels wide. The timer includes decode, resize, detection, optical flow, depth, tracking and report generation. Model startup, HUD, export, notifications and file output are excluded. Pooled throughput divides total frames by total elapsed seconds. Separate passes ran under uncontrolled host load.

| Policy | Frames | Elapsed ns | Pooled FPS | Files above 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Sustained | 11,558 | 127749540793 | 90.47390642858042 | 25/51 | 2203 |
| Persistence | 11,558 | 135375349167 | 85.37743445257503 | 28/51 | 2332 |

The Rust metric tracker at 128 objects measured 6988.081372993071 FPS before and 6862.645208425626 FPS after (median of three 600-step runs). This tracker-only test excludes vision and policy scoring. The Rust implementation is unchanged.

A separate 200-frame review-mode demo ran concurrently with other tests. MP4 processing reached 26.44434436356074 FPS, and combined MP4 and GIF export reached 17.342032179569518 FPS. The guard throughput does not describe rendering speed.

## Training and reproduction

The archived Arc feature cache reproduced its original 600-tree model byte for byte. The [new fit](../train/train_margin.py) added 72 older controls from 0.20 and upweighted 661 hard negatives. The 490 inputs produced 53,867 candidate rows, including 2,531 positives by event time. The exported Rust forest was checked against Python on every training row with absolute tolerance 1e−10.

Run `python -m benchmarks.real.persistence_report` from the checkout for a standard-library audit of the committed tables. To rerun inference, prepare the [models](../README.md#run-the-radar), [training data](../docs/persistence.md) and [input layout](RESULTS-0.23.0.md#reproduce). Supply the new JPEG ranges and annotations in data/later, the 24 earlier ACCIDENT side impacts in data/accident and the original TAD archive at data/tad.zip. Dataset and model licenses apply separately. No test footage is distributed in the benchmark archive.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/windows --archives data/ota --v24
python -m benchmarks.real.selective_data data/windows --archives data/ota --v23
python -m benchmarks.real.arc_screen data/windows runs/thumbs runs/nearest.csv --prior data/round --v24
python -m benchmarks.real.persistence_eval data/windows runs/carmel_results.csv
python -m benchmarks.real.persistence_eval data/windows runs/prior_results.csv --prior
python -m benchmarks.real.persistence_eval data/windows runs/paired.csv --count 30 --index 0 --verify
python -m benchmarks.real.consensus_overlap data/later runs/later_results.csv --v24
python -m benchmarks.real.anticipation_eval crash data/accident runs/side_results.csv --metadata data/metadata --v20 --policy persistence --impacts-only
python -m benchmarks.real.arc_transfer data/extra runs/additional.csv --prepare data/tad.zip --v24
python -m benchmarks.real.arc_transfer data/extra runs/additional_results.csv --v24
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_v24.csv --version v24
python -m benchmarks.real.temporal_eval openings data/round runs/openings_v24.csv --version v24
python -m benchmarks.real.temporal_eval normal data/round runs/normal_v24.csv --version v24
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v23.csv --sustained --timing --fast
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v24.csv --persistence --timing --fast
python -m benchmarks.social runs
```

Use `--version v23` and `--policy sustained` for the archived single-policy TAU and side-impact baselines. Compare sharded outputs by filename and version. Hardware, preprocessing and decoder versions may affect threshold decisions.
