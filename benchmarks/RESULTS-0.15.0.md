# OpenSight 0.15.0 · Roundabout warnings and identity checks

[0.14 results](RESULTS-0.14.0.md) · [Decision rules](../docs/temporal.md) · [Per-video ledgers](real/v15)

**The targets were not met together.** Temporal scoring raised the broad event count on development videos to 33/51. Thirteen had a warning before onset. Three-sample confirmation reduced warning frequency and removed 18 of those 33 event hits. No new labeled normal roundabout set was available to establish a false-alarm rate below 5%.

## Roundabout development replay

The three columns compare `guarded --recovery` from 0.14, `guarded --temporal` from 0.15, and the latter with `--confirm-pair`. The default policy remains unchanged. Each recording counts at most once per metric.

| Recording-level outcome | Recovery | Temporal | Temporal + confirmation |
|---|---:|---:|---:|
| Alarm in the 1.5 seconds before annotated onset | 10/51 | 13/51 | 5/51 |
| Alarm from 1.5 seconds before onset through annotated end | 27/51 | 33/51 | 15/51 |
| Same broad interval, at least one pair alarm | 26/51 | 32/51 | 15/51 |
| Top pair matches near a marked frame | 8/19 | 8/19 | 6/19 |
| Any alarm in eligible three-second openings of those events | 4/24 | 4/24 | 0/24 |
| Other three-second openings with any alarm | 5/34 | 4/34 | 4/34 |
| Full normal roundabout files flagged, training footage | 2/66 | 4/66 | 0/66 |

The [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C events include collisions and near misses. The early window excludes onset. A broad hit can occur after contact and can involve the wrong vehicle. On the 17 recordings whose descriptions indicate vehicle contact, temporal scoring produced 12 broad hits and seven early hits. The [subgroups](real/v14/strata.csv) are exploratory.

The 51 files were held out for 0.14 and then used to choose 0.15 parameters. The earlier 66 category A recordings and 34 B/D openings also informed development. All available category C files had already been used. The first three seconds of B/D and eligible C files precede a labeled event by at least two seconds. They are proxies for nuisance alerts. The full normal files are the only labeled negatives here. File-level rates depend on duration.

## Unseen recordings and overlapping vehicles

The raw temporal decision rules were set before inspecting the new camera scores. The notification filter was developed after the first UA-DETRAC interval and then evaluated on a second interval. Some locations may overlap earlier training or development sites. **New recordings do not guarantee new physical cameras.** Tracking annotations identify vehicles. They do not certify the absence of incidents. The following are alarm counts, without independent false-positive adjudication.

| Camera footage | Recovery | Temporal | Temporal + confirmation |
|---|---:|---:|---:|
| RoundaboutHD, first 32 s from each view | 2/4 | 1/4 | Unmeasured |
| UA-DETRAC test frames 1–125 | 10/40 | 10/40 | 3/40 |
| UA-DETRAC test frames 251–375 | Unmeasured | 7/40 | 2/40 |

The last count is exactly 5%. These 40 later segments use the same cameras as the earlier ones. The filter requires three distinct reports over at least 0.16 seconds and two fully observed pairs. [Raw evidence](real/v15/confirmation.csv) includes frame numbers, generations and IDs. All 80 segments start with empty state. The offline audit applies the count and time rules and a unit test checks them against the live implementation.

| Pair tracking, before → after | UA-DETRAC | RoundaboutHD |
|---|---:|---:|
| Overlap observations | 22,892 | 478 |
| Both vehicles matched | 6,019 → 6,074 | 35 → 35 |
| Both IDs stable from previous frame | 5,807 → 5,865 | 30 → 30 |
| ID switches across all matched vehicles | 33 → 35 | 19 → 19 |

[RoundaboutHD](https://researchdata.bath.ac.uk/1574/) supplies four views of one junction. The replay uses frames 1–480 from each 3840×2160 stream at 15 Hz, resized to 1280×720. The local run retrieved the relevant MP4 data and index ranges from the archive. Per-scene digests include the original SCT ground truth and resized pixel bytes. [UA-DETRAC test](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) supplies 40 separate 960×540 sequences at 25 Hz. Tracking uses the first 125 frames per sequence. The later interval is for notification counts only. The one-to-one assignment requires IoU of at least 0.5. An overlap observation requires at least 20% of the smaller reference box to be covered. A switch counts a changed ID within half a second. Box overlap is an imperfect proxy for occlusion.

## Rear-end and collision-pair audits

After the previous release's 32 files, the remaining 121 [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) rear-collision files were screened on contact sheets. [The manifest](real/v15/rear.csv) retains every file. Files 126 and 127 have the same SHA-256 digest, leaving 120 unique contents. Neither was scored. Nine mostly stationary views with distinguishable vehicles received approximate image-center marks before inference. Other views were moving, unclear or unsuitable. Alternate edits of the same incident can occur. The pair in a multi-vehicle crash and the exact frame of contact can be ambiguous. These marks were made by an AI assistant and have no independent human confirmation.

The highest-evidence pair in [mark − 0.75 s, mark + 0.35 s] must have two boxes covering the marked centers at the reference frame under the [same criterion as 0.14](real/pair_report.py). The test is retrospective. Missing alarms count as failures. Both vehicles could be matched in 7/9 cases. Both releases issued a pair in 2/9 windows and both pairs matched. Confirmation retained one. The separate review-only `closing_pair` diagnostic, added after looking at these misses, proposed three pairs on the nine marked frames and matched one. It abstained on five previous rear examples. This field has no safety role.

The [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) regression replays the [same 59 files](real/v13/manifest.csv) as 0.14. A localized warning must fall in the labeled region strictly before impact with lead at most 1.5 s. Side-impact localization remained 23/32 and joint pair-plus-point matches remained 11/24. The supplementary rear cases remained 4/9 localized and 3/7 joint. The rear clips may share sources with earlier data. The new scoring does not establish improved rear-impact attribution.

## CPU timing

Apple M5 Pro, 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0 and Rust 1.101.0. Each timed replay uses one OpenCV thread, four detector threads, every frame through event end + 0.5 s, and the temporal mode including closing-pair diagnostics. Source counts are 25 at 320×180, three at 1920×1080 and 23 at 3840×2160. Inputs wider than 1280 are resized to 1280. Timing includes decode, resize, inference and guard reports. It excludes initialization, rendering, encoding, JSONL writing and notifications.

| Temporal mode | Frames | Elapsed ns | Pooled FPS | Clips above 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| [Serial](real/v15/speed.csv) | 11558 | 192866260414 | 59.92753722289217 | 15/51 | 4700 |
| [Parallel](real/v15/fast.csv) | 11558 | 176876760211 | 65.34493274420122 | 22/51 | 5182 |

`--fast` prefetches one frame and overlaps depth estimation with detection. Both replays used the same resize limit. Per-file frame and collision counts matched. An additional 86-frame CLI comparison produced identical JSONL. Pooled throughput improved while more individual steps missed the 60 Hz budget. These file replays do not measure live camera latency.

The separate 200-frame review demo with MP4 output ran at 32.58350320666702 FPS during concurrent tests.

The 128-center Rust metric workload went from 6401.491291411247 to 5097.8613503041815 median FPS across three runs of 600 steps each. A repeat measured 6716.36162332759 median FPS. The core algorithms are unchanged. The tracker benchmark excludes video and neural inference.

## Reproduce

The offline audit checks paired inputs, counts, time intervals, ID matches, duplicated records and timing arithmetic. CI runs this audit from the committed CSV files. The video replays ran locally.

```sh
python -m benchmarks.real.temporal_report
```

For new measurements install the [quickstart dependencies](../README.md) and obtain the linked datasets under their original terms. Use the [0.14 layout](RESULTS-0.14.0.md) for the development and ACCIDENT replays. Put the HWID12 clips in data/rear. For camera numbers 1 through 4 copy each RoundaboutHD imagesc00N/video.mp4 and SCT/SCT_GT.txt to data/hd/cN.mp4 and data/hd/gtN.txt. Put the UA-DETRAC test sequence directories in data/ua/test and point data/ua/later to the same directories for the second interval. The replay reads only the frame ranges described above. No raw crash videos are distributed.

```sh
mkdir -p runs
for version in v14 v15
do
  python -m benchmarks.real.temporal_eval hd data/hd runs/hd_$version.csv --version "$version"
  python -m benchmarks.real.temporal_eval ua data/ua/test runs/ua_$version.csv --version "$version"
  python -m benchmarks.real.temporal_eval rear data/rear runs/rear_$version.csv --version "$version"
  python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_$version.csv --version "$version"
  python -m benchmarks.real.temporal_eval openings data/round runs/openings_$version.csv --version "$version"
done
python -m benchmarks.real.temporal_eval normal data/normal runs/normal_v15.csv --version v15
python -m benchmarks.real.confirmation_eval data/ua runs/confirmation.csv
python -m benchmarks.real.closing_eval data/rear runs/closing.csv
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v15
python -m benchmarks.real.recovery_eval holdout data/round runs/speed.csv --temporal --timing
python -m benchmarks.real.recovery_eval holdout data/round runs/fast.csv --temporal --timing --fast
python -m benchmarks.social runs
```

The two-thread accuracy replays preceded the addition of the review-only field. The timed run checks per-file frame and collision counts with that field enabled. The independent camera and rear clips do not supply a fresh labeled roundabout recall test.
