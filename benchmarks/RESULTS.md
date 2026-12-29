# OpenSight 0.14.0 · Roundabout recovery

[Previous report](RESULTS-0.13.0.md) · [How recovery works](../docs/recovery.md) · [Per-file evidence](real/v14)

**The 60% event target was missed.** Recovery gained 21 event-window hits and eight early warnings on 51 previously unused files. It also flagged more quiet-looking openings. Recovery is opt-in. Default guarded retains the 0.13 policy. Neither mode establishes a false-alarm rate under 5% at an unseen junction.

## Roundabout events

The [Roundabout-TAU release](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) includes collisions and near misses. The [holdout](real/v14/holdout.csv) contains all 51 remaining category C files after the 192 prior files, in shuffled order with seed 131313. Filenames and SHA-256 hashes are disjoint from the prior roundabout manifests. Camera locations can recur. The thresholds and weights were fixed before scoring. The release decision to keep recovery optional followed the comparison.

| Recordings with at least one raw collision warning | Default | With recovery |
|---|---:|---:|
| During the 1.5 s before annotated start | 2/51 | 10/51 |
| From 1.5 s before start through annotated end | 6/51 | 27/51 |
| Same broad interval, any image pair | 6/51 | 26/51 |
| Vehicle-contact descriptions, early | 1/17 | 5/17 |
| Vehicle-contact descriptions, broad | 3/17 | 10/17 |
| Traffic conflicts, broad | 3/28 | 17/28 |
| Single-vehicle or cyclist events, broad | 0/6 | 0/6 |

The early interval excludes onset. The broad interval can include the aftermath. Neither requires the right point or actors. These are event counts, not measured crash lead times. The [descriptive subgroups](real/v14/strata.csv) were coded after scoring from the dataset descriptions and are exploratory. [Default](real/v14/holdout_v13.csv) · [Recovery](real/v14/holdout_v14.csv).

## False alarms and pre-event warnings

The unit is one recording with any raw collision alert, before notification cooldown. Do not pool these groups.

| Source | Default | With recovery |
|---|---:|---:|
| Normal TAU A, complete recordings used for training | 1/66 | 2/66 |
| Prior HWID12 negatives, complete recordings | 0/99 | 0/99 |
| New TAU B/D openings | 1/34 | 5/34 |
| Eligible openings within the 51 new C files | 1/24 | 4/24 |
| New ACCIDENT single-vehicle openings | 1/10 | 1/10 |
| Prior ACCIDENT openings | 3/16 | 3/16 |

Openings mean only the first three seconds. TAU annotated onset was at least five seconds into the recording, and the ten new ACCIDENT files have impacts at six seconds or later. The openings are proxies. A collision alarm there may be unrelated to the later event. No fresh, fully labeled normal roundabout set remained. The [99 prior HWID12 recordings](real/v10/final/manifest.csv) included 71 street, 22 elevated and six low-light views. These tests do not establish performance at every angle. [HWID12 source](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset).

## Which two vehicles?

The [anchor audit](real/v14/anchors.csv) covers all 51 new C clips, nine earlier rear-end descriptions and six fixed-camera selections from a seeded sample of 32 HWID12 rear-collision clips. Moving or unsuitable views were excluded from that last group. Some are alternate edits of the same source. The audit sampled the middle of each TAU holdout interval and selected frames around apparent encounters for the rear cases. An AI assistant inspected contact sheets, using approximate centers where both participants could be identified. Blank marks are unscorable. There was no independent human review.

| Group | Marked | Both boxes available | Top pair matches, default | Top pair matches, recovery |
|---|---:|---:|---:|---:|
| New roundabout events | 19/51 | 15/19 | 1/19 | 8/19 |
| Prior roundabout rear descriptions | 5/9 | 4/5 | 1/5 | 1/5 |
| HWID12 fixed rear clips | 5/6 | 4/5 | 0/5 | 0/5 |

The first five usable holdout marks came from the first 18 files. After reviewing aggregate results, the audit was expanded to the remaining 33 without changing the model. The highest evidence pair in [mark − 0.75 s, mark + 0.35 s] is checked against boxes at the mark. Each center must fall inside the corresponding box and within 0.5 normalized distance from its center. Order is interchangeable. Missing predictions count as misses. Recovery issued a pair on 10 of 19 marked holdout cases, of which eight matched. Neither mode issued a pair in the five marked HWID12 rear windows. This retrospective check allows evidence after the mark. [Boxes and IDs before](real/v14/identity_v13.csv) · [After](real/v14/identity_v14.csv).

[ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) is a separate regression replay. It stops before the impact frame and requires a point in the labeled impact rectangle with 0 < lead ≤ 1.5 s. The [59 prior files](real/v13/manifest.csv) include 32 side impacts, nine rear impacts, two additional related side impacts and 16 openings. The rear group can share sources with earlier data. In [both modes](real/v14/side.csv) 23/32 side and 4/9 rear impacts localized. The highest-scoring pair and location matched on 11/24 marked side and 3/7 marked rear cases. Only 4/13 side cases with two marks matched across both observations.

On 3,000 frames from 24 previously evaluated [UA-DETRAC](https://arxiv.org/abs/1511.04136) scenes, both vehicles were matched on 915/2,392 overlapping-pair observations, including 858 stable observations. There were 24 ID switches. [The tracking counts](real/v14/ua.csv) are unchanged. Overlapping boxes are a proxy for occlusion.

## CPU timing

Apple M5 Pro, 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0, Rust 1.101.0. One video at a time, four detector threads, one OpenCV thread. All frames through event end + 0.5 s, with 25 sources at 320×180, three at 1920×1080 and 23 at 3840×2160. Widths above 1280 were resized to 1280. Pooled FPS is total frames divided by total seconds from the first read through guard reports, including decode and resize. It excludes startup, rendering, encoding, network and notification delivery.

| Guarded | Frames | Elapsed ns | Pooled FPS | Clips above 60 FPS | Frames over 16.67 ms |
|---|---:|---:|---:|---:|---:|
| [Default](real/v14/default_speed.csv) | 11558 | 141037645791 | 81.94975132474558 | 23/51 | 2697 |
| [Recovery](real/v14/speed.csv) | 11558 | 154407386251 | 74.85393206003542 | 23/51 | 3591 |

A separate Rust-only 128-center metric benchmark went from 6967.710711149291 to 7344.543824691027 median FPS across three trials of 600 frames. The Rust code did not change. Treat differences as run variation. The rendered 200-frame review demo measured 39.70990130153669 FPS for MP4 during concurrent evaluation. It uses a different video and includes rendering.

## Reproduce

The offline report uses the Python standard library. CI checks split membership, counts, time bounds, identity, regressions and timing arithmetic. It does not download or replay the crash datasets.

```sh
python -m benchmarks.real.recovery_report
```

For full replays, follow the [setup](../README.md) and [prior data layout](RESULTS-0.13.0.md). Add the exact files named in the new manifests under data/round, data/controls and data/rear. Keep original basenames. The media remain subject to upstream terms. Evaluation defaults to the recovery experiment, while the application requires explicit opt-in.

```sh
mkdir -p runs
python -m benchmarks.real.recovery_eval holdout data/round runs/default.csv --v13 --timing
python -m benchmarks.real.recovery_eval holdout data/round runs/recovery.csv --timing
python -m benchmarks.real.recovery_eval openings data/round runs/openings.csv
python -m benchmarks.real.recovery_eval controls data/controls runs/controls.csv
python -m benchmarks.real.recovery_eval normal data/normal runs/normal.csv
python -m benchmarks.real.recovery_eval highway data/highway runs/highway.csv
python -m benchmarks.real.identity_eval data/round data/round data/rear runs/marks-default.csv
python -m benchmarks.real.identity_eval data/round data/round data/rear runs/marks-recovery.csv --recovery
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v14
python -m benchmarks.real.overlap_eval data/ua runs/ua.csv --v14
python -m benchmarks.social runs
```

For paired opening and control replays append `--v13` and change the output path. In the recovery evaluator, omitting `--timing` uses two detector threads as in the event count runs. The timed runs also check event counts against those runs. [Training procedure](../docs/recovery.md).
