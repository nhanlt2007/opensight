# OpenSight 0.9.0 · Visibility and crash attribution

[Previous benchmark](RESULTS-0.8.0.md) · [Per-clip data](real/v09) · [Model and training](../docs/visibility.md)

**Guarded localized 9/48 crashes on the final test.** Three detections were lost and one gained compared with 0.8. The normal-clip alarm rate was 3/63 overall and 3/44 on street views. Neither the recall target nor the per-view false alarm target was achieved. This is research software.

## Final test on unseen files

The final policy was frozen before the [third sample](real/v09/check/manifest.csv) was scored. It ran on the original video frames up to but excluding impact for crashes and on entire normal files. Totals were 2701 pre-impact frames and 17066 normal frames. Crash heights ranged from 480 to 2026 pixels and normal heights from 360 to 1080. See individual files for dimensions, counts and frame rates.

| Correct location, lead in (0, 1.5] s | [0.8](real/v09/check/v08/fresh.csv) | [0.9](real/v09/check/v09/fresh.csv) | Review |
|---|---:|---:|---:|
| All crashes | 11/48 | 9/48 | 32/48 |
| Rear-end | 1/16 | 1/16 | 6/16 |
| Head-on | 0/4 | 1/4 | 4/4 |
| Sideswipe | 3/12 | 2/12 | 7/12 |
| T-bone | 7/16 | 5/16 | 15/16 |

Lead is the impact-frame presentation timestamp minus the timestamp of an earlier collision warning. Take the maximum qualifying lead per clip. A hit requires its point inside the labeled impact rectangle. The 1.5 seconds define a window. Only 5/48 had a correct 0.9 warning at least half a second ahead, down from 6/48. Four files also had alerts earlier than the window. The shortest qualifying lead was about 42 ms. Labels enter scoring after inference.

Guarded combines motion, candidate contacts, local temporal support and background checks. Review is a more permissive motion search with a geometric bonus. It recovered 23 of the 39 misses but marked every normal file. A collision alert anywhere in a normal file counts once, before notification cooldown. Other alert types are excluded.

| Normal views | Flagged by guarded | Review | Exact two-sided 95% interval for guarded |
|---|---:|---:|---:|
| [Elevated](real/v09/check/v09/elevated.csv) | 0/16 | 16/16 | 0–20.59% |
| [Low light](real/v09/check/v09/lowlight.csv) | 0/3 | 3/3 | 0–70.76% |
| [Street and remaining views](real/v09/check/v09/street.csv) | 3/44 | 44/44 | 1.43–18.66% |
| Total | 3/63 | 63/63 | 0.99–13.29% |

Three street clips (290, 738 and 957) each had an image-pair alarm. A detector can follow two vehicles accurately yet misread their projected separation. The exact binomial interval for 9/48 is 8.95–32.63%. Intervals assume independent files. Repeated camera backgrounds and related footage can violate that assumption. The groups are coarse visual categories, with moving cameras included as a stress test of the fixed-view policy. There is no validation across all camera angles.

## What failed

Of 39 misses, 15 lacked a proposed pair in the scoring window, 11 had proposals only outside the region and 13 had a localized proposal without a localized warning. The [rear-end audit](real/v09/check/v09/audit.csv) breaks the 15 rear-end misses into 5, 4 and 6 respectively. The lost localized hits were VSNqivMhWnM_00, Z3VF85Ibvc8_00 and 5ayuUyxh1aQ_00. The gain was YDret7_VHUQ_00.

For 10 of 16 rear-end crashes a single AI annotator marked [approximate vehicle centers](real/v09/check/anchors.csv) before scoring. The annotator inspected images near −0.9 s, −0.4 s and impact using the labeled contact area. Six ambiguous cases remain in recall. At the frame nearest −0.4 s, each of two separate boxes must contain its assigned center within a half-width/half-height ellipse, in either order. For joint success the highest-scoring visual pair alarm in the window must also land in the impact region.

Only **2/10** had two compatible boxes in either version. In both versions the top proposal matched both vehicles and location twice. **0/10** had a matching confirmed alarm. The single successful rear-end location in 0.9 came without a confirmed visual pair. Single-frame exploratory annotations lack independent review and cannot certify identity over a trajectory.

## Small vehicles and short gaps

[600 annotated frames](real/v09/small.csv) cover the first 200 frames of each of three additional UA-DETRAC sequences at 960×540. Hungarian assignment maximizes thresholded IoU with a 0.5 cutoff. Counts are vehicle-frame instances. The image tracker includes propagated boxes.

| Metric | 0.8 | 0.9 |
|---|---:|---:|
| Matched vehicles | 3691/5049 | 3875/5049 |
| Matched under 32 px tall | 990/2168 | 1149/2168 |
| Matched with ≥20% of box area overlapped by another truth box | 159/505 | 163/505 |
| Matched / predicted | 3691/6183 | 3875/7233 |
| ID switches / links within 12 frames | 5/3639 | 0/3816 |

Precision fell as the number of unmatched predictions rose from 2492 to 3358. Box overlap is a proxy for crowding. The annotations do not label true occlusion severity.

The [controlled gap experiment](real/v09/dropout.csv) uses the same full-frame observations for both trackers. In 20-frame blocks, select targets matched throughout the test window, keep five initial observations and omit the target's matched detection for 4, 8 or 11 frames. At 25 Hz the next observations are 0.20, 0.36 and 0.48 s after the last sighting. A recovery requires the same ID without intervening assignment to another matched vehicle. Recoveries were 160/160, 0/151 and 0/143 in 0.8 versus 160/160, 150/151 and 134/143 in 0.9. The old timeout was 0.30 s. Stable selected tracks and repeated windows make this a mechanism test only.

## Development history

| Earlier cohort | 0.8 localized | Trial localized | Trial normal alarms | Trial top pair and point |
|---|---:|---:|---:|---:|
| [First](real/v09/v09) | 12/64 | 19/64 | 13/138 | 2/16 |
| [Second](real/v09/final/v09) | 22/64 | 22/64 | 5/98 | 0/13 |

On the first sample, 0.8 flagged 16/138 normals. The initial candidate flagged 0/28 elevated, 10/100 street and 3/10 dim clips. The dim-scene check removed those three false alarms in development. On the second sample it removed one true hit and no false alarms. The second trial flagged 5/73 street, 0/18 elevated and 0/7 dim. The release check still lost one true hit to this rule and gained no normal-clip improvement from it. The `ungated` columns record alerts before this specific check.

The second trial improved compatible rear-end boxes from 3 to 6 on 13 marked cases but lost both correct pair alarms. Preserving strong consistent pairs under broad scene activity recovered one of these. The release configuration localized [19/64](real/v09/recheck/fresh.csv) and [23/64](real/v09/final/recheck/fresh.csv) in the first and second samples. These are development replays and must stay separate from the final sample.

## Sampling

* [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) real test metadata, shuffled with seeds 9090, 9091 and 9092. Minimum pre-impact durations were 3, 2 and 1.5 s respectively. Each cohort used collision-type quotas. The last cohort contains many short approaches. Exclude earlier crash prefixes (first 11 characters) and allow only one sample per prefix. No new clip enters the 720-file local scorer fit.
* [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) negative samples in sorted path order, shuffled with seed 606. Use half-open ranges [610,750), [750,850) and [850,914). Exclude 2, 2 and 1 duplicate digests respectively. Assign coarse groups from first frames before inference. The manifests contain exact hashes. The files are disjoint. Event and site independence are unverified.
* No new physical range, trajectory coverage or driving safety validation. Source videos and third-party weights are not redistributed.

## CPU measurements

Apple M5 Pro, macOS 27.3.1, Python 3.13.14, Rust 1.101.0 release, OpenCV 5.1, ONNX Runtime 1.32 CPU. [Nine runs](real/v09/speed.csv) include decoding, guarded inference, overlays and H.264 output at 1440×720 through encoder flush. Exclude model initialization, GIF conversion and JSONL. One render may overlap the following inference. Frame timings include queueing and submission to the encoder pipe.

| Input | Median FPS of three runs | p95 ms in median run | Frames over 1/60 s |
|---|---:|---:|---:|
| UA-DETRAC 40191, 960×540 | 77.71770935435865 | 31.734787502500687 | 79/200 |
| UA-DETRAC 40871, 960×540 | 72.96407987723528 | 38.317456249205854 | 84/200 |
| HWID12 negative_samples_138, 1280×720 | 74.51393267819968 | 33.806770497903926 | 65/166 |

[All 48 final crash clips](real/v09/crash-speed.csv) took 40131160586 ns for 2701 pre-impact frames, or **67.30430818744526 FPS** pooled. Only 31/48 exceeded 60 FPS. 762 frames exceeded 1/60 s and p95 was 53.377125 ms. This second run included frame decode and guarded reports, excluding session setup, rendering and file writes. Each file had to reproduce its earlier collision event count.

The separate synthetic 128-object Rust/PyO3 timing used three 600-update runs. The median legacy tracker rate changed from 4941.321681499156 to 4746.909200392955 FPS and the calibrated 50-step metric rate from 8055.659451185644 to 8164.24679298861 FPS. The Rust code did not change. These rates exclude video and neural inference.

## Reproduction

Follow the [quickstart](../README.md) including model preparation. Run the first command for the shipped ledger checks alone. For raw replay, observe dataset terms and expect real accident footage. Extract the [UA-DETRAC training archive](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) with folders 13, 15 and 24, their annotations.csv files and the first 200 ordered JPEGs under data/ua. Output folders below are separate from shipped data.

```sh
python -m benchmarks.real.visibility_report
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.context_data data/check --v09-check
python -m benchmarks.real.visibility_eval data/accident data/check runs/check/v08 fresh --check --legacy-pairs
python -m benchmarks.real.visibility_eval data/accident data/check runs/check/v09 fresh elevated street lowlight --check
python -m benchmarks.real.pair_audit data/accident data/check runs/check/v09 --check
python -m benchmarks.real.measure_crashes data/check/unseen runs/check/v09/fresh.csv > runs/crash-speed.csv
python -m benchmarks.real.small_eval data/ua runs/small.csv
python -m benchmarks.real.dropout data/ua runs/dropout.csv
python -m benchmarks.social runs/core
python -m benchmarks.real.context_data data/first --v09
python -m benchmarks.real.context_data data/second --v09-final
python examples/demo_video.py --backend metric --no-gif --output runs/highway.mp4
python examples/demo_video.py --backend metric --dense --no-gif --output runs/dense.mp4
python examples/demo_video.py --backend metric --input data/first/highway/negative_samples_138.mp4 --no-gif --output runs/720.mp4
```

For the earlier trials, use `visibility_eval` with data/first and no cohort flag, or data/second and `--final`. Use `--legacy-pairs` for 0.8 and `--retest` for the release configuration on either development sample. The original first baseline used the tagged 0.8 Python package. Other baseline runs use the compatibility flag. Checksums and ordered clip ledgers permit comparisons across machines. Model exports, runtimes and timings can differ.
