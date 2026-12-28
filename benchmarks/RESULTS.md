# OpenSight 0.8.0 · Collision locations and vehicle pairs

[Previous release](RESULTS-0.7.0.md) · [Raw clip ledgers](real/v08) · [Pair model and training](../docs/participants.md)

**Guarded localized 14/64 impacts (21.875%). All three extra hits were rear-end collisions.** It missed 50 crashes. It flagged one of 48 normal elevated views, and 24/209 normal files across all views. Throughput exceeded 60 FPS on three timed clips. Neither the 60% recall goal nor a general false alarm rate under 5% was achieved. Research only.

## Paired raw-video results

| Cohort or criterion | v0.7 guarded | v0.8 guarded | Review |
|---|---:|---:|---:|
| [Correct location in final 1.5 s](real/v08/fresh.csv) | 11/64 | 14/64 | 36/64 |
| Correct lead ≥0.5 s within that window | 7/64 | 8/64 | 30/64 |
| Any location in final 1.5 s | 13/64 | 18/64 | 64/64 |
| Any alert earlier than the window | 10/64 | 12/64 | 63/64 |
| Rear-end | 1/32 | 4/32 | 17/32 |
| Sideswipe | 2/16 | 2/16 | 7/16 |
| T-bone | 8/16 | 8/16 | 12/16 |
| [Elevated HWID12 negatives](real/v08/elevated.csv) | 1/48 | 1/48 | 48/48 |
| [Other HWID12 negatives, secondary test](real/v08/excluded.csv) | 19/161 | 23/161 | 161/161 |
| All unique HWID12 negatives | 20/209 | 24/209 | 209/209 |
| [Separate early controls without normal labels](real/v08/control.csv) | 2/16 | 3/16 | 16/16 |

A localized hit requires an imminent collision alert whose normalized point is inside the full annotated impact rectangle. Lead is the annotated impact frame's presentation timestamp minus the current frame's timestamp. Use the largest qualifying lead in (0, 1.5] seconds per clip. This **does not require 1.5 s of advance warning**. The impact frame and all later frames are withheld from inference. On normal clips any such alert anywhere at any time flags the clip. Count clips once before notification cooldown. Other warning kinds do not enter these metrics.

The [replay](real/pair_eval.py) compares the same observations, with thresholds and weights fixed before inference. Guarded preserves the v0.7 local motion and metric decisions and adds a gated visual pair. Six hits used the new route, three overlapping v0.7. Review uses the motion score threshold of 0.5 with a possible 0.5 metric bonus. Treat proposals as diagnostics. Even accepting every published pair candidate would localize only 19/64 crashes on that route alone and flag 47/48 elevated negatives.

All 128 primary files (16,774 frames) were also replayed with the Python code from tag v0.7.0 and the unchanged Rust source compiled for this release. Frame counts, guarded event counts, hits, earliest qualifying lead, early flags and review counts, hits and leads matched. The 161 additional normal clips (46900 frames) used the paired replay only. The aggregate test processed 63674 distinct frames across 289 files.

## Did the forecast identify both vehicles?

The [audit](real/v08/audit.csv) reprocessed all 32 rear-end crashes. Of 28 guarded misses, nine had no published pair proposal in the scoring window. Fourteen had proposals only outside the impact rectangle. Five had an in-box proposal without a qualifying alert there. The four hits include one from the earlier route alone.

[Reference points](real/v08/anchors.csv) are exploratory. Before inference, a single AI annotator inspected crops around labeled impact regions at about −0.9 s, −0.4 s and contact. Two approximate centers were marked at the frame nearest −0.4 s in 20 cases. Twelve ambiguous clips have empty coordinates and remain in the recall denominator. These are neither official participant tracks nor independently adjudicated labels. The annotator could see the contact region. No reference points or rectangles were passed to inference.

Select the highest-scoring pair across the window separately per route, with earliest timestamp breaking ties. Check the two IDs at the reference frame, using generation with metric IDs. In either assignment, each center must lie in its own distinct box with Euclidean offset from box center ≤0.5 after dividing offsets by width and height. Missing IDs count as a miss. Joint success also requires that same forecast to localize contact. This tests consistency at one instant. It cannot establish identity over the entire encounter.

| Rear cases with points | Pair offered | Both IDs visible at reference | Match | Match + location |
|---|---:|---:|---:|---:|
| v0.7 warnings with metric pairs | 0/20 | 0/20 | 0/20 | 0/20 |
| v0.8 top proposal, before gating | 15/20 | 11/20 | 5/20 | 5/20 |
| v0.8 image-pair warnings | 3/20 | 2/20 | 2/20 | 2/20 |

In 14/20 cases no two visible boxes fit the reference points at that instant. One further case lacked a compatible proposal and three lost confirmation. The two matched alerts were on `qCDsyJKE1MA_00` and `TthKPyywzu8_00`. The highest ranked matched warnings led by 0.2666666666666666 s and 0.40000000000000036 s respectively. Missing boxes, approximate markers and track fragmentation can all affect this check.

## Sampling and scope

* [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) test metadata shuffled with seed 8080. Exclude earlier file prefixes (first 11 characters), limit to one clip per prefix and require at least three seconds before impact. The rear-heavy sample omits head-on and single-vehicle crashes. Controls use the first six seconds of 16 different clips with labeled impact at or after nine seconds. No control enters the normal denominator.
* [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) normal paths sorted, shuffled with seed 606, then sampled at indices [400,610). One duplicate by SHA-256 was excluded. A first-frame screen before scoring selected 48 elevated views. The [manifest](real/v08/manifest.csv) retains the label `excluded` for the 161 files outside this primary cohort. We subsequently ran these as a separate stress test without changing the detector or thresholds. All 209 are reported. Some highway backgrounds repeat across files and training.
* The test is file-disjoint. Camera and event independence cannot be guaranteed. The 1/48 result alone has a two-sided exact binomial 95% interval extending to 11.07% even assuming independent clips. Labels, duration and perspective differ across sources. No independent calibration, braking, trajectory coverage or live driving claim is made. No third-party crash footage is redistributed.

## CPU throughput

Apple M5 Pro, macOS 27.3.1 arm64, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0 CPU, Rust release build. Full-frame YOLO-World at 384×224 every fifth frame, optional local crops through the same detector, Lucas–Kanade propagation, depth at 392×224 and two motion resolutions. The [timing file](real/v08/speed.csv) preserves all nine runs.

| Guarded MP4 export | Median FPS | p50 ms | p95 ms | Frames over 1/60 s |
|---|---:|---:|---:|---:|
| UA-DETRAC MVI_40191, 960×540 | 74.27053567787624 | 12.645520502701402 | 32.98601635469822 | 76/200 |
| UA-DETRAC MVI_40871, 960×540 | 76.57680251263804 | 13.022728999203537 | 31.719003556645475 | 76/200 |
| HWID12 negative_samples_135, 1280×720 | 70.38303704631421 | 13.248167000710964 | 35.8217497523583 | 66/166 |

Three runs per clip. Wall FPS includes decode, processing, overlay and H.264 flush at 1440×720. Excludes model initialization, JSONL and GIF conversion. Latencies are from the median-throughput run through submission to the encoder pipe. One render may overlap the next inference. These are three short normal videos. The average does not bound frame latency or predict throughput on every crash clip.

For 128 tracks with 50 forecast steps the Rust IMM update median was 8509.653471451438 FPS. Including the rear query it was 7588.757347055425 FPS. Three runs of 600 updates after 60 warmups. Image detection and pair attribution are outside this microbenchmark.

## Reproduce

The first command checks the shipped files with the Python standard library. For video replay, follow the [quickstart](../README.md#run-the-radar) and review dataset terms. Downloading the full set includes real crashes. Omit `--other-views` and the `excluded` group for the primary evaluation alone.

```sh
python -m benchmarks.real.pair_report
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.context_data data/v08 --v08 --other-views
python -m benchmarks.real.pair_eval data/accident data/v08 runs/v08 fresh control elevated excluded
python -m benchmarks.real.pair_audit data/accident data/v08 runs/v08
python -m benchmarks.real.pair_report runs/v08
python examples/demo_video.py --backend metric --input data/v08/highway/negative_samples_135.mp4 --no-gif --output run.mp4
python -m benchmarks.social runs/core
```
