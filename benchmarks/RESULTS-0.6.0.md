# OpenSight 0.6.0 · What happened to the 91 missed crashes?

[0.5.1](RESULTS-0.5.1.md) · [Clip ledgers](real/v06) · [Per-miss audit](real/v06/misses.csv) · [Model and training](../docs/context.md) · [Replay code](real/context_eval.py)

**The new verifier recovered seven previous misses but gave no net gain on 64 new crashes.** It flagged more of the new negative videos. We kept the 0.5.1 rule as the default and made the verifier experimental via `--context`. No measured policy met all three goals. This software is for research only.

## Paired evaluation

Each row uses the same decoded frames, original motion peaks and geometry for all policies. Guarded is the released default. Context adds the verifier to guarded. Review retains its permissive threshold for human inspection. The experimental weights, thresholds and media manifest were frozen before the new cohort replay. The choice to keep the old default was made after inspecting results. New cohorts are now regression sets for future work.

| Crash group | Guarded | Context | Review |
|---|---:|---:|---:|
| [112 development videos](real/v06/old.csv) | 21/112 | 28/112 | 85/112 |
| [64 new sources](real/v06/fresh.csv) | 20/64 | 20/64 | 51/64 |
| New sources, earliest correct lead ≥0.5 s | 9/64 | 11/64 | 44/64 |
| New sources, any warning earlier than the 1.5 s scoring window | 3/64 | 5/64 | 64/64 |

| Negative or control group | Guarded | Context | Review |
|---|---:|---:|---:|
| [Roundabout-TAU category A](real/v06/normal.csv), previously seen | 3/66 | 1/66 | 64/66 |
| [HWID12 elevated roadside views](real/v06/elevated.csv), new | 1/18 | 3/18 | 18/18 |
| [Eight-second pre-event controls](real/v06/control.csv), new | 3/48 | 7/48 | 48/48 |
| [Other HWID12 views](real/v06/highway.csv), mixed viewpoints | 14/62 | 23/62 | 62/62 |
| [No-incident dashcams](real/v06/external.csv), fixed-camera policy stress test | 19/33 | 27/33 | 33/33 |

The HWID12 sample as a whole yielded 15/80, 26/80 and 80/80 flagged clips. We report all 80 even though many are moving cameras. The elevated subset was identified visually from first frames **before scoring**. It is a small set with repeated scenes. Even one false alarm there exceeds 5%. Dashcams deliberately stress the fixed-camera assumption. No result here evaluates the separate `--dashcam` policy. Controls come from other crash videos and may include hazardous maneuvers. They have no independent normal label. Do not pool these denominators.

### Scoring rules

* Recall@1.5s requires a raw `imminent_collision` point inside the annotated rectangle with 0 < impact timestamp − warning timestamp ≤ 1.5 s. Each video counts once. Lead is the largest qualifying difference. A hit can be only one frame early. The metric measures location and timing, without requiring correct participant IDs. The observer never sees the impact frame, ground-truth location or label. Predicted TTC is a different quantity.
* Each negative clip is flagged if it contains any collision warning, including the final partial window. Alerts for other behaviors are excluded. The first eight seconds of each control were observed, with at least three seconds remaining before the annotated impact. All full negative files decoded to their declared frame counts.
* All 403 evaluation files were replayed, totaling 97,394 analyzed frames. No exclusions were made for missing ground estimates. On the two historical cohorts the previous decisions and event counts were checked against the [0.5.1 ledgers](real/social/after). The verifier operates on existing peaks. Removing its two score fields allows a paired replay of the unchanged default rule. An integration test checks that result against a separate default session.

### Failure breakdown

| First unmet condition in 0.5.1 | Misses | Recovered with context |
|---|---:|---:|
| Motion and history present, no paired support at qualifying peaks and no other confirmation | 40 | 4 |
| Peaks outside annotated rectangle | 18 | 0 |
| Review hit, all in-box motion scores below 1.5 | 17 | 1 |
| In-box peaks below review acceptance | 9 | 0 |
| Pair available but evidence insufficient | 6 | 1 |
| Insufficient local motion history | 1 | 1 |

These are ordered diagnostic categories derived from recorded evidence. They do not establish physical causes. The following counts overlap. Eight missed clips had no valid plane in the window, 27 never had two simultaneous live tracks, 64 had no social pair anywhere, and 84 had no pair associated with an in-box peak. In 51 cases the metadata rated image quality poor or very poor. Review localized 64 of the 91. In three clips guarded fired in time but outside the box.

| Collision type | Default misses in old set | Recovered | New guarded | New context | New review |
|---|---:|---:|---:|---:|---:|
| Rear-end | 27 | 0 | 1/16 | 0/16 | 11/16 |
| Sideswipe | 25 | 1 | 4/16 | 4/16 | 10/16 |
| T-bone | 22 | 2 | 8/16 | 9/16 | 15/16 |
| Head-on | 17 | 4 | 7/16 | 7/16 | 15/16 |

The verifier gained two new hits and lost two previously correct ones on the 64 new sources. The largest remaining gap is rear-end detection. Co-directional traffic can have little opposing flow. Local rescoring cannot fix missing locations. The next experiments should measure longitudinal closing under occlusion and recall of the candidate generator before tuning another gate.

## Media and independence

The [manifest](real/v06/manifest.csv) pins filenames and SHA-256 digests for 403 evaluation and 64 hard-negative training videos. The 194 original training clips are specified separately by [cohort selection](real/cohort.py). Raw videos are not redistributed. Check source licenses before downloading.

* [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) supplies the labeled crash cohorts. New samples used the test split, seed 6026 and at most one clip per 11-character source prefix, excluding all earlier local source prefixes. The quota was 16 per type with at least four seconds before impact. Another 48 sources with impact at or after 11 seconds supplied controls. Filename checks do not rule out reuploads or shared camera locations.
* [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) supplied all 66 normal clips and 64 separate B/D training clips. The old 112 and 66 were used in threshold development. The seven recovered misses measure development performance.
* [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) supplied 80 randomly sampled negative clips (seed 606, sorted filenames). [Accident Dataset Videos](https://www.kaggle.com/datasets/haradibots/accident-dataset-videos) supplied all 33 no-incident clips. Camera motion is a major source of false positives.

## CPU performance

Apple M5 Pro, macOS 27.3.1 arm64, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0 CPU and a release Rust build. YOLO-World uses 384×224 every fifth frame. Optical flow propagates boxes between detections. Depth uses 392×224. Motion runs at 256×144 and 512×288. Input resolutions and frame counts are in the per-clip files.

| MP4 sample | Input | Guarded median FPS | Context median FPS |
|---|---|---:|---:|
| UA-DETRAC MVI_40191, 200 frames | 960×540 | 76.4146610573206 | 73.62498552233683 |
| UA-DETRAC MVI_40871, 200 frames | 960×540 | 75.35310702371687 | 71.56439897094316 |
| HWID12 negative_samples_105, 217 frames | 1280×720 | 64.3988271860093 | 61.616549928632644 |

[All 18 measurements](real/v06/speed.csv) include decode, inference, motion, rendering and 1440×720 H.264 encoding through flush. Model loading, GIF export and JSONL logging were excluded. Three runs per sample and mode, alternating guarded and context. Each run averaged over 60 FPS. On the independent clip, the median-throughput guarded run had 34/217 frames over 16.67 ms and the context run had 78/217. These samples establish neither a frame deadline nor 60 FPS across the entire dataset. The separate 128-track 50-step Rust IMM microbenchmark reached 8677.473244746745 FPS with Python inputs. No new trajectory coverage claim is made.

## Reproduce

From a checkout, the first command validates the shipped ledgers without external dependencies. Other commands require the [model setup](../README.md#run-the-radar) and downloads of real accident footage. Use an empty destination.

```sh
python -m benchmarks.real.context_report
python -m benchmarks.real.accident_data data/accident --extended
python -m benchmarks.real.normal data/normal
python -m benchmarks.real.context_data data/independent
python -m benchmarks.real.context_audit data/accident data/misses.csv
python -m benchmarks.real.context_eval data/accident data/normal data/independent runs/v06 old normal fresh control elevated highway external
python -m benchmarks.real.context_report runs/v06
python examples/demo_video.py --backend metric --input data/independent/highway/negative_samples_105.mp4 --no-gif --output run.mp4
python examples/demo_video.py --backend metric --context --input data/independent/highway/negative_samples_105.mp4 --no-gif --output verify.mp4
python -m benchmarks.social runs/core
```

See [training and inference](../docs/context.md) for model reproduction. Timing depends on hardware, load and power settings.
