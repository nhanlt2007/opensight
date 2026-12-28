# OpenSight 0.3.0 · CPU video and real traffic

Apple M5 Pro, macOS arm64, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0 CPUExecutionProvider, four inference threads, two OpenCV threads. YOLO11n, 512×288 letterbox, six COCO road classes, 0.25 confidence, class-agnostic NMS at 0.5 IoU. One inference every fifth frame. Nine Lucas–Kanade points per box, forward/backward consistency, median shift and bounded scale. Rust runs on all frames.

## Throughput

| Workload | Frames | Stream FPS | p50 / p95 ms | FPS incl. GIF |
|---|---:|---:|---:|---:|
| MVI_40191, ACI, 15 peak IDs | 200 | **123.68** | 7.19 / 12.22 | 92.15 |
| MVI_40871, image TTC, 17 peak IDs | 200 | **151.71** | 5.46 / 10.44 | 102.22 |
| MVI_40191, ACI plus asynchronous MobileCLIP | 200 | 100.10 | 8.39 / 14.07 | 77.45 |
| MVI_40871, full queue, 21 peak IDs | 1,720 | 129.96 | 5.96 / 13.77 | 123.13 |

First two rows are medians of three complete runs. Stream FPS values were 123.68, 123.93, 123.68 and 151.71, 151.81, 148.05 respectively. Other rows are single runs. Stream timing covers decoding 960×540 video, detection/flow, tracking, rules, rendering, 1280×590 H.264 encoding, worker shutdown and encoder flush. Frame percentiles end at the encoder write. Each of these eight runs had one frame over 16.67 ms and zero over 40 ms. No frames were dropped. Throughput is hardware specific and deadlines can be missed.

Setup, downloads and model load are excluded. In-process setup was 0.51–0.56 s on the short cached samples and 3.63 s for the query run. That run logged 606 nonempty crop labels across frames including repeated cached labels. Its batch worker can skip refreshes when busy. The historical 3.84 FPS result used another detector, synchronous queries and a different GIF encoder. Those workloads are not directly comparable. A fresh v0.3.0 default-mode run with synchronous MobileCLIP processed 3.71 FPS through MP4 flush and 3.67 FPS including GIF generation.

The 25 Hz source is preserved in MP4. GIF playback uses 180 frames in 6,000 ms via frame rate conversion. The HUD averages up to 30 preceding processing intervals. The highway clip had 176 frames with calibrated tubes and zero alert frames. The queue preview had 58 screen-space warning frames and no tubes. There were too few completed tracks to fit a proxy profile there.

The separate synthetic Rust benchmark measured **5,051.8 updates/s** at 128 centers, 75 steps, 0.1979 ms mean and 0.2441 ms p95. The 10,000-frame 512-track stress run took 4.64 s, peak process RSS 18.3 MiB. These exclude video and rendering.

## Whole-path coverage

| Evaluation scene | Matched / GT boxes | Fixed 0.05 | Tolerance only | Tolerance + ACI | Mean final radius |
|---|---:|---:|---:|---:|---:|
| MVI_40191, 1601–2495 | 13,604 / 15,927 | 112/117 | 115/117 | 115/117 (98.29%) | 152.01 projected units |
| MVI_40192, 1–2195 | 25,963 / 28,183 | 211/227 | 219/227 | 219/227 (96.48%) | 149.71 projected units |
| MVI_40204, 1–1225 | 15,151 / 22,428 | 118/135 | 132/135 | 132/135 (97.78%) | 435.00 pixels |
| MVI_40213, 1–1790 | 5,988 / 7,702 | — | — | No eligible paths | — |
| Pooled eligible paths | | 441/479 (92.07%) | 466/479 | **466/479 (97.29%)** | Mixed units |

[One row per scored identity](real/paths.csv). Counts require all 50 projected bottom-midpoint errors to fit at a single cutoff after 25 consecutive observations, with Hungarian IoU ≥ 0.5 at cutoff and 50 uninterrupted future annotations. Excludes missed and incomplete tracks. Detector or ID errors can remove difficult cases. The old 105-path cohort differs from the new 117-path cohort. Projection is approximate. The last evaluable scene needed a very wide tube relative to the 960×540 frame. Narrower tubes would miss more often.

The highway calibration bank uses 135 IDs from MVI_40191 frames 201–1450, excluding preview IDs. The original holdout excludes both sets of IDs. We transferred the same geometry to MVI_40192. A separate 86-path image bank pooled MVI_40201 (85), MVI_40211 (0) and MVI_40212 (1). Labels are used to form banks and score predictions. No test labels drive online adaptation.

**Ablation.** The conservative initial order statistic accounts for all 25 additional covered paths here. Delayed ACI changed the highway score threshold from 29.84 up to 31.74 but added no covered paths. The image bank stayed at 87.00. There were 100, 208, 89 and 0 completed proxy updates, respectively. See [the bounded update](../docs/core.md). Tracks are dependent, distribution shift remains, and these observations provide no guarantee on new traffic or on erratic motorbikes.

## Real crash warnings

[ACCIDENT](https://accidentbench.github.io/) real CCTV only, [public dataset](https://www.kaggle.com/datasets/picekl/accident). The fixed selection takes three development and twelve test clips per type in lexical path order from the in-distribution split with at least seven seconds of pre-impact footage. We used the 12 development clips to check the relative speed threshold, then evaluated 48 distinct test sources. Metadata SHA-256 is pinned in [the selector](real/accident_data.py). No accident videos are redistributed.

| Type | Clips | Early control | Any timely warning | Timely and localized |
|---|---:|---:|---:|---:|
| Head-on | 12 | 3 | 6 | 6 |
| Rear-end | 12 | 4 | 6 | 5 |
| Sideswipe | 12 | 8 | 7 | 4 |
| T-bone | 12 | 3 | 5 | 5 |
| Total | 48 | 18 | 24 | **20 (41.67%)** |

[Per-clip outcomes](real/accident.csv). Replay starts at frame zero. A hit requires an alert in the final 1.5 s **before** impact whose predicted contact midpoint falls inside the labeled box. We verify the impact frame presentation timestamp against the annotation within 50 ms. Repeated alerts count once per clip. Median earliest qualifying lead among hits was **0.858 s**. The equal-length control window 4.5 to 3 s before impact triggered in 18 clips anywhere in the image. These are crash clips, so that count cannot estimate false alarms per hour on ordinary traffic. The annotations do not verify the pair IDs. No probability, warning precision or safety guarantee is established.

These cameras lack surveyed road geometry. The evaluated alert uses Rust IDs, recent timestamped center velocities and approaching rectangles in image space. It does not validate metric swept-disc TTC, stopping distance, loitering or wrong-way detection. The high miss count and frequent early alerts make this unsuitable for operational use.

## Reproduce v0.3.0

Follow the [CPU quickstart](../README.md), install the vision extra for queries and extract the pinned [UA-DETRAC training archive](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) with folders 31–37 and annotation CSVs under `data/ua`. The long run uses all 1,720 ordered JPEGs from folder 44 transcoded with OpenCV mp4v at 25 Hz. Respect each dataset's terms. The optional crash benchmark downloads footage of real accidents.

```sh
python -m benchmarks.real.cache data/ua road
python -m benchmarks.real.coverage data/ua runs/metrics
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.cache data/accident cctv
python -m benchmarks.real.crashes data/accident train runs/dev.csv
python -m benchmarks.real.crashes data/accident test runs/test.csv
```

Detector and flow outputs are cached for reproducible offline scoring only. Timing measurements run from videos without cached boxes. See also the [0.2 baseline](RESULTS-0.2.md).
