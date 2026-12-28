# OpenSight 0.4.0 · CPU radar evaluation

[Earlier image rules](RESULTS-0.3.md) · [Real crash outcomes](real/v04_crashes.csv) · [Path diagnostics](real/v04_paths.csv) · [Guard behavior](../docs/guard.md)

## Outcome

| Target | Observed | Interpretation |
|---|---:|---|
| Over 60 processed FPS | 90.98 highway, 88.51 queue | Passed on this CPU. Frame deadlines can be missed. |
| At least 95% two-second path coverage | 351/353 (99.43%) | Passed on eligible projected paths. Mean final radius 64.16 m. |
| Over 70% timely, localized crash recall | 7/48 (14.58%) | Failed. The previous screen-space method hit 20/48. |
| Under 5% false alarms | 53/1,720 queue frames with warnings (3.08%) | Unverified. A warning-frame fraction is not a false alarm rate. |

## Throughput

Apple M5 Pro, macOS arm64, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0 CPU provider, four inference threads and two OpenCV threads. No GPU or cached detections. YOLOv8s-WorldV2 runs at 384×224 every five frames. Depth Anything V2 Metric Outdoor Small runs at 392×224 approximately once per second, with faster retry on failed fits. Both graphs run synchronously. The stream includes optical flow, both trackers, guard rules, rendering and H.264 flush. It excludes model initialization, downloads and GIF postprocessing. Percentiles stop at the encoder write.

| Input | Stream FPS per run | Median p50 / p95 ms | Median FPS with GIF |
|---|---|---:|---:|
| MVI_40191, 200 frames | 88.01, 90.98, 91.27 | 7.51 / 15.56 | 64.59 |
| MVI_40871, 200 frames | 88.51, 88.48, 90.16 | 7.83 / 15.72 | 61.58 |
| MVI_40871, 1,720 frames | 91.58 | 7.85 / 15.98 | omitted |

The long run had 344 detector keyframes, 19 peak IDs, 73 frames over 16.67 ms and a maximum of 106.96 ms. The short queue had no metric collision warnings. The highway preview had 12 warning frames. The GIF does not demonstrate a confirmed crash. The sparse vision stage alone measured 278.55 and 293.74 FPS on the short clips. Those numbers exclude depth, tracking and rendering.

## Geometry and coverage

We evaluated the depth graph on every hundredth lexically sorted validation image of the [KITTI depth selection](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction), starting at zero. The ten corresponding 16-bit maps were divided by 256. Over 813,013 valid reference pixels at 1–75 m, MAE was **5.346 m** and mean absolute relative error was **0.3593**. Eight frames passed the ground fit. The input is resized to a fixed aspect ratio. This ten-image diagnostic measures depth, not overall 3D reconstruction error.

The fit masks detections and regresses inverse depth on normalized camera rays. A robust relative-error fit covers a broad image region. If it fails, a lower-region absolute inverse-depth fit is attempted. Implausible height, roll, spatial extent or residual support suppresses the projection. A fixed 70° field of view is assumed. Static cameras retain the initial accepted plane until it fails a consistency check. A projected footpoint is the visible box bottom midpoint. Clipped feet and rays beyond the accepted range are rejected.

We used 174 separate calibration identities from UA-DETRAC, 121 from MVI_40191 frames 201–1450, 52 from MVI_40201, zero from MVI_40211 and one from MVI_40212. Earlier IDs are excluded from later intervals. Each eligible vehicle contributes its first cutoff after 25 continuous observations with a one-to-one match at IoU ≥0.5 and 50 future annotations whose footpoints project through the issuing plane. Detections and sparse flow run directly on the original JPEGs. Missed or unprojectable objects are excluded. The coverage criterion requires every sampled error in the next two seconds to fit.

| Evaluation | Covered | ADE | FDE | Mean final radius |
|---|---:|---:|---:|---:|
| MVI_40191, 1601–2495 | 106/106 | 3.39 | 8.15 | 58.44 |
| MVI_40192, 1–2195 | 192/193 | 4.63 | 12.34 | 63.67 |
| MVI_40204, 1–1225 | 52/53 | 6.53 | 14.23 | 77.38 |
| MVI_40213, 1–1790 | 1/1 | 3.23 | 6.59 | 65.29 |
| Total | 351/353 | 4.54 | 11.35 | 64.16 |

All distances are estimated metres from a shared projection of the forecasts and annotated 2D boxes. Common scale error can cancel. The tubes are often too broad to separate lanes. A high coverage fraction here does not validate metric accuracy or narrow uncertainty. ACI uses delayed tracker outcomes as proxies. Non-stationary traffic, two-wheelers and new camera sites have no guaranteed coverage. See the [motion equations and assumptions](../docs/core.md).

## CCTV crash replay

Same 48 real [ACCIDENT](https://accidentbench.github.io/) test clips as v0.3.0, selected by [pinned metadata](real/accident_data.py) from [Kaggle](https://www.kaggle.com/datasets/picekl/accident). The cohort has been reused, including during development, and is not an untouched external test. We processed from frame zero, excluding the impact frame, and checked each labeled frame timestamp within 50 ms. A clip counts once if an alert occurred in the preceding 1.5 seconds and its estimated contact midpoint was inside the impact box. Projected body contact uses a height offset. Pair identity is unverified. The early control window spans 4.5–3 s before impact. Invalid ground leaves the clip in the denominator.

| Type | Clips | Early metric | Timely metric | Timely and localized | Localized 2D advisory |
|---|---:|---:|---:|---:|---:|
| Head-on | 12 | 1 | 2 | 2 | 3 |
| Rear-end | 12 | 1 | 4 | 2 | 4 |
| Sideswipe | 12 | 1 | 1 | 1 | 5 |
| T-bone | 12 | 1 | 3 | 2 | 2 |
| Total | 48 | 4 | 10 | 7 | 14 |

The seven localized metric hits had a median earliest lead of 1.067 s. Ground estimates were available for 7,828 of 10,236 pre-impact frames. The separate image advisory had 14 early control hits. The two channels overlap. They are not additive. Real-world lead-time, actuator latency and crash probability have not been validated.

The [initial version](real/initial_metric_crashes.csv) also hit 7/48. It issued collision warnings in [247 queue frames](real/initial_metric_queue.json). After observing stationary-depth jitter we required box motion and added the second plane fit. The [same queue](https://github.com/nhanlt2007/opensight/blob/v0.4.0/benchmarks/real/metric_queue.json) then triggered in 53 frames. This is an in-development comparison. The [separate MVI_40991 recording](https://github.com/nhanlt2007/opensight/blob/v0.4.0/benchmarks/real/metric_independent.json) had 24 warnings in 1,820 frames with 1,595 ground-valid frames. Neither clip has independent negative-event labels. The 2D advisory remained frequent and is excluded from acoustic alerts.

## Reproduce

Prepare the models as in the [quickstart](../README.md). Extract the pinned [UA-DETRAC training set](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) with numbered JPEGs and annotations under data/ua. Use all ordered images of folders 44 and 48 encoded with OpenCV mp4v at 960×540 and 25 Hz for the two controls. The ACCIDENT download includes real crash footage. Keep it out of Git.

```sh
python -m benchmarks.real.depth data/depth_selection/val_selection_cropped
python -m benchmarks.real.metric_paths data/ua python/opensight/metric_bank.json --calibrate
python -m benchmarks.real.metric_paths data/ua paths.csv
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.guard_eval data/accident crashes.csv
python -m benchmarks.real.guard_eval data/queue.mp4 queue.json --queue
python -m benchmarks.real.guard_eval data/independent.mp4 independent.json --queue
python examples/demo_video.py --backend metric --input data/queue.mp4 --no-gif --output full.mp4
```
