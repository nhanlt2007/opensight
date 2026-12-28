# Historical OpenSight 0.2 results

Apple M5 Pro, arm64 macOS, Python 3.13.14, Rust 1.101.0. The test environment used PyTorch 2.16.0, torchvision 0.29.2, OpenCLIP 4.3.0 and OpenCV 5.1.0. Single-machine results have no portability guarantee.

| Workload | Measured result |
|---|---:|
| Rust update from 128 shuffled crossing centers, 75 steps | 5,162.1 FPS · 0.1937 ms mean · 0.2132 ms p95 |
| All 10,000 regular-grid updates, 512 tracks, periodic dropouts | 4.25 s · 18.5 MiB peak process RSS |
| MobileNetV3, MobileCLIP, tracking, map, MP4 and GIF, 200 frames | 3.84 processed FPS |
| Display cadence | 25 Hz |
| Camera-specific whole-path coverage | **97 / 105 · 92.38%** |
| Mean displacement error across steps | 27.06 projected units |
| Mean final displacement error at 2 seconds | 45.33 projected units |
| Final conformal radius at 2 seconds | 166.45 projected units |

Motion timing excludes reading Python output columns, detection and drawing. The complete video measurement excludes model load and download. It includes a label refresh on acquisition and every 12 frames. It is an offline CPU demo. [YOLO, ByteTrack, OWL-ViT and synthetic controls](BASELINES.md) use different workloads. Do not interpret small timing differences as statistically established improvements.

## Calibration experiment

* **Data.** [UA-DETRAC mirror](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf), training set, MVI_40191. Frames 1–200 are the preview, 201–1450 calibration and 1601–2495 evaluation. Exclude preview IDs from calibration and both preview and calibration IDs from evaluation. These are disjoint time ranges from one camera. Temporal dependence remains.
* **Procedure.** Faster R-CNN MobileNetV3 FPN, proposal threshold 0.35, NMS 0.45, 25 consecutive observations, motion association, one cutoff per matched annotated identity with 50 future labels. Hungarian matching to vehicle boxes at IoU ≥ 0.5. Use the projected bottom midpoint. Approximate geometry uses a nominal decimetre scale. These are not surveyed distances. Evaluation uses the original JPEGs. The demo transcodes the preview frames to MP4.
* **Result.** 114 calibration paths, rank 110 at alpha 0.05, q = 33.29063. Each evaluation path must fit at all 50 samples. Observed coverage was below the nominal 95% target. Conditional selection excludes detection failures and incomplete tracks. Wide tubes make overlap common. Calibration applies to individual paths, never jointly to all vehicles or to crash probability.
* **Warning checks.** The default 200-frame clip produced 176 frames with tubes and zero high-risk frames. A separate image-space profile fitted on frames 201–560 and replayed on the first 60 frames yielded eight high-risk frames. No crash annotations establish that any were true positives. The sample cannot support precision, recall, real-world lead-time or false-alarms-per-hour claims.

## Does the trained encoder help association?

Trained the temporal ViT for 2,000 CPU steps on a separate [traffic clip](https://media.roboflow.com/supervision/video-examples/vehicles.mp4) reduced to 192×108, batch 16, seed 42, gap 3. Elapsed training loop 162.02 seconds. All three test scenes are separate from that footage. Count ID changes between successive matched observations of the same annotated actor, including after a detection gap. This diagnostic is neither HOTA nor standard IDF1.

| First 180 frames | Matched boxes | Motion | Motion + SSL |
|---|---:|---:|---:|
| MVI_20011 | 1,473 | 42 | 40 |
| MVI_40191 | 2,101 | 109 | 101 |
| MVI_63554 | 899 | 35 | 36 |
| Total | 4,473 | 186 | 177 |

The aggregate dropped by 4.84%, with one regression. This is a small comparison against motion alone. It does not isolate training benefit versus an untrained visual encoder, nor establish a gain on new cameras. Keep the encoder optional.

## Reproduce

Install the extras in the [quickstart](../README.md). Supply the extracted UA-DETRAC training archive, retaining directories `detrac_31_MVI_40191`, `detrac_1_MVI_20011` and `detrac_57_MVI_63554` with their annotations.csv and numbered JPEGs. The script writes a local mobile.jsonl cache under each scene. Do not add the dataset or caches to Git.

```sh
python benchmarks/motion.py
python benchmarks/stress.py
python benchmarks/detrac.py data/ua --detect --profile runs-profile.json --encoder runs/temporal.pt
```

Omit the encoder for the coverage-only run. Omit `--detect` to reuse matching cached detections from the same model and settings. For the separate baselines install the compare extra, put [yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt), [yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) and the linked vehicles.mp4 in data, and run `python benchmarks/run_benchmarks.py --video data/vehicles.mp4 --models data`. The baseline runner checks known hashes.
