# OpenSight · v0.3.0

![A traffic queue on UA-DETRAC MVI_40871 with live CPU throughput, tracks and projected image-space conflicts](assets/demo_preview.gif)

**Track vehicles, forecast the next two seconds and inspect where forecasts fail.** Rust handles motion and conformal inference. Python runs the detector, optical flow, text queries and video renderer.

[![CI](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/code-MIT-16816c)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-306998)](pyproject.toml)

[Tiếng Việt](docs/vi.md) · [Measured results](benchmarks/RESULTS.md) · [Calibration](docs/calibration.md) · [Rust API](docs/core.md) · [Security](SECURITY.md)

| Experiment | Observed result |
|---|---|
| Highway with calibrated tubes, Apple M5 Pro CPU | **123.68 FPS** median, including MP4 encoding |
| Dense queue in the GIF, image coordinates | **151.71 FPS** median, up to 17 simultaneous IDs |
| Highway with asynchronous MobileCLIP queries | **100.10 FPS** in one run |
| Two-second coverage, selected UA-DETRAC paths | **466/479** inside the tube at every step (97.29%) |
| Real ACCIDENT CCTV clips | **20/48** warnings in the labeled region within 1.5 s before impact |

The preview shows a **screen-space conflict**. No crash or avoidance maneuver is labeled in this clip. Red indicates predicted overlap. A queue can trigger false alarms. The source is 25 Hz, the GIF is resampled to 30 FPS and the HUD measures processing speed. **Research only. Do not use these alerts for vehicle control.** See [per-clip failures](benchmarks/real/accident.csv) and [tube widths](benchmarks/RESULTS.md).

## Run on CPU

Use Python 3.12 or 3.13 in a fresh virtual environment with stable Rust and a native linker.

```sh
git clone https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install -e ".[realtime,test,evaluation]"
python -m opensight.realtime
python examples/demo_video.py --backend realtime --dense --rule "imminent collision"
python examples/demo_video.py --backend realtime --output highway.mp4 --gif highway.gif
```

The one-time export checks the upstream YOLO11n checkpoint SHA-256 before loading it and writes a 512×288 ONNX model into `OPENSIGHT_CACHE` (default `~/.cache/opensight`). You can pass `--weights /path/to/yolo11n.pt` to the exporter. Each built-in video uses a checksum-verified range of about 14 MB. The dense command regenerates `output_demo.mp4` and `assets/demo_preview.gif`. The highway command uses the bundled MVI_40191 profile.

The CPU backend runs detection on frames 0, 5, 10 and so on. It measures motion in between with sparse forward/backward Lucas–Kanade flow. Rust associates observations and predicts motion every frame. New arrivals can wait four frames for detection. Without text queries this backend uses six COCO traffic categories. The optional model and export tooling are subject to [Ultralytics licensing](https://www.ultralytics.com/license). No weights ship in this repository.

## Ask for objects and motion events

```sh
python -m pip install -e ".[video,vision,train]"
python examples/demo_video.py --backend realtime --query car --query truck --label-interval 60 --rule "two cars about to collide" --output prompts.mp4 --gif prompts.gif
python examples/demo_video.py --backend realtime --input traffic.mp4 --direction 1 0 --rule "wrong-way vehicle" --rule "loitering" --rule "imminent collision" --log events.jsonl --output street.mp4 --gif street.gif
```

The three exact rule names work offline with a prepared detector. MobileCLIP embeds other phrases and compares them to these three intents and background prompts without rule training. An unsupported phrase may be rejected or misclassified. Geometry decides **when** a rule fires.

| Intent | Trigger |
|---|---|
| `wrong-way vehicle` | Sustained track moving against the supplied allowed direction. `1 0` means rightward in normalized image coordinates. Use a single-direction view. |
| `loitering` | Center stays within 0.012 normalized units for at least three seconds. Stationary traffic also qualifies. |
| `imminent collision` | On a road plane, simultaneous tube overlap and nominal swept-disc TTC below 1.5 s. In image space, two successive forecasts of approaching rectangle contact within 1.5 s. |

Blue indicates acquisition. Teal tracks have 25 continuous observations. Amber indicates overlapping calibrated regions within 1.5 seconds. Crimson highlights the IDs that triggered a rule. Early image-space warnings work without tubes. The right panel uses the box bottom midpoint for motion and a crosshair for projected image-space contact between boxes.

MobileCLIP crop matching runs asynchronously with at most one four-crop batch in flight. Unmatched or expired labels fall back to the detector. The timing table includes a separate text-enabled run. No per-frame language throughput is implied.

## Full-frame open vocabulary mode

```sh
python examples/demo_video.py --input traffic.mp4 --query car --query motorbike --query pedestrian --query obstacle --output street.mp4 --gif street.gif --log frames.jsonl
```

A torchvision Faster R-CNN with a MobileNetV3 backbone proposes boxes every frame. OpenCLIP's timm FastViT image tower encodes crops and ranks the text prompts against alternative categories and background. Labels refresh on acquisition, reappearance and every 12 frames. Use `--label-interval 1` to reclassify every crop every frame. The CLI keeps all proposals for tracking and displays the detector label when no prompt wins. An object missed by the proposal model cannot be recovered by the crop classifier.

```python
from PIL import Image
from opensight.vision import TrafficVision

model = TrafficVision(backend="mobileclip")
matches = model.locate(Image.open("street.jpg"), ["motorbike", "car", "pedestrian", "obstacle"])
print([(d.label, d.score, d.xyxy) for d in matches])
```

The automatic backend warns and falls back to pretrained COCO labels if MobileCLIP fails to initialize. `--backend torchvision` requests that mode explicitly. The COCO model weights remain necessary. MobileCLIP scores are cosine similarities, COCO scores are detector confidences. For direct open-vocabulary localization without the COCO proposal stage, use `opensight.vision.OpenVocabulary` with the separate OWL-ViT weights.

**An unknown camera needs its own geometry and error measurements.** Without a camera file the map uses image coordinates. Without a compatible calibration profile the CLI collects past track errors. Short videos may finish without tubes. The online fallback uses detector tracks as proxies and carries no ground-truth coverage claim. [Fit a profile for a fixed camera](docs/calibration.md).

## Train from an MP4 directory

```sh
python train/train_ssl.py --smoke --out runs/check.pt
python train/train_ssl.py ./traffic --steps 2000 --batch 16 --gap 3 --out runs/temporal.pt
python examples/demo_video.py --input street.mp4 --encoder runs/temporal.pt --output features.mp4 --gif features.gif
```

Both modes decode real footage. With no paths, smoke mode uses the sample for three CPU steps. The main loader walks MP4 directories recursively and forms RGB triplets within one clip. A 4-block ViT encodes two context frames. A predictor estimates the future EMA teacher embedding with cosine loss, smooth L1 and a variance penalty. CUDA enables mixed precision. The checkpoint includes the online encoder, teacher, predictor, optimizer and gradient scaler.

The optional `--encoder` extracts patch features for each real crop. Rust uses cosine distance alongside gated motion for association. Recalibrate when changing encoders. The default demo uses motion-only association to match its bundled profile. On three short clips, enabling the trained encoder reduced aggregate ID changes from 186 to 177, with a regression on one clip.

## Build and contribute

```sh
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
python benchmarks/motion.py
python benchmarks/stress.py
```

Install `.[test]` for a minimal core build. The extension uses PyO3 and Rayon. The package is installed from this checkout and has no published PyPI release. [Contribution checklist](CONTRIBUTING.md).

**Credits** · Original footage and annotations by Wen et al., [UA-DETRAC](https://arxiv.org/abs/1511.04136). The preview uses MVI_40871. The highway profiles use MVI_40191 via the [dataset mirror](https://huggingface.co/datasets/abhineet123/ua_detrac), marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include cropping the time range, resizing, re-encoding, overlays and projection. MIT applies to the project code. Model weights and third-party assets retain their respective licenses.
