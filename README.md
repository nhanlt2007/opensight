# OpenSight

![Real UA-DETRAC highway footage with MobileCLIP labels and a two-second road-plane forecast](assets/demo_preview.gif)

**Track traffic from video and inspect how far each forecast could miss.** A Rust motion engine, text-guided image matching and self-supervised video training, with a reproducible camera-specific experiment.

[![CI](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/code-MIT-16816c)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-306998)](pyproject.toml)

[Tiếng Việt](docs/vi.md) · [Measurements](benchmarks/RESULTS.md) · [Calibration](docs/calibration.md) · [Rust API](docs/core.md) · [Security](SECURITY.md)

## Run the clip

Use Python 3.12 or 3.13 in a fresh virtual environment with stable Rust and a native linker.

```sh
git clone https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install -e ".[video,vision,train,test,evaluation]"
python examples/demo_video.py
python -m pytest -v
```

First use downloads a verified 14 MB slice of the [UA-DETRAC archive](https://huggingface.co/datasets/abhineet123/ua_detrac), torchvision weights and [MobileCLIP-S1](https://huggingface.co/apple/MobileCLIP-S1-OpenCLIP). Allow about 0.5 GB for model and sample files plus the Python environment. A local MP4 bypasses the sample download. The CLI writes a silent eight-second `output_demo.mp4` and a six-second `assets/demo_preview.gif` for the example. Change both output paths for your own recordings.

| View | What it means |
|---|---|
| Left | Direct camera frames with detected boxes, labels and Rust track IDs. |
| Right | Box bottom midpoints projected onto an approximate road plane. Dots mark half-second intervals. Shading is the union of the predicted discs with the calibrated error radius added. |
| Blue | A track needs 25 consecutive observations before the demo displays a forecast. |
| Amber | Two mature tracks have overlapping uncertainty discs at a common step within 1.5 s. |
| Flashing red | The same pair also has a nominal swept-disc TTC below 1.5 s. This is a geometric warning with no calibrated probability. |

The example contains no triggered red alerts. The renderer never inserts a crash event. **Research use only.** The sample targets 95% marginal path coverage. On 105 held-out vehicle paths, 97 were completely covered (**92.38%**). This misses the target. The output plays at 25 Hz. Full CPU processing is slower than playback. See [measured speed, identity changes and failure cases](benchmarks/RESULTS.md).

## Use your own video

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

**An unknown camera needs its own geometry and error measurements.** Without a camera file the map uses image coordinates. Without a compatible calibration profile the CLI collects past track errors. Short videos may finish with no tubes or alerts. The online fallback uses detector tracks as proxies and carries no ground-truth coverage claim. [Fit a profile for a fixed camera](docs/calibration.md).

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

**Credits** · Original footage and annotations by Wen et al., [UA-DETRAC](https://arxiv.org/abs/1511.04136). The preview and calibration residuals are derived from MVI_40191 via the [dataset mirror](https://huggingface.co/datasets/abhineet123/ua_detrac), marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include cropping the time range, resizing, re-encoding, overlays and projection. MIT applies to the project code. Model weights and third-party assets retain their respective licenses.
