# OpenSight · v0.27.0

![Real highway video with radar, estimated ground velocities and two-second forecasts](assets/demo_preview.gif)

**One camera, two seconds of predicted motion.** OpenSight detects vehicles from text prompts, tracks them with optical flow and forecasts their paths on a fitted road plane. The right panel shows estimated distances, velocity vectors and uncertainty contours.

The GIF uses **review** on ordinary UA-DETRAC highway traffic. A red candidate is a model warning. There is no labeled crash in this example.

[![CI](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/code-MIT-16816c)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-306998)](pyproject.toml)

[Tiếng Việt](docs/vi.md) · [Benchmarks and failures](benchmarks/RESULTS.md) · [Guard](docs/guard.md) · [Rust API](docs/core.md) · [Security](SECURITY.md)

## What changed in 0.27.0

**Two more early warnings on 51 roundabout clips.** Both gains were in traffic conflicts. Early warnings on the vehicle-contact subset stayed at 9/17. The separate `--repeat-pair` option waits for prior evidence of both IDs and can suppress true alerts. The default guard and `--screen` remain available.

| Measure | 0.26.1 Screen | 0.27 Balance | Balance + repeat |
|---|---:|---:|---:|
| Early notifications on roundabout development clips | 17/51 | 19/51 | 9/51 |
| At least one second of lead | 10/51 | 11/51 | 2/51 |
| Highest-ranked early pair matches both marks | 4/19 | 4/19 | 2/19 |
| Normal Carmel windows with a collision alarm, final sample | 7/90 | 6/90 | 3/90 |
| Diagnostic score | 4.14/10 | 4.40/10 | 3.91/10 |

The 51 clips informed development and include near misses. The final 90 control windows cover new times at three familiar cameras. The extra check flagged 3/90 and warned early on 9/51. No tested setting demonstrated both requested targets together. Rangeline / 116th still had 2/30 false alarms with the extra check. The silent approach list reached 31/51. Only `alerts` counts as notification recall.

The 0.27 CPU replay processed 11,558 frames at **91.45 pooled FPS** on Apple M5 Pro. 25/51 files exceeded 60 FPS individually. Partial-occlusion matching improved stable overlap pairs by four frame-level matches. Full exit identity remained at 16/27 episodes. This is experimental software for reviewing footage.

```sh
opensight guard --source traffic.mp4 --balance --fast --jsonl runs/balance.jsonl
opensight guard --source traffic.mp4 --balance --repeat-pair --fast --jsonl runs/repeated.jsonl
```

[How confirmation works](docs/guard.md#balance-on-fixed-cameras) · [Results and scoring](benchmarks/RESULTS.md) · [Previous release](benchmarks/RESULTS-0.26.1.md)

## Run the radar

Use a fresh Python 3.12 or 3.13 virtual environment with stable Rust and a native linker. One-time preparation downloads and verifies the upstream checkpoints, then exports two CPU graphs.

```sh
git clone --branch v0.27.0 https://github.com/nhanlt2007/opensight.git
cd opensight
python -m venv .venv
source .venv/bin/activate
python -m pip install "maturin>=1.10,<2"
python -m pip install -e ".[realtime,vision,test,evaluation]" --no-build-isolation
python -m opensight.bev_3d
python -m opensight.realtime --world
python examples/demo_video.py --backend metric --no-gif --output guarded.mp4
python examples/demo_video.py --backend metric --policy review
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. No input file is needed. The demo fetches and caches 200 real highway frames (960×540, eight seconds). The first command writes `guarded.mp4`. The second regenerates `output_demo.mp4` and `assets/demo_preview.gif`. The source plays at 25 Hz. The GIF uses 180 frames over six seconds. The HUD measures recent output throughput. The right panel is a tilted projection of a fitted flat road. The cuboids are schematic. Arrows show filtered motion, red circles show forecast conflict zones and thin contours show the selected track's 0.5, 1 and 2 second radii. Wide contours can extend beyond the visible grid. Bright centerline strokes have a fixed display width.

## Observe a camera or recording

```sh
opensight guard --source traffic.mp4 --jsonl runs/traffic.jsonl --record runs/hud.mp4
opensight guard --source traffic.mp4 --advance --fast --jsonl runs/advance.jsonl
opensight guard --source traffic.mp4 --temporal --fast --jsonl runs/temporal.jsonl
opensight guard --source traffic.mp4 --temporal --confirm-pair --jsonl runs/confirmed.jsonl
opensight guard --source traffic.mp4 --recovery --jsonl runs/recovery.jsonl
opensight guard --source traffic.mp4 --context --jsonl runs/experimental.jsonl
opensight guard --source dashcam.mp4 --dashcam --show --bell
opensight guard --source 0 --show
opensight guard --source env:CAMERA_URL --webhook-env ALERT_URL --jsonl runs/live.jsonl
```

For offline inspection, `opensight guard --source traffic.mp4 --policy review --jsonl candidates.jsonl` records high-sensitivity estimates. The default `guarded` policy misses many impacts. See [training and limitations](docs/conflict.md).

Use a private environment variable for RTSP credentials. The optional webhook posts alert metadata only. The terminal bell depends on local settings. Use `--direction 0 1` only when the allowed traffic direction is forward. [Guard thresholds and limitations](docs/guard.md) cover camera-relative motion, cut-ins, wrong-way travel, projected contact and unexpected objects.

## Change the vocabulary

The default model uses 12 prompts including motorcycle, pedestrian, deer, fallen cargo and tire on road. The model computes detections with those text features in the network. Lucas–Kanade propagates boxes for four more frames. To replace the vocabulary, re-export the graph. This overrides the cached default and disables the bundled calibration until the original prompts are restored. Custom categories can trigger the obstacle rule.

```sh
python -m opensight.realtime --world --prompt car --prompt motorcycle --prompt "fallen cargo" --prompt dog
python examples/demo_video.py --backend metric --input street.mp4 --output local.mp4 --no-gif
python -m opensight.realtime --world
```

Open vocabulary does not imply reliable detection of arbitrary hazards. The model still needs suitable prompts. Erratic behavior is a motion problem and has no dedicated classifier here. [Depth Anything V2 Metric Outdoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf), [YOLO-World](https://docs.ultralytics.com/models/yolo-world/) and [CLIP](https://huggingface.co/timm/vit_base_patch32_clip_224.openai) have separate terms. Review [Ultralytics licensing](https://www.ultralytics.com/license). Upstream weights stay under `OPENSIGHT_CACHE`. The small motion network trained for OpenSight ships in the package.

## Earlier image and road-plane modes

```sh
python -m opensight.realtime
python examples/demo_video.py --backend realtime --output highway.mp4 --gif highway.gif
```

The earlier YOLO11n mode uses six COCO road labels with optional asynchronous MobileCLIP. The following text rules and camera-file options apply to the earlier modes. [Historical measurements](benchmarks/RESULTS-0.3.md) use a different detector and forecast model.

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

MobileCLIP crop matching runs asynchronously with at most one four-crop batch in flight. Unmatched or expired labels fall back to the detector. Earlier benchmark tables cover text-enabled runs. No per-frame language throughput is implied.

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

## Limitations

* Heavy occlusion, small distant objects, glare, darkness, rain, fog and snow can interrupt tracks or produce false motion. Severe-weather performance has no separate validation here.
* A flat road, a centered principal point and a 70° horizontal field of view are assumptions. A steep angle, camera shake, zoom, curves and overpasses can invalidate estimated metres and TTC.
* The motion network was trained on fixed CCTV. A missing plane can still yield an image-only warning. There is no ego-motion compensation or guaranteed 95% coverage on a new camera.

## Roadmap

1. Recover missed early pair alerts while controlling false alarms per camera. Validate both recall and false alarms at previously unseen sites.
2. Have independent annotators track both participants over time and label braking onset and occlusion.
3. Validate range against surveyed camera geometry and measure tail latency on additional CPUs.

## Build and contribute

```sh
cargo test --locked
python -m pytest -v
python -m benchmarks.real.context_report
python -m benchmarks.real.rear_report
python -m benchmarks.real.pair_report
python -m benchmarks.real.visibility_report
python -m benchmarks.real.encounter_report
python -m benchmarks.real.occlusion_report
python -m benchmarks.real.attribution_report
python -m benchmarks.real.junction_report
python -m benchmarks.real.recovery_report
python -m benchmarks.real.temporal_report
python -m benchmarks.real.selective_report
python -m benchmarks.real.junction_audit
python -m benchmarks.real.anticipation_report
python -m benchmarks.real.converge_report
python -m benchmarks.real.arc_report
python -m benchmarks.real.consensus_report
python -m benchmarks.real.sustained_report
python -m benchmarks.real.persistence_report
python -m benchmarks.real.foresight_report
python -m benchmarks.real.path_report
python -m benchmarks.real.continuity_report
python -m benchmarks.real.screen_report
python -m benchmarks.real.balance_report
python -m benchmarks.real.advance_report
cargo clippy --locked --all-targets -- -D warnings
python benchmarks/motion.py
python benchmarks/stress.py
```

Install `.[test]` for a minimal core build. The extension uses PyO3 and Rayon. The package is installed from this checkout and has no published PyPI release. [Contribution checklist](CONTRIBUTING.md).

**Credits** · Original footage and annotations by Wen et al., [UA-DETRAC](https://arxiv.org/abs/1511.04136). The preview uses MVI_40191. The queue uses MVI_40871. The calibration bank uses projected annotations from training scenes 31, 33, 35 and 36 via the [dataset mirror](https://huggingface.co/datasets/abhineet123/ua_detrac), marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include cropping the time range, resizing, re-encoding, overlays and projection. MIT applies to the project code. Model weights and third-party assets retain their respective licenses.
