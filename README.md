# OpenSight

**Self-Supervised Open-World Vision & Conformal Trajectory Engine**

[![CI](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-14836c)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-306998)](pyproject.toml)

![Simulated intersection: input on the left and projected paths with two-second contact alerts on the right](assets/preview.gif)

Track centers, forecast 2.5 seconds of motion and rank likely **image-plane** contacts.
The Rust core runs independently of the detector. Optional Python tools learn video
features without labels and localize objects from natural-language queries.

[Quickstart](#motion-quickstart) · [Video](#video-demo) · [Training](#learn-from-unlabeled-video) · [Benchmark report](benchmarks/RESULTS.md) · [Security](SECURITY.md)

## What was measured

Apple M5 Pro, CPU. The first row starts from detections. The other rows include detector inference on the same traffic clip.

| Pipeline | FPS | Input |
|---|---:|---|
| OpenSight motion core | **5,904.2** | 128 crossing centers, 75 future steps |
| YOLOv8n + OpenSight | 40.03 | Video |
| YOLOv8n + ByteTrack | 39.59 | Video |
| YOLO11n + OpenSight | 44.16 | Video |
| YOLO11n + ByteTrack | 43.67 | Video |
| OWL-ViT + OpenSight | 6.65 | Video and two text prompts |

With independent synthetic data, 1,914 of 2,000 trajectories stayed inside the calibrated
tube at every sampled time (**95.70%**). The first warning preceded disc contact by
**2.000 s** in one controlled head-on simulation. The traffic test measures throughput.
It has no ground-truth collision labels. See [protocol and limitations](benchmarks/RESULTS.md).

## Motion quickstart

Install Python 3.10+ and stable Rust. Run these commands in a fresh virtual environment.

```sh
git clone https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install -e ".[test]"
python -m pytest -q
python benchmarks/motion.py
```

```python
from opensight import ConformalTracker

tracker = ConformalTracker(dt=1/30, steps=75, radius=5, gate=30)
for i in range(60):
    frame = tracker.update([(i, 100), (220 - i, 100)])
print(frame.tracks, frame.risks)
```

Pass one list of center points per frame. Use an empty list for a missed frame.
Use the same units for coordinates, association gate and per-object disc radius.
Time is in seconds. Every call predicts the current state and forecasts 1 to H steps ahead.

* `tracks` contains (id, x, y, vx, vy, ax, ay, missed_frames). Two independent constant-acceleration Kalman axes share covariance. Unit observation variance and fixed jerk noise are starting assumptions. Greedy gated assignment may swap identities during occlusion.
* `tubes[i]` contains (x, y, uncertainty_radius) for each future step of track i. The radius is None before calibration.
* `risks` contains (id_a, id_b, TTC, urgency) for nominal swept-disc contacts in the forecast horizon. Missing pairs have no predicted contact. Urgency is 1/(1 + TTC/horizon), a ranking score. TTC uses linear interpolation between predicted samples. Uncertainty does not change the physical disc radius.
* Nonfinite coordinates and magnitudes above 1e9 are ignored. The active track limit is 2,048 and the horizon limit is 600 samples.

## Split conformal calibration

Freeze the model and sampling settings. Collect independent held-out sequences from the target domain. For each one, forecast at a fixed cutoff without accessing future frames, then compute H Euclidean center errors against the true path. Supply those rows to `tracker.calibrate(rows)`. Call `reset()` between sequences to clear tracks while preserving the quantile.

For path i, score the maximum over steps of error/(1 + t²), with t in seconds. For n calibration paths take the ceil((n+1)(1-alpha))th smallest score q. The radius at t is q(1 + t²). At alpha=0.05 at least 19 paths are required. Under exchangeability this gives marginal coverage of the entire next path at the sampled times. It does not guarantee coverage conditional on an object class, under domain shift, after identity switches, or for every actor jointly. Overlapping windows from a single drive are generally dependent.

## Verification

Run `cargo test --locked`, `cargo clippy --all-targets -- -D warnings` and `python -m pytest`.
## Video demo

```sh
python -m pip install -e ".[video]"
python examples/demo_video.py --output intersection.mp4
python examples/demo_video.py --input traffic.mp4 --output motion.mp4
```

The default input is the generated intersection above. For local video, the basic
detector uses background subtraction and assumes a fixed camera. Videos are silent
and resized to 640×360 per panel. Use 16:9 footage. Red marks projected disc overlap
within two seconds after a half-second warm-up. Uncalibrated shading shows the swept
physical disc. To draw conformal tubes, pass `--calibration errors.npy` with a numeric
N×H array of held-out Euclidean errors in resized pixels, H = round(2.5 × source FPS).
Use matching detector settings, time step, site and forecast cutoffs.

### Search by text

```sh
python -m pip install -e ".[video,vision]"
python examples/demo_video.py --input traffic.mp4 --query "a white truck" --query "a car" --threshold 0.2 --min-width 24 --limit 150 --output queries.mp4
```

```python
from PIL import Image
from opensight.vision import OpenVocabulary

detector = OpenVocabulary(device="cpu")
detections = detector.locate(Image.open("street.jpg"), ["a fallen bicycle", "a van"])
print([(d.label, d.score, d.center) for d in detections])
```

The first invocation fetches a pinned [OWL-ViT checkpoint](https://huggingface.co/google/owlvit-base-patch32).
Use short descriptive queries. Scores are detector outputs. A prompt can miss an object, and a box alone cannot establish that a situation is hazardous.

## Learn from unlabeled video

```sh
python -m pip install -e ".[train]"
python train/train_ssl.py --smoke --out runs/smoke.pt
python train/train_ssl.py drive1.mp4 drive2.mp4 --steps 2000 --batch 16 --gap 3 --out runs/encoder.pt
```

A compact four-block ViT uses 16×16 patches, width 192 and 96×96 RGB input.
The student sees two context frames. A temporal predictor uses their feature
difference to predict patch embeddings of the third frame from an EMA teacher.
The loss combines cosine distance and a variance penalty. Each triplet stays
within a single file. The encoder is an independent research output. The
open-vocabulary detector uses its own pretrained weights.

For Colab, select a GPU runtime, clone this repository and run the training script
with local video files. Only PyTorch, OpenCV and NumPy are needed for that script.
CUDA enables mixed precision automatically. Start with the smoke test and use
2000 steps, batch 16. The T4 time target has not been verified. A CPU run on one
538-frame clip resized to 192×108 took 132.8 s for those 2000 steps. This tests
training throughput on a repeated short clip. It does not establish generalization.

```python
import torch
from train.train_ssl import TinyViT

model = TinyViT().eval()
checkpoint = torch.load("runs/encoder.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["encoder"])
# Input is RGB, float32, [batch, 3, 96, 96], scaled to [-1, 1].
```

## Reproduce the comparison

```sh
python benchmarks/run_benchmarks.py --out synthetic.md
python benchmarks/stress.py
python -m pip install -e ".[test,video,vision,compare]"
mkdir -p data
curl -fL https://media.roboflow.com/supervision/video-examples/vehicles.mp4 -o data/vehicles.mp4
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt -o data/yolov8n.pt
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o data/yolo11n.pt
python benchmarks/run_benchmarks.py --video data/vehicles.mp4 --models data
```

The script checks file hashes before loading. The recorded comparison used Python
3.13.14, torch 2.16.0, torchvision 0.29.2, ultralytics 8.4.264, transformers 5.27.1,
NumPy 2.5.5 and OpenCV 5.1.0. See [Roboflow sample assets](https://supervision.roboflow.com/latest/assets/).
External models, video and optional packages retain their own licenses. They are
not distributed in this repository.

## Project status

Source installation only. This project has not published a PyPI release.
OpenSight is research software. Do not use it for driving or safety decisions.
See [security notes](SECURITY.md) and the [MIT license](LICENSE).
