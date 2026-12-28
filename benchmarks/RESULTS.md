# Reproducible measurements

Apple M5 Pro · Darwin arm64 · Python 3.13.14 · release build

## Motion only

| Input | FPS | Mean | p95 | Active tracks |
|---|---:|---:|---:|---:|
| 128 shuffled crossing centers | 5,904.2 | 0.1694 ms | 0.1974 ms | 128–128 |

600 timed updates after 60 warm-ups. Includes Python input, association, 75 forecast
steps at 30 Hz and pairwise contact checks. Excludes detection, rendering and reading
output lists. Track counts do not measure identity switches.

| Method | Whole-path coverage | First warning before contact |
|---|---:|---:|
| OpenSight | 1914/2000 (95.70%) | 2.000 s |
| Constant-velocity Kalman | 46/2000 (2.30%) | 1.967 s |
| Constant-velocity Kalman + same split calibration | 1908/2000 (95.40%) | 1.967 s |
| ByteTrack + finite-difference velocity | no native tubes | 2.000 s |

Coverage uses 999 independent calibration paths (seed 100), 2,000 test paths
(seed 200), Gaussian acceleration and unit measurement noise, 60 observations and
75 future steps. Every sample of each path must be covered. The Kalman reference
uses pointwise Gaussian radii propagated from state covariance without future
process noise. It has no simultaneous calibration and its motion model is misspecified. The next row applies the same split calibration to those predictions. Coverage alone does not measure tube tightness.

Warning test applies one two-second threshold to a noiseless head-on encounter
with perfect observations. ByteTrack receives boxes and an added velocity-based
TTC rule. This single test does not measure real-world lead time or false alarms.

## Traffic clip on CPU

| Pipeline | FPS | Free-text queries |
|---|---:|:---:|
| yolov8n + OpenSight | 40.03 | no |
| yolov8n + ByteTrack | 39.59 | no |
| yolo11n + OpenSight | 44.16 | no |
| yolo11n + ByteTrack | 43.67 | no |
| OWL-ViT + OpenSight | 6.65 | yes |

[Roboflow vehicles.mp4](https://media.roboflow.com/supervision/video-examples/vehicles.mp4),
768×432 source frames. First 5 warm-up, next 60 timed. Detection is shared between
trackers for each YOLO model (640 input, confidence 0.10). OpenSight receives
centers and computes a 63-step forecast. ByteTrack receives boxes. OWL-ViT uses
its native processor and two prompts at threshold 0.15. Disk I/O, video decoding,
source resizing, model loading and drawing excluded.

First frame, “a white truck” alongside “a car”. Top match score 0.387, IoU 0.849 against a manually
marked truck box (190,180,246,260). This checks prompt localization on one example.
The YOLO checkpoints use fixed categories. No unseen-class recall or mAP claim.
