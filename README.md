# OpenSight

Self-supervised open-world vision & conformal trajectory engine

[![CI](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/opensight/actions/workflows/ci.yml)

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
On an Apple M5 Pro, a synthetic crossing with 128 centers and 75 prediction steps took 0.1757 ms per update (5,691 FPS, p95 0.2112 ms). 1,914 of 2,000 independent synthetic paths were covered at all steps. See `benchmarks/motion.py`. Timings exclude image processing and conversion of result columns to Python lists.

Research software. Do not use for driving, vehicle control or safety decisions. MIT license.
