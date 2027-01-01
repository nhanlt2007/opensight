# Motion API

```python
from opensight import ConformalTracker

tracker = ConformalTracker(dt=1 / 30, steps=75, radius=5, gate=30)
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

## Association and overlap

Use `velocity_only=True` for the constant-velocity Kalman variant used by the camera demo. The default estimates acceleration. Use `update_features(centers, features)` for one nonzero feature vector per center. The core unit-normalizes vectors and adds gate² × cosine distance to the squared residual inside the spatial gate. The latest matched feature is kept. Output `matches[i]` gives the original input index or None if a track is coasting.

`overlaps` gives (id_a, id_b, first_sample_time) when the forecast centers at the same step are within twice the sum of disc radius and conformal radius. Without calibration the list is empty. This sampled event can differ from the nominal swept-disc TTC, which checks between samples as well. A simultaneous overlap does not measure collision probability.

## Delayed adaptive calibration

Call `tracker.calibrate(rows, gamma=0.02)` for the optional bounded ACI variant. Retain the **issued** radii. Once the last forecast step is observed, call `tracker.feedback(missed)` once with a boolean indicating whether any step fell outside. The returned q applies to future frames. Plain `calibrate(rows)` disables feedback. Recalibrate to restore the initial bank and level.

Rust updates the error budget a by gamma × (target − miss), clipped to [0.01 × target, target]. A miss lowers a and can widen the next tube. Hits gradually relax it. From n sorted calibration scores, take the larger of the split rank and 1 + the 95th percentile of Binomial(n, 1−a), capped at n. This tolerance adjustment can saturate and cannot extrapolate beyond the largest observed score.

The video session observes only the first completed path per continuous Rust identity, using tracked detections as a proxy and discarding interrupted windows. Feedback is global to the camera, delayed by two seconds and subject to tracking errors. It cannot anticipate an individual sudden turn. Clipping, dependence, selection and proxy outcomes prevent a distribution-free guarantee under arbitrary shift.

## Metric IMM mode in 0.4

```python
from opensight import ConformalTracker

tracker = ConformalTracker.metric(dt=1 / 25, steps=50, radius=1.0, gate=2.7)
frame = tracker.update([(2.0, 16.0), (-1.0, 20.0)])
print(frame.modes)
```

Coordinates are lateral X and forward Z, both in estimated metres. The shared seven-dimensional state contains two positions, two velocities, two accelerations and yaw rate. The three modes use constant velocity, signed acceleration and coordinated turn. The third rotates velocity and integrates position with a trapezoidal step. Its analytic Jacobian propagates the covariance. Each filter begins with the conditional mixture of states and covariances from all three modes. Two independent scalar observations yield log likelihoods for the posterior probabilities in `frame.modes`.

The forecast blends three open-loop rollouts at current posterior weights. Nearby moving actors get bounded, exponentially decaying repulsion from neighbors projected at constant velocity. This is an interaction heuristic. It can deflect the prediction away from a real collision. Swept contact follows the resulting curved paths and includes contact between samples. For metric tracks Rust checks the full time range instead of using the constant-acceleration pruning bound.

The metric calibration uses the same base path score as the split procedure. The issued radius is multiplied by 1 + s × min(t, 1), where s is the smaller of 1 and acceleration magnitude divided by 6 plus 1.5 times absolute yaw rate. The additional term is a conservative modeling choice. The bounded delayed update compares later matched positions to the actual issued radii. It never observes future human annotations at runtime. The camera-level bank is shared by all maneuvers. Small or poorly represented groups have no conditional coverage guarantee.

## Speed-normalized path scores in 0.5

The camera session supplies one observed speed per calibration trajectory. For speed v at issue time and horizon t in seconds, Rust uses the positive scale

    g(v,t) = (0.35 + t) × (1 + min(v,60)/12)
    score = max_t error(t) / g(v,t)
    radius(t) = q × g(v,t) × (1 + 0.12 × s × min(t,1))

The constant floor allows initial position error. Speed modulates linear growth. The bounded maneuver term retains a margin for braking and turning. The same scale is used when scoring the calibration bank and issuing forecasts. Supplying invalid speeds leaves the previous calibration intact. The previous multiplier is retained when callers omit the speeds keyword. The delayed feedback, tolerance rank and track eligibility rules are unchanged.

```python
from opensight import ConformalTracker
from opensight.metric import error_bank

core = ConformalTracker.metric(dt=0.04, steps=50)
paths, speeds = error_bank(25, with_speed=True)
q = core.calibrate(paths, gamma=0.02, speeds=speeds)
```

This changes the uncertainty estimate only. Check the [paired replay](../benchmarks/RESULTS.md) before applying a bank to a different camera. An interval containing a large share of trajectories can still span several lanes.

## Metric interaction field in 0.5.1

The original IMM already nudges nearby moving forecasts apart. A second field now measures how much avoidance a pair would need. It leaves the forecast and swept-contact calculations intact so assumed avoidance cannot erase a predicted collision. Only the second field is controlled by the social switch.

```python
from opensight import ConformalTracker
from opensight.metric import error_bank
from opensight.social import SocialConfig

tracker = ConformalTracker.metric(dt=0.04, steps=50)
errors, speeds = error_bank(25, with_speed=True)
tracker.calibrate(errors, gamma=0.02, speeds=speeds)
SocialConfig(min_closing=2.0).apply(tracker)
for i in range(21):
    x = 16.0 - i * 0.32
    frame = tracker.update([(-x, 24.0), (x, 24.0)])
print(frame.social)
tracker.configure_social(enabled=False)
```

Each row in `frame.social` contains `(id_a, id_b, eta_s, risk, fx, fz, closing_mps, heading_cos, contact_s)`. ETA refers to the closest sampled approach through 1.5 s. The final field is the existing optional swept-disc entry time over the full horizon. A near miss may have no entry. Only an entry strictly between 0.03 and 1.5 seconds can supply TTC for the social warning. The original `frame.risks` rows retain four fields.

For position difference **r** and velocity difference **v** in ground coordinates, closing speed is −**r**·**v** / ‖**r**‖. A valid pair needs two currently observed tracks, a calibrated tube for each, positive radial approach and a closer future separation within the contact diameter plus margin. Both discs with uncertainty must overlap at the same forecast sample in [0.5, 1.5] s. Projection uses estimated metres. A failed fit, stale observation, missing radius or nearly coincident centers suppresses this evidence.

Let c be closing speed, h the heading cosine (zero when a heading is unreliable), g the nonnegative closest clearance in metres and u the positive contact time within 1.5 s or otherwise ETA. The implementation uses

```text
demand = c/(c+3) × (1−0.25h) × exp(−g/1.4) / (1+0.25u)
force on A = 6 × demand × r/‖r‖
force on B = −force on A
risk = 1 − exp(−2 × demand)
```

The vector is a heuristic avoidance demand. Its scale has no measured acceleration calibration. The risk score is dimensionless. It is not a crash probability. See [the Rust implementation](../src/tracker/social_force.rs) and [alert policy](guard.md).

## Rear contacts in 0.7.0

On a metric frame, call `frame.rear_conflicts({follower_id: 0.0, lead_id: 5.0})` with the observed vehicle IDs eligible for pairing. Values are estimated braking magnitudes in [0, 10] m/s². Use zero for coasting. Missing tracks are ignored. A nonmetric frame or out-of-range value raises `ValueError`.

Each tuple contains follower ID, lead ID, predicted contact time in seconds, initial clearance in metres, closing speed in m/s and predicted ground X and Z in metres. This optional pair search is quadratic in eligible vehicle count. The standard Rust update benchmark excludes this separate query. [Assumptions and confirmation rules](longitudinal.md) describe how guarded filters the candidates.
