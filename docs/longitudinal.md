# Following traffic under hard braking

OpenSight 0.7.0 adds a fixed-camera check for a vehicle catching the one ahead. It also changes how the default guarded policy evaluates a local motion peak. **The evaluation found substantial misses, particularly for rear-end impacts.** The [per-clip audit](../benchmarks/real/v07/final/audit.csv) records what the system actually saw.

## Inspect a recording

```sh
opensight guard --source traffic.mp4 --jsonl runs/traffic.jsonl
python examples/demo_video.py --backend metric --input traffic.mp4 --output runs/traffic.mp4 --no-gif
```

* `braking_observations` contains tentative `hard_braking` observations, track IDs and estimated deceleration magnitudes in m/s². These can arise from depth noise. They do not trigger the bell, webhook or collision count by themselves.
* `rear_pairs` contains the follower and leader IDs in that order, projected point, clearance, closing speed, braking estimate and time to predicted contact. A true `reacquired` means the pair survived an observation gap and passed checks on return. Detector dropout and occlusion look alike to this test.
* An `alerts` entry with `source=motion+rear` requires motion evidence near a current contact. Use its `rear_pair.point` for the projected metric location and `point` for the visual peak scored by the benchmark. A purely visual confirmation has empty IDs and no TTC. The horizon refers to verifier training.
* `--context` reproduces the earlier experimental verifier. `--no-social` restores the older threshold rule. Neither enables the new rear model. `--dashcam` has no fixed-camera verification. `review` is for manual triage.

## What Rust computes

The [longitudinal module](../src/tracker/longitudinal.rs) runs lazily on observed metric tracks. For each follower moving at 4–60 m/s, it projects relative position onto the follower's heading and its perpendicular. It selects the closest eligible lead with positive clearance, initial lateral offset up to 1.45 m and heading cosine at least 0.94 for a moving lead above 1 m/s. It assumes a 4.2 m center-to-center distance at contact for all vehicle classes. This proxy is inaccurate for motorcycles and trucks.

For nonnegative braking magnitude `b`, speed `v` and time `t`, the traveled distance is

```text
u = min(t, v/b) for b > 0, otherwise t
D(v, b, t) = v u − b u² / 2
clearance(t) = initial clearance + D(lead) − D(follower)
```

The solver splits the 1.5 s horizon at each stop and at equal longitudinal velocity. On each monotone interval it checks for closure and bisects the first contact. The predicted lateral separation must be below 1.6 m and contact strictly between 0.05 and 1.5 s. Closing speed below 2 m/s requires lead braking of at least 4 m/s². The road plane, heading and apparent acceleration can all be wrong. No lane markings are used.

## Temporal checks

The [observer](../python/opensight/longitudinal.py) keeps at most 0.46 s of real samples for each vehicle ID. A new class, a large position residual, a timestamp reversal or an expired track invalidates continuity. The session resets this state on ground-plane generation changes. A candidate needs four observations spanning at least 0.26 s, and the follower must move at least 0.18 box dimensions. Hard braking requires a speed loss of 1.8 m/s or more over at least 0.35 s, a starting speed of 5–50 m/s, consistent heading, falling intermediate speed and displacement, and 4–12 m/s² apparent deceleration sustained for 0.12 s. Forecast braking is capped at 10 m/s².

A previous pair can be retained through at most 0.2 s of missing observations. It never supplies an alert while hidden. On return, both IDs must be visible, the new TTC must agree with the elapsed forecast within 0.4 s, and clearance may increase by at most 0.2 m. This handles brief gaps under stable IDs. It cannot reconstruct a long occlusion or re-identify a vehicle under a new ID.

## Decision

The original proposal network still examines eight motion slices at two scales. Only peaks with nonnegative raw logits enter the local verifier. Mirrored crops are averaged. The verifier margin and prior are raw logits. Let `local` be the margin plus half the mean of the best two nearby margins from 0.04–0.4 s ago. Missing history contributes a prior of −4. The rank combines 0.6 × local, motion score, 0.25 × recent motion score and 0.5 × convergence capped at 3 before weighting.

* Existing social, opposing-flow and persistent-motion routes require a margin of at least 0.5 and positive local evidence.
* A new visual route requires a positive margin, motion score at least 35% of the configured motion threshold, prior motion at least 0.25 and either a rank of 6.75 or a sum of local evidence and capped convergence of 7.
* A live rear pair must be within 0.065 normalized image distance. It needs the same motion and prior floors, a margin and local evidence each at least 0.5, and closing speed at least the configured alert threshold or measured lead braking of at least 4 m/s². A pair is consumed once per update. The candidate with the highest motion score chooses first.

These are heuristic scores. There is no calibrated crash probability or guaranteed lead time.

## Reproduce the verifier

Use the [setup](../README.md#run-the-radar) with PyTorch and ONNX installed. Prepare separate media directories using the [benchmark instructions](../benchmarks/RESULTS.md#reproduce). None of these training commands reads the final evaluation directory.

```sh
python -m benchmarks.real.context_data data/v06 --training
python -m train.context_data data/accident data/cache train
python -m train.context_data data/v06/hard data/cache hard
python -m train.context_data data/accident data/cache old
python -m train.context_data data/normal data/cache normal
python -m train.train_braking data/accident data/cache data/braking.onnx --device mps
python -m train.road_data data/accident data/v06 data/first data/roads
python -m train.train_braking data/accident data/cache data/road.onnx --device mps --steps 5000 --roads data/roads
```

The first verifier trained for 3,000 AdamW steps on 194 ACCIDENT training clips plus 112 retired development crashes, 64 Roundabout-TAU B/D hard negatives and 66 category A normal clips. The final verifier was trained from scratch and added the v0.6 groups of 64 crash clips, 48 controls and 18 elevated clips, plus 21 of 31 first-trial elevated clips. The latter are manifest positions whose zero-based index modulo three differs from two. The other ten and the first trial crash and control groups informed threshold choices. The 112/66 ledgers record training-set behavior only.

The final sampler drew 24 positive patches, eight additional rear-end positives, ten backgrounds, four hard negatives, four normal patches, six controls and eight highway patches per step. The positive pool contained 3,167 in-box patches within 1.3 s of impact, including 818 rear-end patches. For 16 of 64 examples per step, an 8×8 area is masked for one or two motion slices at both scales. This is augmentation of real input. It does not establish performance on real occlusions. Strong control and highway candidates are oversampled. See [the sampler](../train/train_braking.py) and [data preparation](../train/road_data.py).

Use `--device cpu` without Apple MPS. Fitted weights can differ between platforms. The release ships both tested ONNX graphs. Inference uses the CPU provider. No original crash media is included.
