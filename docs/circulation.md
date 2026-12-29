# Roundabout guard and pair confirmation

Use the default policy on a fixed camera. A known roundabout can be configured explicitly to avoid relying on scene recognition.

```sh
opensight guard --source traffic.mp4 --jsonl runs/auto.jsonl
opensight guard --source traffic.mp4 --roundabout --jsonl runs/ring.jsonl
opensight guard --source traffic.mp4 --v12 --jsonl runs/before.jsonl
```

The stricter mode can miss most incidents. Check [the paired results](../benchmarks/RESULTS.md) before interpreting a quiet stream. For manual incident review compare the raw video with the earlier policy. Do not use these warnings for vehicle control.

## Decision path

1. The fixed-camera guard runs the [existing local and pair checks](attribution.md). After the dim-scene check, the new stage uses the current frame and past observations. It leaves dashcam, review and other alert types alone.
2. A small RBF support vector classifier uses spatial gradients at two scales, brightness, saturation and contrast. It scores the first analysis frame and refreshes after two seconds, averaging the previous and new scores. A margin of at least −0.32 or the explicit flag activates the stricter mode. The view estimate can learn camera and dataset appearance. It has no road map or lane topology.
3. For each proposed contact, the guard recovers both center trajectories over at most 0.65 seconds and nine earlier samples. It divides the relative displacement by average box dimensions. Two finite differences estimate velocity change. A bounded correction projects the near miss up to 0.55 seconds ahead. These distances are in box units. The projection supplies no metric TTC.
4. A tree ensemble scores observed gap reduction, projected miss, motion support, heading, alignment and tracking error. Following vehicles must close by at least 0.14 box units with alignment of at least 0.9 and projected miss at most 0.46. Two projected tracks, recently reassigned IDs and competing pairs within 0.30 score units are rejected for new assignments. A single bridged vehicle needs at least three earlier joint observations and a tighter residual bound.
5. In stricter mode only a repeated high-scoring pair can produce a collision alarm. Both scores must reach 1.2 within 0.28 seconds. The two estimated contact points must be within 0.08 in normalized image coordinates. A projected vehicle cannot refresh the confirmation cache. Motion without two IDs is suppressed. The first strong observation alone cannot fire.
6. Elsewhere a unique pair can explain an existing motion warning while preserving its estimated location. Additional warnings need recent support. If exactly two tracked vehicles yield one reliable nonintersecting projection with a large miss, a nearby anonymous warning is suppressed. Previously accepted visual pairs retain their original ranking. History expires across gaps, cuts and clock resets.

At motion updates JSONL reports include `circulation_margin` and `circulating`. Newly assigned contacts include `interaction_margin`, `image_ids`, `participant_boxes` and `bridged_ids`. Margins are ranking scores. An image ID may change when a vehicle disappears. The marker `~` denotes a track temporarily carried by optical flow.

## Rebuilding the two models

Use the [0.12 manifests](../benchmarks/real/v12) including the check set, plus [round_plan.csv](../benchmarks/real/v13/round_plan.csv) rows marked `dev=1`. The camera classifier uses first frames and horizontal flips from 189 prior ACCIDENT files versus 28 category A and 40 category C recordings. That is a dataset proxy for viewpoint. The fixed split reserves all other files from model fitting. The A recordings and the first incident replay were inspected when revising the confirmation rule. Only the separate check follows that revision.

Use `data/v12/unseen/`, `data/v12/check/unseen/`, `data/v5/normal/` for the A files and `data/v13/round/` for the C files. The metadata directory must contain ACCIDENT metadata-real.csv. Run after the [quickstart](../README.md).

```sh
python -m pip install scikit-learn==1.10.0
python -m train.train_circulation data runs-view.npz
python -m train.train_interactions runs/cache runs-pairs.json --extract data data/metadata --validate
```

The interaction model uses 15,558 candidate observations from those same files. ACCIDENT positives require the forecast point inside the labeled crash region during the last 1.5 seconds before impact. The older single-vehicle files supply three-second opening excerpts. For development C files, all proposals in the interval from 1.5 seconds before the annotated start through the end receive weak positive labels. Other vehicles can appear during these intervals. These labels cannot identify the actual participants. Five-fold diagnostics group candidates by file. The shipped model uses all development rows and checks its exported scores against scikit-learn. Runtime inference uses NumPy and OpenCV.
