# Persistent pair ranking

Use `--persistence` for experiments with a fixed traffic camera. The mode learns from examples of ordinary traffic that an earlier model scored as hazardous. It compares a pair with its previous observation before reporting a conflict in a circulating scene. The default guard and Rust API are unchanged.

## Run on a recording

Prepare the [two vision models](../README.md#run-the-radar). Compare the same input with both modes.

```sh
opensight guard --source traffic.mp4 --persistence --fast --jsonl runs/persistence.jsonl
opensight guard --source traffic.mp4 --sustained --fast --jsonl runs/sustained.jsonl
```

For a live source, omit `--fast`. The Python option is `MetricSession(fps, persistence=True)`. Keep fixed-camera guarded mode, participant tracking and social cues enabled. Choose one policy per session. Adding `--confirm-pair` changes the alert stream and is outside the primary comparison.

## What triggers a warning

The tracker shares the faint-detection and optical-flow logic of [Sustained](sustained.md). In circulating traffic at a scene margin of at least 0.55, the [policy](../python/opensight/persistence.py) ranks potential conflicts as follows.

1. Keep two distinct image IDs. Use the last direct observation of the same unordered pair within 250 ms. A gap, camera shift or change in scene mode can discard this history. A normalized contact point displacement of 0.12 or more breaks the association.
2. Require shrinking separation, sufficient closing speed and a small projected miss distance. These quantities are measured relative to box extents. They cannot establish a physical collision.
3. Combine 60% of the new forest margin with 40% of the Arc margin. Reject a previous combined margin below −3. Add 0.45 times the prior margin capped above at 2, then add 0.5. Both models share training samples. Scores are ranking statistics, not probabilities.
4. A close, aligned approach with a measured history of closing can receive extra weight. Nearly opposite motion needs faster closing and a smaller miss distance. A single projected participant requires a nonnegative previous margin and incurs a 0.65 penalty. Projected observations cannot seed another projection.
5. Abstain when another pair within 0.20 score units shares a vehicle or projects to a nearby point. On other roads, retain the earlier crossing and merging checks. The fallback from Sustained that could issue a warning despite a large disagreement between rankers is disabled.

Evaluated reports carry `persistence`. The collision event includes `image_ids`, `bridged_ids` and a normalized `point`. The circulating branch adds `control_margin`, `arc_margin` and `alert_grade`. A verified grade reflects model agreement. Only independent annotations can confirm the event.

## Refit the model

The [trainer](../train/train_margin.py) reads 202 TAU inputs and 288 earlier Carmel controls. It checks the manifest hashes against the 51 development events and later controls. Arc supplies the initial scores. A control pair scoring at least −2.5 gets four times its original negative weight. Earlier context from event clips does not receive that multiplier. The trainer balances the positive weights after mining, fits 600 boosted trees and checks Rust scores against the Python model on every training row.

Supply the original TAU files, the 0.17 through 0.20 OTA windows and a fresh cache. Run from the checkout with the realtime, evaluation and ranking dependencies installed. The reference fit used scikit-learn 1.10.0.

```sh
python -m pip install -e ".[realtime,evaluation,ranking]" --no-build-isolation
mkdir -p runs
python -m train.train_margin runs/cache --videos data/round --ota data/old-windows --output runs/margin.json
```

For a repeat fit on the same cached features omit both media options. Reference training used cached historical features and freshly extracted 0.20 controls. Different preprocessing or library versions can change scores. The shipped forest is [margin.json](../python/opensight/margin.json).

## Known failure modes

An occlusion during the first observation can prevent a warning altogether. Unusual camera angles, slow approaches, moving cameras and lost IDs remain difficult. The classifier can learn typical paths at a familiar site from contact locations. See [the per-camera measurements](../benchmarks/RESULTS-0.24.0.md) before interpreting the results. This is a research tool for inspecting traffic recordings. Never use it for vehicle control.
