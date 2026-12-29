# Fixed-camera incident recovery

Use this experimental mode to inspect extra candidates on recorded traffic. It produced more early alarms on previously unused files and also more alarms well before annotated events. The default guard retains the 0.13 rules. [Results and individual recordings](../benchmarks/RESULTS.md).

```sh
opensight guard --source junction.mp4 --recovery --jsonl runs/recovery.jsonl
opensight guard --source junction.mp4 --recovery --require-pair --jsonl runs/pairs.jsonl
```

The Python equivalent is `MetricSession(fps, recovery=True)`. No extra inference service or scikit-learn installation is needed to run the models. Rust tracker methods and the forecast calibration are unchanged.

## How a warning is generated

1. The [circulation classifier](circulation.md) and existing guard run first. [Recovery](../python/opensight/recovery.py) keeps at most 14 sampled reports spanning up to 1.25 s. A scene reset, timestamp reversal or gap above 0.35 s starts a new history.
2. For up to 24 image tracks, it estimates recent and previous velocities using centers of boxes. It compares present separation, projected miss, deceleration, turning, earlier approach and local motion. Distances are measured in box dimensions or normalized image coordinates. The two models operate without metric depth.
3. A single projected ID can participate only after two earlier pair observations, stable location and a shrinking gap. Projected boxes never enter the observed history. Two hidden vehicles cannot establish a pair. A competing pair within 0.15 score that shares a participant or close location blocks attribution.
4. On a circulating scene the pair threshold is 1.1. Elsewhere it is 2.1 and requires rapid longitudinal closure with a small projected miss. A near-stationary leader is allowed. Rear approaches get +0.22 and projected participants get −0.18. Increasing the social motion threshold above 1.5 raises the gates by the excess. These scores are model margins.
5. A new pair cannot reuse IDs from an existing collision warning. It may add IDs to one nearby anonymous warning while keeping its point. If no pair or existing warning qualifies on a roundabout, repeated local motion with support can produce an anonymous alert at margin 1.4. A camera shift score above 0.22 suppresses new recovery alarms.

Look for `recovered: true` in the JSONL alert. An `image_pair` reports `image_ids`, `participant_boxes` and `bridged_ids`. A `localized_motion` alert makes no identity claim. Image IDs are distinct from Rust metric IDs. The 1.5 s horizon describes the analysis window. It does not measure time to impact. Repeated alerts are possible.

## Training and limits

[Training code](../train/train_recovery.py) selects 66 normal files and 93 event files from the prior [plan](../benchmarks/real/v13/round_plan.csv) and [check](../benchmarks/real/v13/check.csv). Nine files with rear-impact descriptions are excluded. The earlier evaluation files in this training set are now development data. No new holdout file is used for fitting.

Each event interval supplies weak labels from 1.5 seconds before onset through the annotated end. Location descriptions give coarse spatial weights. The training data do not identify the responsible vehicles. Two gradient-boosted classifiers learn from 42,605 pair observations and 40,273 localized observations. A second fit upweights hard negatives fivefold. The exporter checks the margins against scikit-learn on all training examples. Refitting from cached features reproduced the bundled JSON byte for byte here.

With the quickstart dependencies and official Roundabout-TAU files under `data/normal` and `data/round`, run the following from the repository root. The reference environment used Python 3.13 and scikit-learn 1.10.0.

```sh
python -m pip install scikit-learn==1.10.0
OMP_NUM_THREADS=4 python -m train.train_recovery runs/cache data/annotations/roundabout_vau_object_grounding_qa_pairs.json runs/recovery.json --extract data
```

A single-frame image mark can be ambiguous during overlap. A low frame rate, a new ID after a gap, a wrong scene classification or multiple vehicles converging near an exit can defeat this approach. Weak labels can reward unrelated motion. Use independently annotated participant tracks and new sites before drawing conclusions about collision prediction.
