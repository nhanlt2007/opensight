# Which two vehicles are approaching?

Use the [quickstart](../README.md) to prepare the CPU models. Compare the fixed-camera policies on the same recording.

```sh
opensight guard --source traffic.mp4 --jsonl current.jsonl
opensight guard --source traffic.mp4 --v11 --jsonl previous.jsonl
opensight guard --source traffic.mp4 --require-pair --jsonl two-ids.jsonl
```

## Reading the output

A collision warning with `source=image_pair` has two image IDs. Look those IDs up in the current `image_tracks`. A tilde in the overlay indicates [recovery with optical flow](occlusion.md). Image IDs are independent of metric track IDs. An empty `ids` list means that no metric pair is asserted. The field `horizon_s` describes a prediction window. It does not measure TTC.

| Field when present | Interpretation |
|---|---|
| `following` | Similar image headings or a nearly stationary participant. This does not establish lane membership. |
| `gap_drop` | Change in center separation since the oldest recent proposal for this unordered pair, normalized by the two average box dimensions. Positive means shrinking. |
| `contact_margin` | Uncalibrated decision score from the pair or local motion classifier. Compare scores only within the same classifier. |
| `temporal_contact` | The additional temporal decision path supplied this warning. |
| `pair_age_s` | Time since both IDs had supporting geometry without a flow bridge. The alarm uses current boxes. |
| `bridged_ids` | Participants localized temporarily by flow. A bridge cannot create metric observations. |

## Decision rules

The [verifier](../python/opensight/attribution.py) keeps up to 550 ms of motion samples and pair proposals. It resets on a seek or large timestamp jump. A second cache retains a supported, closing pair for at most 280 ms. That cache can attach IDs to a current motion alarm only when both IDs are present, at most one is bridged, the current boxes remain close and the contact agrees spatially. A missing ID, ambiguous alternative or reacquisition prevents this assignment.

The extra following-vehicle path checks a decrease of at least 0.10 normalized units, a small projected miss and sustained alignment. It requires corroborating local motion or a rapid approach to a nearly stationary participant. Near-tied competing pairs are rejected. A secondary candidate cannot replace a previously accepted warning at the same location or reuse a participant in that frame. The original joint verifier still has its own gates.

On a fixed camera the new default checks the road plane about every two seconds and retries a failed fit about every half-second, rounded to detector keyframes. This saves CPU but can delay detection of a camera change. Use `--v11` for the previous decision rules and depth schedule. Moving-camera mode, review, Rust and PyO3 remain unchanged.

## Training and reproducibility

The [development list](../benchmarks/real/v12/development.csv) pins 628 earlier files. Each pair and motion sample gets a weak positive label only when its predicted point is inside the impact rectangle during the last 1.5 seconds before impact. These labels cannot identify the actual drivers or vehicles. Rear-end positives receive 1.6 times the weight of other positives before class balancing. Two 72-tree gradient boosting models are stored as JSON. The runtime only traverses their nodes. The trainer verifies the exported scores against scikit-learn.

Place each development file under `data/dev/<version>/unseen/` or, for normal videos, `data/dev/<version>/highway/`. Use the exact version strings in the CSV. The metadata directory contains the pinned ACCIDENT metadata-real.csv. Run from the repository root after installing the video dependencies.

```sh
python -m pip install scikit-learn==1.10.0
python -m train.train_attribution runs/traces runs/attribution.json --extract data/dev data/metadata
python -m train.train_attribution runs/traces runs/validation.json --validate
```

The validation option holds out approximately one quarter of source prefixes by SHA-256 and prints score exceedance counts for six thresholds. It is a development diagnostic. The [release benchmark](../benchmarks/RESULTS.md) replays different video files with frozen weights. Do not use the release test cases to retrain a model and then present them as independent evidence.
