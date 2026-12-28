# Small vehicles and contact attribution

The default fixed-camera `guarded` path in 0.9 adds a local detector pass, short-gap association and a learned local motion score. The Rust tracking API and metric forecast calibration are unchanged. Only full-frame detections enter metric tracking. A recovered image ID says nothing about metric depth or the identity of a driver.

## What runs on a frame

1. The normal detector runs every fifth frame. A second pass takes one 34% × 34% crop at intervals of at least 220 ms with motion peaks or 320 ms otherwise. A peak without two large visible vehicles has priority. Otherwise the crop covers a cluster of small vehicles or a central horizon region. Its confidence cutoff is `max(0.08, 0.65 × full threshold)`. Crop-edge boxes and duplicates are filtered. Optical flow propagates the extra observations.
2. Each track predicts the next center from its observed displacement. Greedy one-to-one assignment considers displacement relative to box dimensions, size change, elapsed time and mean color from up to nine body pixels. After a gap over 300 ms, a track needs three previous observations and a close color, position and scale match. It expires after 520 ms. A stream interruption over 350 ms resets history. Only observed or flow-propagated boxes enter proposals. Similar vehicles can still exchange IDs.
3. The [pair scorer](participants.md) tests projected box contact. A separate 55-feature scorer evaluates each motion peak using recent local flow, braking, convergence and the persistence of nearby peaks. It uses only present and past frames. Broad changes across a 16 × 9 grid penalize support. A swept contact can survive that penalty when it is confirmed, temporally consistent, scores at least 2, lies within 0.055 normalized distance of the peak, has local support of at least 0.5 at default settings and background activity at most 0.18.
4. In a dim frame (median grayscale at most 64), an otherwise anonymous collision alert needs two distinct observed vehicle centers within 0.12 normalized distance of the point. This check can suppress a true crash. It supplies no identities. A strong motion peak can also warn without an identified pair. Never interpret these warnings as verified physical contacts.

`image_tracks[].reacquired` marks a returning image track after a gap above 150 ms. `image_pairs` contains up to three ranked proposals. `alerts` is the decision stream. On motion updates, inspect `approaches`, `background_activity` and `visibility_rejections` to trace suppressed events. A motion score is a ranking feature. Only a geometric source may report TTC.

## Compare the three policies

```sh
opensight guard --source cctv.mp4 --jsonl current.jsonl
opensight guard --source cctv.mp4 --legacy-pairs --jsonl v08.jsonl
opensight guard --source cctv.mp4 --no-participants --jsonl v07.jsonl
```

The comparison flags apply to fixed cameras with social scoring enabled. Dashcam and review paths use different decisions. Review is a high-sensitivity search tool.

## Rebuild the local scorer

[The training manifest](../benchmarks/real/v09/fit.csv) lists 720 earlier files. Positive peaks are inside a labeled impact rectangle in the last 1.3 s before impact. Nearby ambiguous samples are excluded. Labels describe the event location and time only. A peak can be on a different vehicle. The weighted gradient-boosted classifier used 119380 examples including 1351 positives. The exporter compares all training margins against the Python tree evaluator. Re-fitting from cached features on the benchmark host produced an identical JSON file.

```sh
python -m pip install scikit-learn==1.10.0
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.context_data data --approach
OMP_NUM_THREADS=3 python -m train.train_approach data/features data/approach.json --data data
```

Use the [release test procedure](../benchmarks/RESULTS.md) to compare real clips. Single-frame center marks are approximate and unreviewed. The controlled gaps remove detections on an otherwise fully matched track. They omit the effects of glare, physical occluders, abrupt lane changes and camera motion.
