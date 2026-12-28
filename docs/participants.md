# Which vehicles might make contact?

OpenSight 0.8 adds an image-space route to fixed-camera guarded. Use `--no-participants` or `MetricSession(..., participants=False)` to compare with 0.7. Moving cameras, legacy, context, review and balanced do not use this branch. The original Rust tracker and its PyO3 interface are unchanged.

## Follow an alert

Look for `source == "image_pair"` in the frame's `alerts`. The two `image_ids` correspond in order to `participant_boxes` (left, top, right, bottom divided by frame width and height). The HUD prefixes them with **I**. The normalized `point` estimates where the two visible bodies may meet. A pair has no metric TTC. The field `ids` contains metric IDs only when **both** observations link to live ground tracks in this frame. Use `generation` with metric IDs. The two-second notification cooldown uses the unordered visual pair through depth interruptions.

`image_tracks` contains current detections and propagated boxes, their optional metric link and a flag for local detection. `focus_pass` indicates an additional detector call. `image_pairs` contains up to three proposals at each motion update. Only the highest scoring confirmed proposal can add a warning. Existing alerts remain in the list, including any independent motion-only forecast nearby. Filter by source when counting routes. The older `image_advisories` use their own tracker and ID space.

## From observations to a proposed contact

1. Full-frame YOLO-World and Lucas–Kanade provide observations. If fewer than two vehicle boxes are near a motion peak, one local crop can run through the same model. Its width and height are each 45% of the frame. Calls are at least 180 ms apart. Edge truncation and overlap checks reject duplicates. Crop tracks use optical flow for up to 320 ms and never alter ground calibration.
2. In the [image tracker](../python/opensight/participants.py), predicted center residual and scale change constrain one-to-one greedy assignment. Cars, buses, trucks, motorcycles and bicycles qualify. A gap over 300 ms expires a track. A reversed clock or image size change clears history. Both members must be visible. Only the 32 highest-confidence stable tracks enter the pair search. Stability requires three observations spanning at least 140 ms.
3. For each approaching pair divide horizontal and vertical displacements by the corresponding mean box dimensions. In these units the time of closest approach is the negative dot product of relative position and velocity divided by squared relative speed. Intersect the two axis overlap intervals for 80% footprints. Predict the contact point from the facing edges, blending first overlap and closest approach. This is a perspective-dependent heuristic. Passing vehicles on separate lanes may overlap on camera.
4. The [ranker](../python/opensight/pair.json) uses 36 features, including motion consistency, closing speed, clearance, same-direction similarity, local motion, braking evidence and recent pair history. A score is an uncalibrated margin. The default gate requires swept contact, local motion score of at least 0.25 (one sixth of `motion_threshold`) and rank at least 1. Require clearance at most 0.32, area ratio at least 0.35 and 180 ms of pair support unless rank reaches 3. There is no forecast guarantee.

## Training and limitations

The [training manifest](../benchmarks/real/v08/train.csv) lists 499 earlier files in fit order. It includes 234 original training clips, 48 historical test crashes, 64 v0.6 crashes with local detection, 49 elevated highway negatives, 32 older normal clips and 72 early control segments. Historical test and development footage used here cannot serve as independent evidence for this release. The v0.7 trials informed threshold selection. No v0.8 test file was used to fit weights or adjust thresholds.

Of 27,024 examples, 1,325 projected into a labeled crash rectangle in the last 1.3 seconds. These weak labels can reward an unrelated vehicle. Near misses within a 0.05 margin and 1.8 s are ignored during fitting. Rear positives receive a 1.5 weight multiplier before class balancing. The fit uses 85 histogram-boosted trees, seed 808. [Training](../train/train_pairs.py) verifies the portable tree scorer against scikit-learn on every fit example. Inference reads JSON and requires no scikit-learn or Python object deserialization.

Prepare the models and data using the [quickstart](../README.md#run-the-radar) and [v0.7 instructions](../benchmarks/RESULTS-0.7.0.md#reproduce). Use Python 3.13 and the following commands from the repository root. Only use datasets under their own terms. The final step writes a separate candidate file.

```sh
python -m pip install scikit-learn==1.10.0
python -m train.pair_data data/accident data/normal data/v06 data/first runs/pair_features
python -m train.train_pairs runs/pair_features runs/candidate.json
```

Rebuilding from the saved feature cache reproduced the packaged JSON byte for byte on the test machine. Feature extraction was spot-checked against raw video for one file per cohort. CPU kernels, decoding and package versions may affect a fresh build. The [independent measurements](../benchmarks/RESULTS.md) include failures of both localization and identity.
