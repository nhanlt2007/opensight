# Consensus for fixed-camera traffic

Consensus is an opt-in research policy for comparing alert volume and early detection. It misses many events. See the [paired benchmark](../benchmarks/RESULTS-0.22.0.md) before interpreting a warning or the absence of one.

After [preparing the models](../README.md#run-the-radar), start a fresh session for each recording.

```sh
opensight guard --source traffic.mp4 --consensus --fast --jsonl runs/consensus.jsonl
opensight guard --source traffic.mp4 --consensus --fast --confirm-pair --jsonl runs/confirmed.jsonl
opensight guard --source traffic.mp4 --arc --fast --jsonl runs/arc.jsonl
```

For live cameras omit `--fast`. In Python use `MetricSession(fps, consensus=True)`. Keep the fixed-camera guarded policy, social evidence and participant tracking enabled. The CLI rejects combinations with other policy flags, dashcam mode or `--verified-only`. No existing policy changes automatically.

## Which pairs qualify

When the scene is circulating with margin at least 0.55, the [decision code](../python/opensight/consensus.py) applies the following conditions.

1. The same two distinct image IDs must have a directly observed eligible match at the previous decision, at most 250 ms earlier. The predicted contact point must move less than 0.12 in normalized image coordinates. The previous Arc margin must be at least −2.5.
2. The pair must have at least two prior distance measurements, close faster than 0.40 normalized units per second, lose more than 0.12 units of separation and pass within 0.90 units in the projection. The tracker normalizes each image axis by the average box extent of the pair on that axis.
3. The weaker of the [Arc](arc.md) and [Converge](converge.md) tree margins plus 0.65 must clear the decision threshold. At the standard setting the required score is zero. Both models share training data and their scores are uncalibrated. The selector abstains if a second qualifying pair within 0.20 points shares a vehicle or lies within 0.065 of the selected contact point.
4. A single projected participant costs the full 0.65 bonus, requires a nonnegative previous Arc margin, a further decrease in separation and a stable predicted contact location. A projected observation cannot establish history for a second gap.

A decision gap over 350 ms, a scene mode change, a reset or excessive global camera motion clears history. Outside circulating traffic the policy retains Converge's checks. Changed image tracks can still change those results.

## Partial vehicles

The detector admits tentative vehicle observations down to a score of 0.045. A weak observation may follow a strong detection from the last keyframe. Lucas–Kanade flow predicts the prior box, and a new detector observation of the same class must agree in position and size. If either score is below 0.07, the other must reach 0.08 and the normalized center residual must be below 0.24. Other pairs keep the 0.36 bound. A competing association within 0.10 prevents promotion. Existing detections take precedence. These observations support image tracking only. They can preserve a vehicle behind a neighbor or introduce a repeated false detection.

## Reading reports

Look for `consensus` in decision reports. Collision records carry `image_ids`, `bridged_ids` and a normalized `point`. Circulating proposals include `arc_margin`, `convergence_margin` and `repeated`. A directly measured circulating pair receives the model grade `verified`. A projected participant receives `early`. Neither grade establishes a real crash. IDs are session-local.

The optional [pair confirmation](../python/opensight/confirmation.py) stage requires at least three reports for the same pair within 0.4 s spanning at least 0.16 s, including two direct observations. It can suppress isolated false alarms and lose real short events. It acts after pair selection. There is no retroactive warning.
