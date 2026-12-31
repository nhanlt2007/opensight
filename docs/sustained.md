# Reviewing approaching vehicles on fixed cameras

The experimental `--sustained` mode issues an early report when a pair keeps closing despite disagreement between two motion models. It can also delay warnings for vehicles travelling in opposite directions. The default guard and the Rust API are unchanged. Check the [paired results](../benchmarks/RESULTS-0.23.0.md) for misses and false alarms.

## Run a recording

Follow the [model setup](../README.md#run-the-radar) and run these commands from the source checkout.

```sh
mkdir -p runs
opensight guard --source traffic.mp4 --sustained --fast --jsonl runs/traffic.jsonl
opensight guard --source traffic.mp4 --consensus --fast --jsonl runs/baseline.jsonl
```

For a live camera, omit `--fast`. In Python use `MetricSession(fps, sustained=True)`. Use fixed-camera guarded mode with social and participant tracking enabled. Choose one policy per session. `--confirm-pair` applies an extra notification filter and changes the operating point.

## How the decision works

1. [Keyframes](../python/opensight/pipeline.py) admit a fresh detection with a score in [0.03, 0.045) only if it matches an earlier vehicle with a score of at least 0.12. The label and extent must agree, the normalized center residual must be below 0.18 and another plausible match vetoes the association. A very faint detection cannot confirm another very faint detection. Between keyframes the forward and backward optical flow passes share image pyramids for strong and tentative boxes.
2. [Sustained](../python/opensight/sustained.py) first asks [Consensus](consensus.md) to select a pair. The fallback can run on either road type when that selector has no winner and no unresolved tie. It requires the same two directly observed IDs on consecutive updates at most 250 ms apart. The normalized separation must decrease. At least three historical distances measured at least 180 ms earlier must support a mean closing rate above 0.50 vehicle extents per second. Current and earlier projected miss distances must be small. These checks use image geometry and cannot establish physical contact.
3. The fallback averages the current Arc and Converge margins and adds 0.20 times the previous Arc margin clipped to [−3, 2], plus 0.75. Competing pairs sharing an ID or a nearby point within a margin of 0.20 cause abstention. Scores are uncalibrated. Both models share training data.
4. For nearly opposite motion (heading cosine below −0.95), a single candidate is withheld. The same two directly measured IDs must recur within 250 ms and the normalized warning point must move less than 0.10. An unreported candidate does not consume the early notification cooldown. A real head-on collision can be missed.

Guard JSONL contains `sustained` on evaluated decisions. Check `alerts` for the kind `imminent_collision`. The fallback sets `sustained_approach` and the early grade. A confirmed opposite-direction candidate carries `opposed_confirmed`. Track IDs are local to a stream and generation.

## Check a disputed pair offline

If the event begins at 9 seconds on the guard clock, run the following command.

```sh
python -m benchmarks.real.pair_review runs/traffic.jsonl --onset 9
```

This optional analysis uses only reports in [7.5, 9) seconds. It needs a supplied event time and does not alter the live stream. It discards projected IDs, resets across timestamp gaps or generation changes, and ranks each pair by its strongest two-observation support. The lower score of two direct observations 75–400 ms apart sets their rank. Near ties return `null`. The output time belongs to the higher-scoring observation in the selected pair. It is a retrospective reference time, not the time at which a live alert became available.

In the CarR3 development recording, a single high score at 8.0 s selected a different pair from repeated alerts at 8.5–8.7 s. Review selected IDs 7 and 42, matching the later marks. This case motivated the review tool. The [offline audit](../benchmarks/real/sustained_report.py) applies the same ranking to saved event windows. Those tables do not retain generation boundaries between alerts. On the side-impact set the review rule discarded a correct candidate. Treat the output as a lead for manual inspection.

## Limits

The detector can lose both participants during a long occlusion. Nearby cars can share motion and appearance. Camera movement, low frame rate, rain and unusual viewpoints can invalidate the geometry. Use this mode for research on recorded footage. Never use it to control a vehicle.
