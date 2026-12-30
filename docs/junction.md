# Junction guard for fixed cameras

Use this experimental mode to study side impacts and the cost of suppressing repeated warnings. A long interval without a warning can include a real crash. The [paired results](../benchmarks/RESULTS.md) show a large loss of early warnings at roundabouts.

```sh
opensight guard --source traffic.mp4 --junction --fast --jsonl runs/junction.jsonl
```

Prepare the [models](../README.md#run-the-radar) first. Omit `--fast` for live sources. In Python, use `MetricSession(fps, junction=True)` with fixed-camera guarded mode, the current tracking pipeline, participants and social evidence. This flag selects one policy. Do not combine it with `--selective`, `--advance`, `--roundabout`, `--temporal`, `--recovery` or older compatibility modes. Default guard and the PyO3 interface are unchanged.

## What to read in JSONL

* `junction` identifies frames on which the policy ran. Scheduled decisions are less frequent than input frames.
* `alerts` contains the notifications. A crossing recovered by the new branch carries `transverse`. The top-level `junction_candidate` is an optional circulating pair for inspection. It cannot trigger the bell or webhook on its own. The same pair can appear in both fields. Never add their counts.
* `image_ids` identify visual tracks within the session. They may differ from metric IDs. `bridged_ids` indicates projection during a gap. Presence of a bridge somewhere in the scene says nothing about whether either participant was hidden.
* A margin ranks competing pairs. Its scale depends on the branch. It has no probability or time units. Estimated contact time depends on perspective and the fitted road plane.

## Decision path

[Tracking](../python/opensight/participants.py) uses the previous motion and appearance gates to construct assignment costs. [Junction](../python/opensight/junction.py) revisits greedy assignments between two overlapping boxes with at least three observations per track. A contested match can move to a second eligible detection to preserve an unmatched trajectory. A two-way swap needs a reduction in total cost above 0.08. A changed box can participate in only one repair per frame. This local check cannot recover a vehicle missing from the detections.

Outside circulating views, the [Selective](selective.md) rear and approach checks remain available. An additional path looks for a crossing pair already supported by the upstream guard. The approach must fall within 1.5 seconds, with converging headings, shrinking separation, low drift and support from local motion or pair quality. Most crossings need a second observation of the same IDs within 280 ms. A fast, persistent, well-aligned approach can pass on one report. A projected track can extend an observed pair for one decision only. A reacquired track cannot initiate this path. Near-tied alternatives sharing a vehicle or location suppress the warning.

In a circulating scene with a classifier margin of at least 0.55, the policy keeps the [0.17 ranker](selective.md) frozen. Its top unambiguous candidate must repeat. At least two historical measurements, decreasing gap, stable location, sufficient closure, low projected miss and comparable box sizes are required. With the standard threshold, a raw rank of 3.0 qualifies, or 1.0 with local support above 0.25. This high threshold discards many real conflicts. A gap over 350 ms, non-increasing time, reset, substantial camera shift or a branch change clears pair memory.

For comparison, run `--selective` separately on the same input. Its substantially higher sensitivity on development footage also produced frequent alarms on ordinary traffic. Neither mode is validated for driving decisions.
