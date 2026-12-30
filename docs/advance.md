# Earlier warnings on a fixed camera

Use the default guard, the 0.15 temporal option and the new option on the same recording to compare them. The [benchmark](../benchmarks/RESULTS-0.16.0.md) separates notification frequency, event timing and pair identity. The default and Rust API are unchanged.

```sh
opensight guard --source traffic.mp4 --advance --fast --jsonl runs/advance.jsonl
opensight guard --source traffic.mp4 --advance --confirm-pair --fast --jsonl runs/confirmed.jsonl
opensight guard --source circle.mp4 --advance --roundabout --fast --jsonl runs/sensitive.jsonl
```

**Use the last command only for offline review of a known roundabout.** Its lower threshold increases nuisance alerts. Do not connect it to a driver warning system. Omitting `--fast` keeps the input size and permits live streams. File mode with `--fast` caps width at 1280, reads one frame ahead and runs depth alongside detection. The preview GIF in the README still demonstrates the separate review policy.

## How a decision is made

1. `MetricSession(fps, advance=True)` requires fixed-camera guarded mode with participants, social evidence, attribution, circulation checks and bridging. It cannot be combined with `--temporal`, `--recovery`, earlier compatibility policies, `--dashcam` or context verification.
2. The [path estimator](../python/opensight/recovery.py) derives two velocities for each tracked object from recent image boxes. It computes relative closing speed, closest approach, changes in gap, heading and braking. The units are box dimensions and seconds. A change in perspective can imitate deceleration.
3. The [early ranker](../python/opensight/advance.py) rejects weak closure and nearly parallel stable traffic. When the same IDs recur within 250 ms and the projected point moves less than 0.11 normalized image units, the previous margin contributes 25%. The ranker abstains when competing proposals with a common ID are within 0.12 score units. Existing guard alerts can still win.
4. At a circulation margin of at least 0.55, the default minimum for new candidates is 0.20. In the explicit `--advance --roundabout` combination it is −0.85. This combination also enables the existing stricter circulation filter. The additional early scoring still requires a visual circulation margin of 0.55. The older standalone `--roundabout` behavior is unchanged.
5. Elsewhere the new proposals require a rear approach. The policy normally waits for [three observations](temporal.md) of the same pair. Two direct reports can qualify if the gap has shrunk over several earlier measurements and the slower car is almost stationary. A large camera shift clears this state. `--confirm-pair` applies a further check to the emitted stream and can delay or remove alerts.
6. A gap over 400 ms requires at least six earlier observations, a last score of at least 0.35, continuous forward/backward optical flow, low motion residual and current partial overlap. At 500 ms the extension ends. Projected boxes cannot renew their history. A projected pair needs a previous direct observation and can never use the two-report exception.

On evaluation frames, `advance` and `advance_roundabout` identify the enabled options. New pair alarms carry `image_ids`, `participant_boxes`, `bridged_ids`, `early_margin`, `repeated`, `longitudinal` and `sustained_rear`. The ranking margin can be negative. It has no calibrated probability or metric TTC interpretation. A 1.5 second forecast horizon is the training interval. An alert 0.1 seconds before onset is an early hit under the reported definition.

## Train the ranker

The training program reads 62 prior Roundabout-TAU category C clips up to the annotated start, 66 full normal files and 34 three-second openings from categories B and D. It assigns a **weak positive** to every eligible pair in the 1.5 seconds before onset. Some pairs are bystanders. Normal clips and openings contribute negative examples, as do earlier samples from event clips at lower weight. Absolute image position, camera shift, activity and track count are omitted from the 50 fitted features. Eligibility still checks camera shift.

Install the repository with its realtime dependencies. Place the original MP4s under `data/training` by basename. See [the manifest selection](../train/train_advance.py) and [source links](../benchmarks/RESULTS-0.16.0.md). Run from the checkout root with a fresh cache directory.

```sh
python -m pip install scikit-learn==1.10.0
python -m train.train_advance runs/features --media data/training
python -m train.train_advance runs/features --output runs/advance.json
```

The extraction step verifies each file hash. For multiple workers give each process a different zero-based `--index` with the same `--count`, then fit after all workers exit. The export uses scikit-learn's version-specific tree representation and checks every training margin against the runtime implementation. Inference reads [the bundled JSON](../python/opensight/advance.json) without scikit-learn. The measured run used Python 3.13.14. Fitting used 16,462 samples including 1,576 weak positives and produced 300 trees. The 51 development videos informed model and threshold selection. They cannot validate generalization.
