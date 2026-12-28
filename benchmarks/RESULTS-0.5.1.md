# OpenSight 0.5.1 · Paired CCTV replay

[Previous report](RESULTS-0.5.0.md) · [Raw baseline](real/social/before) · [Raw candidate](real/social/after) · [Scoring code](real/guard_eval.py) · [Operating modes](../docs/guard.md)

**The default missed 91 of 112 labeled collisions.** It gained two localized hits and lost four against 0.5.0. It flagged fewer normal videos. Reaching the requested joint target requires at least 68 localized hits and at most three normal clips flagged. No measured policy achieved both.

| Policy | Original | Additional | Recall@1.5s | Normal clips flagged (FAR) |
|---|---:|---:|---:|---:|
| 0.5.0 guarded | 12/48 | 11/64 | 23/112 | 23/66 |
| 0.5.1 guarded | 11/48 | 10/64 | 21/112 | 3/66 |
| 0.5.1 guarded without pair evidence | 10/48 | 8/64 | 18/112 | 3/66 |
| 0.5.0 review | 37/48 | 48/64 | 85/112 | 64/66 |
| 0.5.1 review | 37/48 | 48/64 | 85/112 | 64/66 |

**What the field contributes.** Removing only pair support while keeping the new motion and flow rules loses 3 localized hits. The complete release comparison also changes how motion is filtered. The CLI flag `--no-social` restores the older decision rule. It differs from this ablation. A less restrictive development run before the weak-motion checks reached 26/112 with 12/66 false positives. We chose the stricter setting to limit false alerts.

**Reuse of data.** The original 48 crashes, 40 training-split development clips and a subset of normal clips informed development. We inspected the pilot replay on these cohorts, including its false positives, before tightening the weak-motion criteria. This is a regression benchmark. It cannot estimate performance on unseen cameras. There were no gradient updates on test clips, changes to split membership or per-camera exceptions. [Motion model training](../docs/conflict.md) describes the original weights.

## Scoring and footage

* **Guarded** now requires a repeated local motion peak with supporting metric pair evidence, convergent optical flow or unusually strong persistent motion. **Review** accepts a motion score of 0.5 with a 0.5 bonus for nearby contact. Its purpose is manual screening. Neither score is a probability.
* **Recall@1.5s** uses [112 ACCIDENT clips](https://accidentbench.github.io/) from the [fixed selection](real/cohort.py). The observer sees frames from the start until just before impact. The evaluator checks the impact frame timestamp against the annotation within 50 ms. A hit requires at least one warning inside the annotated rectangle with 0 < impact time − warning time ≤ 1.5 s. Lead is the largest qualifying difference. An alert 0.1 s before impact can count. Only 11/112 guarded and 72/112 review hits had at least 0.5 s of lead. Up to three candidates per update can inflate any-hit recall. Matching the participants is not required. Predicted TTC and measured lead are different quantities.
* **False alarm rate (FAR)** is the number of whole [Roundabout-TAU category A](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) clips containing any `imminent_collision` warning divided by 66. It includes the trailing partial window. Other event types are excluded. All 26,219 normal frames were replayed. Counting complete disjoint 1.5 s windows instead gives 33/739 before and 3/739 after for guarded. The 5% target uses whole clips. Roundabouts do not represent all queue or dashcam environments.
* The [0.5.0](https://github.com/nhanlt2007/opensight/tree/v0.5.0) replay matched the original ledgers byte for byte. That evaluator logged lead to four decimal places. The new evaluator preserves the unrounded floating-point lead. Both score hits before formatting. No missing-ground frames were excluded. A valid road fit was present on 7,828/10,236 and 9,852/11,241 pre-impact frames in the two groups. Even a valid plane does not ensure two correct tracks.

## Machine and resolution

Apple M5 Pro CPU, macOS 27.3.1 (26C91), arm64, Python 3.13.14, rustc 1.101.0, Maturin 1.17.1, NumPy 2.5.5, OpenCV 5.1.0, ONNX Runtime 1.32.0 CPU. Crash sources range from 352 to 2400 pixels wide and 270 to 1080 high. Normal clips comprise 56 at 1080×720 and ten at 320×180. YOLO-World uses 384×224 every fifth frame with Lucas–Kanade in between. Depth uses 392×224. Motion uses 256×144 and 512×288. The README example uses 960×540 input.

## Rust core at 128 tracks

Each cell is the exact FPS ratio 600 × 10⁹ / elapsed nanoseconds for the median run of three, with 60 warm-up frames before each set of 600 timed updates. The linked JSON files preserve each measurement. All runs held 128 active tracks. This synthetic crossing workload measures calls to the release PyO3 tracker, including input conversion, association, forecasting and pair calculations. It excludes reading result arrays, detection, video I/O and rendering.

| Workload | 0.5.0 FPS | 0.5.1 FPS |
|---|---:|---:|
| Original linear tracker, 30 Hz, 75 steps | 600000000000 / 117608474 | 600000000000 / 134322919 |
| Metric IMM, 25 Hz, 50 steps | 600000000000 / 204995327 | 600000000000 / 71815802 |
| Metric IMM stress, 30 Hz, 75 steps | 600000000000 / 230164707 | 600000000000 / 85386043 |

The new metric runs enable social scoring. The linear tracker has no metric field. The two-second metric workload uses the bundled 174-path bank. The 75-step metric stress case extends the last calibration value for timing only. No new coverage measurement follows from any throughput result. The metric implementation uses a shared Rayon pool with up to four threads, conservative path bounds and an open-loop rollout without redundant Jacobians. The original tracker already exceeded 4,000 FPS on this machine.

## Sample video

Single runs with the 200-frame highway sample, 40 keyframes, 1440×720 H.264 output and CPU inference. Timed from writer start through flush, excluding model initialization and the offline GIF step. Guarded wrote 200 frames in 2,642,018,625 ns with zero collision warning frames. Review with JSONL logging wrote 200 frames in 2,681,885,083 ns with 65 candidate frames. Respectively 52 and 56 frame processing times exceeded 16.67 ms. These measurements establish throughput on a short sample only. The six-second GIF uses 180 frames with 6,000 ms total duration. It shows an unverified review candidate on ordinary highway footage.

## Reproduce

To audit the committed counts and timings without model downloads, run the first command from the repository root. CI checks clip identity, frame counts, lead consistency and timing sample counts. The remaining commands require the [installation and model setup](../README.md#run-the-radar), network access and disk space for real accident and normal footage.

```sh
python -m benchmarks.real.compare_social benchmarks/real/social/before benchmarks/real/social/after
python -m benchmarks.real.accident_data data/accident --extended
python -m benchmarks.real.normal data/normal
python -m benchmarks.social runs/after
python -m benchmarks.real.guard_eval data/accident runs/after/original.csv
python -m benchmarks.real.guard_eval data/accident runs/after/transfer.csv --cohort transfer
python -m benchmarks.real.normal_eval data/normal runs/after/normal.csv
python -m benchmarks.real.compare_social benchmarks/real/social/before runs/after
```

For a new baseline use a separate v0.5.0 checkout and environment with identical media and cached weights. Copy only the new [timing driver](social.py) to its benchmarks directory. Repeat the four measurement commands there with `runs/before` as destination. Compare the two output directories using 0.5.1. CPU timing depends on system load. No accident footage is redistributed.
