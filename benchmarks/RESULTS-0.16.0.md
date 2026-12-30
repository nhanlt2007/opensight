# OpenSight 0.16.0 · How early was the warning?

[Previous release](RESULTS-0.15.0.md) · [Decision rules and training](../docs/advance.md) · [Per-recording data](real/v16)

**The 60% early recall and 5% false alarm targets were not met together.** The sensitive setting reached 31/51 on development videos at the cost of 20/66 false alarms on the normal training clips. The automatic setting gained nine early hits and lost five. On the independent TAD source it reduced false alarms but also missed more accident-labeled clips. All changes are opt-in. This release is for research.

## Roundabout development replay

The columns use fixed-camera guarded mode with `--temporal`, `--advance` and `--advance --roundabout` respectively. Each row counts recordings. [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. Early means at least one collision alert with timestamp in **[start − 1.5 s, start)**. A lead of 0.1 s qualifies. The onset label can precede contact. An alarm alone does not identify the participants.

| Outcome | 0.15 temporal | Advance | Sensitive |
|---|---:|---:|---:|
| Early alarm | 13/51 | 17/51 | 31/51 |
| Of those described as vehicle contact | 7/17 | 7/17 | 11/17 |
| Early alarm with matching pair on marked cases | 2/19 | 4/19 | 6/19 |
| Any alarm from 1.5 s before start through end | 33/51 | 33/51 | 43/51 |
| Correct pair near the marked frame | 8/19 | 6/19 | 7/19 |
| First three seconds flagged when onset ≥5 s | 4/24 | 8/24 | 11/24 |
| Separate B/D opening segments flagged | 4/34 | 2/34 | 8/34 |
| Complete normal A recordings flagged | 4/66 | 4/66 | 20/66 |

The ranker was fitted on 62 earlier C files, 66 normal A files and 34 B/D openings preceding an event. The last two rows use training data. The 51 [evaluation events](real/v14/holdout.csv) have disjoint file hashes from these 162 clips. They informed model and threshold selection, including the high-sensitivity setting. No unused labeled C cohort was available for independent roundabout validation. The contact subgroup uses [description categories](real/v14/strata.csv).

Of the 34 misses with Advance, 14 had an alarm only at or after onset within the interval, 12 were silent, six had alarms exclusively outside the scoring window and two started at frame zero. These last two remain in the denominator. The median first lead among the 17 early hits was 0.5 s.

## Independent source with normal labels

We downloaded the [UnicomAI TAD benchmark](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) from the authors' Google Drive link. The archive SHA-256 was `aacf5d0b076b6312954a6d2a6244f4a4ce35eef227c04b098c683efe076b1e3a`. The [143-file manifest](real/v16/tad.csv) includes all 127 normal files and the 16 test accident files. Both versions processed all 56,752 frames with independent cold sessions per file, width capped at 1280, two detector threads, one OpenCV thread, prefetch and parallel depth. Source sizes range from 640×480 to 2688×1520. TAD was not used for fitting or threshold selection. The inference code and weights were hashed before the new-policy replay. Physical camera independence and uniqueness of underlying incidents are unverified.

| Clips with any collision alert | 0.15 temporal | Advance | Advance + confirm-pair |
|---|---:|---:|---:|
| Official normal test split | 6/16 | 0/16 | 0/16 |
| Other normal files (TAD train split) | 47/111 | 23/111 | 13/111 |
| All normal files | 53/127 | 23/127 | 13/127 |
| Test accident files | 6/16 | 1/16 | 0/16 |

False alarm rate is the fraction of complete normal recordings with one or more raw collision notifications before webhook cooldown. It depends on clip duration. For Advance the estimate is 18.11%, with a descriptive Wilson 95% interval of 12.38–25.71% if observations were independent. The zero on 16 test negatives does not establish a sub-5% rate. Some test positives show emergency response or stationary wrecks. No onset labels are available for this audit. The last row is an alert count, unsuitable for estimating early recall. The extra confirmation column applies the live filter to Advance reports. The original baseline log has no extra confirmation column.

## Vehicle identity and occlusion

We score the highest-evidence two-ID alarm near a marked frame in [anchor − 0.75 s, anchor + 0.35 s]. The two distinct IDs must contain the marked centers at the anchor and pass the [normalized center-distance check](real/pair_report.py), in either order. No alarm counts as a miss. For the early pair metric only alarms in the early interval qualify, with the same retrospective ID check. Point marks were made by an AI assistant without independent human review.

* [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) rear cases were used for development. Compatible pairs existed in 7/9, and correct top pairs rose from 2/9 to 3/9.
* An [additional TAD sample](real/v16/screen.csv) drew 48 train accident clips using Python 3.13, seed 1616 and random sampling from sorted MP4 archive paths. Seven visually interpretable examples were marked before scoring. Five had compatible pairs, two received a pair alarm near the mark and only one matched in each version. Selection favored visible vehicles. Several videos contain edits, overlays or repeated views. Only one mark was classified as rear-end. This is an exploratory identity test.
* On the [59-file ACCIDENT regression](real/v13/manifest.csv), side-impact warnings localized before impact fell from 23/32 to 16/32. Joint location and pair matches stayed at 11/24. Rear localization fell from 4/9 to 1/9, and joint rear matches fell from 3/7 to 1/7. Three-second control flags fell from 3/16 to 1/16. These use the [previous scoring rules](RESULTS-0.15.0.md). Loss of short warnings outside confident roundabout views is a material regression.
* For [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) we used previously unscored frames 376–500 from all 39 test sequences long enough. These are new intervals in known sequences at 960×540 and 25 Hz. The 380-frame sequence was excluded. A pair overlaps if at least 20% of the smaller labeled box is covered. One-to-one matches require IoU ≥0.5. Both IDs must persist from the previous frame for a stable pair. An ID change within 0.5 s counts as a switch. Overlap is a proxy for occlusion.

| UA-DETRAC, 4,875 frames | 0.15 temporal | Advance |
|---|---:|---:|
| Both vehicles matched in 22,783 overlap observations | 6,826 | 6,838 |
| Both IDs stable across adjacent frames | 6,566 | 6,578 |
| ID switches across matched vehicles | 48 | 49 |

## CPU throughput

Apple M5 Pro, 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0, Rust 1.101.0. We retimed 0.15 before the change. One pass per policy, no parallel video replays during timing. Host load can vary. File processing uses four detector threads, one OpenCV thread, one-frame read-ahead and parallel depth. The 51 inputs include 25 at 320×180, three at 1920×1080 and 23 at 3840×2160. Width is capped at 1280. Every frame through annotated end + 0.5 s enters the pipeline. The timer includes decoding, resizing, model inference, state updates and report creation. It excludes initialization, rendering, encoding, JSONL I/O and notifications.

| Mode | Frames | Elapsed ns | Pooled FPS | Files above 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Temporal | 11558 | 127962180126 | 90.32356270125463 | 23/51 | 2344 |
| Advance | 11558 | 121694648790 | 94.97541687264193 | 31/51 | 2076 |
| Sensitive | 11558 | 155111963204 | 74.51391731016363 | 21/51 | 3977 |

Advance reached 57.093431503388054 pooled FPS on the 320×180 group. Pooled throughput does not imply a steady 60 Hz or measure live camera latency. The 200-frame review demo with MP4 encoding ran at 25.85412536907774 FPS during concurrent tests. The Rust benchmark for 128 metric centers measured 5983.142018710921 median FPS before and 6912.22372158595 after, across three runs of 600 steps. Rust algorithms did not change.

## Reproduce

The [offline report](real/advance_report.py) checks manifests, timing arithmetic, pair identity and raw alert records with the standard library. CI runs this command. Video replays ran locally.

```sh
python -m benchmarks.real.advance_report
```

For full runs install the [quickstart](../README.md) dependencies and obtain the datasets under their original terms. Follow the [previous layout](RESULTS-0.15.0.md) for Roundabout-TAU, HWID12, ACCIDENT and UA-DETRAC. For UA-DETRAC put the 39 eligible sequence folders with annotations and required frames in data/fresh. Place the TAD files from both manifests directly in data/tad by basename. The reference for temporal was the previous commit. The compatibility option is retained for reproduction. No raw accident footage is distributed.

```sh
mkdir -p runs
for v in v15 v16 sensitive
do
  python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_$v.csv --version "$v"
  python -m benchmarks.real.temporal_eval openings data/round runs/openings_$v.csv --version "$v"
  python -m benchmarks.real.temporal_eval normal data/normal runs/normal_$v.csv --version "$v"
done
for v in v15 v16
do
  python -m benchmarks.real.temporal_eval rear data/rear runs/rear_$v.csv --version "$v"
  python -m benchmarks.real.temporal_eval fresh data/fresh runs/fresh_$v.csv --version "$v"
  python -m benchmarks.real.advance_eval data/tad runs/tad_$v.csv --version "$v"
done
python -m benchmarks.real.screen_eval data/tad runs/screened.csv
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v16
for mode in temporal advance sensitive
do
  python -m benchmarks.real.recovery_eval holdout data/round runs/speed_$mode.csv --"$mode" --timing --fast
done
python -m benchmarks.social runs
```

The ranker has a [separate training command](../docs/advance.md). The archive includes both pre-replay and final hashes. After the initial replay the timing harness gained a sensitive option and evaluator imports were sorted. Inference weights and policy sources remained unchanged.
