# OpenSight 0.19.0 · How early, and how often?

[0.18 results](RESULTS-0.18.0.md) · [Decision rules](../docs/anticipation.md) · [Per-file measurements](real/v19) · [Offline audit](real/anticipation_report.py)

**The three targets were not achieved together.** On the development set, both grades together reached 34/51 early events and flagged 3/66 normal files. On new time ranges at familiar sites, they flagged 25/72 controls. Filtering to verified reports reduced that to 3/72 and lost 30 early events on the development set. The unchanged default guard is separate.

All columns use fixed-camera guarded mode. Junction uses `--junction`, both grades use `--anticipate`, and verified only adds `--verified-only`. Count a file or window once if any collision report qualifies, before notification cooldown and without `--confirm-pair`. Diagnostics do not count. Each file starts a separate session. Times, labels and participant marks are available only to the scorer. The input manifests and point estimates were recorded before scoring. Model and policy hashes were recorded before the new-input 0.19 replay. Older examples informed development, including unsuccessful attempts to train a more selective ranker. The released ranker uses the existing weights.

## Early warnings at roundabouts

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. All available category C files had already been used. These 51 [development events](real/v14/holdout.csv) have influenced policy selection since 0.14. Category A negatives also informed training. An early hit requires any collision alert in **[start − 1.5 s, start)**. Lead is start minus the earliest qualifying time. This criterion allows very short leads and unrelated alerts.

| Measure | Junction | Both grades | Verified only |
|---|---:|---:|---:|
| Early | 4/51 | 34/51 | 4/51 |
| At least 0.5 s early | 2/51 | 28/51 | 2/51 |
| At least 1 s early | 1/51 | 18/51 | 1/51 |
| First 3 s flagged when onset ≥5 s | 0/24 | 13/24 | 0/24 |
| Separate B/D first 3 s flagged | 0/34 | 1/34 | 0/34 |
| Whole normal videos flagged | 0/66 | 3/66 | 0/66 |
| TAD normal files flagged | 6/127 | 6/127 | 6/127 |
| TAD accident files flagged anywhere | 1/16 | 1/16 | 1/16 |

With both grades, 12/17 vehicle-contact descriptions had an early alert. Of 17 missed early windows across all descriptions, seven had only late reports within the event, seven were silent, one had reports only outside the interval and two started at time zero. The highest-scoring early pair matched the later point marks in 5/19 cases versus 1/19 with Junction. The 13/24 early nuisance flags show why a timing hit can be misleading. The [TAD](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) regression uses [file labels](real/v16/tad.csv) on 56,752 frames. Only six of 111 training normals and zero of 16 test normals triggered.

## New footage and independence limits

### Carmel

[Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [93 windows](real/v19/carmel.csv) exclude all 0.17 and 0.18 camera/shard combinations. Sites recur. Each window contains 200 JPEG images at 320×180, approximately 10 Hz, with original timestamps, gaps ≤250 ms, and a digest over timestamps and compressed images. Selection used seed 1919 per camera, one window per shard. Controls came from every thousandth index row starting at 400, with no anomaly label within 16 seconds of the center. An unlabeled hazard remains possible.

| Video windows | Junction | Both grades | Verified only |
|---|---:|---:|---:|
| Monon / Elm controls flagged | 0/24 | 0/24 | 0/24 |
| Rangeline / 116th controls flagged | 2/24 | 12/24 | 2/24 |
| Rangeline / Medical controls flagged | 1/24 | 13/24 | 1/24 |
| All new controls flagged | 3/72 | 25/72 | 3/72 |
| Frames with alerts on new controls | 4 | 485 | 4 |
| Strong cutoff, 1.5 s before label start | 0/21 | 18/21 | 0/21 |
| Strong cutoff, anywhere | 3/21 | 21/21 | 3/21 |
| Previous 0.18 controls flagged | 2/72 | 33/72 | 2/72 |

Label 18 is a strong cutoff. Its timestamp marks the start of an anomalous object's interval. **18/21 cannot establish crash recall.** Even within the same 1.5 s interval before an arbitrary control center, 13/72 controls triggered. The verified-only pooled control rate is 3/72, with a descriptive 95% Wilson interval of 0.01427080746692518 to 0.11549276741316111. One camera still exceeded 5%. The sites and overlapping sources limit independence.

A [similarity screen](real/v19/nearest.csv) against earlier Roundabout-TAU clips found 16/21 cutoff windows and 8/72 controls with a five-frame mean absolute grayscale difference below 2 at 48×27. These may reuse earlier footage. Excluding these windows after scoring leaves 23/64 controls flagged with both grades and 3/64 with verified only. The five remaining cutoff labels had five early alerts with both grades and zero with verified only. This exploratory exclusion cannot establish independence. A separate verified-only replay of all 51 development files and all 93 new windows matched the filtered alert timestamps exactly.

### Side impacts

The [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) [manifest](real/v19/manifest.csv) includes 96 distinct hashes and 96 distinct 11-character source keys within this batch. Metadata was shuffled with seed 1919. Of the 36 additional impacts, **seven** had unused keys, four sideswipes and three T-bones with just 52 pre-impact frames in total. The other 29 were new filenames from previously encountered keys with at least 1.5 seconds of history. They may include related incidents. Sixty other unused keys supplied two-second openings of single-vehicle crashes at least four seconds from the start. These are short proxy controls.

We decoded 2,570 pre-impact frames and 1,914 control frames at source resolution. A hit must fall inside the annotated impact region in **[impact − 1.5 s, impact)**. The highest-scoring pair in that interval must also match both points for joint credit. The assistant visually estimated [points](real/v19/anchors.csv) on pre-impact crops closest to 0.23 s and, where usable, 0.60 s before impact. No independent annotator verified them. The [matching rule](real/pair_report.py) allows either order, including at the second mark, so a within-pair swap can pass.

| Measure | Junction | Both grades |
|---|---:|---:|
| Localized, unused source keys | 0/7 | 0/7 |
| Localized, related source keys | 11/29 | 11/29 |
| Localized with ≥0.5 s lead | 7/36 | 8/36 |
| Both vehicles representable | 15/27 | 15/27 |
| Top pair and location correct | 10/27 | 10/27 |
| Same pair at both marks and location correct | 9/18 | 9/18 |
| Control openings flagged | 0/60 | 0/60 |
| Earlier side regression localized | 15/32 | 16/32 |
| Earlier side pair and location correct | 11/24 | 12/24 |
| Earlier rear regression localized | 2/9 | 2/9 |

Of 25 misses, ten had no proposal, eight had an in-region proposal without a matching warning and seven had proposals only outside the region. None of the top alarms on marked cases involved a bridged ID. The fresh data show no gain in correct crash pairs. A separate seeded sample of [32 HWID12 side clips](real/v19/hwid.csv) from [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) produced zero notifications in both modes across 5,349 frames. Moving views, edits, possible duplicates and file-level labels make this a stress test. The earlier nine marked rear clips retained four correct pairs.

## Identity during overlap

The [0.18 protocol](RESULTS-0.18.0.md#identity-through-overlap) defines overlap as at least 20% of the smaller labeled box. For an episode we require two consecutive overlapping frames and both vehicles labeled immediately before and after. Missing detections stay in the denominator. Overlap approximates occlusion. These tracking labels cannot establish collision identity.

| UA-DETRAC, 39 earlier scenes at 960×540 | Junction | Both grades |
|---|---:|---:|
| Vehicles matched at IoU ≥0.5 | 42761/62105 | 43366/62105 |
| Both overlapping vehicles matched | 6838/22783 | 6930/22783 |
| Both IDs stable from preceding frame | 6578/22783 | 6674/22783 |
| ID switches within 0.5 s | 49 | 64 |
| Both IDs preserved across an episode | 34/135 | 35/135 |
| Both IDs uninterrupted through overlap | 32/135 | 33/135 |

Only 53/135 episodes had both tracks at entry in either version. RoundaboutHD, four views at one site resized to 1280×720, improved from three to four pairs at entry but retained both IDs through **0/14** episodes in both versions.

## CPU measurements

Apple M5 Pro, 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0, Rust 1.101.0. We retimed both versions in separate sequential passes on the 51 development files through event end + 0.5 s. Four detector threads, one OpenCV thread, width capped at 1280, one-frame prefetch and parallel depth. Elapsed time includes decode, resize, inference, tracking and report generation. Initialization, drawing, encoding, writing and delivery are excluded. Pooled FPS divides total frames by total wall time.

| Policy | Frames | Elapsed ns | Pooled FPS | Files above 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Junction | 11558 | 145637233459 | 79.36157344854965 | 24/51 | 3131 |
| Both grades | 11558 | 124896647498 | 92.54051434955515 | 32/51 | 2042 |

The 25 files at 320×180 pooled 57.894185582403864 FPS. Three 1920×1080 and 23 3840×2160 sources pooled 103.49956057962892 and 101.56200986431567 FPS after resizing. Content and host load differ. The Rust-only median for 128 metric centers across three runs of 600 steps was 5009.428203075774 before and 7338.268147436227 FPS after. This microbenchmark does not exercise the new tree evaluator. The separate review demo rendered and encoded at 21.124120048374234 FPS under concurrent load.

## Reproduce

Run `python -m benchmarks.real.anticipation_report` without video dependencies to validate the committed tables. CI runs this audit. For inference, prepare the [models](../README.md#run-the-radar) and use the [previous input layouts](RESULTS-0.18.0.md#reproduce). Supply the listed media under its original terms. Store the 96 ACCIDENT files directly in data/unseen, metadata-real.csv in data/metadata and the HWID12 files in data/hwid. The new OTA windows have their own directory.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/new --archives data/ota --v19
python -m benchmarks.real.selective_data data/new --v19 --prior data/round data/normal --output runs/nearest.csv
python -m benchmarks.real.anticipation_eval new data/new runs/new.csv --policy anticipate
python -m benchmarks.real.anticipation_eval old data/old runs/old.csv --policy anticipate
python -m benchmarks.real.anticipation_eval crash data/unseen runs/crash.csv --policy anticipate --metadata data/metadata
python -m benchmarks.real.anticipation_eval hwid data/hwid runs/hwid.csv --policy anticipate
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout.csv --version v19
python -m benchmarks.real.temporal_eval normal data/normal runs/normal.csv --version v19
python -m benchmarks.real.temporal_eval openings data/round runs/openings.csv --version v19
python -m benchmarks.real.temporal_eval rear data/rear runs/rear.csv --version v19
python -m benchmarks.real.temporal_eval fresh data/fresh runs/fresh.csv --version v19
python -m benchmarks.real.advance_eval data/tad runs/tad.csv --version v19
python -m benchmarks.real.episodes_eval fresh data/fresh runs/episodes_fresh.csv --v19
python -m benchmarks.real.episodes_eval hd data/hd runs/episodes_hd.csv --v19
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v19
python -m benchmarks.real.recovery_eval holdout data/round runs/speed.csv --anticipate --timing --fast
python -m benchmarks.social runs
```

For the previous policy, use `--policy junction`, `--version v18`, `--v18` for junction_eval and `--junction` for timing. Omit the version flag for the original episode comparison. Earlier 0.18 accuracy results were reused for regression tests. Both versions were run on the additional files.
