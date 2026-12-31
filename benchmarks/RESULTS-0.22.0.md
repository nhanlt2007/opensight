# OpenSight 0.22.0 · Fewer alerts and missed early warnings

[Previous release](RESULTS-0.21.0.md) · [Policy details](../docs/consensus.md) · [Per-file measurements](real/v22) · [Offline audit](real/consensus_report.py)

**No setting met all three targets.** Consensus cleared 31 of the 35 flagged control windows in the new Carmel test and added none. Four of 72 still triggered, one more than the target permits. On the roundabout development set it lost 23 early warnings and gained none. Keep the previous policy available for sensitivity comparisons.

Both columns use fixed-camera guarded mode with social and participant tracking. Arc is `--arc` and Consensus is `--consensus`. The default guard is unchanged. Each clip starts a fresh session. We count collision reports before delivery cooldown. Tracking, scoring and thresholds were fixed before evaluating the new footage. The [release](https://github.com/nhanlt2007/opensight/releases/tag/v0.22.0) includes source hashes, test logs and per-input tables.

## Carmel false alarms

We selected 72 new controls and eight near cutoffs from [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The three cameras are familiar. The unit is a 200-frame interval at 320×180 with original timestamps, approximately 10 Hz. A control counts once if **any** collision alert occurs. Unlabeled hazards are possible. A flagged control is a false alarm proxy.

| Normal windows flagged | Arc | Consensus |
|---|---:|---:|
| Monon / Elm | 2/24 | 2/24 |
| Rangeline / 116th | 16/24 | 1/24 |
| Rangeline / Medical | 17/24 | 1/24 |
| New controls | 35/72 | 4/72 |
| New controls excluding possible visual repeats | 34/64 | 4/64 |
| Earlier 0.21 controls replayed | 23/55 | 1/55 |
| Individual reports on 72 new controls | 702 | 8 |

The new control intervals total 1,466,308 ms. The observed Consensus rate was 5.56% with a descriptive 95% Wilson interval of 2.18% to 13.43%. Repeated sites can induce dependence. The prior 55 intervals are reported separately. The earlier Arc logs matched on all 55 inputs.

For the [manifest](real/v22/carmel.csv), shuffle every thousandth index row starting at 350 with seed 2222 per camera, preferring previously unused shards. Exclude anomalies within 16 s of control centers. Keep centers at least 60 s from all 0.17 through 0.21 centers and each other at the same site. Take 100 frames before and 100 starting at the center, in one shard with no gap above 250 ms. Each camera/shard combination occurs once in the new set. Of 80 combinations, 39 were unused. Each digest includes timestamps and compressed JPEG data.

The [visual check](real/arc_screen.py) compared each center with 48×27 grayscale thumbnails from 270 earlier TAU recordings. A mean absolute difference below two over up to five aligned frames flagged eight possible repeats. This check can miss shared footage. The results do not establish generalization to new cameras.

There were no eligible label 19 or 18 windows left under these sampling rules. On eight additional label 17 near cutoffs, Arc alerted in the 1.5 seconds before the label on 6/8 and Consensus on **0/8**. Arc also alerted in 20/72 equivalent intervals before arbitrary control centers, Consensus in 0/72. Cutoff starts are not crash times.

## Early roundabout warnings

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. The [51 events](real/v14/holdout.csv) have influenced development and threshold comparisons. They cannot establish independent crash recall. No new category C camera set was available here. A timing hit requires any collision report in **[onset − 1.5 s, onset)**. Lead is onset minus the first qualifying report time. An unrelated pair can count.

| Measure | Arc | Consensus |
|---|---:|---:|
| Early hit | 37/51 | 14/51 |
| At least 0.5 s of lead | 29/51 | 9/51 |
| At least 1 s of lead | 20/51 | 3/51 |
| Any hit from 1.5 s before onset through event end | 43/51 | 26/51 |
| Highest-scoring early pair matches later point marks | 4/19 | 3/19 |
| First 3 s flagged when onset is at least 5 s | 14/24 | 3/24 |
| Separate B/D openings flagged | 12/34 | 0/34 |
| Whole category A recordings flagged | 19/66 | 1/66 |

We compared motion thresholds and model combinations on development data, including 72 older 0.20 controls. Existing rankers share training examples. Ordinary TAU clips and openings influenced earlier fits. The new filter uses the lower of two margins, repeated pair evidence and a measured decrease in separation. The narrower selection loses genuine signals as well as nuisance alarms.

### Optional pair confirmation

After reviewing the raw results, we replayed all 34 positive inputs through the existing `--confirm-pair` filter. The 8,789 replayed frames reproduced the raw alert times, participant IDs and projected IDs. An input with no raw collision cannot receive one from this filter. It requires at least three reports for the pair spanning 0.16 to 0.40 s, including two direct observations.

With `--consensus --confirm-pair` the new controls fell to **1/72** (one at Monon / Elm). Early warnings fell to **6/51**. This is a secondary analysis on the same inputs. The CPU measurements below use the unfiltered policy.

## Vehicle identity through overlap

We ranked 22 eligible [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac) sequences by annotated overlap count in frames 1251–1375. Both versions processed the [top 12](real/v22/later.csv), totaling 1,500 additional frames at 960×540. These are new time ranges on known cameras. An overlap covers at least 20% of the smaller labeled box. An episode requires two or more consecutive overlapping frames with both vehicles labeled immediately before and after. Matches require IoU ≥0.5. A missing track counts against continuity.

| New frames | Arc | Consensus |
|---|---:|---:|
| Matched vehicles | 15,633/22,480 | 15,975/22,480 |
| Both vehicles matched during overlap | 4,299/10,425 | 4,492/10,425 |
| Both IDs stable from the previous frame | 4,181/10,425 | 4,373/10,425 |
| ID switches within 0.5 s | 25 | 21 |
| Both IDs present at entry | 25/63 | 28/63 |
| Both IDs preserved at exit | 18/63 | 18/63 |
| Both IDs uninterrupted | 14/63 | 15/63 |
| Collision reports on tracking footage | 3 | 3 |

One previously missed exit succeeded and one previous success failed. On the earlier 751–875 regression the exit count rose from 49/164 to 53/164, while ID switches rose from 24 to 26. Overlap is a proxy for occlusion. Stable IDs alone cannot establish which vehicles collided.

## Crash transfer

The [20 additional ACCIDENT clips](real/v22/manifest.csv) have [published impact times and regions](https://www.kaggle.com/datasets/picekl/accident). We checked for filenames absent from previous result tables, with at least 1.5 s before impact. Source recordings are related to earlier inputs. We stopped before the annotated impact frame. Localization requires a warning point inside the supplied impact rectangle during the last 1.5 s. These labels do not specify vehicle IDs.

| Additional CCTV footage | Arc | Consensus |
|---|---:|---:|
| Any early report | 9/20 | 11/20 |
| Localized T-bone | 8/18 | 10/18 |
| Localized head-on | 0/2 | 0/2 |

On the previous [side-impact regression](real/v20/manifest.csv), both localized 8/24 and flagged 0/60 control openings. Correct top pair plus location improved from 3/15 to 4/15, and from 2/13 to 3/13 when both marks had to match. These are approximate point marks without independent human verification. The matcher permits an ID swap within the pair. The rear-end regression retained the same 4/9 correct pairs.

The [24 additional TAD files](real/v22/additional.csv) come from the accident training partition of the [TAD benchmark](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench). Seed 2222 sampled 24 of the remaining 101 paths. Paths and file hashes are disjoint from the earlier TAD screens and evaluations. On 10,905 frames Arc flagged 3/24 files, Consensus 7/24. File labels allow any report anywhere in the video. They cannot measure early recall, identify participants or exclude shared source footage.

## CPU throughput

Apple M5 Pro with 15 physical cores, macOS 27.3.1, CPython 3.13.14. Both runs used 51 development videos, four detector threads, one OpenCV thread, one-frame prefetch and parallel depth. Inputs were resized to at most 1280 pixels wide. The timer includes decode, resize, detection, optical flow, depth, tracking and report generation. It excludes model startup, HUD, encoding, output and notification delivery. Pooled throughput divides total frames by elapsed seconds. The two sequential passes were taken at different times under uncontrolled host load.

| Policy | Frames | Elapsed ns | Pooled FPS | Files over 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Arc | 11,558 | 126305644249 | 91.50818293768775 | 27/51 | 2055 |
| Consensus | 11,558 | 132142206253 | 87.46637677496474 | 26/51 | 2243 |

For 128 tracks the median Rust metric tracker speed over three 600-step passes was 7196.8651606858475 FPS before and 5754.135845077564 after. No Rust tracking implementation changed. This microbenchmark excludes camera processing and policy scoring.

## Reproduce

Run `python -m benchmarks.real.consensus_report` for the standard-library audit of the committed CSVs. CI checks both the new and earlier ledgers. For video inference, prepare the [models](../README.md#run-the-radar), obtain the source footage under its own terms, and follow the [earlier input layout](RESULTS-0.21.0.md#reproduce). MIT covers the code. OTA has noncommercial restrictions.

Use data/round for all TAU clips, including both the 0.13 and 0.14 manifests, and data/normal for category A. Supply annotations.csv and img01251.jpg through img01375.jpg in each data/later/SEQUENCE_NAME, and frames 751–875 for the 0.20 sequences in data/earlier. Place the [additional ACCIDENT files](real/v22/manifest.csv) in data/additional. The 0.20 regression uses data/unseen. Store metadata-real.csv in data/metadata. Supply original OTA archives in data/ota. The commands below write to a separate runs directory.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/windows --archives data/ota --v22
python -m benchmarks.real.selective_data data/windows --archives data/ota --v21
python -m benchmarks.real.arc_screen data/windows runs/thumbs runs/nearest.csv --prior data/round data/normal --v22
python -m benchmarks.real.consensus_eval carmel data/windows runs/carmel_results.csv
python -m benchmarks.real.consensus_eval prior data/windows runs/prior_results.csv
python -m benchmarks.real.consensus_eval accident data/additional runs/accident_results.csv --metadata data/metadata
python -m benchmarks.real.consensus_overlap data/later runs/later_results.csv
python -m benchmarks.real.consensus_overlap data/earlier runs/earlier_results.csv --earlier
python -m benchmarks.real.arc_transfer data/extra runs/additional.csv --prepare data/tad.zip --v22
python -m benchmarks.real.arc_transfer data/extra runs/additional_results.csv --v22
python -m benchmarks.real.anticipation_eval crash data/unseen runs/regression_results.csv --metadata data/metadata --v20 --policy consensus
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_v22.csv --version v22
python -m benchmarks.real.temporal_eval openings data/round runs/openings_v22.csv --version v22
python -m benchmarks.real.temporal_eval rear data/rear runs/rear_v22.csv --version v22
python -m benchmarks.real.temporal_eval normal data/normal runs/normal_v22.csv --version v22
python -m benchmarks.real.converge_confirm data/windows data/round runs/confirmed.csv --v22
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v22.csv --consensus --timing --fast
python -m benchmarks.social runs
```

Use `--version v21`, `--policy arc` or `--arc` for the corresponding older runs. Timing was repeated for both policies. The 0.21 TAU and earlier ACCIDENT results use archived per-file data. On the new inputs both policies processed the raw recordings. Sort by filename and policy before comparing sharded outputs. Small numeric differences can alter tracking and thresholds.
