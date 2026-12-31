# OpenSight 0.23.0 · Repeated approaches on fixed cameras

[Previous results](RESULTS-0.22.0.md) · [How the policy works](../docs/sustained.md) · [Measurements](real/v23) · [Offline audit](real/sustained_report.py)

**Sustained recovered two early warnings but lost one correct top pair.** It also increased Carmel control flags from 3/90 to 9/90. It missed 35 of 51 development events before onset. The new policy remains optional. Choose `--consensus` for the 0.22 comparison and `--sustained` for 0.23. Both use fixed-camera guarded mode, participants and social cues. Each input starts a fresh session. Counts include collision reports before notification cooldown. The default guard and Rust tracker are unchanged.

## Carmel controls

Both policies processed 21,200 frames in 106 previously unused time windows from three **known** cameras. [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8) is by H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Each interval has 200 frames at 320×180 with original timestamps near 10 Hz. The 90 controls span 1,833,289 ms. Any collision report flags the entire control once. Unlabeled hazards are possible.

| Control windows flagged | Consensus | Sustained |
|---|---:|---:|
| Monon / Elm | 1/30 | 1/30 |
| Rangeline / 116th | 0/30 | 6/30 |
| Rangeline / Medical | 2/30 | 2/30 |
| All three sites | 3/90 | 9/90 |
| After screening possible repeats | 3/83 | 9/83 |
| Individual reports | 5 | 11 |

Sustained flagged 9/90 controls (10.00%). The descriptive 95% Wilson interval is 5.35% to 17.92%. The pooled target requires at most four flagged controls. At each individual site it permits at most one out of 30.

The [manifest](real/v23/carmel.csv) fixes the inputs. For each site, shuffle candidate indices with seed 2323 and prefer previously unused shards. Controls start from every thousandth index row beginning at 850 as candidate centers. Keep 100 frames before and 100 starting at the center, in one shard, with no gap above 250 ms. Exclude anomalies within 16 seconds of a control center. Require at least 60 seconds between centers at the same site, including samples from 0.17–0.22. Each camera/shard combination appears once, 24 of 106 are new. The digest includes JPEG data and timestamps.

The [visual repeat check](real/arc_screen.py) used 48×27 grayscale thumbnails from 270 TAU MP4 files. Seven controls had a mean absolute difference below two over up to five aligned frames. Both the full and screened results are shown. This cannot exclude all shared footage. Wilson intervals are descriptive because windows at the same site may be correlated.

The sampling rules left no eligible label 18 or 19 windows. On 16 additional label 17 near cutoffs, Consensus reported 2/16 and Sustained 1/16 in the 1.5 seconds before the label. In the same interval before arbitrary control centers the counts were 1/90 and 2/90. A near cutoff is a separate event category with no labeled impact.

### Stricter notifications

All six additional control flags occurred at Rangeline / 116th. After observing the raw results, we replayed all 43 inputs with collision reports through the existing `--sustained --confirm-pair` filter. The replay checked 10,674 frames for identical raw report times, IDs and projected participants. The filter cannot create alerts on negative inputs. It needs three reports spanning 0.16–0.40 seconds with at least two direct observations.

Only **1/90 controls** remained flagged (Monon / Elm). Early warnings fell to **8/51**. This secondary comparison uses the same footage. The throughput figures below use the unfiltered policy.

## Roundabout warnings

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. The [51 events](real/v14/holdout.csv) and 72 older Carmel controls from 0.20 informed development. The historical filename “holdout” is retained for compatibility. The current test does not establish independent crash recall. Policy code and manifests were hashed before the new evaluations. No new crash camera cohort was available.

An early hit is any report during **[onset − 1.5 s, onset)**. Lead is onset minus the first qualifying report time. Even a report about an unrelated pair can count. For the marked subset, the highest-scoring early pair must also match two later point annotations in either order. Missing alerts count as misses.

| Metric | Consensus | Sustained |
|---|---:|---:|
| Early warning | 14/51 | 16/51 |
| Lead ≥0.5 s | 9/51 | 11/51 |
| Lead ≥1.0 s | 3/51 | 5/51 |
| Any report from 1.5 s before onset through event end | 26/51 | 27/51 |
| Correct early top pair at later marks | 3/19 | 2/19 |
| First 3 s flagged when onset ≥5 s | 3/24 | 4/24 |
| Separate B/D openings flagged | 0/34 | 0/34 |
| Category A recordings flagged | 1/66 | 3/66 |

The gains were Car-Car-PE-Gray-96TH-10-31-25 and Car-Rndbt-Rangeline-136TH-1-2-26. Neither adds a verified early pair. In CarR3, a new single high-scoring candidate displaced the correct pair from the top rank. Using the separate [review tool](real/pair_review.py) after inspecting that failure restored the marked count to 3/19. Both policies then made seven selections. This secondary analysis requires a supplied onset and is excluded from the live results.

## Overlap and tracking

Both versions ran on [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) test frames 1401–1525 at 960×540. The [12 sequences](real/v23/later.csv) with the most annotated overlaps among 17 eligible sequences provided 1,500 new frames from familiar cameras. An overlap covers at least 20% of the smaller box. Matching requires IoU ≥0.5. An episode has at least two consecutive overlapping frames and both vehicles labeled immediately before and after. Missing tracks count against continuity.

| Additional frames | Consensus | Sustained |
|---|---:|---:|
| Matched vehicle boxes | 14,376/18,729 | 14,395/18,729 |
| Both vehicles matched during overlap | 3,161/6,848 | 3,176/6,848 |
| Both IDs stable from previous frame | 3,072/6,848 | 3,085/6,848 |
| ID switches within 0.5 s | 12 | 11 |
| Both IDs present at entry | 32/56 | 32/56 |
| Same IDs at exit | 18/56 | 18/56 |
| Both IDs uninterrupted | 17/56 | 17/56 |
| Collision reports on tracking footage | 0 | 1 |

In the 751–875 regression, both kept 53/164 pairs at exit and 47/164 uninterrupted. Switches fell from 26 to 25. These are overlap proxies. Continuity at exit did not improve on either set.

## CCTV impact checks

[ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) supplies timestamps and impact rectangles. Localization requires a warning inside that rectangle during the last 1.5 seconds before impact. Processing stops before the impact frame. The [20 clips](real/v22/manifest.csv) and [24 side impacts](real/v20/manifest.csv) are regressions. Neither set is a new independent crash test.

| Check | Consensus | Sustained |
|---|---:|---:|
| Any early report on 20 clips | 11/20 | 11/20 |
| Correct time and region | 10/20 | 10/20 |
| T-bone subset localized | 10/18 | 10/18 |
| Head-on subset localized | 0/2 | 0/2 |
| Prior side impacts localized | 8/24 | 8/24 |
| Correct region and pair on marked side impacts | 4/15 | 4/15 |
| Correct at both marks with region | 3/13 | 3/13 |

The side cohort has 17 T-bones and seven sideswipes. The [point marks](real/v20/anchors.csv) permit ID swaps within a pair and lack independent human verification. Retrospective review reduced the joint result to 3/15 for both policies.

We also tested the first three seconds of [19 more single-vehicle recordings](real/v23/manifest.csv) with impacts at least five seconds into the file. Both flagged 1/19 openings on 1,039 frames, with 12 individual reports for Consensus and 11 for Sustained. These clips have new filename stems. Seventeen share an 11-character source prefix with earlier data. The other two prefixes are new, which does not prove camera independence. These openings measure nuisance alerts only.

## CPU throughput

Apple M5 Pro, 15 physical cores, macOS 27.3.1, CPython 3.13.14. Four detector threads, one OpenCV thread, one-frame prefetch and parallel depth. Inputs are resized to at most 1280 pixels wide. Timing includes decode, resize, detection, flow, depth, tracking and report creation. Model startup, HUD, encoding, output and notifications are excluded. Pooled FPS divides total frames by the sum of elapsed seconds. The two runs occurred at different times under uncontrolled host load.

| Policy | Frames | Elapsed ns | Pooled FPS | Files over 60 FPS | Steps over 1/60 s |
|---|---:|---:|---:|---:|---:|
| Consensus | 11558 | 136170562619 | 84.87884442644803 | 29/51 | 2483 |
| Sustained | 11558 | 148672738040 | 77.74121975805915 | 21/51 | 3485 |

For 128 objects the Rust metric tracker ran at 7219.351066249422 FPS before and 6089.4254042546245 FPS after, taking the median of three 600-step runs. This measures tracking only. The implementation is unchanged.

In a separate 200-frame demo with the review policy during concurrent test runs, MP4 processing reached 33.33070506836076 FPS and combined MP4 and GIF export reached 21.668261089545172 FPS. The headline guard timing does not describe rendering speed.

## Reproduce

Use `python -m benchmarks.real.sustained_report` from the checkout to audit the saved CSVs with the standard library. CI also checks the earlier results. For inference prepare the [models](../README.md#run-the-radar) and follow the [input layout](RESULTS-0.22.0.md#reproduce). Supply all TAU inputs together in data/round and the OTA archives in data/ota. Use data/later for the 0.23 windows and data/earlier for the 0.20 windows, each with annotations.csv and the original numbered JPEG files per sequence. Put all 63 ACCIDENT videos in data/accident and metadata-real.csv in data/metadata. Source data and weights retain their own licenses. No test footage is included in the release archive.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/windows --archives data/ota --v23
python -m benchmarks.real.arc_screen data/windows runs/thumbs runs/nearest.csv --prior data/round --v23
python -m benchmarks.real.consensus_eval carmel data/windows runs/carmel_results.csv --v23
python -m benchmarks.real.consensus_eval accident data/accident runs/accident_results.csv --metadata data/metadata --v23
python -m benchmarks.real.consensus_eval single data/accident runs/single_results.csv --metadata data/metadata --v23
python -m benchmarks.real.consensus_overlap data/later runs/later_results.csv --v23
python -m benchmarks.real.consensus_overlap data/earlier runs/earlier_results.csv --earlier --v23
python -m benchmarks.real.anticipation_eval crash data/accident runs/side_results.csv --metadata data/metadata --v20 --policy sustained --impacts-only
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_v23.csv --version v23
python -m benchmarks.real.temporal_eval openings data/round runs/openings_v23.csv --version v23
python -m benchmarks.real.temporal_eval normal data/round runs/normal_v23.csv --version v23
python -m benchmarks.real.converge_confirm data/windows data/round runs/confirmed.csv --v23
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v22.csv --consensus --timing --fast
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v23.csv --sustained --timing --fast
python -m benchmarks.social runs
```

Earlier TAU alert tables and the previous side-impact baseline come from 0.22. Both policies were timed again. On all additional inputs both processed raw footage. Use `--version v22` or `--policy consensus` to regenerate single-policy baselines. Sort by name and policy before comparing sharded outputs. Numeric differences across decoders and machines can affect threshold decisions.
