# OpenSight 0.12.0 · Pair attribution under partial occlusion

[Previous release](RESULTS-0.11.0.md) · [Decision rules and training](../docs/attribution.md) · [Per-file results](real/v12) · [Separate check](real/v12/check)

**Mixed crash localization reached exactly 60%. Rear-end localization stayed at 3/14.** A separate check reached 27/32 on T-bones. The guard failed the all-view false alarm target, with alerts on 44/66 normal roundabout recordings. This research release is unsuitable for driving decisions.

## Which results were independent?

We selected 189 real [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) source files absent from earlier manifests and local video caches. We used distinct SHA-256 hashes and distinct first 11 filename characters across the two new sets. These checks cannot establish unique physical sites or exclude re-encoded events. No test footage entered the [628-file training set](real/v12/development.csv).

1. **Mixed replay** used 85 crashes and 48 pre-incident excerpts. The first frozen trial localized 52/85, scored 10/31 correct top pairs and flagged 21/48 controls. We inspected these failures, prevented the secondary scorer from replacing corroborated contacts and tightened local support. We disclose [the initial trial](real/v12/trial.csv) and treat the final mixed replay as development evidence. The 64 T-bones and four of the rear-end cases use the dataset test split. The other 17 crashes use previously unused files from its train split.
2. **Separate check** used another 32 test-split T-bones and 24 pre-incident excerpts, with the revised policy frozen before scoring. None of the remaining eligible new test sources provided another rear-end case. These results measure transfer to new files of a single crash type. They do not establish rear-end generalization.

All native pre-impact frames were decoded at presentation timestamps. Two detector threads and one OpenCV thread were used for scoring. The impact image was excluded. Guarded is the fixed-camera pipeline with social evidence and participants. Review in these ledgers applies the permissive fusion rule to the same motion peaks and contacts. No cooldown is applied. A hit requires a predicted point inside the labeled rectangle at a lead greater than zero and at most 1.5 seconds. Lead equals impact timestamp minus prediction timestamp. We retain the longest qualifying lead. Anonymous motion can count as a location hit.

| Location metric | 0.11 guarded | 0.12 guarded | Review on 0.12 inputs |
|---|---:|---:|---:|
| Mixed, 6,505 frames | 50/85 | 51/85 | 67/85 |
| T-bone | 45/64 | 46/64 | 57/64 |
| Rear-end | 3/14 | 3/14 | 5/14 |
| Sideswipe | 1/5 | 1/5 | 3/5 |
| Head-on | 1/2 | 1/2 | 2/2 |
| Separate T-bone check, 2,538 frames | 26/32 | 27/32 | 28/32 |

In the mixed cohort two hits were gained and one lost. Hits with at least 0.5 seconds of lead declined from 32 to 31. Among 34 misses, ten had no pair proposal, six only had proposals outside the labeled region and 18 had an unconfirmed proposal inside it. Both policies missed all eight rear-end cases with under 1.5 seconds of context. Of eleven rear-end misses, three had no proposal, three only had proposals outside the region and five had unconfirmed in-region proposals. The separate check gained one hit and retained 17/32 hits at least 0.5 seconds before impact. Its 84.375% location recall has an exact 95% binomial interval of 67.21–94.72% assuming independent files.

## Did the warning identify the right vehicles?

A single AI reviewer visually marked two approximate centers on 31 of the first 48 mixed cases and 21 of 32 check cases before replay. The rest were ambiguous and remain in the location denominators. The reference frame is nearest 0.4 s before impact, shortened to 48% of the available lead on very short clips. A second mark near −0.9 s is available in 14 and 10 cases respectively. There was no independent human validation.

The highest-evidence visual warning in the window must land in the impact rectangle. Each marked center must fall within the inscribed ellipse of a different box for those two IDs at the reference frame. The two-frame check uses the same unordered ID set and cannot detect a swap within it. The scores are approximate and conditional on markability.

| Outcome | 0.11 | 0.12 |
|---|---:|---:|
| Mixed, two compatible tracks at reference time | 18/31 | 18/31 |
| Mixed, top pair and location correct | 11/31 | 12/31 |
| Mixed, correct at both marked times | 6/14 | 6/14 |
| Rear-end, top pair and location correct | 2/11 | 2/11 |
| Separate check, top pair and location correct | 13/21 | 13/21 |
| Separate check, correct at both marked times | 6/10 | 6/10 |

Only one correct top warning used a bridged ID in each set for each version. No gain under occlusion was established. The tracker itself was unchanged. Replaying 3,000 frames at 960×540 from the same 24 UA-DETRAC sequences as 0.11 matched both vehicles in 915/2,392 overlapping pair-frames, retained both IDs in 858 and recorded 24 ID switches over 17,941 links in both runs. Overlap covers at least 20% of the smaller box and is a proxy for occlusion. One new collision alarm appeared in MVI_41063 at frame 124. These sequences lack crash labels.

## False alarms and controls

A file counts once if it has any raw imminent-collision alarm. Other alarm kinds are excluded. The normal sets below are previously used regression data. There is no new independently labeled all-angle normal set. Additional footage from the UA-DETRAC and Roundabout-TAU archives was unavailable due to CDN timeouts.

| Full normal recordings | 0.12 files with alerts |
|---|---:|
| HWID12 elevated | 0/22 |
| HWID12 street and other | 0/71 |
| HWID12 low light | 0/6 |
| HWID12 overall, 25,622 frames | 0/99 |
| [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU) category A, 26,219 frames | 44/66 |

Even keeping only visual pair alerts flagged 27/66 roundabout clips. Different clip durations, traffic and camera distributions make a pooled rate misleading. The following controls are separate files that later show a single-vehicle crash. We use the first four seconds for the mixed replay and three seconds for the check, ending at least two seconds before impact. Existing hazards may be present. The view groups use visual inspection of the first frame. Dim is a lighting group, and roadside includes remaining views.

| Pre-incident controls | 0.11 | 0.12 |
|---|---:|---:|
| Mixed elevated | 10/25 | 10/25 |
| Mixed roadside | 3/8 | 2/8 |
| Mixed dim | 5/15 | 3/15 |
| Mixed overall | 18/48 | 15/48 |
| Check elevated | 3/9 | 4/9 |
| Check roadside | 2/6 | 2/6 |
| Check dim | 1/9 | 1/9 |
| Check overall | 6/24 | 7/24 |

## End-to-end CPU throughput

Apple M5 Pro, macOS 27.3.1, Python 3.13.14, Rust 1.101.0 release, OpenCV 5.1.0 and ONNX Runtime CPU 1.32.0. Four detector threads, one OpenCV thread. Widths ranged from 314 to 2,400 pixels, heights from 192 to 1,352. Each serial replay includes decoding through the guarded report. Setup, drawing, JSONL and disk output are excluded. The benchmark requires the exact per-file alert counts from the corresponding scoring run.

| Pass | Pooled FPS | Clips over 60 FPS | Frames exceeding 1/60 s | p95 ms |
|---|---:|---:|---:|---:|
| 0.11 mixed | 63.263768971268014 | 45/85 | 2146/6505 | 63.2478664 |
| 0.12 mixed | 78.34264270361571 | 69/85 | 1744/6505 | 32.8971002 |
| 0.12 mixed repeat | 91.24587421915204 | 80/85 | 1246/6505 | 25.7192836 |
| 0.12 separate check | 83.34785419287842 | 28/32 | 545/2538 | 33.756751799999996 |

The fixed-camera depth fit is refreshed less often, which can delay recovery after a view change. System load varied across runs. Pooled throughput is not a frame deadline guarantee. The unchanged Rust/PyO3 legacy tracker measured 4912.638347571865 before and 4966.590614092358 FPS after on 128 synthetic objects, median of three 600-update runs. This benchmark omits video processing.

## Reproduction

Run the [quickstart](../README.md). For real replays, obtain the named clips under their respective dataset terms. Place the pinned metadata-real.csv in data/metadata, the two ACCIDENT sets in data/mixed/unseen and data/check/unseen, and the two normal sets in their own directories. The roundabout directory also needs categories.json. Verify dataset hashes before making comparisons. Original videos are excluded from Git.

```sh
python -m benchmarks.real.attribution_report
python -m benchmarks.real.attribution_eval data/metadata data/mixed runs/mixed-before.csv --v11
python -m benchmarks.real.attribution_eval data/metadata data/mixed runs/mixed.csv
python -m benchmarks.real.attribution_eval data/metadata data/check runs/check-before.csv --check --v11
python -m benchmarks.real.attribution_eval data/metadata data/check runs/check.csv --check
python -m benchmarks.real.highway_eval data/highway runs/highway.csv
python -m benchmarks.real.roundabout_eval data/roundabout runs/roundabout.csv
python -m benchmarks.real.overlap_eval data/ua runs/overlap.csv --v12
python -m benchmarks.real.measure_crashes data/mixed/unseen runs/mixed-before.csv --v11
python -m benchmarks.real.measure_crashes data/mixed/unseen runs/mixed.csv
python -m benchmarks.real.measure_crashes data/check/unseen runs/check.csv
```

The first command verifies the shipped ledgers offline. For UA-DETRAC layout and scene IDs see the [previous protocol](RESULTS-0.11.0.md). See the [training recipe](../docs/attribution.md) for the weak supervision, model export and old-file manifest.
