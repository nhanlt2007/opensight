# OpenSight 0.13.0 · Roundabout alarms and missed incidents

[Previous results](RESULTS-0.12.0.md) · [Decision rules](../docs/circulation.md) · [Video ledgers](real/v13)

**The stricter guard missed more incidents.** On 32 separate roundabout event recordings the number with a warning around the event fell from 21 to 6. Only three had a warning in the 1.5 seconds before the annotated start. The low false-alarm rate on familiar footage is unsuitable as evidence of safety.

The default `guarded` path checks local motion and vehicle-pair evidence and applies the new circulation filter on fixed cameras. For the ACCIDENT comparison, `review` rescores the same motion peaks and metric contacts at a threshold of 0.5, adding 0.5 for a contact within 0.08 normalized image distance. This is an offline sensitivity comparison. The Roundabout-TAU results below use guarded mode.

## Roundabout-TAU

| Recording group | 0.12 | First trial | 0.13 default |
|---|---:|---:|---:|
| Normal, at least one raw collision alarm | 44/66 | 6/66 | 1/66 |
| C, event window | 20/30 (8 early) | 8/30 (2 early) | 6/30 (2 early) |
| C subset with rear-end description | 6/9 (2 early) | 3/9 (0 early) | 3/9 (0 early) |
| B, event window | 7/12 (2 early) | 1/12 (0 early) | 1/12 (0 early) |
| D, event window | 9/12 (2 early) | 2/12 (0 early) | 1/12 (0 early) |

A normal file counts once if any raw imminent-collision alert appears at any point before notification cooldown. The 66 full category A files contain 26,219 frames. The raw counts fell from 658 to 10 in the first trial and 2 in the final run. On the 28 files used in fitting the camera model, 0 triggered in the final replay. On the remaining 38, 1 triggered. **All 66 were used in development or error analysis.** The first trial triggered on 6/38 outside fitting. We inspected those errors, required repeated pair evidence and suppressed a narrow class of motion warnings where the only pair clearly misses. The final 1/66 is a regression result. No additional A videos were available in this archive. The remaining false alarms were on `frames-000000_s3859_n421.mp4` at 19.0 and 19.1 seconds for image IDs 67 and 40. Both automatic and forced roundabout CLI runs reproduced them.

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) provides event intervals. For categories B, C and D, a file counts if any alarm occurs from 1.5 seconds before the annotated start through the annotated end. Early means the half-open interval before the start. Timing alone cannot verify impact, exact lead or which vehicles were involved. The first replay used 24 randomly selected C files, 12 B, 12 D and six more C files identified by rear-end descriptions, including nine rear-end descriptions in total. Categories B and D are excluded from the normal denominator. Another 40 category C recordings supplied weak labels during training. [Initial plan](real/v13/round_plan.csv) · [First trial](real/v13/trial) · [Final replay](real/v13/round_auto.csv).

### Independent file check after the revision

The [second selection](real/v13/check.csv) used seed 131313 to sample 32 further C clips with start at or after 5 seconds. We froze the decision code before scoring. File hashes and names are distinct from development and the first replay. Intersections and viewpoints may overlap. Both versions processed the same 9,910 frames. The system sees pixels and timestamps, without interval labels. For all B, C and D recordings, we preserve frame cadence, cap width at 1,280 pixels and stop at the end of the file or 0.5 seconds after the labeled interval. Normal recordings use native dimensions.

| Separate C recordings | 0.12 | 0.13 |
|---|---:|---:|
| Alarm during first three seconds | 8/32 | 1/32 |
| Alarm in final 1.5 seconds before annotated start | 15/32 | 3/32 |
| Alarm around the event, including the event itself | 21/32 | 6/32 |

The first three seconds are only a pre-event control. These files contain incidents and cannot substitute for an independent normal set. The [earlier policy](real/v13/check_v12.csv) is available with `--v12` for comparison with [the new one](real/v13/check_auto.csv).

The separate HWID12 regression used 99 previously seen full recordings and 25,622 frames. The number flagged changed from 0 to 5 in the first trial and 0 in the final run. Rates depend on duration, viewpoint and traffic density. No rate is guaranteed at a new site.

## Crash localization and identity

[ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) supplies an impact frame and rectangular image region. Inference stops before impact. A positive requires at least one raw collision point inside that region with a lead greater than zero and at most 1.5 seconds. The earliest qualifying alert gives the lead. This definition allows a warning milliseconds before impact. It does not require a full 1.5 seconds of advance notice.

| Cohort and criterion | 0.12 | 0.13 |
|---|---:|---:|
| New side-impact files, correct location | 23/32 | 23/32 |
| Same, location and at least 0.5 s lead | 18/32 | 17/32 |
| Same, location from a two-ID alarm | 21/32 | 21/32 |
| Top pair matches both vehicle centers | 12/24 | 12/24 |
| Top pair and its location both match | 11/24 | 11/24 |
| Same IDs at both marked times and correct location | 4/13 | 4/13 |
| Supplementary rear-end files, correct location | 4/9 | 4/9 |
| Same, correct location and at least 0.5 s lead | 3/9 | 3/9 |
| Same, top pair and location both match | 3/7 | 3/7 |
| Supplementary roundabout side impacts, correct location | 0/2 | 0/2 |
| Opening three seconds of 16 single-vehicle clips with impact at or after 5 s, any alarm | 3/16 | 3/16 |

The [manifest](real/v13/manifest.csv) separates 32 new T-bones, 16 controls and 11 supplementary clips. Previously unused 11-character source prefixes and file hashes screen the first two groups. The new groups were selected by shuffling metadata with seed 1313, filtering for at least 1.5 seconds of context on impacts and five seconds on controls. The source includes multiple official splits. This is a project holdout with no guarantee of geographic independence. The two supplementary groups can share older source footage and include multiple excerpts of the same source. The first-pass results were visible during the confirmation revision. Exact label times and boxes never enter the detector. These excerpts cannot establish sensitivity across all crash types.

At 23/32, side-impact localization is 71.875%. The descriptive exact 95% binomial interval spans 53.25% to 86.25% assuming independent files. The sample cannot establish a lower bound above 60%. Of nine misses, two lacked a pair proposal, three had proposals outside the region and four had an unconfirmed proposal in the region. Four of the five missed rear impacts lacked proposals. The remaining one had an unconfirmed proposal. A threshold change alone cannot create missing detections. Review localized 29/32 side impacts and 6/9 rear impacts but also alerted on all 16 opening excerpts.

[Anchor points](real/v13/anchors.csv) are AI readings from image crops, recorded before replay without independent human verification. The nearer frame targets about 0.4 seconds before impact, shortened for very short clips. The earlier frame targets 0.9 seconds. Each distinct ID must contain its corresponding marked center within a normalized center distance of 0.5 using box width and height as defined by [match](real/pair_report.py), allowing either assignment. The highest-evidence two-ID alarm in the window is scored. A missing alarm counts as a miss on a marked case. Clips with unreadable centers are excluded from identity counts. Only 19/24 marked side impacts had any compatible pair at the anchor.

On four marked side impacts with a bridged ID in any in-window pair alert, the highest-ranked pair and point matched twice. One marked rear-end case met that bridge condition and matched. These are model-selected subsets. A bridge is only a proxy for occlusion. The overlapping-object check used 3,000 frames in 24 prior UA-DETRAC scenes. Both vehicles matched in 915/2,392 overlap observations and 858 retained stable IDs under the evaluator. There were 24 identity switches. Tracking counts were unchanged from 0.12. The new logic acts on alarms.

### Examples to inspect

* In `s80RaghtMRk_04` the alarm used IDs 7 and 6, including a projected ID 7. Both the location and pair matched.
* In `QQ3MyzcyOL4_00` an alert localized the impact but the top pair failed the identity check. In `8uCJX3Qp78g_00` the top IDs matched but their point missed the region.
* In `c_fIpDR79Wo_00` lead declined from 0.6673333333333336 to 0.36703333333333354 seconds. Additional checks can delay warnings.

## CPU timing

Apple M5 Pro, macOS 27.3.1, Python 3.13.14, Rust 1.101.0 release, OpenCV 5.1.0 and ONNX Runtime CPU 1.32.0. Four detector threads and one OpenCV thread. Each timed pass decodes source frames and computes guarded reports. Setup, drawing, writing JSONL and encoding are excluded. The scoring jobs used two detector threads and ran separately from the serial timing passes. Timings check alarm counts against the scored ledgers.

| Run | Pooled FPS | Clips above 60 FPS | Frames over 1/60 s | p95 ms |
|---|---:|---:|---:|---:|
| 0.12 side impacts | 70.13540704541711 | 23/32 | 1013/3593 | 49.3418334 |
| 0.13 side impacts | 65.77577396214365 | 23/32 | 1132/3593 | 51.0758912 |
| 0.13 side impacts repeat | 65.69027324536516 | 23/32 | 1140/3593 | 51.3034836 |
| 0.13 every tenth normal roundabout file | 90.26162382318186 | 6/7 | 691/3457 | 24.721725 |

Side-impact frame widths were 480–2,400 pixels and heights 360–1,332. The roundabout sample used seven complete recordings in manifest order, widths 320–1080 and heights 180–720. Pooled FPS divides all frames by total wall time. It does not describe tail latency or rendered video speed. [Timing by recording](real/v13/round_speed.csv).

The 128-object Rust metric benchmark measured 4641.42447049798 median FPS before and 4049.6556081753556 afterward. Rust code and its PyO3 interface are unchanged. The new checks run in Python. The separate 200-frame review demo encoded MP4 at 28.506519564386338 FPS during concurrent testing. Rendering and export can fall well below 60 FPS.

## Reproduce

Use the [quickstart](../README.md) for model setup. The [training notes](../docs/circulation.md) cover feature extraction. The [offline report](real/junction_report.py) uses only the Python standard library. CI checks ledgers and recomputes the top-pair matches without downloading the datasets. It does not run the full video benchmark.

```sh
cargo test --locked
python -m pytest -v
python -m benchmarks.real.junction_report
```

For new replays obtain the named files from their respective sources under the upstream terms. Keep the original basenames. Put ACCIDENT metadata-real.csv in data/metadata, the 59 clips in data/v13/unseen, A files in data/normal and the other Roundabout-TAU clips in data/round. Use the HWID12 filenames in [the earlier manifest](real/v10/final/manifest.csv) and UA-DETRAC scene directories matching [the evaluator](real/overlap_eval.py). The ledgers contain hashes and measurements. No crash footage is included.

```sh
mkdir -p runs
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/before.csv --v12
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/after.csv
python -m benchmarks.real.circulation_eval data/normal data/round runs/round-before.csv --mode v12
python -m benchmarks.real.circulation_eval data/normal data/round runs/round-after.csv
python -m benchmarks.real.circulation_eval data/normal data/round runs/check-before.csv --check --mode v12
python -m benchmarks.real.circulation_eval data/normal data/round runs/check-after.csv --check
python -m benchmarks.real.highway_eval data/highway runs/regression.csv
python -m benchmarks.real.overlap_eval data/ua runs/overlap.csv --v13
python -m benchmarks.real.measure_crashes data/v13/unseen runs/before.csv --v12
python -m benchmarks.real.measure_crashes data/v13/unseen runs/after.csv
python -m benchmarks.real.measure_roundabouts data/normal
```
