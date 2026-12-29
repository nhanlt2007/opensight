# OpenSight 0.10.0 · Collision location and vehicle identity

[Previous release](RESULTS-0.9.0.md) · [Decision rules and training](../docs/encounter.md) · [Frozen test files](real/v10/final)

**The location improved. Correct identification of both vehicles stayed at 4/18.** Guarded localized 35/64 crashes (54.6875%), below the requested >60%. It flagged 3/99 normal files overall. All three false alarms came from the elevated group, which failed the <5% target.

## Final test on 163 new files

The same two policies ran on 4,533 pre-impact frames (384–1246 pixels high) and 25,622 normal frames (360–1080 pixels high). See the CSV files for native resolution and rate per file. The 0.9 comparison uses the compatibility path. The final configuration and participant marks were fixed before scoring.

| Location in the final 1.5 s | [0.9 guarded](real/v10/final/v09/fresh.csv) | [0.10 guarded](real/v10/final/v10/fresh.csv) | Review |
|---|---:|---:|---:|
| All | 28/64 | 35/64 | 50/64 |
| T-bone | 27/56 | 33/56 | 48/56 |
| Sideswipe | 1/8 | 2/8 | 2/8 |

Guarded gained eight localized hits and lost one. It warned inside the window on 40 files, including five with no warning in the impact region. Only **23/64** had a localized warning at least half a second before impact, up from 19/64. The median qualifying lead among hits was 0.5833333333333335 s. The shortest was 0.038461538461538325 s. Warnings earlier than the window occurred on 15 crashes, up from five.

Of 29 misses, nine files had no pair proposal in the window, eleven had proposals only outside the region and nine had a localized proposal without a localized warning. These categories describe where evidence was lost. A proposal can refer to unrelated vehicles.

| Normal videos with an alarm | 0.9 guarded | 0.10 guarded | Review |
|---|---:|---:|---:|
| [Elevated](real/v10/final/v10/elevated.csv) | 0/22 | 3/22 | 22/22 |
| [Street and other views](real/v10/final/v10/street.csv) | 3/71 | 0/71 | 71/71 |
| [Low light](real/v10/final/v10/lowlight.csv) | 0/6 | 0/6 | 6/6 |
| Total | 3/99 | 3/99 | 99/99 |

The original street alarms in files 125, 929 and 949 disappeared. Two new elevated files (1101 and 1104) had visual pair alarms. File 1087 had a location alarm without an attributed pair. This is a shift in the distribution of errors. Six dim videos with zero failures provide little evidence about future performance.

## Which vehicles were involved?

| [Marked subset](real/v10/final/anchors.csv) | [0.9](real/v10/final/v09/audit.csv) | [0.10](real/v10/final/v10/audit.csv) |
|---|---:|---:|
| Both participants had compatible tracked boxes | 7/18 | 7/18 |
| A visual pair alarm was issued in the window | 5/18 | 4/18 |
| Top pair matched both centers and location | 4/18 | 4/18 |

The same four cases succeeded. In `_GY8RpsMk9o_00`, 0.9 got the location right with a pair that failed the center test. Version 0.10 dropped that alarm and lost the location hit. Eleven cases lacked compatible boxes for both participants at the marked frame. Three more had compatible candidates but no matching alarm. Improving detection and maintaining both tracks are still prerequisites for higher attribution recall. Across all 64 cases, a pair warning landed in the impact region in 21 cases, up from 19. Most of those identities have no reference marks.

## Development and regression checks

The [earlier 159 files](real/v10/manifest.csv) were used to decide whether to adjust the threshold by viewpoint. Before that adjustment, localized hits rose from 28 to 38 of 64, while normal alarms rose from 6 to 8 of 95, all street views. Joint matches rose from 3 to 4 of 21 marked clips. One of two rear-end impacts was localized, with both IDs matched, up from zero. These results belong to the intermediate model.

The [retrospective replay](real/v10/regression/fresh.csv) uses the released model on 48 previously examined crash clips from 0.9. Localized hits rose from 9 to 14, including 1 to 2 of 16 rear-end crashes. Correct top pair and location rose from 0 to 1 on 10 marked rear-end cases. These files are excluded from the final test.

## CPU performance

Apple M5 Pro, macOS 27.3.1, Python 3.13.14, Rust 1.101.0 release, OpenCV 5.1.0, ONNX Runtime 1.32 CPU. [Nine export runs](real/v10/final/speed.csv) include decoding, guarded reports, radar rendering and H.264 output at 1440×720 through encoder flush. The renderer may overlap the next inference. Initialization, JSONL and GIF conversion are excluded. The three timing videos are reused fixtures.

| Input | Median FPS of 3 runs | p95 ms in median run | Frames over 1/60 s |
|---|---:|---:|---:|
| UA-DETRAC 40191, 960×540 | 78.8227934039313 | 32.83878954753163 | 78/200 |
| UA-DETRAC 40871, 960×540 | 80.39271035079258 | 30.757937490852783 | 77/200 |
| HWID12 negative_samples_138, 1280×720 | 80.59155494679759 | 31.53997950721532 | 63/166 |

[All 64 test crashes](real/v10/final/crash-speed.csv) took 62182675542 ns for 4,533 decoded frames and guarded reports, or **72.8981176909681 FPS** pooled. **51/64** clips exceeded 60 FPS. Across all clips, 1129 frames exceeded 1/60 s and p95 latency was 54.173858200000005 ms. Sessions ran sequentially, excluding model and session setup, rendering and disk output. The event count in each clip reproduced the earlier accuracy pass. Throughput above 60 FPS does not guarantee a 16.67 ms deadline.

In a separate synthetic 128-object Rust/PyO3 benchmark (median of three runs, 600 updates each), the legacy rate changed from 4555.8220087114305 to 5149.597082650261 FPS. The calibrated 50-step metric rate changed from 7811.974319228102 to 8555.79859410547 FPS. The Rust implementation was unchanged. This variation includes machine conditions and excludes video and neural inference.

## How we scored the recordings

* **Guarded** is the default fixed-camera policy. It checks pair geometry, local temporal support, scene motion and image appearance. **Review** uses the same motion peaks and metric contacts with a permissive score threshold. The evaluator computes this second policy on the shared evidence. Use it only to search offline.
* **Localized recall** counts a clip once if an imminent-collision point falls inside the labeled impact rectangle with lead in (0, 1.5] seconds. Lead is impact-frame PTS minus warning PTS. Take the longest qualifying lead. The impact frame itself never goes into inference. This window does not require a full 1.5 seconds of advance notice. A wrong pair, an anonymous point or an unrelated warning elsewhere in the clip can coexist with a hit.
* **Normal alarm rate** counts at least one imminent-collision warning anywhere in a complete normal file, divided by the number of normal files. Score raw events before webhook cooldown. Exclude other event kinds. Longer files have more opportunities for a false alarm.
* **Two IDs and location** uses the highest-evidence visual pair warning in the window. Its point must land in the impact rectangle and its two distinct IDs must jointly match two marked centers on the reference frame, in either order. Each center must be within the ellipse inscribed in its corresponding tracked box. A correct candidate that was never issued does not count. The [audit](real/v10/final/v10/audit.csv) stores the boxes, chosen IDs, point and impact rectangle for independent arithmetic checks.
* A single AI annotator inspected crops around the labeled region near −0.9 s, −0.4 s and impact. Centers were marked on the frame nearest −0.4 s before scoring. In the final sample, the first 24 cases include all eight sideswipes and the first 16 T-bones. Six ambiguous cases have empty centers. They remain in the overall recall denominator. Single-frame labels have no independent human review and cannot verify identity throughout a track.

## Sampling and sources of bias

[ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) real test recordings were shuffled with seeds 1010 and 1011 using type quotas and a minimum 1.5 seconds before impact. A new sample may not repeat an older source prefix (first 11 characters). [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) normal paths were sorted and shuffled with seed 606. The ranges [914, 1010) and [1010, 1112) lost one and three duplicate files respectively. View groups were assigned visually from first frames before scoring. Street includes mixed and moving views tested under the fixed-camera policy. Low light is a lighting category, not a camera angle.

The [final manifest](real/v10/final/manifest.csv) shares no filename or SHA-256 with the development or earlier training manifests. Neither new cohort entered model fitting. Separate files can still share events, locations or camera backgrounds. The viewpoint classifier may exploit differences between the two source datasets. The final sample is dominated by T-bones, contains no rear-end or head-on crashes and cannot establish safety across camera angles. No new physical range or trajectory coverage validation was performed.

## Reproduce

Run the first command from a source checkout with Python 3.10+ for the arithmetic checks. For raw replay, follow the [quickstart](../README.md) including model preparation and observe dataset terms. The source material includes actual accidents. The following shell commands keep all generated data outside the shipped tables.

```sh
python -m benchmarks.real.encounter_report
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.context_data data/trial --v10
python -m benchmarks.real.context_data data/release --v10-final
for trial in trial release; do
  flag=--v10-test
  out=runs
  if [ "$trial" = release ]; then
    flag=--release-test
    out=runs/final
  fi
  for version in v09 v10; do
    mode=""
    if [ "$version" = v09 ]; then mode=--v09; fi
    python -m benchmarks.real.visibility_eval data/accident data/$trial "$out/$version" fresh elevated street lowlight "$flag" $mode
    python -m benchmarks.real.pair_audit data/accident data/$trial "$out/$version" "$flag" $mode
  done
done
python -m benchmarks.real.context_data data/check --v09-check
python -m benchmarks.real.visibility_eval data/accident data/check runs/regression fresh --check --retest
python -m benchmarks.real.encounter_report runs --skip-timing
python -m benchmarks.real.measure_crashes data/release/unseen runs/final/v10/fresh.csv > runs/final/crash-speed.csv
python -m benchmarks.social runs/core
python -m benchmarks.real.context_data data/earlier --v09
python examples/demo_video.py --backend metric --no-gif --output runs/highway.mp4
python examples/demo_video.py --backend metric --dense --no-gif --output runs/dense.mp4
python examples/demo_video.py --backend metric --input data/earlier/highway/negative_samples_138.mp4 --no-gif --output runs/720.mp4
```

Repeat the last three commands three times for export medians. Model exports and decoders can vary. [Training steps](../docs/encounter.md) describe both frozen classifiers.
