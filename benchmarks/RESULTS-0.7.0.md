# OpenSight 0.7.0 · Rear-end encounters

[Previous release](RESULTS-0.6.0.md) · [Final ledgers](real/v07/final) · [First trial](real/v07) · [Verifier and training](../docs/longitudinal.md)

**Guarded localized 8/64 crashes and flagged 1/44 normal highway clips in the final evaluation.** The goal of over 60% recall was missed. The observed false-alarm fraction was below 5% on this particular set. Repeated camera locations and a small denominator limit that result. This research software is unsuitable for driving decisions.

## Final test on 132 new video files

The [evaluation](real/rear_eval.py) processed 16,601 frames with a frozen model and thresholds. Source names and digests are in the [manifest](real/v07/final/manifest.csv). Each policy used the same frames, visual proposals and geometry. We recovered v0.6 guarded by removing only the new verifier and rear-pair fields before the original decision. Review uses the original permissive score threshold of 0.5 with a possible 0.5 metric bonus. An independent replay checked v0.6 decisions against the earlier ledgers for all 112 historical crashes and 66 normal videos.

| Group | v0.6 guarded | v0.7 guarded | Review |
|---|---:|---:|---:|
| [Localized crashes](real/v07/final/fresh.csv) | 8/64 | 8/64 | 42/64 |
| Correct lead at least 0.5 s | 5/64 | 5/64 | 33/64 |
| Any alert earlier than the scoring window | 1/64 | 2/64 | 62/64 |
| Rear-end | 1/32 | 1/32 | 19/32 |
| T-bone | 5/13 | 5/13 | 12/13 |
| Sideswipe | 0/13 | 0/13 | 6/13 |
| Head-on | 2/6 | 2/6 | 5/6 |
| [Elevated normal clips flagged](real/v07/final/elevated.csv) | 4/44 | 1/44 | 44/44 |
| [Six-second pre-event controls flagged](real/v07/final/control.csv) | 2/24 | 2/24 | 24/24 |

Guarded gained one T-bone hit and lost one. The new hit came just 0.04166666666666652 s before impact. Only one correct alert used the rear route, on a crash the previous rule also found. Its earliest qualifying v0.7 alert led by 0.56 s. The controls exceed 5% flagged, but do not carry a normal label. They end at least three seconds before an annotated impact and may show hazardous motion.

### Why 31 rear-end crashes were missed

A [second pass](real/rear_audit.py) examined all [32 cases](real/v07/final/audit.csv) in the last 1.5 s. Nine had no peak in the annotated location. Twenty had a peak eligible for the verifier but no associated, corroborated rear pair there. Two had associated pairs but failed confirmation. These categories describe missing evidence. They do not prove which vehicle was occluded or braking. Only six in-box peaks across all 32 clips had a rear association. Nine clips had no frame with two live projected tracks in the window.

The final highway set produced 340 frames with a braking observation and three with a reacquired pair. No reacquired pair was recorded on the final crash set. These observations have no separate ground truth. They do not count as collision warnings. Controlled unit tests cover interrupted tracks and simultaneous braking. Real-world braking and occlusion recall remain unknown.

## First trial before highway retraining

The earlier verifier improved on the training footage but increased alarms on the first new elevated set. We retained the failed trial, expanded training and selected a new decision on development clips. The final model never trained or tuned on the 132 final files. The two trials use different cohorts. Comparing the two percentages directly would confound model and sampling changes.

| First trial, 96,866 frames | v0.6 guarded | First verifier | Review |
|---|---:|---:|---:|
| [Crashes](real/v07/fresh.csv) | 22/80 | 22/80 | 60/80 |
| Rear-end | 0/32 | 0/32 | 16/32 |
| [Elevated highway negatives](real/v07/elevated.csv) | 5/31 | 9/31 | 31/31 |
| [Other highway views](real/v07/highway.csv) | 25/109 | 24/109 | 109/109 |
| [Pre-event controls](real/v07/control.csv) | 3/40 | 3/40 | 39/40 |
| [Historical training crashes](real/v07/old.csv) | 21/112 | 25/112 | 85/112 |
| [Historical training normals](real/v07/normal.csv) | 3/66 | 1/66 | 64/66 |

In the first-trial ledgers, `guarded` refers to the first verifier. In the final ledgers it refers to the shipped default. In both sets `rear` counts only the subset of warnings with source `motion+rear`.

## Protocol and media

* Recall@1.5s counts a video once if a raw `imminent_collision` point is inside the impact rectangle and 0 < impact PTS − warning PTS ≤ 1.5 s. The lead column gives the largest such difference. Ground truth is used for scoring and stopping only. The model never sees the impact frame. This metric does not require correct participant IDs or 1.5 seconds of advance notice. A normal clip counts once if any collision warning is emitted over the full clip. Alerts are evaluated before notification cooldown. Missing ground fits remain in the denominator.
* [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) provided labeled test crashes with at least three seconds before impact and separately sampled controls with at least nine seconds. Seeds 7071 and 7072 shuffled metadata in the first and final rounds. Sampling excluded earlier filename prefixes and took one per source. The final 88 sources were checked against 578 earlier source names. This cannot exclude reuploads.
* [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) supplied normal videos. After shuffling sorted negative paths with seed 606 we used positions [80,220) and [220,400). Before inference we selected elevated roadside views from first frames. The first trial also measured other viewpoints as a stress test. The final manifest explicitly lists the 136 other viewpoints screened out before inference. Several views share backgrounds with training clips. This is a file-disjoint evaluation, with no claim of camera independence or dashcam performance.
* The [training description](../docs/longitudinal.md) identifies reused data, including [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU). Third-party videos are not redistributed.

## CPU throughput

Apple M5 Pro, macOS 27.3.1 arm64, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0 CPU, Rust release build. YOLO-World runs at 384×224 every fifth frame with Lucas–Kanade propagation. Depth uses 392×224. Motion uses 256×144 and 512×288. The [timing file](real/v07/speed.csv) preserves every run.

| Guarded MP4 export | Median FPS | p50 ms | p95 ms | Frames over 1/60 s |
|---|---:|---:|---:|---:|
| UA-DETRAC MVI_40191, 960×540, 200 frames | 94.4764463723938 | 11.512583500007167 | 21.25893094489583 | 74 |
| UA-DETRAC MVI_40871, 960×540, 200 frames | 94.34062763619553 | 11.960083502344787 | 20.729406254395144 | 74 |
| HWID12 negative_samples_128, development, 1280×720, 166 frames | 91.04734265901939 | 11.557083496882115 | 21.636177250911715 | 62 |
| HWID12 negative_samples_127, final, 1280×720, 166 frames | 92.49850585519694 | 11.121812502096873 | 20.92147925577592 | 61 |

Three runs per video. Latencies are from the median-throughput run, measured from decode start through submission to the encoder pipe. At most one render overlaps the next inference. Wall FPS includes final H.264 flush at 1440×720. Model initialization, JSONL and GIF conversion are excluded. Throughput above 60 FPS does not imply every frame finishes in 16.67 ms. The timing sample does not cover the whole dataset.

The 128-track Rust IMM microbenchmark used 50 steps and 600 timed updates after 60 warmups. The median of three runs was 7512.74066908218 FPS for update alone and 7667.808552456405 FPS in a separate run including the optional rear query. Independent timing noise precludes treating the query as a speedup. We moved ID validation outside the inner pair loop after the main replay and rechecked five clips against their ledgers. The thresholds, weights and pair math stayed fixed. No new coverage estimate was made.

## Reproduce

The first command validates the shipped ledgers with the Python standard library. For raw video replay prepare the [models](../README.md#run-the-radar) and check dataset terms. The following commands download real crash footage.

```sh
python -m benchmarks.real.rear_report
python -m benchmarks.real.accident_data data/accident --extended
python -m benchmarks.real.normal data/normal
python -m benchmarks.real.context_data data/v06
python -m benchmarks.real.context_data data/first --v07
python -m benchmarks.real.context_data data/final --final
python -m benchmarks.real.rear_eval data/accident data/normal data/first runs/v07 old normal fresh elevated highway control --trial
python -m benchmarks.real.rear_eval data/accident data/normal data/final runs/v07/final fresh elevated control
python -m benchmarks.real.rear_audit data/accident data/final runs/v07/final/audit.csv
python -m benchmarks.real.rear_report runs/v07
python examples/demo_video.py --backend metric --input data/final/highway/negative_samples_127.mp4 --no-gif --output run.mp4
python -m benchmarks.social runs/core
```
