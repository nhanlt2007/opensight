# OpenSight 0.27.0 · Roundabout warnings and occluded pairs

[Previous results](RESULTS-0.26.1.md) · [Guard](../docs/guard.md#balance-on-fixed-cameras) · [Measurements](real/v27) · [Offline audit](real/balance_report.py)

**Early notification recall remains below 60%.** The new forest produces many more candidate pairs than the notification filter accepts. Counting silent candidates would inflate recall. None of these experimental policies is validated for driving decisions.

| Measure | 0.26.1 Screen | 0.27 Balance | Balance + repeat |
|---|---:|---:|---:|
| Early notifications on roundabout development clips | 17/51 | 19/51 | 9/51 |
| At least one second of lead | 10/51 | 11/51 | 2/51 |
| Highest-ranked early pair matches both marks | 4/19 | 4/19 | 2/19 |
| Normal Carmel windows with a collision alarm, final sample | 7/90 | 6/90 | 3/90 |
| Diagnostic score | 4.14/10 | 4.40/10 | 3.91/10 |

### Final control windows by camera

| Camera | Screen | Balance | Balance + repeat |
|---|---:|---:|---:|
| Monon / Elm | 1/30 | 1/30 | 0/30 |
| Rangeline / 116th | 4/30 | 4/30 | 2/30 |
| Rangeline / Medical | 2/30 | 1/30 | 1/30 |
| Pooled | 7/90 | 6/90 | 3/90 |

The false-alarm proxy is 7.78%, 6.67% and 3.33% respectively. Descriptive 95% Wilson intervals are Screen 3.82% to 15.19% · Balance 3.09% to 13.79% · Balance + repeat 1.14% to 9.35%. All three repeated-mode flags occurred at the two roundabouts. Rangeline / 116th exceeded the 5% target with 2/30 flagged windows. Related windows can violate independence assumptions. These estimates cannot guarantee performance on another camera.

| Carmel cohort | Screen | Balance alerts | Local candidates |
|---|---:|---:|---:|
| Older training windows | 2/90 | 2/90 | 4/90 |
| Additional training windows | 3/72 | 2/72 | 7/72 |
| 0.26.1 windows used in this fit | 6/60 | 6/60 | 1/60 |
| Gate development | 3/90 | 4/90 | 34/90 |
| Repeat check development | 9/90 | 10/90 | 32/90 |
| Final paired audit | 7/90 | 6/90 | 27/90 |

### How to read the comparison

The extra check accepts only a current direct Balance collision alert. It requires both IDs in an earlier direct alert or approach proposal from 40 to 600 ms ago. It clears state on scene and clock discontinuities. The [timing rows](real/v27/speed.csv) record these notifications during a separate pass. Each must be traceable to the same alert and prior support in the paired replay. For negatives we ran the extra check on the final sample. Earlier cohorts informed development.

The diagnostic score is a project-specific comparison out of ten. We use `4 × early fraction + 3 × max(0, 1 − flagged fraction / 0.20) + 2 × top pair fraction + fraction of files above 60 FPS`. The 20% zero-credit point and weights are judgment calls. The two new modes share the same timed run. This score is unsuitable for safety certification.

### CPU performance

Apple M5 Pro, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0 and ONNX Runtime 1.32.0. The new run took 126,390,146,208 ns for 11,558 frames, giving **91.44700237136385 pooled FPS**, with 25/51 clips above 60 FPS and 2,228 iterations over 1/60 s. [Screen](real/screen/speed.csv) previously measured 94.45119930244424 pooled FPS, 28/51 clips above 60 and 2,034 late iterations. Background load was uncontrolled.

Timing includes decoding, resizing to at most 1280 pixels wide, detection, depth, tracking, notification decisions, the repeat check and collection of repeated events. Inputs include 320×180, 1920×1080 and 3840×2160. Model startup, rendering, encoding, network delivery and JSONL serialization are excluded. Each file stops 0.5 seconds after the labeled interval or at EOF. We use one OpenCV thread, four detector threads, prefetch and concurrent depth inference. The comparison replay uses two detector threads. The audit verifies matching frame counts, alert counts and early hits.

The separate Rust benchmark uses 128 objects and three trials of 600 updates after 60 warm-up frames. The median was 4997.07080038133 FPS on the legacy workload and 8807.807346125293 FPS on the 50-step metric workload. These numbers exclude vision and decoding.

## What the experiment measures

We use fixed-camera guarded mode with both alert grades. Each file starts with fresh tracking state. The two modes share the same detector and image measurements. The 0.26.1 Screen decision is computed before the new gate and checked against archived reports on all 273 historical files. We count every collision in `alerts` before delivery cooldown. The additional `approach_pairs` field is for local review. It cannot trigger a bell, HUD warning or webhook on its own.

### Roundabouts

The [51 Roundabout-TAU category C clips](real/v14/holdout.csv) include near misses. Although the folder uses the historical term “holdout”, these clips informed threshold selection. They were excluded from the new forest fit. Results here are development results. An early hit requires at least one collision report with `0 < onset − report time ≤ 1.5 s`. This can credit an unrelated pair. Lead of at least a second requires a hit between 1 and 1.5 seconds before onset.

| Development endpoint | Screen | Balance alerts | Local candidates |
|---|---:|---:|---:|
| Early timing | 17/51 | 19/51 | 31/51 |
| At least one second of lead | 10/51 | 11/51 | 19/51 |
| Vehicle contact | 9/17 | 9/17 | 13/17 |
| Traffic conflict | 7/28 | 9/28 | 16/28 |
| Single vehicle | 1/5 | 1/5 | 1/5 |
| Cyclist | 0/1 | 0/1 | 1/1 |
| Top early pair matches both marks | 4/19 | 4/19 | 4/19 |
| Any matching early pair | 4/19 | 4/19 | 5/19 |
| All collision reports or candidates | 289 | 307 | 604 |

Balance kept all 17 Screen timing hits. Both gains came from conflicts. The [description groups](real/v14/strata.csv) are coarse. For 19 marked events we test the highest-evidence early pair and separately all early pairs against [two approximate point marks](real/v14/anchors.csv) and [archived ID boxes](real/v25/holdout_v25.csv), in either order. Ten marked clips received early notifications under each policy. Four matched both marks. Scores from different routes have different scales. The point marks cannot establish vehicle identity through occlusion.

### Additional roundabout events

We checked two known cameras for previously unused strong cut-offs (label 18) and near cut-offs (label 17). We excluded prior clip identifiers, centres within 20 seconds of recorded windows, missing timestamp matches, large frame gaps and windows spanning two archives. One [strong cut-off](real/v27/cuts.csv) and seven [near cut-offs](real/v27/near.csv) survived. Screen and Balance missed all eight early windows. One near cut-off produced a silent early candidate. These are challenging interactions with no confirmed impact labels. They cannot validate independent crash recall.

### Identity under partial overlap

[UA-DETRAC](https://arxiv.org/abs/1511.04136), Wen et al., via the [pinned test archive](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf). We ran both policies from scratch on 1,375 annotated 960×540 frames at 25 Hz. We used [frames 1551–1675 in ten sequences](real/v27/tracking.csv) and [frames 2001–2125 in MVI_40712](real/v27/later.csv). The latter sequence also appears in the first group. Earlier experiments used other portions of these recordings. The video windows were set aside from patch tuning. For each interval the digest covers annotations followed by the original ordered JPEG bytes.

| Endpoint | Screen | Balance |
|---|---:|---:|
| Matched annotated vehicles | 11,958/14,642 | 11,967/14,642 |
| Both vehicles matched during box overlap | 1,054/2,385 | 1,061/2,385 |
| Both matched with unchanged IDs since prior frame | 1,004/2,385 | 1,008/2,385 |
| ID changes within half a second | 19 | 19 |
| Both IDs preserved on exit | 16/27 | 16/27 |
| Both IDs held throughout overlap | 11/27 | 11/27 |

We count each overlapping truth pair in each frame. Complete episodes span at least two frames and require both ground-truth IDs on each side. We keep failures in the denominator. Only 19 of the 27 episodes had both tracks detected at entry. The small frame-level gain does not demonstrate better recovery of a complete pair after occlusion. Box overlap is a proxy for occlusion. These vehicle trajectories have no collision-pair labels.

### Model and split decisions

The [training recipe](../train/train_balance.py) uses 346 historical inputs plus the three older Carmel cohorts (90, 72 and 60 controls). We upweighted 2,469 difficult negative proposals and trained 600 boosted trees on 75,710 examples with 2,531 positives. Training verifies native Rust scores against the fitted estimator. Labels come from time windows and may include unrelated vehicles. The forest uses image-plane geometry, including contact location, and can learn site-specific patterns.

We first tried using all eligible candidates as alerts. That prototype marked 34/90 normal clips in the [transfer cohort](real/v27/transfer.csv), compared with 3/90 under Screen. We therefore used this cohort for development, including testing evidence thresholds and repeated-pair requirements. The [second cohort](real/v27/audit.csv) stayed outside forest training and Balance gate selection. Balance flagged 10/90 against 9/90 for Screen. We used that failure to develop the optional repeat check, then froze all policies before measuring [the third cohort](real/v27/repeat.csv). The third cohort alone supplies the false-alarm component of the score. The earlier two samples were outside the forest fit and are now development data. All three samples are reported.

Carmel windows have 200 frames at 320×180, approximately 10 Hz, using actual timestamps. We count a window once if any collision alert occurs. Controls avoid labeled anomalies by more than 20 seconds at their centres. Each centre is at least 90 seconds away from earlier manifest centres at that camera and other control centres. All 100,000 frames across 500 Carmel windows were checked against the original timestamp and archive indices, with no duplicate frame index at the same camera. We shuffled indices at stride 500 per camera using Python Random, starting at 400 with seed 2700 for transfer and 350 with seed 2701 for audit, then 250 with seed 2702 for repeat. We retained the first 30 single-shard windows per site without gaps over 250 ms. Unmarked hazards may still exist. Measurements at new times on the same three cameras cannot certify new sites.

Sources include [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) and [Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8), H. Lichtenberg, Starwit Technologies GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No video is bundled. Dataset and model terms apply separately.

## Reproduce

Use `python -m benchmarks.real.balance_report` for the offline audit with the standard library. For real video replay prepare [the models](../README.md#run-the-radar) and the MP4 files named in the manifests. Each Carmel window directory must contain its indexed JPEGs and a headerless times.csv with frame number and timestamp in milliseconds. Place only the selected UA-DETRAC sequence directories, each with annotations.csv and the original JPEG files, under each tracking input. Compare output by name with the [checked-in rows](real/v27).

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/windows --archives data/ota --v27
python -m benchmarks.real.balance_eval holdout data/round runs/holdout_results.csv
for group in carmel controls fresh transfer audit cuts near repeat
do
  python -m benchmarks.real.balance_eval "$group" data/windows "runs/${group}_results.csv"
done
python -m benchmarks.real.balance_tracking data/ua1551 1551 runs/tracking.csv
python -m benchmarks.real.balance_tracking data/ua2001 2001 runs/later.csv
python -m benchmarks.real.recovery_eval holdout data/round runs/speed.csv --balance --fast --timing
```

For refitting, use the SHA-256 named JSON files for the 346 records returned by `train.train_balance.inputs()[0]`. Generate those records with the video and control extraction functions in [train_arc](../train/train_arc.py). With the additional 222 window directories available, run `python -m train.train_balance data/arc_cache runs/balance.json --controls data/windows`. Keep the 51 roundabout development videos and the transfer, audit, repeat, near and cuts inputs out of the forest fit.
