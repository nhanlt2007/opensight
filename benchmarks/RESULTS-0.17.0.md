# OpenSight 0.17.0 · Which vehicles triggered a warning?

[Previous release](RESULTS-0.16.0.md) · [Decision rules and training](../docs/selective.md) · [Per-recording data](real/v17)

**The new policy improves early warnings on development footage. Independent evidence is insufficient for the requested safety targets.** The comparison uses fixed-camera guarded mode with `--advance` and `--selective`. The default guard and review mode are unchanged. All counts use raw collision notifications before cooldown. Review is a separate high-sensitivity inspection mode and produced the README preview.

## Camera transfer after freezing the policy

Each input starts a new tracker. Both policies see the same detections on the new sources. Separate state machines process each frame causally. File names, camera labels, event times and annotations never enter either decision. The same videos can include multiple views of one incident. Distinct file hashes establish byte-level separation only.

### Carmel, Indiana

[Overhead Traffic Anomalies](https://huggingface.co/datasets/ssweetigrid/overhead-traffic-anomalies/tree/c91511d7a1a8b9eb2293dd0fc2ece166d95010d8) by H. Lichtenberg, Starwit Technologies GmbH, 2025, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We used the original JPEGs and timestamps for [101 windows](real/v17/carmel.csv) across three cameras. Each contains 200 frames at 320×180 and roughly 10 Hz. No footage is redistributed.

Controls have no annotated anomaly overlapping the 32 seconds centered on the anchor. The rate counts any alert over the entire roughly 20-second window. Missing labels remain possible. Within-camera samples are correlated.

| Camera | Advance | Selective | Selective reports |
| --- | ---: | ---: | ---: |
| MononElmStreetNB | 1/24 | 1/24 | 1 |
| RangelineS116thSt | 14/24 | 15/24 | 1095 |
| RangelineSMedicalDr | 16/24 | 19/24 | 448 |
| Pooled | 31/72 | 35/72 | 1544 |

Selective raised the number of flagged controls from 31 to 35 and raw reports from 325 to 1,544. In window `RangelineS116thSt_890100`, 132 of 200 frames triggered warnings, up from 30. Separate full replays reproduced both counts. The sensitive circulating branch repeatedly scores ordinary traffic in these views. A match on timing alone can easily be misleading.

Event windows cover strong cutoffs (18) and near collisions (19). The anchor starts the anomalous object interval. It is an unreliable proxy for the instant of conflict. We report a warning in the preceding 1.5 seconds separately from any warning in the window. For controls (0), the same interval ends at the randomly sampled center. An alert in this window on ordinary traffic shows how often a timestamp match can occur by chance. These measures cannot validate crash recall.

| Label | Advance before | Selective before | Advance anywhere | Selective anywhere |
| --- | ---: | ---: | ---: | ---: |
| 0 | 8/72 | 19/72 | 31/72 | 35/72 |
| 18 | 7/22 | 13/22 | 19/22 | 20/22 |
| 19 | 6/7 | 7/7 | 7/7 | 7/7 |

Selection used Python seed 1717 per camera, shuffling timestamp-sorted candidates for labels 19 then 18, with caps of 8 and 10. Controls were drawn from every thousandth index row starting at 200, shuffled with the same generator. A selection requires 100 frames of history, a single shard, adjacent gaps at most 250 ms and a separation of at least 350 rows between selected centers. All windows were checked against the source index, label file and digest. The [similarity screen](real/v17/nearest.csv) searches 270 prior MP4s for the closest 48×27 grayscale thumbnail at each anchor and checks nearby frames at offsets −4, −2, 0, 2, 4 where available. A low mean absolute difference can also reflect similar backgrounds. It cannot certify unique cameras or incidents.

38/101 windows had sequence differences below 5 grey levels. The two Rangeline sites appear in prior roundabout material. Treat these as repeat-site stress tests even where frames differ. The Monon control sample alone is too small to establish a rate below 5%.

### Seattle, Washington

[WSDOT Traffic Database](https://visal.cs.cityu.edu.hk/downloads/trafficdb/) courtesy Washington State Department of Transportation. A. B. Chan and N. Vasconcelos, *Probabilistic Kernels for the Classification of Auto-Regressive Visual Processes*, CVPR 2005. This is a separate highway camera on I-5. We used all 254 day and 21 night AVI clips and skipped each first frame as recommended by the dataset authors. [Density labels](real/v17/seattle.csv) describe traffic flow. They do not certify the absence of collisions. The camera sees only a few seconds per clip. Short histories can suppress alarms. During the loader check, 67 AVI headers overstated frame counts. We switched to decoded presentation timestamps and verified decoded counts against the publisher’s list on all 275 clips. All 14,148 usable frames were retained. FFmpeg logged legacy codec header warnings. No detector, policy, selection or weight changed. The initial and corrected hash lists are in the release archive. Shared-prefix results were also compared against separate sessions on one Seattle clip and one window per Carmel camera. All report counts, timestamps and IDs matched.

| Period | Advance | Selective | Selective reports |
| --- | ---: | ---: | ---: |
| day | 29/254 | 1/254 | 2 |
| night | 0/21 | 0/21 | 0 |

### Additional accident videos

The [new TAD screen](real/v17/screen.csv) draws 80 train accident videos with Python 3.13 seed 1717 from sorted archive MP4 paths after excluding the 48 previously screened files. Multiple clips can show the same incident, edits, aftermath, overlays or repeated camera angles. All 80 files are scored. A flag anywhere in an accident-labelled file can concern an unrelated vehicle. No onset labels are used.

Of 80 accident-labelled files, 19 triggered Advance and 15 triggered Selective. Selective gained 1 and lost 5 over 41,504 decoded frames. See [paired outputs](real/v17/transfer.csv).

Seven examples with interpretable vehicles had [exploratory point marks](real/v17/screen.csv) placed before the new predictions were viewed. At native resolution both versions could represent five pairs, issued one pair near the marks and matched **1/7**. The marks were estimated visually by the assistant and lack independent human review. The sample favors visibility and is too small to support a population claim.

## Development and regression tests

### Roundabouts

[Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU/tree/489ae6e697cc7423b9c7fc53348e6bb4ae693536) category C includes near misses. Early means at least one notification in **[start − 1.5 s, start)**. Even a short lead counts. The lead is measured from the first alert in that interval to onset. The 51 recordings influenced parameter selection. The normal A and opening B/D rows were also used for fitting. Do not interpret these results as independent validation.

| Outcome | Advance | Selective |
|---|---:|---:|
| Early warning | 17/51 | 33/51 |
| Early with at least 0.5 s lead | 10/51 | 26/51 |
| Early with at least 1 s lead | 7/51 | 15/51 |
| Early among vehicle contact descriptions | 7/17 | 12/17 |
| Early with matching pair on marked cases | 4/19 | 5/19 |
| Any alert from 1.5 s before start through end | 33/51 | 43/51 |
| Top pair matched near the mark | 6/19 | 7/19 |
| Alarm in first 3 s when onset ≥5 s | 8/24 | 13/24 |
| Separate B/D openings flagged | 2/34 | 1/34 |
| Full A normal videos flagged | 4/66 | 1/66 |

Selective missed 18 onsets. Seven had no alerts, eight first qualified at or after onset, one only alerted outside the scoring window and two started at frame zero. The frequent opening alerts on event recordings make temporal coincidence a serious confound.

### TAD highway regression

We reused all 143 recordings from the [v0.16 manifest](real/v16/tad.csv), 56,752 frames from the [UnicomAI TAD benchmark](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench). Their prior results and traces informed filter design. The false alarm rate is the fraction of 127 complete normal files with at least one collision alert. File lengths differ. Accident files may begin after impact.

| TAD subset | Advance | Selective |
| --- | ---: | ---: |
| test/normal | 0/16 | 0/16 |
| train/normal | 23/111 | 6/111 |
| normal | 23/127 | 6/127 |
| test/accident | 1/16 | 1/16 |

Selective flagged 6/127 normal recordings. The descriptive 95% Wilson interval is (0.021829790121226596, 0.09924390443611819) in fractional units. Related clips violate the independence assumption.

The optional `--confirm-pair` step would cut the count to 3/127 and suppress the only accident-file warning (0/16). It is excluded from the headline comparison.

### Vehicle identity and occlusion

For HWID12, marked TAD and roundabout clips, the top pair within [mark − 0.75 s, mark + 0.35 s] is checked retrospectively against two points on distinct boxes at the marked frame. The early ID check instead ranks pairs in the pre-onset interval. [ACCIDENT](real/v13/manifest.csv) additionally requires a localized pre-impact warning under the [previous rules](RESULTS-0.15.0.md). These legacy regression cases were available during development.

| Outcome | Advance | Selective |
|---|---:|---:|
| [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset) rear pair | 3/9 | 4/9 |
| ACCIDENT rear pair and location | 1/7 | 2/7 |
| ACCIDENT side pair and location | 11/24 | 7/24 |
| Side cases with joint match and same IDs at both marks | 5/13 | 3/13 |
| Side cases localized before impact | 16/32 | 8/32 |
| Control openings flagged | 1/16 | 0/16 |

On [39 known UA-DETRAC scenes](real/v17/fresh_v17.csv), frames 376–500, 960×540, alarms fell from 10 in four scenes to three in two scenes. Labels measure tracking. Both policies matched 42,761/62,105 vehicle boxes. On 22,783 overlapping pair observations both vehicles were matched 6,838 times, with both IDs preserved from the last frame 6,578 times. There were 49 switches under the same half-second rule. **Track continuity did not improve.** Selective changes notification decisions after tracking. The loss on side impacts is a reason to leave this mode optional.

## CPU timing

Apple M5 Pro, 15 physical cores, macOS 27.3.1, Python 3.13.14, OpenCV 5.1.0, ONNX Runtime 1.32.0, Rust 1.101.0. One sequential pass per version on the same 51 files, 25 at 320×180, three at 1920×1080 and 23 at 3840×2160. Four detector threads, one OpenCV thread, one-frame prefetch, parallel depth and width capped at 1280. The timer includes decoding, resizing, inference, association and report creation through event end + 0.5 s. It excludes initialization, rendering, encoding, JSONL and dispatch. Pooled FPS divides total frames by total time.

| Policy | Frames | Elapsed ns | Pooled FPS | Files above 60 FPS | Steps over 1/60 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advance | 11558 | 169709227916 | 68.10472324887834 | 21/51 | 4651 |
| Selective | 11558 | 121229123463 | 95.34012677677724 | 30/51 | 2104 |

For 128 metric centers the Rust core measured 4504.5299016663375 median FPS before and 5915.0897735639555 after. Three runs of 600 steps were used. The Rust implementation was unchanged.

The 320×180 subgroup processed 1,533 frames at 56.84445070348445 FPS. Only seven of its 25 clips exceeded 60 FPS. Host load can vary between timing runs. The separate 200-frame review demo encoded MP4 at 22.643993545849998 FPS under concurrent load. This is not the throughput of a live guard.

## Reproduce

Run the same offline validation as CI with `python -m benchmarks.real.selective_report`. For real video, install the [realtime dependencies](../README.md), prepare the [prior datasets](RESULTS-0.16.0.md) and obtain the new sources under their original terms. Put the additional TAD clips by basename under data/extra and extract both Seattle archives under data/seattle. The OTA helper expects camera/testdata directories with index.csv, anomaly-labels.csv and the selected archives under frames_shards. It reads local tar members without extracting untrusted filenames. Keep training, evaluation and installation caches separate.

```sh
mkdir -p runs
python -m benchmarks.real.selective_data data/windows --archives data/ota
python -m benchmarks.real.selective_data data/windows --prior data/round data/normal --output runs/nearest.csv
python -m benchmarks.real.selective_eval carmel data/windows runs/carmel_results.csv
python -m benchmarks.real.selective_eval seattle data/seattle runs/seattle_results.csv
python -m benchmarks.real.transfer_eval data/extra runs/transfer.csv
python -m benchmarks.real.screen_eval data/extra runs/screened.csv --v17
python -m benchmarks.real.advance_eval data/tad runs/tad_v17.csv --version v17
python -m benchmarks.real.temporal_eval rear data/rear runs/rear_v17.csv --version v17
python -m benchmarks.real.temporal_eval normal data/normal runs/normal_v17.csv --version v17
python -m benchmarks.real.temporal_eval fresh data/fresh runs/fresh_v17.csv --version v17
python -m benchmarks.real.temporal_eval holdout data/round runs/holdout_v17.csv --version v17
python -m benchmarks.real.temporal_eval openings data/round runs/openings_v17.csv --version v17
python -m benchmarks.real.junction_eval data/metadata data/v13 runs/side.csv --v17
python -m benchmarks.real.recovery_eval holdout data/round runs/speed_v17.csv --selective --fast --timing
python -m benchmarks.social runs
```

Timing and pre-change checks were repeated locally. Previous accuracy rows are preserved in the 0.16 ledgers. The release includes raw per-clip results, model and source hashes, test output and environment details. CI checks the published ledgers and unit tests. It does not download third-party accident datasets.
