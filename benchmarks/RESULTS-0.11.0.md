# OpenSight 0.11.0 · When one vehicle disappears

[0.10 results](RESULTS-0.10.0.md) · [Recovery rules](../docs/occlusion.md) · [Per-file and per-frame results](real/v11)

**Guarded localized 47 of 77 new crashes (61.04%). Correct top pair and location stayed at 8 of 18 marked crashes.** The 99 previously examined normal files produced zero alerts, but the new pre-impact controls produced 31/96. The test does not establish a false alarm rate below 5% across camera views.

## Which cars were involved?

We evaluated 125 consecutive frames per scene at 960×540 and 25 Hz from [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf). Of the 24 sequences, IDs 12 and 34 already had imagery in the local cache from earlier experiments. The primary table excludes them. The remaining 22 sequences had new frame replays. The project had previously downloaded annotation files, and different sequences can share camera backgrounds.

| 2,750 frames from 22 sequences | [0.10](real/v11/ua-v10.csv) | [0.11](real/v11/ua-v11.csv) |
|---|---:|---:|
| Both overlapping vehicles matched in the same frame | 734/2085 | 808/2085 |
| Both also retained their respective IDs from the previous frame | 685/2085 | 758/2085 |
| Vehicle instances matched | 15230/18841 | 15577/18841 |
| Matches / predictions | 15230/24651 | 15577/27539 |
| ID switches / associations within 12 frames | 15/14912 | 21/15259 |
| Sequences with any collision alert | 0/22 | 0/22 |

The denominator counts one unordered pair per frame when the intersection covers at least 20% of the smaller reference box. Hungarian matching assigns detections one-to-one at IoU ≥0.5 using the project's existing cost. A stable pair needs both IDs matched to the same respective ground-truth objects one frame earlier. The setting measures overlap, a proxy for occlusion. A pair can contribute in many frames. There are no collision labels here.

The 0.11 tracker recovered more pairs but introduced more unmatched predictions and ID switches. Only 320 of 1,428 flow-bridged boxes in the new sequences were matched. The full 24-sequence comparison gave 804 → 915 simultaneous matches and 750 → 858 stable matches in 2,392 overlapping pair-frames. None of the 24 five-second excerpts raised a collision warning.

## Independent crash files

The [locked manifest](real/v11/manifest.csv) uses [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) real test videos. It has no shared file hashes or 11-character source prefixes with the earlier release manifests. Source prefixes are a heuristic. Physical site and event independence are unverified. The algorithm was fixed before scoring 0.11 on these recordings. No model weights were refitted. The comparison used native frames, two detector threads, one OpenCV thread and identical inputs for both versions.

| Location in the last 1.5 seconds | [0.10 guarded](real/v11/v10.csv) | [0.11 guarded](real/v11/v11.csv) | Review |
|---|---:|---:|---:|
| All crashes | 45/77 | 47/77 | 65/77 |
| T-bone | 43/64 | 45/64 | 61/64 |
| Sideswipe | 0/8 | 0/8 | 1/8 |
| Rear-end | 1/3 | 1/3 | 1/3 |
| Head-on | 1/2 | 1/2 | 2/2 |

Lead is the impact-frame presentation timestamp minus warning timestamp. A hit needs a point within the labeled rectangle and lead in (0, 1.5] seconds. We take the largest qualifying lead for each file. The impact frame never enters inference. An anonymous point or even a mistaken pair can score a location hit. Guarded uses the fixed-camera decision pipeline. Review replays the more permissive motion rule on the same peaks and contacts.

The 5,686 pre-impact frames ranged from 240 to 1,352 pixels high. The sample uses a seed of 1111 and type quotas. Thirteen scarce non-T-bone examples have only 1 to 1.5 seconds before impact. The 64 T-bones have at least 1.5 seconds. This mix strongly affects aggregate recall. Four locations were gained and two lost. Only **27/77** had a hit at least 0.5 seconds ahead, down from 28/77. Of 30 misses, 16 lacked a proposed pair in the window, seven had proposals only outside the impact region and seven had an unconfirmed localized proposal.

### Attribution audit

A single AI annotator inspected crops around the labeled impact area near −0.9 s, −0.4 s and impact for the first 32 cases. The [marks](real/v11/anchors.csv) were recorded before inference. The nearest frame to −0.4 s has two approximate centers in 18 cases. The other 14 cases were too ambiguous and remain in overall recall. Eight cases also have marks at the first sampled frame at or after −0.9 s. There was no independent human review.

| Marked subset | 0.10 | 0.11 |
|---|---:|---:|
| Two compatible image tracks at the reference frame | 12/18 | 13/18 |
| At least one visual pair warning in the window | 12/18 | 11/18 |
| Highest-scoring visual warning matched both IDs and the location | 8/18 | 8/18 |
| Same top pair also matched at the earlier frame | 2/8 | 2/8 |

The two centers must each be inside the ellipse inscribed in a different box. Assignment is unordered on each frame. The two-frame check tests membership of the same ID set and cannot detect a swap within the pair. All eight top pair successes were unchanged. No top alarm in the marked sample relied on a bridged ID. The data support better simultaneous tracking in overlap, without a demonstrated improvement in crash-pair identification.

## Alarm burden

Count a file once for any raw imminent-collision alert before notification cooldown. Do not count wrong-way, cut-in or obstacle alerts. The cohorts below answer different questions and must be kept separate.

| Previously used [HWID12 normal videos](real/v11/regression.csv), full duration | 0.10 | 0.11 |
|---|---:|---:|
| Elevated | 3/22 | 0/22 |
| Street and other | 0/71 | 0/71 |
| Low light | 0/6 | 0/6 |
| All | 3/99 | 0/99 |

This is a regression test. Some of these files were examined during development. HWID12 had no remaining unused normal files in the previously sampled list. There is no new independently labeled estimate of the full-video normal false alarm rate.

| New ACCIDENT four-second controls | 0.10 | 0.11 | 0.11 with `--require-pair` |
|---|---:|---:|---:|
| Elevated | 15/45 | 15/45 | 6/45 |
| Roadside and remaining views | 2/14 | 3/14 | 1/14 |
| Dim | 7/37 | 13/37 | 0/37 |
| All | 24/96 | 31/96 | 7/96 |

These are the first four seconds from 96 other source files with a labeled single-vehicle impact at least six seconds into the video. They contain 6,189 frames (240–2160 pixels high). They can already contain hazardous maneuvers. The grouping is visual from the first frame. Dim is a lighting group and can include different camera angles. The increase of seven flagged controls is concentrated in anonymous alarms. Review raised alerts in 92/96 controls. Restricting 0.11 to visual pair alarms reduces location hits to 28/77. The optional CLI filter was added after the evaluation using the existing pair-only ledger and verified separately on two recordings.

## CPU measurements

Apple M5 Pro, macOS 27.3.1, Python 3.13.14, Rust 1.101.0 release, OpenCV 5.1.0, ONNX Runtime 1.32 CPU. Four detector threads for timing. [Rendered MP4 throughput](real/v11/speed.csv) includes decoding, guarded reports, radar and H.264 export at 1440×720 through encoder flush. Rendering can overlap the next inference. Excludes initialization, JSONL and GIF conversion.

| Input | Median FPS of three | p95 ms in median run | Frames over 1/60 s |
|---|---:|---:|---:|
| UA-DETRAC 40191, 960×540 | 76.88579964155018 | 32.69684585320646 | 79/200 |
| UA-DETRAC 40871, 960×540 | 80.58733662680346 | 30.63851459446596 | 78/200 |
| HWID12 negative_samples_138, 1280×720 | 82.26727789251973 | 31.068843753018882 | 63/166 |

The following passes measured decoding and guarded reports without rendering, session setup or file writes. Each file reproduced its collision event count. These are separate runs under varying system load. They do not isolate the effect of threading.

| 77 crash files | Pooled FPS | Clips above 60 | Frames over 1/60 s | p95 ms |
|---|---:|---:|---:|---:|
| [Default](real/v11/crash-speed.csv) | 60.080653919027455 | 41/77 | 2102/5686 | 62.98996875 |
| [Optional parallel depth](real/v11/parallel-speed.csv) | 56.88048633760959 | 34/77 | 2467/5686 | 61.396792 |
| [Default repeat](real/v11/repeat-speed.csv) | 64.64087842592488 | 53/77 | 1734/5686 | 60.6598645 |

Throughput and frame deadlines are different. In the first default pass, 2,102 frames exceeded 1/60 s. For a separate synthetic 128-object Rust/PyO3 benchmark (median of three runs of 600 updates), the legacy tracker measured 5299.166989496335 FPS before and 4653.498450109684 FPS after. The calibrated 50-step metric tracker measured 7846.512383483541 and 6947.014759500196 FPS respectively. Rust logic was unchanged. These figures exclude video and vision inference.

## Reproduction

The first command checks the shipped ledgers, pair geometry, cohort separation and timing arithmetic with the standard library. For fresh replays, follow the [quickstart](../README.md) including model preparation. Respect the datasets' terms and expect actual crash footage. Download the [UA-DETRAC training archive](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf) and place the sequence folders listed in [overlap_eval.py](real/overlap_eval.py) under data/ua with annotations.csv and the first 125 ordered JPEGs. The last row of each scene contains the SHA-256 of its annotations followed by its ordered JPEG bytes.

```sh
python -m benchmarks.real.occlusion_report
python -m benchmarks.real.accident_data data/accident
python -m benchmarks.real.context_data data/new --v11
mkdir -p runs
python -m benchmarks.real.occlusion_eval data/accident data/new runs/v10.csv --v10
python -m benchmarks.real.occlusion_eval data/accident data/new runs/v11.csv
python -m benchmarks.real.overlap_eval data/ua runs/ua-v10.csv --v10
python -m benchmarks.real.overlap_eval data/ua runs/ua-v11.csv
python -m benchmarks.real.context_data data/old --v10-final
python -m benchmarks.real.visibility_eval data/accident data/old runs/old elevated street lowlight --release-test --v11-regression
python - <<'PY'
import csv
from pathlib import Path
data = []
for name in ("elevated", "street", "lowlight"):
    with Path(f"runs/old/{name}.csv").open() as f:
        data.extend(csv.DictReader(f))
with Path("runs/regression.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(data[0]))
    w.writeheader()
    w.writerows(data)
PY
python -m benchmarks.real.occlusion_report runs --skip-timing
python -m benchmarks.real.measure_crashes data/new/unseen runs/v11.csv > runs/crash-speed.csv
python -m benchmarks.real.measure_crashes data/new/unseen runs/v11.csv --parallel-depth > runs/parallel-speed.csv
python -m benchmarks.real.measure_crashes data/new/unseen runs/v11.csv > runs/repeat-speed.csv
python -m benchmarks.social runs/core
python -m benchmarks.real.context_data data/earlier --v09
python examples/demo_video.py --backend metric --no-gif --output runs/highway.mp4
python examples/demo_video.py --backend metric --dense --no-gif --output runs/dense.mp4
python examples/demo_video.py --backend metric --input data/earlier/highway/negative_samples_138.mp4 --no-gif --output runs/720.mp4
```

Run the last three exports three times each for medians. Decoder and model versions can affect results. Accuracy replays were split across files for throughput. Each timing pass processed clips sequentially. The optional depth scheduling change was added after the default accuracy run. It does not change the decision rule. No new validation of metric depth, uncertainty coverage or driving safety was performed.
