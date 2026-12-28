# Fixed-camera motion model

The purpose of this model is to screen traffic footage for a likely impact location, including small, partially occluded objects. It consumes only images and timestamps. It does not estimate vehicle identity or distance. The geometry branch runs separately and can supply estimated contact time and associated tracks.

## Data and training

The [ACCIDENT](https://accidentbench.github.io/) in-distribution training split supplied 234 clips after metadata filtering. The first 40 shuffled clips are development data. Of the remaining 194, 188 had usable pre-impact histories. No test clip is used for gradient updates. The sampler groups by filename with its last suffix removed. Multiple excerpts may come from one compilation. A second audit by the first eleven filename characters found 14 shared prefixes between development and training and none between the combined train/development pool, the original 48 and the new 64 evaluation clips. This check cannot rule out reuploads.

Two stages of development compared a single-resolution model against the augmented model. The latter used horizontal reflection, rotation, rescaling and translations applied to both flow vectors and targets. The model was trained with 3,500 AdamW steps on Apple MPS, batch size 32 and a one-cycle schedule. Indoor or moving-camera footage is outside this model's intended domain.

Each example uses eight causal optical flow and absolute brightness difference slices. The extractor starts at most 6.5 seconds before the labeled impact for training. It excludes the impact frame. A positive example ends at most 1.1 seconds before impact. The heatmap target is a Gaussian centered on the annotated impact box. Negatives end more than two seconds before the labeled event or come from ordinary UA-DETRAC recordings 12, 33 and 35. Those background windows are weak labels. The loss combines weighted spatial logistic loss and a pooled frame-level term.

The released ONNX model has SHA-256 `afc884f9736bac58a4ea1c3e7af698388560492d3c6eac971606b66d2b98a33c`. The graph has dynamic spatial dimensions. Its weights are separate from the detector and monocular depth models. Review the dataset terms before reusing the model. No accident footage is included.

## Reproduction

Use the environment in the [quickstart](../README.md) with PyTorch and OpenCV. Use the specified [UA-DETRAC files](../benchmarks/RESULTS.md). The first command downloads real crash footage. Keep the data private.

```sh
python -m benchmarks.real.accident_data data/accident --extended
python -m benchmarks.real.history data/accident data/motion
python -m train.train_conflict data/accident data/motion data/model.onnx --traffic data/ua --steps 3500 --device mps
```

Use `--device cpu` for CPU training. Model training and export can vary across devices and library releases. The training command writes checkpoints next to the output. Evaluation uses the bundled graph.

## Inference

OpenCV DIS estimates dense translation-compensated optical flow at 256×144 and 512×288. Each observation is resampled to half size. The model averages predictions from the original and horizontally reflected inputs at each scale. It aligns the resulting maps to 64×36 and takes up to three local maxima with subcell refinement.

The score combines the peak logit (63%), nonnegative support within a normalized distance of 0.08 at the previous motion update (25%) and the weaker current scale (12%). A nearby geometric warning adds 0.5 for balanced, review and legacy guarded. The default [guarded policy](guard.md) now uses motion history, opposing flow and the Rust interaction field. These weights are heuristics. The uncalibrated scores cannot establish crash probability. Opening more candidate locations increases both opportunities for a correct hit and false alerts. The [operating points](../benchmarks/RESULTS.md) therefore include negative clips and localized hits with per-clip lead times. Pair identity and cross-camera generalization remain open problems.
