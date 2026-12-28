# Verifying a candidate impact with local motion

In 0.6.0, `opensight guard --source traffic.mp4 --context --jsonl candidates.jsonl` enables an experimental verifier on a fixed camera. In that release the standard command retained the 0.5.1 guarded decision. On 64 new crashes the verifier gained two localized hits and lost two. On 18 high-angle highway negatives the number of flagged clips rose from one to three. [Paired results](../benchmarks/RESULTS-0.6.0.md) explain why this is opt-in.

## Inference

1. The existing [motion detector](conflict.md) emits up to three spatial peaks per update. The new verifier checks peaks with nonnegative logits. Each crop uses eight past motion slices at two scales. A 48×48 square around the peak is zero-padded at image boundaries and downsampled to 24×24. Each slice has horizontal and vertical flow and an absolute brightness difference channel.
2. The [ONNX model](../python/opensight/context.onnx) has five convolutional blocks, spatial average pooling and a scalar logit. The CPU implementation batches the original and mirrored crops, reversing the horizontal flow component. It averages the two logits. Crops are quantized to the same 1/32 grid as training.
3. The current logit must be positive for a verified peak to pass. The verifier looks for earlier peaks within 0.085 in normalized image coordinates and 40–400 ms in time. It averages the two largest recent logits or uses the sole available one. With no history the prior is −4. The current frame cannot confirm itself. A cut or time gap clears history.
4. A positive logit can retain a guarded decision or help recover a weaker peak. The [rank calculation](../python/opensight/context.py) compares three scores derived from counterflow, projected pairs and local motion history. A score of at least one on any route suffices, with a minimum motion score of 0.5. These are heuristic thresholds selected on development data. The original guarded thresholds still control the original routes. Raising them alone does not disable the additional routes.
5. Each frame has a `context_verification` flag. The motion peak fields `context` and `context_prior` are raw scores. An alert accepted solely by the verifier has source `motion+context`, empty IDs and no TTC. The original metric contact rule is required to attach a contact time. The reported 1.1 s motion window is the training horizon. It is not an estimated time to impact.

A verifier can suppress detections. It cannot create a candidate at a location the proposal network never visited. Latency and recall on fast turns, weak light, camera shake, weather and occlusions remain open issues. Use the camera in fixed position. The verifier rejects dashcam mode, disabled social scoring and policies other than guarded.

## Training provenance

The original motion network is unchanged. The verifier was trained from scratch with 194 ACCIDENT training clips after reserving the original 40 development clips, plus 64 Roundabout-TAU negatives from categories B (41) and D (23). These categories identify driving violations or abnormal road use. They provide weak negatives for a collision task. They may contain dangerous behavior. The normal category A clips were excluded from gradient updates. Roundabout-TAU categories can share camera locations.

Only pre-impact frames are used. Training extraction starts up to 7.5 s before impact. An in-box peak within 1.1 s of impact is a positive. Negatives start more than 2.5 s before impact or lie outside a 0.08 margin around the rectangle, with score at least 0.25. The additional hard negatives also require a score of 0.25. The resulting cache supplied 1,739 positive, 10,230 background and 15,798 hard-negative patches. The model sampled 32, 16 and 16 respectively per batch. Training used 2,000 AdamW steps on Apple MPS with affine transforms, sign-corrected flow, gain variation and a one-cycle learning rate. Inference uses ONNX Runtime CPU. The verifier SHA-256 is `ffabf7d1ff93062b9fd0a6cea8a55d1462416daebf20a91b7a48059b1bcefc27`.

## Rebuild

Install the extras and prepare models as in the [quickstart](../README.md#run-the-radar). Use a new cache for each run. The commands fetch third-party data. Check the source licenses before use. Keep the data local.

```sh
python -m benchmarks.real.accident_data data/accident --extended
python -m benchmarks.real.context_data data/independent --training
python -m train.context_data data/accident data/context train
python -m train.context_data data/independent/hard data/context hard
python -m train.train_context data/context data/verifier.onnx --device mps
```

Use `--device cpu` where MPS is unavailable. The training command saves intermediate state dictionaries every 500 steps. It leaves the shipped release model untouched. Different accelerators and library versions can change fitted weights. To reproduce the release evaluation use the versioned ONNX graph from this checkout. Dataset licenses remain separate from the MIT code license.
