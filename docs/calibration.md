# Calibrate a fixed camera

Reserve a reference recording and a separate evaluation recording. Hold camera position, lens, detector settings, frame rate, encoder and cropping fixed. Do not use this transform for a moving camera. The bundled MVI_40191 profile is only selected for the built-in clip.

## 1. Choose coordinates

By default the map represents image positions normalized to 960×540. For a surveyed flat road, supply a JSON file with four corresponding non-collinear points. Enter `image` points in the 960×540 reference image and `metres` in local ground coordinates, in the same order. Set `bounds` to the visible ground rectangle [minimum X, minimum Y, maximum X, maximum Y]. Positive Y points upward in the map. The following illustrates the file format. Replace every value with measurements from your camera.

```json
{
  "image": [[215,480],[750,480],[572,160],[391,160]],
  "metres": [[0,0],[12,0],[12,50],[0,50]],
  "bounds": [-2,-2,14,60]
}
```

The box bottom midpoint approximates ground contact. Ground units are decimetres inside Rust. The demo uses a common 0.9 m disc radius in ground mode or six normalized pixels in image mode. These simplify vehicle shape. The sample uses an approximate vanishing point and scale inferred from lane markings, without a survey. The median and lane markings on the map are schematic.

## 2. Fit on labeled reference footage

Provide CSV columns `frame,id,left,top,right,bottom`. Use zero-based frame numbers, stable unique actor IDs, one row per actor per frame, and full-resolution source pixels. Include at least 19 distinct eligible paths, preferably many more, in representative conditions.

```sh
python -m pip install -e ".[video,vision,evaluation]"
python examples/calibrate_video.py --input reference.mp4 --annotations boxes.csv --camera camera.json --output road.json
python examples/demo_video.py --input evaluation.mp4 --camera camera.json --calibration road.json --output result.mp4 --gif result.gif --log result.jsonl
```

Omit `--camera` from both commands for image coordinates. If using an SSL encoder pass the exact same `--encoder` file to both. The profile records the reference file SHA-256, FPS, geometry, detector setting, checkpoint digest and horizon. The CLI rejects the exact same input file. It cannot detect renamed camera sites, mislabeled data or re-encoded duplicates. Check source provenance yourself.

Detections are assigned to ground truth by one-to-one IoU matching at 0.5. Each identity contributes the first eligible cutoff after 25 consecutive observations with two seconds of complete future annotations. Rust fits the pathwise order statistic from Euclidean errors. Detection failures and incomplete tracks are excluded, which can bias coverage. Check width and inclusion rate on independent drives. See the [motion API](core.md).

## 3. Interpret the fallback

Without a profile on local input, after a 25-observation warm-up, each continuous track can contribute one forecast compared with its next two seconds of detector positions. After 39 distinct nonzero paths the CLI freezes a proxy calibration bank. The realtime backend can then adjust the radius using delayed feedback. Future frames never calibrate earlier overlays. During collection there are no tubes or road-plane TTC alerts. Independent screen-space rules remain active. The proxy uses noisy tracking output and cannot establish 95% coverage. The JSONL records whether radii are active. Its overlap list also includes immature tracks, while the road-plane TTC rule requires mature tracks.

An image-space crossing can be a false positive caused by perspective. Monitor scene-specific alert rates and inspect footage before drawing conclusions. No operating threshold here is validated for road safety.

For the CPU backend install the realtime extra and run `python -m opensight.realtime` once. Add `--backend realtime` to **both** calibration and demo commands. Use motion association without `--encoder`. The LK5 profile is incompatible with the MobileNet profile. The unknown-camera image rule can warn before calibration. It evaluates predicted image overlap, which can occur between objects at different depths.
