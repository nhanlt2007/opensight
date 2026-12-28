# Guard operation and failure modes

Install and prepare both models using the [quickstart](../README.md). Guard is a read-only research observer. Keep the output separate from vehicle controls and emergency notification systems.

```sh
opensight guard --source traffic.mp4 --jsonl runs/frames.jsonl --record runs/overlay.mp4
opensight guard --source dashcam.mp4 --dashcam --jsonl runs/ego.jsonl --bell
opensight guard --source 0 --show --limit 500
opensight guard --source env:CAMERA_URL --jsonl runs/live.jsonl --webhook-env ALERT_URL
```

Use your own trusted video or an authorized camera. The numeric source selects a local webcam. A direct RTSP URL is accepted. For private streams, pass the environment variable name as shown to keep passwords out of shell history. Native decoders may still log connection details. The reader uses TCP where negotiated, with an eight-second open timeout and four-second read timeout on FFmpeg streams. A dropped stream exits with an error. There is no automatic reconnection. Press Q or Escape in the display window to stop. Without a JSONL path, telemetry goes to standard output. The optional bell emits the terminal BEL character and depends on terminal settings.

## Fixed-camera collision policies

```sh
opensight guard --source cctv.mp4 --policy guarded --jsonl guarded.jsonl
opensight guard --source cctv.mp4 --policy balanced --jsonl balanced.jsonl
opensight guard --source cctv.mp4 --policy review --jsonl review.jsonl
```

The default **guarded** profile uses a score threshold of 3.25. **Balanced** uses 2.25 and **review** uses 0.50. Use review to collect possible locations for manual inspection. It can trigger on almost every ordinary traffic clip. Keep external notifications off for review. The three settings only affect the fixed-view collision channel. A dashcam continues to use camera-relative estimates and rejects other policies.

A small supervised network processes eight past motion slices from two image resolutions, at up to 10 updates per second. Motion runs concurrently with detection. The caller waits for both branches on the current frame. A cut or time gap clears the motion history. A missing ground fit prevents metric contact estimation, while image motion can still produce a warning.

A fixed-view collision in `alerts` has a normalized image point, a score and a source field. The motion horizon of 1.1 s is the positive training interval. Only a nearby geometric contact supplies IDs and an estimated TTC. A motion-only alert has an empty ID list and no TTC. The image marker locates that forecast. A score has no probability interpretation. `metric_contacts` and `motion_peaks` are intermediate evidence. Peaks occur only at inference updates. The webhook cooldown groups all motion-only alerts of the same kind for two seconds. Clip-level recall measures the raw JSONL stream before this cooldown.

## What a warning means

* **Metric contact** requires positive predicted time to contact below 1.5 seconds. For pairs, use radius 1 m per object, closing speed ≥1.25 m/s, peak pair speed ≥2 m/s and a 30 ms exclusion for existing contact. In fixed views, at least one box center must move a quarter of a box dimension in normalized image coordinates over a window of up to 0.4 s. Two consecutive candidate frames are required. On fixed cameras this contact can strengthen a nearby motion peak. On dashcams this rule directly triggers collision warnings. A perspective error or identity switch can still produce an alert.
* **Cut-in** flags lateral convergence at short longitudinal separation, or movement toward a camera-relative corridor with `--dashcam`. It assumes approximately forward-facing axes. **Wrong-way** needs an explicit permitted direction in ground coordinates, for example `--direction 0 1` on a one-way view. The speed threshold against that direction is 2 m/s.
* **Unseen road obstacle** means a nonstandard prompt match at score ≥0.25 within a forward corridor. This includes animals or cargo in the default vocabulary. The name does not establish novelty, drivable space or danger. A custom label such as “white van” also falls outside the default vehicle allowlist. Inspect the vocabulary before enabling notifications.
* A separate `image_advisories` array records image-plane overlap candidates for analysis. These have separate IDs. They never trigger a bell, red metric warning or webhook. A rejected ground plane pauses metric alerts.

## Telemetry

Each frame carries time, frame number, track generation, keyframe status, ground support fraction, estimated camera height, tracks, image advisories and confirmed rule alerts. Tracks include the full-resolution box, estimated position and velocity on the road, mode probabilities, age and forecast end radius. IDs can restart when the generation changes. The indicator `estimated` is never a survey certificate. The height and horizontal scale depend on an assumed 70-degree field of view, square pixels and a centered principal point.

Optional webhook delivery sends only time, a marker for estimated geometry and new alerts as JSON. The destination must use HTTPS, except for a local test receiver. A bounded eight-message queue, two-second per-event cooldown, short network timeouts and disabled redirects keep delivery off the inference thread. Failures or backlog are reported at shutdown. There is no persistent spool, signing, delivery guarantee or automatic retry. Restrict access to telemetry. No webhook is enabled by default.

The filter uses nominal FPS for dynamical time steps. File timestamps are used to score events. Variable frame rates, moving cameras, zoom and camera vibration degrade estimates. The dashcam option adds a camera-relative closing rule and smooths the fitted plane. There is no visual odometry, ego CAN input, lane segmentation or metric speed certification. A straight queue, an overpass or a bend can defeat these assumptions.
