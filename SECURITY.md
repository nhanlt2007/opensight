# Security and intended use

Report security issues privately through [GitHub security advisories](https://github.com/nhanlt2007/opensight/security/advisories/new).
Include a minimal synthetic reproducer, version, platform and impact. Do not share credentials,
identifying footage or model files in issues. Security fixes target main.

* Treat video, model weights and native decoders as trust boundaries. Use isolated environments,
  local trusted files, current dependencies and resource limits. Avoid passing network URLs.
* OWL-ViT uses a pinned revision with safetensors and disables remote Python code.
  After downloading the model once, use OpenVocabulary(offline=True).
  The optional comparison checks the expected SHA-256 hashes before loading YOLO weights.
  Do not load unknown pickle checkpoints or relax these checks for arbitrary files.
* A local pip-audit of the optional environment flagged Pillow 13.0.0 for
  [CVE-2026-137940](https://advisories.gitlab.com/pypi/pillow/CVE-2026-137940/).
  No fixed version was listed at scan time. OpenSight does not call ImageMath.
  Keep the vision and comparison extras isolated, use trusted media and update when a fix is available.
  The motion package has no Python runtime dependencies.
* Use cargo audit and pip-audit on the exact environment you deploy. Scans cannot prove absence of defects.

This is a research prototype. Forecasts use image coordinates or an estimated ground plane. Perspective, camera motion,
occlusion and detection errors may create spurious alerts or hide hazards. Never use these
outputs for driving, emergency response, safety-critical decisions or control.

The default preview requests a fixed byte range and checks its SHA-256 before decoding.
MobileCLIP uses a pinned safetensors revision. Torchvision downloads its own pretrained detector.
Use only trusted local checkpoints with the optional appearance encoder. Treat calibration files
as data from a trusted operator. Their schema and identifiers cannot attest to label quality.
Camera-specific projection and replay of one dataset do not establish collision reliability.
