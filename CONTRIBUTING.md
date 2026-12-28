# Contributing

Reproduce a defect on a clean checkout and include the commit, OS, Python and Rust versions. For tracking issues, prefer a minimal sequence of center points, expected IDs and actual IDs. Keep private recordings and checkpoints out of Git.

Use a virtual environment and install `python -m pip install -e ".[test,video,vision,train,evaluation]"`. Run `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked` and `pytest -v`. Full tests download public model weights and real footage. Core-only tests need the test extra.

For benchmark changes include the device, model version, data split, warm-up and timed operations. Report errors and missed targets. Keep the evaluation split independent of calibration and tuning. For vulnerabilities follow [SECURITY.md](SECURITY.md).
