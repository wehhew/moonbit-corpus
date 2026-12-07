## Summary

<!-- Briefly describe what this PR changes and why. -->

## Contribution Type

- [ ] Pipeline / Toolchain Feature or Bug Fix (`feat/` or `fix/`)
- [ ] New Permissive MoonBit Data Source Manifest (`configs/community_sources.yaml` — **no raw `.mbt` source copies!**)
- [ ] Documentation / Tests (`docs/` or `test/`)

## Pre-Submission Checklist

- [ ] Base branch is **`dev`** (never target `main` directly unless cutting a release).
- [ ] All modified text files use **UTF-8 without BOM** and **Unix LF (`\n`)** line endings.
- [ ] Zero `data/` artifacts, Parquet/JSONL outputs, model weights, `.env`, secrets, or local absolute paths committed.
- [ ] If adding data sources to `configs/community_sources.yaml`:
  - [ ] Every repository carries a physically verified permissive SPDX license (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Zlib`, etc.) with zero copyleft contamination.
  - [ ] Verified non-overlap with locked holdouts (`HumanEval-MoonBit`, `MBPP-MoonBit`, `McEval-Hard`, `SWE-AGI`) and existing corpus via `uv run mbcorpus precheck-incoming`.
- [ ] Local verification passed:
  - [ ] `moon -C mbt_core check --deny-warn` & `moon -C mbt_core test --target wasm`
  - [ ] `uv run pytest -q -W error::SyntaxWarning`
