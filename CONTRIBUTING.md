# Contributing to `moonbit-corpus`

Thank you for helping build an open, compiler-verified, contamination-free **MoonBit 1.0** training corpus and reproducible data pipeline (`CPT`, `SFT`, and zero-privilege Wasm `RLVR`).

---

## 1. Prerequisites

- **MoonBit 1.0 Toolchain** (`moon` / `moonc` >= `v1.0.0-rc1`):
  - Install from <https://www.moonbitlang.com/download/> and verify with `moon version --all`.
- **Python 3.11+** and **[`uv`](https://docs.astral.sh/uv/)**:
  - Sync development dependencies:
    ```bash
    uv sync --extra dev
    ```
- **Git** (configured with Unix `LF` line endings; see `.gitattributes`).

---

## 2. Local Verification Commands

Before opening a pull request, build the native MoonBit semantic core (`mbt_core`) and run both the MoonBit and Python test suites:

```bash
# 1. Check, test, and build the MoonBit Wasm semantic core
moon -C mbt_core update
moon -C mbt_core check --deny-warn
moon -C mbt_core test --target wasm
moon -C mbt_core build --target wasm --release

# 2. Run the full Python verification suite (zero SyntaxWarnings)
uv run pytest -q -W error::SyntaxWarning
```

You can also verify the CLI health check locally:

```bash
uv run mbcorpus doctor
```

---

## 3. Branching & Pull Request Workflow

We follow the branching strategy documented in [`docs/WORKFLOW.md`](docs/WORKFLOW.md):

1. **Default development base**: Create feature or bugfix branches off **`dev`** (never push directly to `main` or `dev`):
   - `feat/<short-topic>` for new pipeline capabilities or data sources
   - `fix/<short-topic>` for bug fixes or real-world hardening
   - `docs/<short-topic>` or `chore/<short-topic>` for documentation and maintenance
2. **Pull Request target**: Open your PR against **`dev`**. Releases are promoted from `dev` to `main` via release PRs after full QA gates pass.
3. **CI gates**: Every PR must pass GitHub Actions (`mbt_core` `--deny-warn` check + Wasm tests + full `uv run pytest`).

---

## 4. Non-Negotiable Corpus & Engineering Invariants

All contributions to the pipeline and source registries must preserve these core guarantees (see [`docs/QUALITY_ASSURANCE.md`](docs/QUALITY_ASSURANCE.md)):

1. **Strict Permissive Licensing & Attribution**:
   - `cpt_permissive`, `sft_permissive`, and `rl_verifiable` accept **only** physically verified permissive SPDX licenses (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Unlicense`, `CC0-1.0`, `Zlib`, etc.) with zero transitive copyleft dependencies.
   - `CC-BY-SA-4.0` documentation prose from `moonbitlang/moonbit-docs` is strictly isolated into `cpt_docs_cc_by_sa` and temporally verified (`>= 2024-07-04T00:00:00Z`).
   - Do **not** add repositories listed in `configs/sources.yaml` under `explicitly_excluded_repos` (e.g., all-rights-reserved books, `CC-BY-NC-ND`, `MPSL`, or locked holdout benchmarks).
2. **Zero Holdout Contamination**:
   - Locked evaluation benchmarks (`HumanEval-MoonBit`, `MBPP-MoonBit`, `McEval-Hard`, `SWE-AGI`) must remain strictly excluded via `HoldoutDecontamIndex` and `SweAgiBlocklist`.
   - Repository clusters routed to `rl_verifiable` must have zero overlap with `CPT` or `SFT` clusters.
3. **Compiler Truth & Zero-Privilege Wasm Sandbox**:
   - All SFT code blocks and RLVR reference solutions must pass `moonc` 1.0 compilation (`--deny-warn`) and zero-privilege Wasm test execution (`configs/empty_wasm_policy.json = {}`).
   - Never relax anti-cheat checks, build-script quarantine rules (`pre-build`), or process timeout guards.
4. **File Encoding, Line Endings & Secrets Hygiene**:
   - All text files must use **UTF-8 without BOM** and **Unix LF (`\n`)** line endings.
   - **Never commit** `data/`, Parquet/JSONL artifacts, model weights, `.env` files, API tokens (`HF_TOKEN`, `GH_TOKEN`, etc.), or machine-specific absolute paths.

---

## 5. Reporting Issues & Suggesting Data Sources

- **Suggesting permissive MoonBit repositories**: Open an issue with the repository URL, verified SPDX license, and confirmation that it is not derived from any locked holdout benchmark.
- **Security vulnerabilities**: Please report sandbox escapes, build-hook bypasses, or credential issues privately to the repository maintainers before public disclosure.

---

## 6. License

By contributing to `moonbit-corpus`, you agree that your code contributions will be licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). Upstream corpus records retain their original permissive licenses and attribution notices in `THIRD_PARTY_NOTICES.md`.
