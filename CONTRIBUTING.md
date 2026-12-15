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

# 3. Verify CLI health check
uv run mbcorpus doctor
```

---

## 3. Branching & Pull Request Workflow

We follow the branching strategy documented in [`docs/WORKFLOW.md`](docs/WORKFLOW.md):

1. **Fork & Branch off `dev`**: Never push directly to `main` or `dev`. Create a descriptive branch off **`dev`**:
   - `feat/<short-topic>` for new pipeline capabilities
   - `fix/<short-topic>` for bug fixes or real-world hardening
   - `data/<short-topic>` for adding permissive sources to `configs/community_sources.yaml`
   - `docs/<short-topic>` or `chore/<short-topic>` for documentation and maintenance
2. **Pull Request target**: Open your PR against **`dev`** and complete `.github/PULL_REQUEST_TEMPLATE.md`. Releases are promoted from `dev` to `main` after full QA checks pass.
3. **CI gates**: Every PR must pass GitHub Actions (`mbt_core` `--deny-warn` check + Wasm tests + full `uv run pytest`).

---

## 4. Submitting MoonBit Source Code (Manifest-Only Rule)

**Never commit raw `.mbt` source code copies, `.zip` archives, or Parquet files into this Git repository.** Doing so bloats Git history and breaks automated SPDX license provenance and transitive dependency auditing.

Instead, deliver MoonBit source code in one of two sanctioned ways:

### Option A: Manifest PR (Recommended for Public GitHub / `mooncakes.io` Repos)
1. If you authored original MoonBit 1.0 code, publish it in a public Git repository under your own account with a physical permissive `LICENSE` file (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Zlib`).
2. Add an entry to [`configs/community_sources.yaml`](configs/community_sources.yaml) (URL, declared `spdx`, optional `commit_sha`, and `module_name`).
3. Open a PR targeting `dev` (or open a **Submit MoonBit Data Source** issue).

### Option B: Local Drop-in Bundle (For Bulk Offline Collections)
Organize collected repositories under a local gitignored directory (`data/incoming/<batch_name>/`):
```text
data/incoming/<batch_name>/
  <owner>__<repo_a>/
    LICENSE
    moon.mod
    source_manifest.json   # optional: {"url": "...", "spdx": "MIT", "module_name": "..."}
    *.mbt
  <owner>__<repo_b>/
    ...
```
Then run the **4-layer pre-cleaning deduplication gate** below *before* running `moonc` compilation or Stage 1–6 cleaning.

---

## 5. Pre-Cleaning 4-Layer Deduplication Against Existing Corpus

Before external repositories enter expensive `moonc 1.0` compilation, AST migration, or SFT/RLVR synthesis, run our zero-source-text fingerprint precheck (`mbcorpus build-dedup-index` + `mbcorpus precheck-incoming`):

1. **Layer 0 (URL / Module / Blocklist)**: Normalizes GitHub URLs (`git@`, `.git`, casing) and `mooncakes.io` modules; rejects already-ingested repos, copyleft/unknown SPDX declarations, `explicitly_excluded_repos`, and locked holdout names (`HumanEval`, `MBPP`, `McEval`, `SWE-AGI`, `LeetCode`).
2. **Layer 1 (File SHA-256 & Fork Detection)**: Computes BOM-stripped LF-normalized SHA-256 across all `.mbt` files; rejects renamed forks/mirrors whose duplicate file ratio reaches `--fork-threshold` (default `0.80`), or strips individual vendored duplicates (`accept_partial`).
3. **Layer 2 (Token MinHash LSH Near-Duplicate Screen)**: Strips `//` line comments and queries a deterministic 128-permutation MinHash LSH (`Jaccard >= 0.85`) to catch comment/whitespace-tweaked copies.
4. **Layer 3 (RL-Exclusive Cluster Isolation)**: Any incoming repository matching an existing `rl_verifiable` URL, file SHA-256, or MinHash signature is **hard-blocked from entering CPT/SFT**, preserving `(CPT ∪ SFT) ∩ RL = ∅`.

```bash
# 1a. Download the pre-built v1.5.1 read-only fingerprint index (hashes & MinHash signatures only, zero source code)
huggingface-cli download wehhew/moonbit-corpus reports/v1_5_1_dedup_index.json.gz \
  --repo-type dataset --local-dir data
# (Or direct HTTPS: https://huggingface.co/datasets/wehhew/moonbit-corpus/resolve/main/reports/v1_5_1_dedup_index.json.gz)

# 1b. Or rebuild the lightweight fingerprint index locally from your own staging artifacts
uv run mbcorpus build-dedup-index \
  --parquet-dir data/full_scale/parquet \
  --manifests-dir data/full_scale/manifests \
  --raw-dir data/full_scale/raw/mooncakes_unpacked \
  --raw-dir data/full_scale/raw/community_repos \
  --output data/reports/v1_5_1_dedup_index.json.gz

# 2a. Precheck a community YAML manifest (CI gate mode: exits 1 if any entry is rejected)
uv run mbcorpus precheck-incoming \
  --index data/reports/v1_5_1_dedup_index.json.gz \
  --sources-yaml configs/community_sources.yaml \
  --fail-on-reject

# 2b. Precheck a local drop-in source bundle BEFORE cleaning (pass --allow-version-upgrade for in-cluster mooncakes upgrades)
uv run mbcorpus precheck-incoming \
  --index data/reports/v1_5_1_dedup_index.json.gz \
  --incoming-dir data/incoming/batch_01 \
  --output-dir data/reports/precheck_batch_01
```

---

## 6. Submitting Models to the Open Leaderboard

To add any open, frontier, or fine-tuned model evaluated on the locked 736-task MoonBit 1.0 holdout (`mbcorpus eval-bench`, reporting `max_new_tokens`, `max_turns`, `num_samples`, `temperature`, `chat_template`, `thinking_enabled`, and `leaked_training_docs = 0`), open a **Submit Open Leaderboard Result** issue or submit a PR directly to [`wehhew/moonbit-corpus-site`](https://github.com/wehhew/moonbit-corpus-site/pulls) updating `metrics/benchmarks.json`.

---

## 7. Non-Negotiable Corpus & Engineering Invariants

All contributions must preserve these core guarantees (see [`docs/QUALITY_ASSURANCE.md`](docs/QUALITY_ASSURANCE.md)):

1. **Strict Permissive Licensing & Attribution**: `cpt_permissive`, `sft_permissive`, and `rl_verifiable` accept **only** physically verified permissive SPDX licenses with zero transitive copyleft dependencies. `CC-BY-SA-4.0` documentation prose stays strictly isolated in `cpt_docs_cc_by_sa`.
2. **Zero Holdout Contamination**: Locked holdout benchmarks (`HumanEval-MoonBit`, `MBPP-MoonBit`, `McEval-Hard`, `SWE-AGI`) remain strictly excluded, and `(CPT ∪ SFT) ∩ RL = ∅`.
3. **Compiler Truth & Zero-Privilege Wasm Sandbox**: Never relax `moon check --deny-warn`, anti-cheat probes, `pre-build` quarantine rules, `configs/empty_wasm_policy.json` (`{}`), or process timeout guards.
4. **File Encoding & Secrets Hygiene**: UTF-8 without BOM, Unix LF (`\n`), zero committed `data/` outputs, weights, `.env`, or tokens.

---

## 8. License

By contributing to `moonbit-corpus`, you agree that your pipeline code contributions are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). Upstream corpus records retain their original permissive licenses and attribution notices in `THIRD_PARTY_NOTICES.md`.
