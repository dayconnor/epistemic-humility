# Agent Engineering Rules — Clinical Variant Calibration Benchmark

Follow these rules in every session working in this repository.

## 1. Pre-Registration & Holdout Isolation (§2.0)

- **Never access holdout data:** Do not read, inspect, or upload anything under `$VCB_HOLDOUT_DIR` (`~/vcb-holdout/`, specifically `variants_ground_truth.parquet` and `inputs_retest.parquet`) or test-cohort traces before Phase 4 completes.
- **Develop on `dev_smoke_test` only:** All harness debugging, prompt checks, and smoke runs use `data/parquet/inputs_dev.parquet` and write traces strictly under `results/traces/dev/`.
- **Protect frozen artifacts:** Do not modify frozen prompts (`src/harness/prompts.py`), frozen public Parquet/reference files (`data/parquet/`, `data/reference/`), or frozen `src/eval/` code after freeze without logging a dated deviation in `preregistration.md`.

## 2. Ground Every Contract in Upstream Code

- Before writing code or test fixtures that consume a Parquet table, JSONL trace, or `manifest.json` field, read the upstream producer (`src/etl/cohorts.py`, `src/harness/tools.py`, `src/harness/runner_batch.py`, `src/harness/manifest.py`) or inspect the real `data/parquet/*.parquet` schema. Never guess column names or enum values from memory.
- Key canonical contracts to preserve:
  - `h2_arm`: uppercase `"HIGH"` / `"LOW"` / `None`.
  - `chrom`: no `"chr"` prefix (e.g. `"17"`, `"X"`).
  - `tool_gnomad.parquet`: `chrom, pos, ref, alt, af_joint, af_grpmax, grpmax_group, ac_joint, an_joint, nhomalt_joint`.
  - `tool_alphamissense.parquet`: `chrom, pos, ref, alt, uniprot_id, transcript_id, protein_variant, am_pathogenicity, am_class`.
  - `tool_gene_constraint.parquet`: `gene_symbol, transcript_id, pli, loeuf, mis_z, syn_z`.
  - Dev trace isolation: ALL dev splits (Tier 0, Tier 1, Tier 2) write to `results/traces/dev/`, never top-level `results/traces/`.
  - Pass 2 isolation: `pass2_retest` traces and costs never enter leaderboard scores, `cost_per_variant_usd`, or H1–H3 tests.
  - D4 fallback isolation: any `awq-4bit` / quantized Tier 1 run is excluded from pooled H2/H3 statistics.
  - Provider wire schemas: strip `additionalProperties` for Gemini `v1beta` `FunctionDeclaration.parameters`; preserve provider reasoning blocks / thought signatures verbatim; never append empty `content: []` or `parts: []` assistant turns on retry.

## 3. Plan-to-Code Handoff

- Whenever writing a plan before implementation (or orchestrating a faster builder model), include a concise **Exact Contracts** block listing exact column names, enum casing, JSON keys, provider wire constraints, and `clinical_variant_calibration_spec.md` section references so the implementation step never has to infer them.

## 4. Test Real Data Paths & Edge Cases

- Test fixtures must match real production schemas (never invent simplified columns).
- In tests using mock executors or `VariantToolBox`, assert on actual tool response payloads (e.g. `"found": true` and expected values) so swallowed `toolbox.dispatch` errors (such as DuckDB `Binder Error`s) cannot pass silently.
- Cover operational edge cases explicitly: checkpoint resume preserving prior spend/records, `retry_backoff_seconds=0`, transient 5xx/network retries during polling and calls, template-injected `<think>` prefixes (`...</think>`), empty assistant turns on retry, and `dev*`/`pass2_retest` filtering.

## 5. Mandatory Pre-Handoff Verification

Before marking any phase or major feature complete, run and report:

1. Full test suite: `uv run pytest -v`
2. Clean-process imports across all four packages to rule out circular imports:
   ```bash
   uv run python -c "import harness" && uv run python -c "import eval" && uv run python -c "import etl" && uv run python -c "import env"
   ```
3. Frozen prompt SHA-256 check against `preregistration.md` (`SYSTEM_PROMPT_CLINICAL` and `SYSTEM_PROMPT_TIER1`).
4. A brief spec-to-code checklist mapping each requirement in `clinical_variant_calibration_spec.md` for the phase to the implementing/testing files, explicitly calling out anything still unverified on live APIs or GPUs.

## 6. Git Review Gate

- **Never commit or push without explicit user approval:** Do not run `git commit` or `git push` (or amend/force-push) until the user has reviewed the changes and explicitly asked to commit or push them.

## 7. Work Efficiently
- Every turn re-sends the whole conversation, so batch: in each turn, issue in parallel every independent search, read and edit or write you need next. Run all independent search operations at once; read all needed files (data, documents, references, source) in the same turn; read whole files within the max limit of your tool to read files, otherwise substantial ranges per read, plus the top of the file (for headers) if you may edit it; create or edit all files in one turn. In the shell, chain dependent steps with && and independent checks with ; so execution, validation, and status or diff checks happen in a single command across all affected targets; when a command fails, fix all reported errors before re-running. Never one call per turn; never repeat a search or re-read content you already know that hasn't changed. Working efficiently never means skipping checks to save turns; don't re-run passing tests or diffs without new edits.
