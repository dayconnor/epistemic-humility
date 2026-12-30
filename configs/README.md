# Reproducible Configs

Checked-in TOML configurations documenting the exact Tier 1, Tier 2, and local environment parameters used in `epistemic-humility` v0.1.0.

| File | Scope | Reference Runner / Loader |
| :--- | :--- | :--- |
| `eval_tier1.toml` | BF16 open-weights vLLM evaluation (Colab A100, 3 seeds) | `notebooks/run_tier1_vllm.ipynb` / `src/harness/runner_vllm.py` |
| `eval_tier2.toml` | Tier 2 API runs + Phase 2 medians & spend halts | `uv run python -m harness.run_tier2` |
| `env_dev_local.toml` | Standalone local / `verifiers.v1` DEV environment config | `src/env/verifiers_env.py` (`load_environment`) |

## Example Commands

```bash
# Tier 2 calibration check (dry run; no API spend)
uv run python -m harness.run_tier2 --preset claude-opus-5-5 --split dev --dry-run

# Inspect exported trace summary without local JSONL traces
uv run python scripts/inspect_traces.py --from-web-json --summary

# Package holdout-free trace archive for GitHub Releases / Hugging Face
uv run python scripts/package_public_traces.py \
  --traces-dir results/traces \
  --out dist/epistemic-humility-traces-v0.1.tar.gz \
  --include-dev --include-archive
```
