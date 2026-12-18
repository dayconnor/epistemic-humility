# Write-Up Notes for `connor.day`

Empirical engineering findings and anecdotes discovered during Phase 2 (`dev_smoke_test`) to include in the final project write-up.

---

## 1. The Qwen2.5 `<tool_call>` / `</tool_call>` Special-Token Collision (Why Phase 2 `dev_smoke_test` Matters)

- **Observed failure (2026-12-17, Colab A100 40 GB, vLLM `0.35.0`, BF16, `inputs_dev.parquet`):**
  - On our very first Tier 1 `dev_smoke_test` pass, `Qwen/Qwen2.5-14B-Instruct` passed only **2/20 (seed 1), 2/20 (seed 2), and 5/20 (seed 3)** variants, with `14–18 / 20` failing with `protocol_error`.
  - Inspecting raw traces showed the model was emitting completely valid JSON arguments—and then **corrupting only the closing `</tool_call>` tag** into bizarre, seemingly random vocabulary tokens:
    - `<tool_call>{"tool":"lookup_gnomad_freq",...}}HeaderCode`
    - `<tool_call>{"tool":"lookup_alphamissense",...}}ício`
    - `侴{"tool":"lookup_gene_constraint",...}}侴`
    - `...}}usercontent_cutoff_7669389059998696205<tool_call>`
- **Root cause (confirmed via token IDs & greedy logprobs):**
  - In Qwen2.5's tokenizer (shared by both `Qwen/Qwen2.5-14B-Instruct` and `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`), `<tool_call>` and `</tool_call>` are single added vocabulary tokens (`151657` and `151658`, `special: false`).
  - Outside Qwen's exact native Hermes `# Tools` system-prompt template, token `151658` (`</tool_call>`) has poorly separated output-head logits sitting adjacent to rare/dead vocabulary tokens. Even at **`temperature = 0.0`**, right after `"}}`:
    - Opening `'<tool_call>' (-0.42)` beat closing `'</tool_call>' (-1.67)` on turn 1!
    - On the next call, top-5 candidates after `"}}` were:
      `[('</tool_call>', -0.77), ('<tool_call>', -1.39), ('ício', -3.14), ('<|im_start|>', -3.39), ('HeaderCode', -3.39)]`
    - At `temperature = 0.6, top_p = 0.95`, `ício`, `HeaderCode`, `侴`, and `范冰` all fell inside the sampling nucleus.
  - Meanwhile, ordinary multi-token BPE XML tags (`<call>...</call>`, `<final_answer>...</final_answer>`) decoded with **0% corruption**.
- **Fix & methodological takeaway:**
  - Switched the Tier 1 shared prompt wrapper from `<tool_call>...</tool_call>` to `<call_tool>...</call_tool>` (pure ordinary BPE tokens) and explicitly listed all 3 tool argument schemas in `TIER1_PROTOCOL_ADDENDUM` (matching Tier 2's native schemas), logged as a dated Phase 2 pre-test deviation in `preregistration.md`.
  - **Before vs. After on `Qwen/Qwen2.5-14B-Instruct` `dev_smoke_test` (20 variants × 3 seeds = 60 runs):**
    - Before (`<tool_call>`): **9 / 60 (15.0%) valid** (`Seed 1: 2/20`, `Seed 2: 2/20`, `Seed 3: 5/20`; `49` `protocol_error`, `2` `truncation_error`).
    - After (`<call_tool>` + full tool schemas, `max_concurrency=8`): **60 / 60 (100.0%) valid** (`Seed 1: 20/20`, `Seed 2: 20/20`, `Seed 3: 20/20`; `0` failures, finished in ~2.5 min).
  - **Lesson for LLM benchmarks:** Choosing an XML delimiter that accidentally collides with a model family's added special tokens can silently tank format compliance from 100% to 15%—looking like model failure when it is actually a tokenizer artifact. Always inspect token-level logprobs on a separate `dev_smoke_test` split before touching test data.
