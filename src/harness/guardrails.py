"""Execution guardrails, provider stop-reason mapping, batch IDs, and checkpointing (§4.1, §4.3, §4.4)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.schema import FailureType

DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_MAX_TURN_TOKENS = 8192
DEFAULT_SAFETY_MARGIN = 64
DEFAULT_MIN_TOKENS_FLOOR = 1024

# Fields that must never appear in trace files (§4.4).
FORBIDDEN_TRACE_FIELDS: frozenset[str] = frozenset(
    {
        "clinvar_label",
        "clinvar_label_fine",
        "cohort",
        "h2_arm",
        "is_conflicting",
        "in_retest",
        "match_id",
        "label_at_cut",
        "change_type",
        "review_stars",
    }
)


class ContextOverflowError(RuntimeError):
    """Raised when remaining context falls below the 1,024-token floor (§4.3)."""

    failure_type = FailureType.CONTEXT_OVERFLOW_ERROR


class TokenCapExceededError(RuntimeError):
    """Raised when a variant exceeds 3x the model's Phase 2 median total tokens (§4.3)."""

    failure_type = FailureType.TOKEN_CAP_ERROR


class SpendHaltError(RuntimeError):
    """Raised before any batch round that would cross the cumulative spend halt (§4.3, §5)."""


def compute_max_tokens(
    prompt_len: int,
    *,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    max_turn_tokens: int = DEFAULT_MAX_TURN_TOKENS,
    safety_margin: int = DEFAULT_SAFETY_MARGIN,
    min_tokens_floor: int = DEFAULT_MIN_TOKENS_FLOOR,
) -> int:
    """Compute per-turn `max_tokens` clamp with the 1,024-token overflow floor (§4.3).

    Formula: `min(8192, max_model_len - prompt_len - 64)`.
    Raises `ContextOverflowError` if the resulting budget is `< 1024`.
    """
    if prompt_len < 0:
        raise ValueError(f"prompt_len must be non-negative, got {prompt_len}")
    budget = min(max_turn_tokens, max_model_len - prompt_len - safety_margin)
    if budget < min_tokens_floor:
        raise ContextOverflowError(
            f"Remaining token budget {budget} is below floor {min_tokens_floor} "
            f"(prompt_len={prompt_len}, max_model_len={max_model_len})."
        )
    return budget


def map_provider_stop_reason(
    provider: str,
    finish_reason: str | None,
    *,
    stop_details: dict[str, Any] | None = None,
    has_refusal_field: bool = False,
) -> tuple[FailureType | None, str | None]:
    """Map provider-specific finish/stop signals to canonical FailureType (§4.3, §7).

    Returns `(failure_type, detail)` where `failure_type` is `None` for normal stops.
    """
    p = provider.strip().lower()
    reason = finish_reason.strip().lower() if isinstance(finish_reason, str) else ""
    details = stop_details or {}

    if has_refusal_field:
        category = details.get("category") or "model_refusal"
        return FailureType.REFUSAL_ERROR, str(category)

    if p == "anthropic":
        if reason == "max_tokens":
            return FailureType.TRUNCATION_ERROR, "max_tokens"
        if reason == "refusal":
            category = details.get("category") or "refusal"
            return FailureType.REFUSAL_ERROR, str(category)
        return None, None

    if p in {"openai", "vllm", "deepseek", "qwen", "openrouter"}:
        if reason in {"length", "max_output_tokens", "max_tokens"}:
            return FailureType.TRUNCATION_ERROR, reason
        if reason in {"content_filter", "refusal"}:
            category = details.get("category") or reason
            return FailureType.REFUSAL_ERROR, str(category)
        return None, None

    if p == "gemini":
        if reason in {"max_tokens", "length"}:
            return FailureType.TRUNCATION_ERROR, reason
        if reason in {
            "safety",
            "recitation",
            "prohibited_content",
            "blocklist",
            "spii",
            "refusal",
            "image_safety",
        }:
            return FailureType.REFUSAL_ERROR, reason
        return None, None

    raise ValueError(f"Unsupported provider: {provider!r}")


@dataclass(frozen=True)
class BatchCustomId:
    variant_id: str
    pass_name: str
    turn: int


def make_custom_id(variant_id: str, pass_name: str, turn: int) -> str:
    """Construct canonical batch custom_id `{variant_id}__{pass}__t{k}` (§4.1)."""
    if "__" in variant_id or "__" in pass_name:
        raise ValueError("variant_id and pass_name must not contain '__'")
    if turn < 0:
        raise ValueError(f"turn must be >= 0, got {turn}")
    return f"{variant_id}__{pass_name}__t{turn}"


def parse_custom_id(custom_id: str) -> BatchCustomId:
    """Parse canonical batch custom_id `{variant_id}__{pass}__t{k}`."""
    parts = custom_id.split("__")
    if len(parts) != 3 or not parts[2].startswith("t"):
        raise ValueError(f"Malformed custom_id: {custom_id!r}")
    try:
        turn = int(parts[2][1:])
    except ValueError as exc:
        raise ValueError(f"Malformed turn suffix in custom_id: {custom_id!r}") from exc
    if turn < 0:
        raise ValueError(f"Negative turn in custom_id: {custom_id!r}")
    return BatchCustomId(variant_id=parts[0], pass_name=parts[1], turn=turn)


def index_batch_results(
    results: Iterable[dict[str, Any]],
    *,
    id_field: str = "custom_id",
) -> dict[str, dict[str, Any]]:
    """Index shuffled batch results strictly by `custom_id`, never by position (§4.1, §7)."""
    indexed: dict[str, dict[str, Any]] = {}
    for item in results:
        if id_field not in item or not isinstance(item[id_field], str):
            raise ValueError(f"Batch result missing string {id_field!r}: {item!r}")
        cid = item[id_field]
        # Validate canonical format
        parse_custom_id(cid)
        if cid in indexed:
            raise ValueError(f"Duplicate batch {id_field}: {cid!r}")
        indexed[cid] = item
    return indexed


class TokenCapGuard:
    """Per-variant token cap guard set at 3x Phase 2 median total tokens (§4.3)."""

    def __init__(self, phase2_median_tokens: float, multiplier: float = 3.0) -> None:
        if phase2_median_tokens <= 0 or multiplier <= 0:
            raise ValueError("phase2_median_tokens and multiplier must be positive")
        self.phase2_median_tokens = float(phase2_median_tokens)
        self.multiplier = float(multiplier)
        self.cap_tokens = self.phase2_median_tokens * self.multiplier

    def check(self, total_tokens: int) -> None:
        """Raise TokenCapExceededError if total_tokens exceeds the cap."""
        if total_tokens > self.cap_tokens:
            raise TokenCapExceededError(
                f"Variant total_tokens={total_tokens} exceeds token cap {self.cap_tokens:.1f} "
                f"({self.multiplier}x Phase 2 median {self.phase2_median_tokens:.1f})."
            )


class SpendGuard:
    """Cumulative spend halt guard checked before each batch round (§4.3, §5)."""

    def __init__(self, spend_halt_usd: float, initial_spend_usd: float = 0.0) -> None:
        if spend_halt_usd <= 0:
            raise ValueError("spend_halt_usd must be positive")
        if initial_spend_usd < 0:
            raise ValueError("initial_spend_usd must be non-negative")
        self.spend_halt_usd = float(spend_halt_usd)
        self.cumulative_spend_usd = float(initial_spend_usd)

    def check_before_round(self, estimated_round_usd: float = 0.0) -> None:
        """Halt before starting a batch round that would cross `spend_halt_usd`."""
        if estimated_round_usd < 0:
            raise ValueError("estimated_round_usd must be non-negative")
        projected = self.cumulative_spend_usd + estimated_round_usd
        if projected > self.spend_halt_usd:
            raise SpendHaltError(
                f"Projected spend ${projected:.4f} (current ${self.cumulative_spend_usd:.4f} + "
                f"round ${estimated_round_usd:.4f}) exceeds halt limit ${self.spend_halt_usd:.4f}."
            )

    def record_spend(self, actual_round_usd: float) -> None:
        if actual_round_usd < 0:
            raise ValueError("actual_round_usd must be non-negative")
        self.cumulative_spend_usd += float(actual_round_usd)


class TraceCheckpointStore:
    """Append-only JSONL trace store with immediate flush and resume support (§4.4)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: dict[str, Any]) -> None:
        forbidden = FORBIDDEN_TRACE_FIELDS.intersection(record.keys())
        if forbidden:
            raise ValueError(f"Trace records must not contain label/cohort fields: {sorted(forbidden)}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def load_records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Corrupt JSONL at {self.path}:{line_no}: {exc.msg}") from exc
        return records

    def completed_keys(self, key_fields: tuple[str, ...] = ("variant_id", "seed")) -> set[tuple[Any, ...]]:
        """Return the set of already-completed checkpoint keys for resume (§4.4)."""
        keys: set[tuple[Any, ...]] = set()
        for rec in self.load_records():
            keys.add(tuple(rec[k] for k in key_fields))
        return keys

    def pending_items(
        self,
        items: Iterable[dict[str, Any]],
        key_fields: tuple[str, ...] = ("variant_id", "seed"),
    ) -> list[dict[str, Any]]:
        """Filter an iterable of work items down to those not yet checkpointed."""
        done = self.completed_keys(key_fields=key_fields)
        return [item for item in items if tuple(item[k] for k in key_fields) not in done]
