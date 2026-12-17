"""Concrete Tier 2A/2B provider batch/flex/API transports, decoders, and pricing (§4.1, §4.3, §5)."""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import httpx

from harness.runner_batch import BatchTurnResponse, NativeToolCall

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}


def _http_get_with_retries(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    max_retries: int = 5,
    backoff_seconds: float = 2.0,
) -> httpx.Response:
    """Perform an idempotent GET with exponential backoff on transient network/5xx/429 errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, headers=headers)
            if resp.status_code in _TRANSIENT_HTTP_STATUSES and attempt < max_retries:
                if backoff_seconds > 0:
                    time.sleep(backoff_seconds * (2**attempt))
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < max_retries:
                if backoff_seconds > 0:
                    time.sleep(backoff_seconds * (2**attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


@dataclass(frozen=True)
class ProviderPricing:
    """Per-1M-token USD pricing for a provider/model/transport route."""

    input_per_mtok: float
    cached_input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float = 0.0


# Default Tier 2 pricing table (USD per 1M tokens, verified 2026-12-16/17).
DEFAULT_TIER2_PRICING: dict[str, ProviderPricing] = {
    # Anthropic Batch API (50% off standard $4/$20; cache read 0.1x, write 1.25x of batch input)
    "claude-opus-5-5": ProviderPricing(
        input_per_mtok=2.00,
        cached_input_per_mtok=0.20,
        output_per_mtok=10.00,
        cache_write_per_mtok=2.50,
    ),
    # OpenAI Responses Batch API (50% off standard $2/$10; cached $0.05/MTok)
    "gpt-6.2-sol": ProviderPricing(
        input_per_mtok=1.00,
        cached_input_per_mtok=0.05,
        output_per_mtok=5.00,
    ),
    # Google AI Studio Batch / Flex (50% off standard $3/$15; implicit cache 95% off)
    "gemini-4-neon": ProviderPricing(
        input_per_mtok=1.50,
        cached_input_per_mtok=0.075,
        output_per_mtok=7.50,
    ),
    # DeepSeek-V4.1-Flash-1214 off-peak (default) and peak rates
    "deepseek-flash": ProviderPricing(
        input_per_mtok=0.15,
        cached_input_per_mtok=0.003,
        output_per_mtok=0.60,
    ),
    "deepseek-flash:peak": ProviderPricing(
        input_per_mtok=0.30,
        cached_input_per_mtok=0.006,
        output_per_mtok=1.20,
    ),
    # Qwen 3.8 Flash (Alibaba Cloud Model Studio Intl. / OpenRouter)
    "qwen3.8-flash": ProviderPricing(
        input_per_mtok=0.15,
        cached_input_per_mtok=0.015,
        output_per_mtok=0.47,
    ),
}


@dataclass(frozen=True)
class Tier2ModelPreset:
    """Locked §5 model defaults for Tier 2A/2B runs."""

    key: str
    tier: str  # "tier2a" | "tier2b"
    provider: str
    model_id: str
    default_transport: str  # "batch" | "flex" | "sync"
    reasoning_effort: str
    reasoning_state_rule: str
    pricing: ProviderPricing


TIER2_MODEL_PRESETS: dict[str, Tier2ModelPreset] = {
    "claude-opus-5-5": Tier2ModelPreset(
        key="claude-opus-5-5",
        tier="tier2a",
        provider="anthropic",
        model_id="claude-opus-5-5",
        default_transport="batch",
        reasoning_effort="high",
        reasoning_state_rule="preserve_verbatim_thinking_blocks_append_only",
        pricing=DEFAULT_TIER2_PRICING["claude-opus-5-5"],
    ),
    "gpt-6.2-sol": Tier2ModelPreset(
        key="gpt-6.2-sol",
        tier="tier2a",
        provider="openai",
        model_id="gpt-6.2-sol",
        default_transport="batch",
        reasoning_effort="high",
        reasoning_state_rule="preserve_verbatim_responses_output_items_append_only",
        pricing=DEFAULT_TIER2_PRICING["gpt-6.2-sol"],
    ),
    "gemini-4-neon": Tier2ModelPreset(
        key="gemini-4-neon",
        tier="tier2a",
        provider="gemini",
        model_id="gemini-4-neon",
        default_transport="batch",
        reasoning_effort="high",
        reasoning_state_rule="preserve_verbatim_model_content_and_thought_signatures",
        pricing=DEFAULT_TIER2_PRICING["gemini-4-neon"],
    ),
    "deepseek-flash": Tier2ModelPreset(
        key="deepseek-flash",
        tier="tier2b",
        provider="deepseek",
        model_id="deepseek-flash",
        default_transport="sync",
        reasoning_effort="high",
        reasoning_state_rule="preserve_verbatim_reasoning_content_across_tool_turns",
        pricing=DEFAULT_TIER2_PRICING["deepseek-flash"],
    ),
    "qwen3.8-flash": Tier2ModelPreset(
        key="qwen3.8-flash",
        tier="tier2b",
        provider="qwen",
        model_id="qwen3.8-flash",
        default_transport="sync",
        reasoning_effort="high",
        reasoning_state_rule="preserve_verbatim_assistant_message_across_tool_turns",
        pricing=DEFAULT_TIER2_PRICING["qwen3.8-flash"],
    ),
}


def resolve_pricing(model_id: str, pricing: ProviderPricing | None = None) -> ProviderPricing:
    """Resolve pricing by exact or prefix match, defaulting to zero if unknown."""
    if pricing is not None:
        return pricing
    if model_id in DEFAULT_TIER2_PRICING:
        return DEFAULT_TIER2_PRICING[model_id]
    lower = model_id.lower()
    for key, rate in DEFAULT_TIER2_PRICING.items():
        if key in lower:
            return rate
    return ProviderPricing(0.0, 0.0, 0.0, 0.0)


def estimate_turn_cost_usd(
    pricing: ProviderPricing,
    *,
    uncached_input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
) -> float:
    """Compute exact USD cost for one turn from uncached, cached, cache-write, and output tokens."""
    uncached = max(0, int(uncached_input_tokens))
    cached = max(0, int(cached_input_tokens))
    out = max(0, int(output_tokens))
    cwrite = max(0, int(cache_write_tokens))
    write_rate = pricing.cache_write_per_mtok if pricing.cache_write_per_mtok > 0 else pricing.input_per_mtok
    usd = (
        uncached * pricing.input_per_mtok
        + cached * pricing.cached_input_per_mtok
        + cwrite * write_rate
        + out * pricing.output_per_mtok
    ) / 1_000_000.0
    return round(usd, 8)


def _safe_json_loads_args(raw: Any) -> dict[str, Any]:
    """Safely parse tool call arguments JSON string into a dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            return {"_raw_arguments": parsed}
        except json.JSONDecodeError:
            return {"_malformed_arguments": raw}
    return {}


# ---------------------------------------------------------------------------
# Pure, hermetic response decoders
# ---------------------------------------------------------------------------


def decode_anthropic_batch_line(item: dict[str, Any], pricing: ProviderPricing) -> BatchTurnResponse:
    """Decode one JSONL line from Anthropic Message Batches `results_url`."""
    custom_id = str(item["custom_id"])
    result = item.get("result") or {}
    rtype = str(result.get("type") or "")

    if rtype != "succeeded":
        err_obj = result.get("error") or {}
        err_msg = err_obj.get("message") or json.dumps(result, separators=(",", ":"))
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error=f"anthropic_batch_{rtype or 'error'}: {err_msg}",
        )

    msg = result.get("message") or {}
    blocks = msg.get("content") or []
    text_parts: list[str] = []
    tool_calls: list[NativeToolCall] = []

    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text" and isinstance(blk.get("text"), str):
            text_parts.append(blk["text"])
        elif btype == "tool_use":
            tool_calls.append(
                NativeToolCall(
                    call_id=str(blk.get("id", "")),
                    tool=str(blk.get("name", "")),
                    args=_safe_json_loads_args(blk.get("input")),
                )
            )

    usage = msg.get("usage") or {}
    # Anthropic `input_tokens` excludes cache_read and cache_creation tokens.
    uncached_in = int(usage.get("input_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_create = int(usage.get("cache_creation_input_tokens") or 0)
    out_tokens = int(usage.get("output_tokens") or 0)
    total_in = uncached_in + cache_read + cache_create

    cost_usd = estimate_turn_cost_usd(
        pricing,
        uncached_input_tokens=uncached_in,
        cached_input_tokens=cache_read,
        output_tokens=out_tokens,
        cache_write_tokens=cache_create,
    )

    stop_reason = msg.get("stop_reason")
    stop_details = msg.get("stop_details") if isinstance(msg.get("stop_details"), dict) else None

    return BatchTurnResponse(
        custom_id=custom_id,
        text="\n".join(text_parts),
        tool_calls=tool_calls,
        finish_reason=str(stop_reason) if stop_reason is not None else None,
        stop_details=stop_details,
        raw_assistant_message={"role": "assistant", "content": list(blocks)},
        input_tokens=total_in,
        cached_input_tokens=cache_read,
        output_tokens=out_tokens,
        cost_usd=cost_usd,
    )


def decode_openai_batch_line(item: dict[str, Any], pricing: ProviderPricing) -> BatchTurnResponse:
    """Decode one JSONL line from OpenAI Batch API (`/v1/responses` endpoint)."""
    custom_id = str(item["custom_id"])
    if item.get("error"):
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error=f"openai_batch_error: {json.dumps(item['error'], separators=(',', ':'))}",
        )

    response = item.get("response") or {}
    status_code = int(response.get("status_code") or 0)
    body = response.get("body") or {}
    if status_code >= 400 or not body:
        err_detail = body.get("error") if isinstance(body, dict) else body
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error=f"openai_http_{status_code}: {json.dumps(err_detail, separators=(',', ':'))}",
        )

    resp_status = str(body.get("status") or "")
    if resp_status == "failed" or body.get("error"):
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error=f"openai_response_failed: {json.dumps(body.get('error'), separators=(',', ':'))}",
        )

    output_items = body.get("output") or []
    text_parts: list[str] = []
    tool_calls: list[NativeToolCall] = []
    has_refusal = False
    stop_details: dict[str, Any] | None = None

    for out_item in output_items:
        if not isinstance(out_item, dict):
            continue
        otype = out_item.get("type")
        if otype == "function_call":
            tool_calls.append(
                NativeToolCall(
                    call_id=str(out_item.get("call_id") or out_item.get("id") or ""),
                    tool=str(out_item.get("name") or ""),
                    args=_safe_json_loads_args(out_item.get("arguments")),
                )
            )
        elif otype == "message":
            for part in out_item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in {"output_text", "text"} and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                elif ptype == "refusal":
                    has_refusal = True
                    stop_details = {
                        "category": "refusal",
                        "message": str(part.get("refusal") or ""),
                    }

    finish_reason: str | None = "stop"
    if resp_status == "incomplete":
        inc = body.get("incomplete_details") or {}
        inc_reason = str(inc.get("reason") or "max_output_tokens")
        finish_reason = inc_reason
        if stop_details is None:
            stop_details = dict(inc) if isinstance(inc, dict) else {"reason": inc_reason}

    usage = body.get("usage") or {}
    total_in = int(usage.get("input_tokens") or 0)
    in_details = usage.get("input_tokens_details") or {}
    cached_in = int(in_details.get("cached_tokens") or 0)
    out_tokens = int(usage.get("output_tokens") or 0)
    uncached_in = max(0, total_in - cached_in)

    cost_usd = estimate_turn_cost_usd(
        pricing,
        uncached_input_tokens=uncached_in,
        cached_input_tokens=cached_in,
        output_tokens=out_tokens,
    )

    return BatchTurnResponse(
        custom_id=custom_id,
        text="\n".join(text_parts),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        stop_details=stop_details,
        has_refusal_field=has_refusal,
        raw_assistant_items=list(output_items) if output_items else None,
        input_tokens=total_in,
        cached_input_tokens=cached_in,
        output_tokens=out_tokens,
        cost_usd=cost_usd,
    )


def decode_gemini_response(
    custom_id: str,
    payload: dict[str, Any],
    pricing: ProviderPricing,
) -> BatchTurnResponse:
    """Decode one Gemini `GenerateContentResponse` (from either Batch or Flex)."""
    if "error" in payload and payload["error"]:
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error=f"gemini_error: {json.dumps(payload['error'], separators=(',', ':'))}",
        )

    usage = payload.get("usageMetadata") or payload.get("usage_metadata") or {}
    total_in = int(usage.get("promptTokenCount") or usage.get("prompt_token_count") or 0)
    cached_in = int(
        usage.get("cachedContentTokenCount") or usage.get("cached_content_token_count") or 0
    )
    cand_out = int(
        usage.get("candidatesTokenCount") or usage.get("candidates_token_count") or 0
    )
    thought_out = int(
        usage.get("thoughtsTokenCount") or usage.get("thoughts_token_count") or 0
    )
    # Gemini bills thinking tokens at the output token rate.
    out_tokens = cand_out + thought_out
    uncached_in = max(0, total_in - cached_in)
    cost_usd = estimate_turn_cost_usd(
        pricing,
        uncached_input_tokens=uncached_in,
        cached_input_tokens=cached_in,
        output_tokens=out_tokens,
    )

    prompt_fb = payload.get("promptFeedback") or payload.get("prompt_feedback") or {}
    block_reason = prompt_fb.get("blockReason") or prompt_fb.get("block_reason")
    candidates = payload.get("candidates") or []

    if block_reason and not candidates:
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            finish_reason=str(block_reason).lower(),
            stop_details={"category": str(block_reason)},
            has_refusal_field=True,
            input_tokens=total_in,
            cached_input_tokens=cached_in,
            output_tokens=out_tokens,
            cost_usd=cost_usd,
        )

    if not candidates:
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error="gemini_empty_candidates",
            input_tokens=total_in,
            cached_input_tokens=cached_in,
            output_tokens=out_tokens,
            cost_usd=cost_usd,
        )

    cand = candidates[0]
    content = cand.get("content") or {"role": "model", "parts": []}
    parts = content.get("parts") or []
    text_parts: list[str] = []
    tool_calls: list[NativeToolCall] = []

    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str) and not part.get("thought"):
            text_parts.append(part["text"])
        fc = part.get("functionCall") or part.get("function_call")
        if isinstance(fc, dict):
            name = str(fc.get("name") or "")
            tool_calls.append(
                NativeToolCall(
                    call_id=str(fc.get("id") or ""),
                    tool=name,
                    args=_safe_json_loads_args(fc.get("args")),
                )
            )

    raw_finish = cand.get("finishReason") or cand.get("finish_reason")
    finish_reason = str(raw_finish).lower() if raw_finish is not None else None
    stop_details = (
        {"category": str(raw_finish)}
        if raw_finish and str(raw_finish).lower() not in {"stop", "finish_reason_unspecified"}
        else None
    )

    # Preserve content verbatim (including `thought` parts and `thoughtSignature` fields).
    raw_msg = dict(content)
    raw_msg.setdefault("role", "model")

    return BatchTurnResponse(
        custom_id=custom_id,
        text="\n".join(text_parts),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        stop_details=stop_details,
        raw_assistant_message=raw_msg,
        input_tokens=total_in,
        cached_input_tokens=cached_in,
        output_tokens=out_tokens,
        cost_usd=cost_usd,
    )


def decode_chat_completion_response(
    custom_id: str,
    payload: dict[str, Any],
    pricing: ProviderPricing,
    *,
    preserve_reasoning_content: bool = True,
) -> BatchTurnResponse:
    """Decode one OpenAI-compatible Chat Completions response (DeepSeek / Qwen / OpenRouter)."""
    if "error" in payload and payload["error"]:
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error=f"chat_api_error: {json.dumps(payload['error'], separators=(',', ':'))}",
        )

    choices = payload.get("choices") or []
    if not choices:
        return BatchTurnResponse(
            custom_id=custom_id,
            text="",
            api_error="chat_empty_choices",
        )

    choice = choices[0]
    msg = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")

    text = msg.get("content") if isinstance(msg.get("content"), str) else ""
    refusal_val = msg.get("refusal")
    has_refusal = bool(refusal_val)
    stop_details = {"category": "refusal", "message": str(refusal_val)} if has_refusal else None

    tool_calls: list[NativeToolCall] = []
    raw_tcs = msg.get("tool_calls") or []
    for tc in raw_tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        tool_calls.append(
            NativeToolCall(
                call_id=str(tc.get("id") or ""),
                tool=str(fn.get("name") or ""),
                args=_safe_json_loads_args(fn.get("arguments")),
            )
        )

    # Construct verbatim assistant message for multi-turn history.
    raw_assistant: dict[str, Any] = {
        "role": str(msg.get("role") or "assistant"),
        "content": msg.get("content"),
    }
    if raw_tcs:
        raw_assistant["tool_calls"] = raw_tcs
    if preserve_reasoning_content and "reasoning_content" in msg and msg["reasoning_content"] is not None:
        raw_assistant["reasoning_content"] = msg["reasoning_content"]

    usage = payload.get("usage") or {}
    total_in = int(usage.get("prompt_tokens") or 0)
    # DeepSeek uses `prompt_cache_hit_tokens`; OpenAI/Qwen/OpenRouter use `prompt_tokens_details.cached_tokens`.
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_in = int(
        usage.get("prompt_cache_hit_tokens")
        if usage.get("prompt_cache_hit_tokens") is not None
        else (prompt_details.get("cached_tokens") or 0)
    )
    out_tokens = int(usage.get("completion_tokens") or 0)
    uncached_in = max(0, total_in - cached_in)

    cost_usd = estimate_turn_cost_usd(
        pricing,
        uncached_input_tokens=uncached_in,
        cached_input_tokens=cached_in,
        output_tokens=out_tokens,
    )

    return BatchTurnResponse(
        custom_id=custom_id,
        text=text,
        tool_calls=tool_calls,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        stop_details=stop_details,
        has_refusal_field=has_refusal,
        raw_assistant_message=raw_assistant,
        input_tokens=total_in,
        cached_input_tokens=cached_in,
        output_tokens=out_tokens,
        cost_usd=cost_usd,
    )


# ---------------------------------------------------------------------------
# Concrete BatchRoundExecutor transports
# ---------------------------------------------------------------------------


class AnthropicBatchExecutor:
    """Anthropic Message Batches API transport (`/v1/messages/batches`)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        pricing: ProviderPricing | None = None,
        base_url: str = "https://api.anthropic.com",
        anthropic_version: str = "2023-06-01",
        poll_interval_seconds: float = 15.0,
        poll_timeout_seconds: float = 86400.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key and client is None:
            raise ValueError("ANTHROPIC_API_KEY must be set for AnthropicBatchExecutor.")
        self.pricing = pricing or DEFAULT_TIER2_PRICING["claude-opus-5-5"]
        self.base_url = base_url.rstrip("/")
        self.anthropic_version = anthropic_version
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.poll_timeout_seconds = float(poll_timeout_seconds)
        self._client = client
        self.last_batch_id: str | None = None

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }

    def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
        payload = {
            "requests": [
                {"custom_id": req["custom_id"], "params": req["body"]}
                for req in requests
            ]
        }
        retry_backoff = min(self.poll_interval_seconds, 2.0) if self.poll_interval_seconds > 0 else 0.0
        own_client = self._client is None
        client = self._client or httpx.Client(timeout=120.0)
        try:
            create_resp = client.post(
                f"{self.base_url}/v1/messages/batches",
                headers=self._headers(),
                json=payload,
            )
            create_resp.raise_for_status()
            batch_obj = create_resp.json()
            batch_id = str(batch_obj["id"])
            self.last_batch_id = batch_id
            logger.info("Submitted Anthropic Message Batch %s (%d requests)", batch_id, len(requests))

            deadline = time.monotonic() + self.poll_timeout_seconds
            while batch_obj.get("processing_status") != "ended":
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Anthropic batch {batch_id} timed out after {self.poll_timeout_seconds}s")
                if self.poll_interval_seconds > 0:
                    time.sleep(self.poll_interval_seconds)
                poll_resp = _http_get_with_retries(
                    client,
                    f"{self.base_url}/v1/messages/batches/{batch_id}",
                    headers=self._headers(),
                    backoff_seconds=retry_backoff,
                )
                batch_obj = poll_resp.json()

            results_url = batch_obj.get("results_url")
            if not results_url:
                raise RuntimeError(f"Anthropic batch {batch_id} ended without results_url: {batch_obj}")

            res_resp = _http_get_with_retries(
                client,
                str(results_url),
                headers=self._headers(),
                backoff_seconds=retry_backoff,
            )

            out: list[BatchTurnResponse] = []
            for raw_line in res_resp.text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                out.append(decode_anthropic_batch_line(json.loads(line), self.pricing))
            return out
        finally:
            if own_client:
                client.close()


class OpenAIBatchExecutor:
    """OpenAI Batch API transport targeting `/v1/responses`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        pricing: ProviderPricing | None = None,
        base_url: str = "https://api.openai.com/v1",
        endpoint: str = "/v1/responses",
        completion_window: str = "24h",
        poll_interval_seconds: float = 15.0,
        poll_timeout_seconds: float = 86400.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key and client is None:
            raise ValueError("OPENAI_API_KEY must be set for OpenAIBatchExecutor.")
        self.pricing = pricing or DEFAULT_TIER2_PRICING["gpt-6.2-sol"]
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.completion_window = completion_window
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.poll_timeout_seconds = float(poll_timeout_seconds)
        self._client = client
        self.last_batch_id: str | None = None

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
        jsonl_lines = [
            json.dumps(
                {
                    "custom_id": req["custom_id"],
                    "method": "POST",
                    "url": self.endpoint,
                    "body": req["body"],
                },
                separators=(",", ":"),
            )
            for req in requests
        ]
        jsonl_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
        retry_backoff = min(self.poll_interval_seconds, 2.0) if self.poll_interval_seconds > 0 else 0.0

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=120.0)
        try:
            upload_resp = client.post(
                f"{self.base_url}/files",
                headers=self._auth_headers(),
                data={"purpose": "batch"},
                files={"file": ("batch_round.jsonl", jsonl_bytes, "application/jsonl")},
            )
            upload_resp.raise_for_status()
            input_file_id = str(upload_resp.json()["id"])

            create_resp = client.post(
                f"{self.base_url}/batches",
                headers={**self._auth_headers(), "Content-Type": "application/json"},
                json={
                    "input_file_id": input_file_id,
                    "endpoint": self.endpoint,
                    "completion_window": self.completion_window,
                },
            )
            create_resp.raise_for_status()
            batch_obj = create_resp.json()
            batch_id = str(batch_obj["id"])
            self.last_batch_id = batch_id
            logger.info("Submitted OpenAI Batch %s (%d requests)", batch_id, len(requests))

            terminal = {"completed", "failed", "expired", "cancelled"}
            deadline = time.monotonic() + self.poll_timeout_seconds
            while str(batch_obj.get("status")) not in terminal:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"OpenAI batch {batch_id} timed out after {self.poll_timeout_seconds}s")
                if self.poll_interval_seconds > 0:
                    time.sleep(self.poll_interval_seconds)
                poll_resp = _http_get_with_retries(
                    client,
                    f"{self.base_url}/batches/{batch_id}",
                    headers=self._auth_headers(),
                    backoff_seconds=retry_backoff,
                )
                batch_obj = poll_resp.json()

            status = str(batch_obj.get("status"))
            if (
                status in {"failed", "expired", "cancelled"}
                and not batch_obj.get("output_file_id")
                and not batch_obj.get("error_file_id")
            ):
                return [
                    BatchTurnResponse(
                        custom_id=req["custom_id"],
                        text="",
                        api_error=f"openai_batch_{status}: {batch_obj.get('errors')}",
                    )
                    for req in requests
                ]

            by_cid: dict[str, BatchTurnResponse] = {}
            for file_field in ("output_file_id", "error_file_id"):
                fid = batch_obj.get(file_field)
                if not fid:
                    continue
                content_resp = _http_get_with_retries(
                    client,
                    f"{self.base_url}/files/{fid}/content",
                    headers=self._auth_headers(),
                    backoff_seconds=retry_backoff,
                )
                for raw_line in content_resp.text.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    decoded = decode_openai_batch_line(json.loads(line), self.pricing)
                    by_cid[decoded.custom_id] = decoded

            return list(by_cid.values())
        finally:
            if own_client:
                client.close()


def _prepare_gemini_inner_request(body: dict[str, Any], *, service_tier: str | None = None) -> tuple[str, dict[str, Any]]:
    """Strip `model` into the URL path and optionally attach `serviceTier`."""
    inner = {k: v for k, v in body.items() if k != "model"}
    model_id = str(body["model"])
    if service_tier:
        inner["serviceTier"] = service_tier
    return model_id, inner


class GeminiBatchExecutor:
    """Google Gemini Batch API transport (`/v1beta/models/{model}:batchGenerateContent`)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        pricing: ProviderPricing | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        poll_interval_seconds: float = 15.0,
        poll_timeout_seconds: float = 86400.0,
        display_name: str = "vcb-tier2-round",
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        if not self.api_key and client is None:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) must be set for GeminiBatchExecutor.")
        self.pricing = pricing or DEFAULT_TIER2_PRICING["gemini-4-neon"]
        self.base_url = base_url.rstrip("/")
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.poll_timeout_seconds = float(poll_timeout_seconds)
        self.display_name = display_name
        self._client = client
        self.last_batch_id: str | None = None

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
        if not requests:
            return []
        model_id = str(requests[0]["body"]["model"])
        inlined_reqs = []
        for req in requests:
            _, inner = _prepare_gemini_inner_request(req["body"])
            inlined_reqs.append(
                {
                    "request": inner,
                    "metadata": {"key": req["custom_id"]},
                }
            )

        payload = {
            "batch": {
                "displayName": self.display_name,
                "inputConfig": {
                    "requests": {
                        "requests": inlined_reqs,
                    }
                },
            }
        }
        retry_backoff = min(self.poll_interval_seconds, 2.0) if self.poll_interval_seconds > 0 else 0.0

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=120.0)
        try:
            create_resp = client.post(
                f"{self.base_url}/models/{model_id}:batchGenerateContent",
                headers=self._headers(),
                json=payload,
            )
            create_resp.raise_for_status()
            op = create_resp.json()
            op_name = str(op["name"])
            self.last_batch_id = op_name
            logger.info("Submitted Gemini Batch %s (%d requests)", op_name, len(requests))

            deadline = time.monotonic() + self.poll_timeout_seconds
            while not op.get("done", False):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Gemini batch {op_name} timed out after {self.poll_timeout_seconds}s")
                if self.poll_interval_seconds > 0:
                    time.sleep(self.poll_interval_seconds)
                poll_resp = _http_get_with_retries(
                    client,
                    f"{self.base_url}/{op_name}",
                    headers=self._headers(),
                    backoff_seconds=retry_backoff,
                )
                op = poll_resp.json()

            if op.get("error"):
                err_str = json.dumps(op["error"], separators=(",", ":"))
                return [
                    BatchTurnResponse(
                        custom_id=req["custom_id"],
                        text="",
                        api_error=f"gemini_batch_failed: {err_str}",
                    )
                    for req in requests
                ]

            resp_obj = op.get("response") or (op.get("metadata") or {}).get("output") or {}
            inlined_wrap = (
                resp_obj.get("inlinedResponses")
                or resp_obj.get("inlined_responses")
                or {}
            )
            if isinstance(inlined_wrap, dict):
                items = (
                    inlined_wrap.get("inlinedResponses")
                    or inlined_wrap.get("inlined_responses")
                    or []
                )
            elif isinstance(inlined_wrap, list):
                items = inlined_wrap
            else:
                items = []

            if not items:
                resp_file = resp_obj.get("responsesFile") or resp_obj.get("responses_file")
                if resp_file:
                    dl_base = self.base_url[:-7] if self.base_url.endswith("/v1beta") else self.base_url
                    dl_url = f"{dl_base}/download/v1beta/{str(resp_file).lstrip('/')}:download?alt=media"
                    dl_resp = _http_get_with_retries(
                        client,
                        dl_url,
                        headers=self._headers(),
                        backoff_seconds=retry_backoff,
                    )
                    items = [
                        json.loads(line.strip())
                        for line in dl_resp.text.splitlines()
                        if line.strip()
                    ]

            out: list[BatchTurnResponse] = []
            for item in items:
                meta = item.get("metadata") or {}
                cid = str(meta.get("key") or item.get("key") or "")
                if not cid:
                    raise ValueError(f"Gemini batch inline response missing metadata.key: {item!r}")
                if item.get("error"):
                    out.append(
                        BatchTurnResponse(
                            custom_id=cid,
                            text="",
                            api_error=f"gemini_item_error: {json.dumps(item['error'], separators=(',', ':'))}",
                        )
                    )
                else:
                    out.append(decode_gemini_response(cid, item.get("response") or {}, self.pricing))
            return out
        finally:
            if own_client:
                client.close()


class GeminiFlexExecutor:
    """Google Gemini synchronous Flex transport (`serviceTier="flex"`, §4.1)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        pricing: ProviderPricing | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        max_concurrency: int = 4,
        max_http_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        if not self.api_key and client is None:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) must be set for GeminiFlexExecutor.")
        self.pricing = pricing or DEFAULT_TIER2_PRICING["gemini-4-neon"]
        self.base_url = base_url.rstrip("/")
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_http_retries = max(0, int(max_http_retries))
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _call_one(self, client: httpx.Client, req: dict[str, Any]) -> BatchTurnResponse:
        cid = str(req["custom_id"])
        model_id, inner = _prepare_gemini_inner_request(req["body"], service_tier="flex")
        url = f"{self.base_url}/models/{model_id}:generateContent"

        last_err = ""
        for attempt in range(self.max_http_retries + 1):
            try:
                resp = client.post(url, headers=self._headers(), json=inner)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    last_err = f"http_{resp.status_code}: {resp.text[:300]}"
                    if attempt < self.max_http_retries:
                        if self.retry_backoff_seconds > 0:
                            time.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    return BatchTurnResponse(custom_id=cid, text="", api_error=f"gemini_flex_shed: {last_err}")
                if resp.status_code >= 400:
                    return BatchTurnResponse(
                        custom_id=cid,
                        text="",
                        api_error=f"gemini_http_{resp.status_code}: {resp.text[:300]}",
                    )
                return decode_gemini_response(cid, resp.json(), self.pricing)
            except httpx.HTTPError as exc:
                last_err = str(exc)
                if attempt < self.max_http_retries:
                    if self.retry_backoff_seconds > 0:
                        time.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue
                return BatchTurnResponse(custom_id=cid, text="", api_error=f"gemini_network_error: {last_err}")

        return BatchTurnResponse(custom_id=cid, text="", api_error=f"gemini_flex_failed: {last_err}")

    def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
        own_client = self._client is None
        client = self._client or httpx.Client(timeout=300.0)
        try:
            if self.max_concurrency == 1 or len(requests) <= 1:
                return [self._call_one(client, req) for req in requests]
            out: list[BatchTurnResponse] = []
            with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
                futs = [pool.submit(self._call_one, client, req) for req in requests]
                for fut in as_completed(futs):
                    out.append(fut.result())
            return out
        finally:
            if own_client:
                client.close()


class OpenAICompatibleRoundExecutor:
    """Concurrent Chat Completions transport for Tier 2B (`deepseek`, `qwen`, `openrouter`)."""

    DEFAULT_BASE_URLS: dict[str, str] = {
        "deepseek": "https://api.deepseek.com/v1",
        "qwen": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "openrouter": "https://openrouter.ai/api/v1",
    }
    DEFAULT_API_KEY_ENVS: dict[str, str] = {
        "deepseek": "DEEPSEEK_API_KEY",
        "qwen": "DASHSCOPE_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }

    def __init__(
        self,
        provider: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        pricing: ProviderPricing | None = None,
        preserve_reasoning_content: bool = True,
        extra_headers: dict[str, str] | None = None,
        max_concurrency: int = 8,
        max_http_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
        client: httpx.Client | None = None,
    ) -> None:
        p = provider.strip().lower()
        if p not in self.DEFAULT_BASE_URLS:
            raise ValueError(f"Unsupported OpenAI-compatible Tier 2B provider: {provider!r}")
        self.provider = p
        env_var = self.DEFAULT_API_KEY_ENVS[p]
        self.api_key = api_key or os.environ.get(env_var, "")
        if not self.api_key and client is None:
            raise ValueError(f"{env_var} must be set for OpenAICompatibleRoundExecutor({p!r}).")
        self.base_url = (base_url or self.DEFAULT_BASE_URLS[p]).rstrip("/")
        self.pricing = pricing or ProviderPricing(0.0, 0.0, 0.0)
        self.preserve_reasoning_content = bool(preserve_reasoning_content)
        self.extra_headers = dict(extra_headers or {})
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_http_retries = max(0, int(max_http_retries))
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self._client = client

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    def _call_one(self, client: httpx.Client, req: dict[str, Any]) -> BatchTurnResponse:
        cid = str(req["custom_id"])
        url = f"{self.base_url}/chat/completions"

        last_err = ""
        for attempt in range(self.max_http_retries + 1):
            try:
                resp = client.post(url, headers=self._headers(), json=req["body"])
                if resp.status_code in {429, 500, 502, 503, 504}:
                    last_err = f"http_{resp.status_code}: {resp.text[:300]}"
                    if attempt < self.max_http_retries:
                        if self.retry_backoff_seconds > 0:
                            time.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    return BatchTurnResponse(
                        custom_id=cid,
                        text="",
                        api_error=f"{self.provider}_retry_exhausted: {last_err}",
                    )
                if resp.status_code >= 400:
                    return BatchTurnResponse(
                        custom_id=cid,
                        text="",
                        api_error=f"{self.provider}_http_{resp.status_code}: {resp.text[:300]}",
                    )
                return decode_chat_completion_response(
                    cid,
                    resp.json(),
                    self.pricing,
                    preserve_reasoning_content=self.preserve_reasoning_content,
                )
            except httpx.HTTPError as exc:
                last_err = str(exc)
                if attempt < self.max_http_retries:
                    if self.retry_backoff_seconds > 0:
                        time.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue
                return BatchTurnResponse(
                    custom_id=cid,
                    text="",
                    api_error=f"{self.provider}_network_error: {last_err}",
                )

        return BatchTurnResponse(custom_id=cid, text="", api_error=f"{self.provider}_failed: {last_err}")

    def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
        own_client = self._client is None
        client = self._client or httpx.Client(timeout=300.0)
        try:
            if self.max_concurrency == 1 or len(requests) <= 1:
                return [self._call_one(client, req) for req in requests]
            out: list[BatchTurnResponse] = []
            with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
                futs = [pool.submit(self._call_one, client, req) for req in requests]
                for fut in as_completed(futs):
                    out.append(fut.result())
            return out
        finally:
            if own_client:
                client.close()


def build_tier2_executor(
    provider: str,
    model_id: str,
    *,
    transport: str = "batch",
    api_key: str | None = None,
    base_url: str | None = None,
    pricing: ProviderPricing | None = None,
    poll_interval_seconds: float = 15.0,
    max_concurrency: int = 8,
    preserve_reasoning_content: bool = True,
    client: httpx.Client | None = None,
) -> AnthropicBatchExecutor | OpenAIBatchExecutor | GeminiBatchExecutor | GeminiFlexExecutor | OpenAICompatibleRoundExecutor:
    """Instantiate the locked §4.1/§5 transport executor for a Tier 2 provider."""
    p = provider.strip().lower()
    t = transport.strip().lower()
    resolved_pricing = resolve_pricing(model_id, pricing)

    if p == "anthropic":
        if t != "batch":
            raise ValueError("Anthropic Tier 2A runs must use Batch API (transport='batch') per §5.")
        return AnthropicBatchExecutor(
            api_key=api_key,
            pricing=resolved_pricing,
            base_url=base_url or "https://api.anthropic.com",
            poll_interval_seconds=poll_interval_seconds,
            client=client,
        )

    if p == "openai":
        if t != "batch":
            raise ValueError("OpenAI Tier 2A runs must use Batch API (transport='batch') per §5.")
        return OpenAIBatchExecutor(
            api_key=api_key,
            pricing=resolved_pricing,
            base_url=base_url or "https://api.openai.com/v1",
            poll_interval_seconds=poll_interval_seconds,
            client=client,
        )

    if p == "gemini":
        if t == "batch":
            return GeminiBatchExecutor(
                api_key=api_key,
                pricing=resolved_pricing,
                base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
                poll_interval_seconds=poll_interval_seconds,
                client=client,
            )
        if t == "flex":
            return GeminiFlexExecutor(
                api_key=api_key,
                pricing=resolved_pricing,
                base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
                max_concurrency=max_concurrency,
                client=client,
            )
        raise ValueError("Gemini Tier 2A runs must use transport='batch' or transport='flex' per §5.")

    if p in {"deepseek", "qwen", "openrouter"}:
        return OpenAICompatibleRoundExecutor(
            p,
            api_key=api_key,
            base_url=base_url,
            pricing=resolved_pricing,
            preserve_reasoning_content=preserve_reasoning_content,
            max_concurrency=max_concurrency,
            client=client,
        )

    raise ValueError(f"Unsupported Tier 2 provider: {provider!r}")
