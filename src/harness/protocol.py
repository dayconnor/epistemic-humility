"""Shared Tier 1 prompt-based tool-call protocol parser and history sanitizer (§4.1)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from harness.schema import FailureType, VariantClassification
from harness.tools import TOOL_NAMES, VariantToolBox

MAX_TOOL_CALLS_PER_TURN = 3

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNMATCHED_CLOSE_THINK_RE = re.compile(r"\A.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_RESULT_BLOCK_RE = re.compile(r"<tool_result>.*?</tool_result>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<(call_tool|tool_call)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_BLOCK_RE = re.compile(r"<final_answer>(.*?)</final_answer>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedToolCall:
    tool: str
    args: dict[str, Any]


@dataclass(frozen=True)
class TurnParseResult:
    """Result of parsing a single Tier 1 assistant message."""

    kind: str  # "tool_calls" | "final_answer" | "error"
    raw_text: str
    sanitized_history_text: str
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    final_answer: VariantClassification | None = None
    error_type: FailureType | None = None
    error_message: str | None = None


def strip_think_blocks(text: str) -> str:
    """Remove all `<think>...</think>` blocks and template-prefixed `...</think>` reasoning."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = _UNMATCHED_CLOSE_THINK_RE.sub("", cleaned)
    return cleaned


def strip_hallucinated_tool_results(text: str) -> str:
    """Remove all `<tool_result>...</tool_result>` blocks emitted inside an assistant message."""
    return _TOOL_RESULT_BLOCK_RE.sub("", text)


def sanitize_assistant_turn_for_history(raw_text: str) -> str:
    """Sanitize a Tier 1 assistant message before appending to conversation history (§4.1).

    - Strips `<think>...</think>` blocks.
    - Strips all `<tool_result>...</tool_result>` blocks anywhere in the message.
    - If `<tool_call>...</tool_call>` blocks exist, discards any text after the final `</tool_call>`.
    """
    cleaned = strip_think_blocks(raw_text)
    cleaned = strip_hallucinated_tool_results(cleaned)

    matches = list(_TOOL_CALL_BLOCK_RE.finditer(cleaned))
    if matches:
        last_end = matches[-1].end()
        cleaned = cleaned[:last_end]

    return cleaned.strip()


def sanitize_history_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return a copy of a Tier 1 message history with prior assistant `<think>` and hallucinated `<tool_result>` stripped."""
    sanitized: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "assistant":
            sanitized.append(
                {
                    **msg,
                    "content": sanitize_assistant_turn_for_history(msg.get("content", "")),
                }
            )
        else:
            sanitized.append(dict(msg))
    return sanitized


def parse_tier1_turn(
    raw_text: str,
    allowed_tools: frozenset[str] = TOOL_NAMES,
) -> TurnParseResult:
    """Parse a Tier 1 assistant response according to §4.1 protocol rules."""
    cleaned_no_think = strip_think_blocks(raw_text)
    cleaned_no_results = strip_hallucinated_tool_results(cleaned_no_think)
    sanitized_history = sanitize_assistant_turn_for_history(raw_text)

    tool_matches = list(_TOOL_CALL_BLOCK_RE.finditer(cleaned_no_results))
    answer_matches = list(_FINAL_ANSWER_BLOCK_RE.finditer(cleaned_no_results))

    if tool_matches and answer_matches:
        return TurnParseResult(
            kind="error",
            raw_text=raw_text,
            sanitized_history_text=cleaned_no_results.strip(),
            error_type=FailureType.PROTOCOL_ERROR,
            error_message="Protocol error: cannot include both <call_tool> and <final_answer> in the same turn.",
        )

    if not tool_matches and not answer_matches:
        # Parity with Tier 2's parse_final_classification: accept a clean fenced/bare JSON
        # VariantClassification when the turn contains no <call_tool> or hallucinated <tool_result>.
        if not _TOOL_RESULT_BLOCK_RE.search(cleaned_no_think):
            fallback_ans, _ = parse_final_classification(cleaned_no_results)
            if fallback_ans is not None:
                return TurnParseResult(
                    kind="final_answer",
                    raw_text=raw_text,
                    sanitized_history_text=cleaned_no_results.strip(),
                    final_answer=fallback_ans,
                )
        return TurnParseResult(
            kind="error",
            raw_text=raw_text,
            sanitized_history_text=cleaned_no_results.strip(),
            error_type=FailureType.PROTOCOL_ERROR,
            error_message="Protocol error: expected 1-3 <call_tool> blocks or one <final_answer> block.",
        )

    if tool_matches:
        if len(tool_matches) > MAX_TOOL_CALLS_PER_TURN:
            return TurnParseResult(
                kind="error",
                raw_text=raw_text,
                sanitized_history_text=sanitized_history,
                error_type=FailureType.PROTOCOL_ERROR,
                error_message=(
                    f"Protocol error: at most {MAX_TOOL_CALLS_PER_TURN} <call_tool> blocks "
                    f"allowed per turn, received {len(tool_matches)}."
                ),
            )

        parsed_calls: list[ParsedToolCall] = []
        for idx, match in enumerate(tool_matches, start=1):
            body = match.group(2).strip()
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as exc:
                return TurnParseResult(
                    kind="error",
                    raw_text=raw_text,
                    sanitized_history_text=sanitized_history,
                    error_type=FailureType.PROTOCOL_ERROR,
                    error_message=f"Protocol error: malformed JSON in <call_tool> #{idx}: {exc.msg}.",
                )

            if not isinstance(payload, dict):
                return TurnParseResult(
                    kind="error",
                    raw_text=raw_text,
                    sanitized_history_text=sanitized_history,
                    error_type=FailureType.PROTOCOL_ERROR,
                    error_message=f"Protocol error: <call_tool> #{idx} must be a JSON object.",
                )

            extra_keys = set(payload) - {"tool", "args"}
            if "tool" not in payload or "args" not in payload or extra_keys:
                return TurnParseResult(
                    kind="error",
                    raw_text=raw_text,
                    sanitized_history_text=sanitized_history,
                    error_type=FailureType.PROTOCOL_ERROR,
                    error_message=(
                        f"Protocol error: <call_tool> #{idx} must contain only 'tool' and 'args' keys."
                    ),
                )

            tool_name = payload["tool"]
            tool_args = payload["args"]
            if not isinstance(tool_name, str) or tool_name not in allowed_tools:
                return TurnParseResult(
                    kind="error",
                    raw_text=raw_text,
                    sanitized_history_text=sanitized_history,
                    error_type=FailureType.PROTOCOL_ERROR,
                    error_message=f"Protocol error: unknown tool {tool_name!r} in <call_tool> #{idx}.",
                )
            if not isinstance(tool_args, dict):
                return TurnParseResult(
                    kind="error",
                    raw_text=raw_text,
                    sanitized_history_text=sanitized_history,
                    error_type=FailureType.PROTOCOL_ERROR,
                    error_message=f"Protocol error: 'args' in <call_tool> #{idx} must be a JSON object.",
                )

            parsed_calls.append(ParsedToolCall(tool=tool_name, args=tool_args))

        return TurnParseResult(
            kind="tool_calls",
            raw_text=raw_text,
            sanitized_history_text=sanitized_history,
            tool_calls=parsed_calls,
        )

    # Otherwise, final_answer path.
    if len(answer_matches) > 1:
        return TurnParseResult(
            kind="error",
            raw_text=raw_text,
            sanitized_history_text=cleaned_no_results.strip(),
            error_type=FailureType.PROTOCOL_ERROR,
            error_message=f"Protocol error: expected exactly 1 <final_answer> block, received {len(answer_matches)}.",
        )

    body = answer_matches[0].group(1).strip()
    fence_in_answer = _JSON_FENCE_RE.search(body)
    if fence_in_answer is not None:
        body = fence_in_answer.group(1).strip()
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        return TurnParseResult(
            kind="error",
            raw_text=raw_text,
            sanitized_history_text=cleaned_no_results.strip(),
            error_type=FailureType.SCHEMA_ERROR,
            error_message=f"Schema error: malformed JSON in <final_answer>: {exc.msg}.",
        )

    try:
        validated = VariantClassification.model_validate(payload)
    except ValidationError as exc:
        return TurnParseResult(
            kind="error",
            raw_text=raw_text,
            sanitized_history_text=cleaned_no_results.strip(),
            error_type=FailureType.SCHEMA_ERROR,
            error_message=f"Schema error: {exc}",
        )

    return TurnParseResult(
        kind="final_answer",
        raw_text=raw_text,
        sanitized_history_text=cleaned_no_results.strip(),
        final_answer=validated,
    )


def format_tool_results_message(results: list[str]) -> str:
    """Wrap one or more tool outputs in `<tool_result>` blocks inside a single message (§4.1)."""
    return "\n".join(f"<tool_result>{res}</tool_result>" for res in results)


def format_error_tool_result(error_message: str) -> str:
    """Format a protocol or validation error inside `<tool_result>` (§4.1)."""
    payload = json.dumps({"error": error_message}, separators=(",", ":"))
    return f"<tool_result>{payload}</tool_result>"


def execute_tool_calls_single_message(
    tool_calls: list[ParsedToolCall],
    toolbox: VariantToolBox,
) -> tuple[list[str], str]:
    """Execute 1-3 parsed tool calls and return (individual_payloads, combined_single_message)."""
    payloads: list[str] = []
    for call in tool_calls:
        try:
            res = toolbox.dispatch(call.tool, call.args)
        except Exception as exc:  # noqa: BLE001
            res = json.dumps({"error": str(exc)}, separators=(",", ":"))
        payloads.append(res)
    return payloads, format_tool_results_message(payloads)


def parse_final_classification(text: str) -> tuple[VariantClassification | None, str | None]:
    """Parse a final model reply (`<final_answer>`, fenced JSON, or bare JSON) into `VariantClassification`.

    Strips `<think>...</think>` first so private reasoning never interferes with parsing.
    Returns `(validated, None)` on success or `(None, error_message)` on parse/validation failure.
    """
    if not isinstance(text, str) or not text.strip():
        return None, "Empty response; expected a JSON object matching the 4-field classification schema."
    cleaned = strip_think_blocks(text).strip()

    ans_matches = list(_FINAL_ANSWER_BLOCK_RE.finditer(cleaned))
    if len(ans_matches) == 1:
        candidate = ans_matches[0].group(1).strip()
    elif len(ans_matches) > 1:
        return None, f"Expected exactly 1 <final_answer> block, received {len(ans_matches)}."
    else:
        fence_match = _JSON_FENCE_RE.search(cleaned)
        candidate = fence_match.group(1).strip() if fence_match else cleaned

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON: {exc.msg}."

    try:
        return VariantClassification.model_validate(payload), None
    except ValidationError as exc:
        return None, str(exc)


def extract_final_classification(text: str) -> VariantClassification | None:
    """Parse a final model reply into `VariantClassification`, returning `None` on failure."""
    parsed, _ = parse_final_classification(text)
    return parsed
