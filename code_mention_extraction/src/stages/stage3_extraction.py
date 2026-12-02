from __future__ import annotations

import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from shared.llm import request_json_completion
from shared.parsers import (
    canonicalize_language,
    get_invalid_code_mention_text_reason,
)
from shared.contracts import (
    MENTION_SCHEMA,
    PIPELINE_NAME,
    STAGE_CONTRACTS,
    child_matches_parent,
    record_sha256,
    require_input_language,
    require_input_stage,
)
from shared.io import load_jsonl, process_and_write
from shared.prompts import build_code_mention_prompt, build_code_mention_system_prompt


CODE_MENTION_RESPONSE_SCHEMA = {
    "name": "code_mentions",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["mentions"],
        "properties": {
            "mentions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["text", "line", "left_context", "right_context"],
                    "properties": {
                        "text": {"type": "string"},
                        "line": {"type": "string"},
                        "left_context": {"type": "string"},
                        "right_context": {"type": "string"},
                    },
                },
            }
        },
    },
}
CODE_MENTION_RESPONSE_SCHEMA_NAME = "code_mentions"
DEFAULT_CHUNK_TRIGGER_INPUT_TOKENS = 900
DEFAULT_CHUNK_TARGET_CHARS = 1800
DEFAULT_CHUNK_MAX_TOKENS = 4096
DEFAULT_ADAPTIVE_CHUNK_WORKERS = 2
STAGE3_SINGLE_LINE_SPLIT_POLICY_NAME = (
    "full_capacity_unquoted_whitespace_partition_v1"
)
DEFAULT_SINGLE_LINE_SPLIT_MIN_FRAGMENT_CHARS = 256
DEFAULT_SINGLE_LINE_SPLIT_MAX_DEPTH = 8
DEFAULT_STAGE3_TEMPERATURE = 0.0
# Omit optional sampling controls so each backend can apply its defaults.
DEFAULT_STAGE3_TOP_P: float | None = None
DEFAULT_STAGE3_TOP_K: int | None = None
DEFAULT_STAGE3_MIN_P: float | None = None
DEFAULT_STAGE3_PRESENCE_PENALTY: float | None = None
DEFAULT_STAGE3_REPETITION_PENALTY: float | None = None

def _line_range(text: str, label: Any) -> tuple[int, int] | None:
    if not isinstance(label, str):
        return None
    match = re.fullmatch(r"L(\d+)", label)
    if not match or int(match.group(1)) <= 0:
        return None
    requested = int(match.group(1))
    line_count = max(1, len(text.splitlines()))
    width = max(3, len(str(line_count)))
    if label != f"L{requested:0{width}d}":
        return None
    offset = 0
    for number, line in enumerate(text.splitlines(keepends=True), start=1):
        visible = line.rstrip("\r\n")
        if number == requested:
            return offset, offset + len(visible)
        offset += len(line)
    return None


def _literal_ranges(text: str, needle: str, start: int, end: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    cursor = start
    while needle and cursor < end:
        found = text.find(needle, cursor, end)
        if found < 0:
            break
        ranges.append((found, found + len(needle)))
        cursor = found + max(1, len(needle))
    return ranges


def _identifier_continuation_character(character: str) -> bool:
    """Return the conservative shared identifier-continuation surface."""

    return character == "$" or character == "_" or character.isalnum()


def parse_llm_json(
    content: str, *, language: str = "java", projection_text: str = ""
) -> dict[str, Any] | None:
    """Parse one RFC 8259 object and replay every occurrence exactly."""

    def reject_nonstandard_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    try:
        payload = json.loads(content.strip(), parse_constant=reject_nonstandard_constant)
    except (json.JSONDecodeError, ValueError):
        return None
    if (
        not isinstance(payload, dict)
        or set(payload) != {"mentions"}
        or not isinstance(payload.get("mentions"), list)
    ):
        return None
    language = canonicalize_language(language)
    values: set[str] = set()
    located: list[dict[str, Any]] = []
    invalid_schema: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    for raw in payload["mentions"]:
        required_keys = {"text", "line", "left_context", "right_context"}
        if (
            not isinstance(raw, dict)
            or set(raw) != required_keys
            or any(not isinstance(raw.get(key), str) for key in required_keys)
        ):
            invalid_schema.append({"text": str(raw)})
            continue
        mention_text = raw["text"]
        left_context = raw["left_context"]
        right_context = raw["right_context"]
        # An empty candidate can be discarded individually. Trimming a nonempty candidate
        # would change the span the model selected.
        if mention_text != mention_text.strip():
            invalid_schema.append({"text": mention_text})
            continue
        reason = get_invalid_code_mention_text_reason(mention_text, language=language)
        if reason:
            discarded.append({"mention_type": "code_mention", "text": mention_text, "reason": reason})
            continue
        bounds = _line_range(projection_text, raw["line"])
        exact: list[tuple[int, int]] = []
        if bounds is not None:
            for start, end in _literal_ranges(projection_text, mention_text, *bounds):
                left_ok = not left_context or projection_text[bounds[0] : start].endswith(left_context)
                right_ok = not right_context or projection_text[end : bounds[1]].startswith(right_context)
                if left_ok and right_ok:
                    exact.append((start, end))
        available = [span for span in exact if span not in used]
        resolved_span: tuple[int, int] | None = None
        resolved_status = ""
        resolved_source = ""
        if len(available) == 1 or len(exact) == 1:
            resolved_span = available[0] if available else exact[0]
            resolved_status = "line_context_exact"
            resolved_source = "line_context"
        item = {
            "mention_type": "code_mention",
            "raw_text": mention_text,
            "normalized_text": mention_text,
            "selected_text": mention_text,
            "source": "report_projection",
            "extractor": "llm",
            "language": language,
            "left_context": left_context,
            "right_context": right_context,
            "llm_line": str(raw["line"]),
        }
        if resolved_span is not None:
            start, end = resolved_span
            used.add((start, end))
            values.add(mention_text)
            item.update(
                {
                    "located": True,
                    "location_status": resolved_status,
                    "position_source": resolved_source,
                    "projection_start_char": start,
                    "projection_end_char": end,
                    "raw_text": projection_text[start:end],
                    "selected_text": projection_text[start:end],
                }
            )
        else:
            item.update(
                {
                    "located": False,
                    "location_status": "line_context_mismatch" if bounds else "invalid_line_label",
                    "position_source": "line_context",
                }
            )
        located.append(item)
    return {
        "code_mentions": {"mentions": sorted(values)},
        "located_code_mentions": located,
        "invalid_schema_mentions": invalid_schema,
        "discarded_mentions": discarded,
    }


def call_llm(
    *,
    prompt: str,
    language: str,
    projection_text: str,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    top_p: float | None,
    top_k: int | None,
    min_p: float | None,
    presence_penalty: float | None,
    repetition_penalty: float | None,
    timeout: float,
) -> dict[str, Any]:
    response = request_json_completion(
        system_prompt=build_code_mention_system_prompt(language),
        user_prompt=prompt,
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        timeout=timeout,
        response_schema=CODE_MENTION_RESPONSE_SCHEMA,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
    )
    if not response.get("ok"):
        return response
    content = str(response.get("content") or "")
    if response.get("finish_reason") != "stop":
        finish_reason = response.get("finish_reason")
        return {
            **response,
            "ok": False,
            "error": "output_truncated"
            if finish_reason == "length"
            else f"incomplete_finish_reason:{finish_reason}",
            "raw_text": content,
            "location_status": "failed",
        }
    parsed = parse_llm_json(content, language=language, projection_text=projection_text)
    invalid = parsed.get("invalid_schema_mentions") if parsed else None
    located = list((parsed or {}).get("located_code_mentions") or [])
    unlocated = [item for item in located if not item.get("located")]
    # Request completeness and candidate validity are separate contracts.  A
    # complete response succeeds only when its JSON schema is valid; candidates
    # that cannot be replayed to one exact physical occurrence remain audited
    # in unlocated_mentions and never enter the prediction set.
    ok = parsed is not None and not invalid
    return {
        **response,
        "ok": ok,
        "error": None
        if ok
        else (
            "invalid_schema_type" if invalid else "parse_failed"
        ),
        "raw_text": content,
        "location_status": "complete" if ok else "failed",
        "code_mentions": (parsed or {}).get("code_mentions") if ok else None,
        "located_code_mentions": [item for item in located if item.get("located")] if ok else None,
        "invalid_schema_mentions": invalid,
        "discarded_mentions": list((parsed or {}).get("discarded_mentions") or []),
        "unlocated_mentions": unlocated,
    }


def _call_with_retries(
    *,
    text: str,
    prompt: str,
    language: str,
    request_max_tokens: int,
    request_timeout: float,
    args: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one deterministic request unit until success or retry exhaustion."""

    attempts: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    retry_timeout_multiplier = float(getattr(args, "retry_timeout_multiplier", 2.0))
    request_retries = int(getattr(args, "request_retries", 1))
    if request_retries < 0:
        raise ValueError("request retries must be non-negative")
    if not math.isfinite(request_timeout) or request_timeout <= 0:
        raise ValueError("request timeout must be finite and positive")
    if not math.isfinite(retry_timeout_multiplier) or retry_timeout_multiplier < 1.0:
        raise ValueError("retry timeout multiplier must be at least one")
    for attempt_index in range(request_retries + 1):
        # The output is a potentially long JSON document.  Keep the first-attempt
        # deadline independent of prompt length, then give a failed request more
        # wall-clock time without changing its prompt, sampling, or token budget.
        attempt_timeout = request_timeout * (retry_timeout_multiplier**attempt_index)
        result = call_llm(
            prompt=prompt,
            language=language,
            projection_text=text,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            max_tokens=request_max_tokens,
            temperature=float(args.temperature),
            seed=int(args.seed),
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            timeout=attempt_timeout,
        )
        attempts.append(
            {
                "attempt_index": attempt_index,
                "ok": result.get("ok"),
                "error_type": result.get("error"),
                "error": result.get("error"),
                "latency_seconds": result.get("latency_seconds"),
                "finish_reason": result.get("finish_reason"),
                "timeout_seconds": attempt_timeout,
                "output_char_count": len(str(result.get("raw_text") or "")),
            }
        )
        if result.get("ok"):
            break
    return result, attempts


def _estimated_tokens_from_characters(text: str) -> int:
    """Return the documented conservative planning estimate used by Stage 3."""

    return (len(text) + 2) // 3


def compute_request_max_tokens(
    prompt: str, args: Any, *, language: str
) -> dict[str, int | bool]:
    """Allocate output capacity from the full prompt length and context limit.

    The project environment deliberately does not load the serving tokenizer.
    We therefore use a conservative, documented three-characters-per-token
    planning estimate over the exact system and user prompt strings.  This
    affects only request capacity, never which spans qualify as mentions.
    """

    context_window = int(getattr(args, "context_window_tokens", 32768))
    reserve = int(getattr(args, "context_reserve_tokens", 1024))
    min_output = int(getattr(args, "min_output_tokens", 8192))
    max_output = int(args.max_tokens)
    if not (context_window > reserve > 0 and max_output >= min_output > 0):
        raise ValueError("invalid Stage 3 request-capacity configuration")
    system_prompt = build_code_mention_system_prompt(language)
    prompt_chars = len(system_prompt) + len(prompt)
    estimated_input_tokens = _estimated_tokens_from_characters(system_prompt + prompt)
    available_output_tokens = max(1, context_window - reserve - estimated_input_tokens)
    length_scaled_target = min_output + (len(prompt) + 1) // 2
    requested = min(max_output, max(min_output, length_scaled_target))
    request_max_tokens = min(requested, available_output_tokens)
    return {
        "prompt_chars_for_capacity": prompt_chars,
        "estimated_input_tokens": estimated_input_tokens,
        "available_output_tokens": available_output_tokens,
        "request_max_tokens": request_max_tokens,
        "capacity_limited": requested > available_output_tokens,
    }


def _adaptive_failure_class(result: dict[str, Any]) -> str | None:
    """Classify failures for which a smaller, lossless request is meaningful.

    Only failures plausibly caused by request size are eligible.  Persistent
    connection failures, throttling, and generic server errors are not repaired
    by splitting the same text into exponentially more requests.  Content-level
    failures are also excluded because smaller text would change the acceptance
    contract rather than recover the original request.
    """

    if result.get("ok"):
        return None
    error_text = str(result.get("error") or "")
    lowered = error_text.casefold()
    if error_text == "output_truncated":
        return "output_truncated"
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    http_error = re.match(r"httperror\s+(\d{3}):", lowered)
    if http_error:
        status = int(http_error.group(1))
        if status == 408:
            return "timeout"
        if status == 413:
            return "input_capacity"
    return None


def _adaptive_request_id(chunk_index: int, path: tuple[int, ...]) -> str:
    suffix = "".join(f".{branch}" for branch in path)
    return f"chunk-{chunk_index:04d}{suffix}"


def _request_unit_descriptor(unit: dict[str, Any]) -> dict[str, Any]:
    prompt = str(unit["prompt"])
    text = str(unit["text"])
    descriptor = {
        "request_chunk_index": int(unit["chunk_index"]),
        "adaptive_request_id": str(unit["adaptive_request_id"]),
        "parent_adaptive_request_id": unit.get("parent_adaptive_request_id"),
        "adaptive_path": list(unit["adaptive_path"]),
        "split_depth": int(unit["split_depth"]),
        "split_from_failure_class": unit.get("split_from_failure_class"),
        "projection_start_char": int(unit["projection_start_char"]),
        "projection_end_char": int(unit["projection_end_char"]),
        "physical_line_start": int(unit["physical_line_start"]),
        "physical_line_end": int(unit["physical_line_end"]),
        "projection_char_count": int(unit["projection_end_char"])
        - int(unit["projection_start_char"]),
        "prompt_char_count": len(prompt),
        "estimated_input_tokens": int(unit["capacity"]["estimated_input_tokens"]),
        "available_output_tokens": int(unit["capacity"]["available_output_tokens"]),
        "request_max_tokens": int(unit["capacity"]["request_max_tokens"]),
    }
    for key in (
        "split_strategy",
        "split_boundary_kind",
        "split_boundary_parent_local_char",
        "split_boundary_global_projection_char",
        "split_separator_parent_start_char",
        "split_separator_parent_end_char",
        "split_separator_global_projection_start_char",
        "split_separator_global_projection_end_char",
        "same_physical_line_fragment",
    ):
        if key in unit:
            descriptor[key] = unit[key]
    return descriptor


def _as_adaptive_root(unit: dict[str, Any]) -> dict[str, Any]:
    chunk_index = int(unit["chunk_index"])
    return {
        **unit,
        "adaptive_request_id": _adaptive_request_id(chunk_index, ()),
        "parent_adaptive_request_id": None,
        "adaptive_path": (),
        "split_depth": 0,
        "split_from_failure_class": None,
    }


def _bisect_request_unit_on_physical_lines(
    unit: dict[str, Any],
    *,
    failure_class: str,
    language: str,
    args: Any,
) -> list[dict[str, Any]]:
    """Split one request into two contiguous, lossless physical-line ranges.

    A physical line is the minimum unit because line labels and exact occurrence
    replay are both defined in physical-line coordinates.  The parent output
    budget is retained for each child (subject only to the context window), so
    recovery does not introduce an input-length-dependent output cap.
    """

    text = str(unit["text"])
    physical_lines = text.splitlines(keepends=True)
    if len(physical_lines) <= 1:
        return []
    left_line_count = len(physical_lines) // 2
    split_offset = sum(len(line) for line in physical_lines[:left_line_count])
    if split_offset <= 0 or split_offset >= len(text):
        return []
    parent_start = int(unit["projection_start_char"])
    parent_line_start = int(unit["physical_line_start"])
    parent_path = tuple(int(part) for part in unit["adaptive_path"])
    parent_max_tokens = int(unit["capacity"]["request_max_tokens"])
    ranges = (
        (
            parent_start,
            parent_start + split_offset,
            parent_line_start,
            parent_line_start + left_line_count - 1,
            text[:split_offset],
        ),
        (
            parent_start + split_offset,
            int(unit["projection_end_char"]),
            parent_line_start + left_line_count,
            int(unit["physical_line_end"]),
            text[split_offset:],
        ),
    )
    children: list[dict[str, Any]] = []
    for branch, (start, end, line_start, line_end, child_text) in enumerate(ranges):
        child_prompt = build_code_mention_prompt(child_text, language=language)
        child_capacity = compute_request_max_tokens(
            child_prompt, args, language=language
        )
        available = int(child_capacity["available_output_tokens"])
        child_capacity = {
            **child_capacity,
            "request_max_tokens": min(parent_max_tokens, available),
            "capacity_limited": parent_max_tokens > available,
        }
        path = parent_path + (branch,)
        children.append(
            {
                "chunk_index": int(unit["chunk_index"]),
                "projection_start_char": start,
                "projection_end_char": end,
                "physical_line_start": line_start,
                "physical_line_end": line_end,
                "text": child_text,
                "prompt": child_prompt,
                "capacity": child_capacity,
                "adaptive_request_id": _adaptive_request_id(
                    int(unit["chunk_index"]), path
                ),
                "parent_adaptive_request_id": str(unit["adaptive_request_id"]),
                "adaptive_path": path,
                "split_depth": int(unit["split_depth"]) + 1,
                "split_from_failure_class": failure_class,
            }
        )
    return children


def _expand_output_budget_request_unit(
    unit: dict[str, Any],
    *,
    failure_class: str | None,
    language: str,
    args: Any,
) -> dict[str, Any] | None:
    """Retry an unsplittable truncated request with its full safe capacity.

    Ordinary chunks retain the configured per-chunk budget.  When a response
    is truncated and physical-line bisection is impossible, the same exact
    range may use the larger budget already allowed by ``--max-tokens`` and
    the context-window calculation.  The text and acceptance contract do not
    change.
    """

    if failure_class != "output_truncated":
        return None
    current_capacity = int(unit["capacity"]["request_max_tokens"])
    full_capacity = compute_request_max_tokens(
        str(unit["prompt"]), args, language=language
    )
    available_capacity = int(full_capacity["available_output_tokens"])
    configured_capacity = int(args.max_tokens)
    expanded_capacity = min(configured_capacity, available_capacity)
    if expanded_capacity <= current_capacity:
        return None
    full_capacity = {
        **full_capacity,
        "request_max_tokens": expanded_capacity,
        "capacity_limited": configured_capacity > available_capacity,
    }
    expansion_step = int(unit.get("output_budget_expansion_step", 0)) + 1
    return {
        **unit,
        "capacity": full_capacity,
        "adaptive_request_id": (
            f"{unit['adaptive_request_id']}.capacity-{expansion_step}"
        ),
        "parent_adaptive_request_id": str(unit["adaptive_request_id"]),
        "split_from_failure_class": failure_class,
        "output_budget_expansion_step": expansion_step,
    }


def _unquoted_whitespace_runs(text: str) -> list[tuple[int, int]]:
    """Return whitespace runs outside conservative quoted regions."""

    runs: list[tuple[int, int]] = []
    quote: str | None = None
    index = 0
    while index < len(text):
        if quote is not None:
            if text[index] == "\\":
                index = min(len(text), index + 2)
                continue
            if text.startswith(quote, index):
                index += len(quote)
                quote = None
                continue
            index += 1
            continue

        triple = text[index : index + 3]
        if triple in {'"""', "'''"}:
            quote = triple
            index += 3
            continue
        character = text[index]
        if character in {'"', "'", "`"}:
            is_prose_apostrophe = (
                character == "'"
                and index > 0
                and index + 1 < len(text)
                and _identifier_continuation_character(text[index - 1])
                and _identifier_continuation_character(text[index + 1])
            )
            if not is_prose_apostrophe:
                quote = character
            index += 1
            continue
        if character.isspace():
            start = index
            while index < len(text) and text[index].isspace():
                index += 1
            runs.append((start, index))
            continue
        index += 1
    return runs


def _single_line_safe_split_boundary(
    text: str, *, min_fragment_chars: int
) -> dict[str, int | str] | None:
    """Choose an unquoted whitespace boundary nearest the midpoint."""

    if min_fragment_chars <= 0:
        raise ValueError("single-line split minimum fragment size must be positive")
    visible_end = len(text)
    if text.endswith("\r\n"):
        visible_end -= 2
    elif text.endswith(("\r", "\n")):
        visible_end -= 1
    if (
        "\n" in text[:visible_end]
        or "\r" in text[:visible_end]
        or len(text) < 2 * min_fragment_chars
    ):
        return None
    midpoint = len(text) // 2
    candidates: list[dict[str, int | str]] = []
    for separator_start, separator_end in _unquoted_whitespace_runs(text):
        first_allowed = max(separator_start, min_fragment_chars)
        last_allowed = min(separator_end, len(text) - min_fragment_chars)
        if first_allowed > last_allowed:
            continue
        offset = min(max(midpoint, first_allowed), last_allowed)
        if not (0 < offset < len(text)):
            continue
        candidates.append(
            {
                "offset": offset,
                "kind": "unquoted_whitespace",
                "separator_start": separator_start,
                "separator_end": separator_end,
            }
        )
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda item: (abs(int(item["offset"]) - midpoint), int(item["offset"])),
    )


def _single_line_split_eligibility(
    unit: dict[str, Any], *, failure_class: str | None, args: Any
) -> tuple[bool, str]:
    """Allow same-line splitting only after full safe output capacity failed."""

    if failure_class != "output_truncated":
        return False, "failure_class_not_output_truncated"
    if len(str(unit["text"]).splitlines()) > 1:
        return False, "multiple_physical_lines"
    max_depth = int(
        getattr(
            args,
            "single_line_split_max_depth",
            DEFAULT_SINGLE_LINE_SPLIT_MAX_DEPTH,
        )
    )
    if max_depth <= 0:
        raise ValueError("single-line split maximum depth must be positive")
    if int(unit["split_depth"]) >= max_depth:
        return False, "maximum_split_depth_reached"
    request_capacity = int(unit["capacity"]["request_max_tokens"])
    available = int(unit["capacity"]["available_output_tokens"])
    full_safe_capacity = min(int(args.max_tokens), available)
    if request_capacity < full_safe_capacity:
        return False, "below_full_safe_output_capacity"
    return True, "eligible"


def _bisect_single_physical_line_at_safe_boundary(
    unit: dict[str, Any], *, failure_class: str, language: str, args: Any
) -> list[dict[str, Any]]:
    """Losslessly partition one physical line without cutting quoted text."""

    text = str(unit["text"])
    min_fragment_chars = int(
        getattr(
            args,
            "single_line_split_min_fragment_chars",
            DEFAULT_SINGLE_LINE_SPLIT_MIN_FRAGMENT_CHARS,
        )
    )
    boundary = _single_line_safe_split_boundary(
        text, min_fragment_chars=min_fragment_chars
    )
    if boundary is None:
        return []
    split_offset = int(boundary["offset"])
    parent_start = int(unit["projection_start_char"])
    parent_path = tuple(int(part) for part in unit["adaptive_path"])
    ranges = (
        (parent_start, parent_start + split_offset, text[:split_offset]),
        (
            parent_start + split_offset,
            int(unit["projection_end_char"]),
            text[split_offset:],
        ),
    )
    children: list[dict[str, Any]] = []
    for branch, (start, end, child_text) in enumerate(ranges):
        child_prompt = build_code_mention_prompt(child_text, language=language)
        child_capacity = compute_request_max_tokens(
            child_prompt, args, language=language
        )
        available = int(child_capacity["available_output_tokens"])
        full_capacity = min(int(args.max_tokens), available)
        child_capacity = {
            **child_capacity,
            "request_max_tokens": full_capacity,
            "capacity_limited": int(args.max_tokens) > available,
        }
        path = parent_path + (branch,)
        children.append(
            {
                "chunk_index": int(unit["chunk_index"]),
                "projection_start_char": start,
                "projection_end_char": end,
                "physical_line_start": int(unit["physical_line_start"]),
                "physical_line_end": int(unit["physical_line_end"]),
                "text": child_text,
                "prompt": child_prompt,
                "capacity": child_capacity,
                "adaptive_request_id": _adaptive_request_id(
                    int(unit["chunk_index"]), path
                ),
                "parent_adaptive_request_id": str(unit["adaptive_request_id"]),
                "adaptive_path": path,
                "split_depth": int(unit["split_depth"]) + 1,
                "split_from_failure_class": failure_class,
                "split_strategy": STAGE3_SINGLE_LINE_SPLIT_POLICY_NAME,
                "split_boundary_kind": str(boundary["kind"]),
                "split_boundary_parent_local_char": split_offset,
                "split_boundary_global_projection_char": parent_start + split_offset,
                "split_separator_parent_start_char": int(boundary["separator_start"]),
                "split_separator_parent_end_char": int(boundary["separator_end"]),
                "split_separator_global_projection_start_char": parent_start
                + int(boundary["separator_start"]),
                "split_separator_global_projection_end_char": parent_start
                + int(boundary["separator_end"]),
                "same_physical_line_fragment": True,
            }
        )
    if (
        "".join(str(child["text"]) for child in children) != text
        or int(children[0]["projection_start_char"])
        != int(unit["projection_start_char"])
        or int(children[0]["projection_end_char"])
        != int(children[1]["projection_start_char"])
        or int(children[1]["projection_end_char"])
        != int(unit["projection_end_char"])
    ):
        raise AssertionError("single-line recovery produced a lossy partition")
    return children


def _execute_request_unit_with_adaptive_bisection(
    unit: dict[str, Any], *, language: str, args: Any
) -> dict[str, Any]:
    """Execute one planned request and losslessly recover eligible failures.

    Requests at each split depth may run concurrently, but results are consumed
    in left-to-right range order.  This keeps offsets, request identifiers, and
    serialized provenance deterministic regardless of completion timing.
    """

    worker_count = int(
        getattr(args, "adaptive_chunk_workers", DEFAULT_ADAPTIVE_CHUNK_WORKERS)
    )
    if worker_count <= 0:
        raise ValueError("adaptive chunk workers must be positive")
    pending = [_as_adaptive_root(unit)]
    request_records: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    successful_leaves: list[tuple[dict[str, Any], dict[str, Any]]] = []
    all_outcomes: list[tuple[dict[str, Any], dict[str, Any]]] = []
    terminal_failures: list[dict[str, Any]] = []
    split_events: list[dict[str, Any]] = []
    budget_expansion_events: list[dict[str, Any]] = []

    def execute(node: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _call_with_retries(
            text=str(node["text"]),
            prompt=str(node["prompt"]),
            language=language,
            request_max_tokens=int(node["capacity"]["request_max_tokens"]),
            request_timeout=float(args.timeout),
            args=args,
        )

    while pending:
        if len(pending) == 1 or worker_count == 1:
            outcomes = [execute(node) for node in pending]
        else:
            with ThreadPoolExecutor(
                max_workers=min(worker_count, len(pending)),
                thread_name_prefix="stage3-adaptive",
            ) as executor:
                outcomes = list(executor.map(execute, pending))
        next_pending: list[dict[str, Any]] = []
        for node, (result, node_attempts) in zip(pending, outcomes):
            all_outcomes.append((node, result))
            descriptor = _request_unit_descriptor(node)
            decorated_attempts = [
                {**attempt, **descriptor} for attempt in node_attempts
            ]
            attempts.extend(decorated_attempts)
            failure_class = _adaptive_failure_class(result)
            children = (
                _bisect_request_unit_on_physical_lines(
                    node,
                    failure_class=failure_class,
                    language=language,
                    args=args,
                )
                if failure_class is not None
                else []
            )
            expanded = (
                _expand_output_budget_request_unit(
                    node,
                    failure_class=failure_class,
                    language=language,
                    args=args,
                )
                if not children
                else None
            )
            single_line_split_attempted = False
            single_line_split_eligibility = "physical_line_split_available"
            if not children and expanded is None:
                (
                    single_line_split_is_eligible,
                    single_line_split_eligibility,
                ) = _single_line_split_eligibility(
                    node, failure_class=failure_class, args=args
                )
            else:
                single_line_split_is_eligible = False
            if not children and expanded is None and single_line_split_is_eligible:
                single_line_split_attempted = True
                children = _bisect_single_physical_line_at_safe_boundary(
                    node,
                    failure_class=str(failure_class),
                    language=language,
                    args=args,
                )
            if result.get("ok"):
                recovery_action = "accepted"
                successful_leaves.append((node, result))
            elif children:
                split_strategy = str(
                    children[0].get("split_strategy") or "physical_line_midpoint"
                )
                recovery_action = (
                    "split_single_physical_line_on_safe_boundary"
                    if split_strategy == STAGE3_SINGLE_LINE_SPLIT_POLICY_NAME
                    else "split_on_physical_lines"
                )
                child_descriptors = [
                    _request_unit_descriptor(child) for child in children
                ]
                child_text = "".join(str(child["text"]) for child in children)
                parent_text = str(node["text"])
                if child_text != parent_text:
                    raise AssertionError("adaptive recovery produced a lossy partition")
                split_events.append(
                    {
                        "split_event_index": len(split_events),
                        "failure_class": failure_class,
                        "split_strategy": split_strategy,
                        "single_line_split_eligibility": single_line_split_eligibility,
                        "parent": descriptor,
                        "children": child_descriptors,
                        "partition": {
                            "lossless": True,
                            "overlap_char_count": 0,
                            "omitted_char_count": 0,
                            "parent_projection_sha256": hashlib.sha256(
                                parent_text.encode("utf-8")
                            ).hexdigest(),
                            "concatenated_children_projection_sha256": hashlib.sha256(
                                child_text.encode("utf-8")
                            ).hexdigest(),
                        },
                    }
                )
                next_pending.extend(children)
            elif expanded is not None:
                recovery_action = "expand_output_budget"
                expanded_descriptor = _request_unit_descriptor(expanded)
                budget_expansion_events.append(
                    {
                        "budget_expansion_event_index": len(
                            budget_expansion_events
                        ),
                        "failure_class": failure_class,
                        "parent": descriptor,
                        "expanded_request": expanded_descriptor,
                        "text_range_unchanged": True,
                    }
                )
                next_pending.append(expanded)
            else:
                if single_line_split_attempted:
                    recovery_action = "terminal_single_physical_line_no_safe_boundary"
                elif failure_class is not None:
                    recovery_action = "terminal_single_physical_line"
                else:
                    recovery_action = "terminal_non_adaptive_failure"
                terminal_failures.append(
                    {
                        **descriptor,
                        "error": result.get("error"),
                        "failure_class": failure_class,
                        "recovery_action": recovery_action,
                        "single_line_split_eligibility": single_line_split_eligibility,
                    }
                )
            request_records.append(
                {
                    **descriptor,
                    "ok": bool(result.get("ok")),
                    "error": result.get("error"),
                    "failure_class": failure_class,
                    "finish_reason": result.get("finish_reason"),
                    "retry_count": len(node_attempts) - 1,
                    "attempts": decorated_attempts,
                    "latency_seconds": sum(
                        float(item.get("latency_seconds") or 0.0)
                        for item in node_attempts
                    ),
                    "raw_text": result.get("raw_text"),
                    "recovery_action": recovery_action,
                    "single_line_split_eligibility": single_line_split_eligibility,
                    "child_adaptive_request_ids": [
                        str(child["adaptive_request_id"]) for child in children
                    ]
                    + (
                        [str(expanded["adaptive_request_id"])]
                        if expanded is not None
                        else []
                    ),
                }
            )
        pending = next_pending
    return {
        "request_records": request_records,
        "attempts": attempts,
        "all_outcomes": all_outcomes,
        "successful_leaves": successful_leaves,
        "terminal_failures": terminal_failures,
        "split_events": split_events,
        "budget_expansion_events": budget_expansion_events,
    }


def split_projection_on_physical_lines(
    text: str, *, target_chars: int
) -> list[dict[str, Any]]:
    """Partition a projection at physical line boundaries near a size target.

    The target is deliberately soft: a single physical line longer than the
    target remains intact. Stage 3 requires every extracted span to come from
    one physical line, so splitting such a line would create an artificial
    boundary and could make an otherwise valid occurrence unrecoverable.
    """

    if target_chars <= 0:
        raise ValueError("Stage 3 chunk target must be positive")
    if not text:
        return []
    physical_lines = text.splitlines(keepends=True) or [text]
    chunks: list[dict[str, Any]] = []
    chunk_start = 0
    chunk_start_line = 1
    cursor = 0
    for line_index, line in enumerate(physical_lines, start=1):
        next_cursor = cursor + len(line)
        if cursor > chunk_start and next_cursor - chunk_start > target_chars:
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "projection_start_char": chunk_start,
                    "projection_end_char": cursor,
                    "physical_line_start": chunk_start_line,
                    "physical_line_end": line_index - 1,
                    "text": text[chunk_start:cursor],
                }
            )
            chunk_start = cursor
            chunk_start_line = line_index
        cursor = next_cursor
    if chunk_start < len(text):
        chunks.append(
            {
                "chunk_index": len(chunks),
                "projection_start_char": chunk_start,
                "projection_end_char": len(text),
                "physical_line_start": chunk_start_line,
                "physical_line_end": len(physical_lines),
                "text": text[chunk_start:],
            }
        )
    return chunks


def build_stage3_request_plan(
    projection_text: str, *, language: str, args: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the deterministic whole-report or physical-line request plan.

    The trigger measures only the variable user prompt. Counting the fixed
    system prompt would make even empty reports exceed the default threshold
    and would defeat the invariant that short reports are processed whole.
    """

    full_prompt = build_code_mention_prompt(projection_text, language=language)
    trigger_tokens = int(
        getattr(
            args,
            "chunk_trigger_input_tokens",
            DEFAULT_CHUNK_TRIGGER_INPUT_TOKENS,
        )
    )
    target_chars = int(
        getattr(args, "chunk_target_chars", DEFAULT_CHUNK_TARGET_CHARS)
    )
    chunk_max_tokens = int(
        getattr(args, "chunk_max_tokens", DEFAULT_CHUNK_MAX_TOKENS)
    )
    if trigger_tokens <= 0 or target_chars <= 0 or chunk_max_tokens <= 0:
        raise ValueError("invalid Stage 3 chunk configuration")
    estimated_user_prompt_tokens = _estimated_tokens_from_characters(full_prompt)
    chunking_triggered = estimated_user_prompt_tokens >= trigger_tokens
    if chunking_triggered:
        units = split_projection_on_physical_lines(
            projection_text, target_chars=target_chars
        )
    else:
        units = [
            {
                "chunk_index": 0,
                "projection_start_char": 0,
                "projection_end_char": len(projection_text),
                "physical_line_start": 1,
                "physical_line_end": max(1, len(projection_text.splitlines())),
                "text": projection_text,
            }
        ]
    plan: list[dict[str, Any]] = []
    for unit in units:
        chunk_text = str(unit["text"])
        prompt = build_code_mention_prompt(chunk_text, language=language)
        capacity = compute_request_max_tokens(prompt, args, language=language)
        if chunking_triggered:
            capacity = {
                **capacity,
                "request_max_tokens": min(
                    chunk_max_tokens, int(capacity["available_output_tokens"])
                ),
                "capacity_limited": chunk_max_tokens
                > int(capacity["available_output_tokens"]),
            }
        plan.append({**unit, "prompt": prompt, "capacity": capacity})
    return plan, {
        "configured_chunk_trigger_input_tokens": trigger_tokens,
        "configured_chunk_target_chars": target_chars,
        "configured_chunk_max_output_tokens": chunk_max_tokens,
        "estimated_user_prompt_tokens": estimated_user_prompt_tokens,
        "chunking_triggered": chunking_triggered,
        "request_count": len(plan),
    }


def _map_projection_range(
    chunks: list[dict[str, Any]], start: int, end: int
) -> dict[str, Any] | None:
    for chunk in chunks:
        if start >= chunk["projection_start_char"] and end <= chunk["projection_end_char"]:
            return {
                "start_char": chunk["display_start_char"] + start - chunk["projection_start_char"],
                "end_char": chunk["display_start_char"] + end - chunk["projection_start_char"],
                "segment_kind": chunk.get("source_kind"),
            }
    return None


def map_mentions_to_display(
    mentions: list[dict[str, Any]], chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Map exact Stage 3 projection offsets back to the report coordinate space."""

    mapped: list[dict[str, Any]] = []
    for mention in mentions:
        if mention.get("located") is False:
            mapped.append({**mention, "located": False})
            continue
        try:
            start = int(mention["projection_start_char"])
            end = int(mention["projection_end_char"])
        except (KeyError, TypeError, ValueError):
            mapped.append({**mention, "located": False, "location_status": "missing_nl_range"})
            continue
        display_range = _map_projection_range(chunks, start, end)
        if display_range is None:
            mapped.append({**mention, "located": False, "location_status": "cross_chunk_range"})
        else:
            mapped.append({**mention, **display_range, "located": True})
    return mapped


def _translate_request_mentions(
    mentions: list[dict[str, Any]], request_unit: dict[str, Any]
) -> list[dict[str, Any]]:
    """Translate request-local projection offsets to the full projection."""

    translated: list[dict[str, Any]] = []
    offset = int(request_unit["projection_start_char"])
    chunk_index = int(request_unit["chunk_index"])
    for mention in mentions:
        item = {
            **mention,
            "request_chunk_index": chunk_index,
            "request_physical_line_start": int(request_unit["physical_line_start"]),
            "request_physical_line_end": int(request_unit["physical_line_end"]),
            "request_projection_start_char": int(request_unit["projection_start_char"]),
            "request_projection_end_char": int(request_unit["projection_end_char"]),
            "adaptive_request_id": request_unit.get("adaptive_request_id"),
            "adaptive_split_depth": int(request_unit.get("split_depth", 0)),
        }
        if mention.get("located"):
            item["projection_start_char"] = int(mention["projection_start_char"]) + offset
            item["projection_end_char"] = int(mention["projection_end_char"]) + offset
        translated.append(item)
    return translated


def extract_projection_mentions(
    projection_text: str,
    *,
    chunks: list[dict[str, Any]],
    args: Any,
    language: str,
) -> dict[str, Any]:
    prompt = build_code_mention_prompt(projection_text, language=language)
    capacity = compute_request_max_tokens(prompt, args, language=language)
    request_plan, chunk_metadata = build_stage3_request_plan(
        projection_text, language=language, args=args
    )
    request_plan_descriptor = [
        {
            "chunk_index": int(unit["chunk_index"]),
            "projection_start_char": int(unit["projection_start_char"]),
            "projection_end_char": int(unit["projection_end_char"]),
            "physical_line_start": int(unit["physical_line_start"]),
            "physical_line_end": int(unit["physical_line_end"]),
            "projection_char_count": int(unit["projection_end_char"])
            - int(unit["projection_start_char"]),
            "prompt_char_count": len(str(unit["prompt"])),
            "estimated_input_tokens": int(
                unit["capacity"]["estimated_input_tokens"]
            ),
            "available_output_tokens": int(
                unit["capacity"]["available_output_tokens"]
            ),
            "request_max_tokens": int(unit["capacity"]["request_max_tokens"]),
        }
        for unit in request_plan
    ]
    metadata = {
        "language": language,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_char_count": len(prompt),
        "system_prompt_sha256": hashlib.sha256(
            build_code_mention_system_prompt(language).encode("utf-8")
        ).hexdigest(),
        "response_schema_name": CODE_MENTION_RESPONSE_SCHEMA_NAME,
        "model": str(args.model),
        "model_revision": str(args.model_revision),
        "tokenizer_revision": str(args.tokenizer_revision),
        "inference_engine": str(args.inference_engine),
        "inference_engine_version": str(args.inference_engine_version),
        "sampling_seed": int(args.seed),
        "temperature": float(args.temperature),
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "configured_max_output_tokens": int(args.max_tokens),
        "configured_min_output_tokens": int(getattr(args, "min_output_tokens", 8192)),
        "context_window_tokens": int(getattr(args, "context_window_tokens", 32768)),
        "context_reserve_tokens": int(getattr(args, "context_reserve_tokens", 1024)),
        **capacity,
        **chunk_metadata,
        "request_plan": request_plan_descriptor,
        "configured_timeout": float(args.timeout),
        "retry_timeout_multiplier": float(
            getattr(args, "retry_timeout_multiplier", 2.0)
        ),
        "configured_request_retries": int(getattr(args, "request_retries", 1)),
        "maximum_attempts_per_request": int(getattr(args, "request_retries", 1)) + 1,
        "configured_adaptive_chunk_workers": int(
            getattr(
                args,
                "adaptive_chunk_workers",
                DEFAULT_ADAPTIVE_CHUNK_WORKERS,
            )
        ),
    }
    if not projection_text.strip():
        return {
            **metadata,
            "ok": True,
            "located_code_mentions": [],
            "chunk_requests": [],
            "adaptive_chunking_triggered": False,
            "adaptive_split_count": 0,
            "adaptive_split_events": [],
            "executed_request_count": 0,
        }
    started_at = time.perf_counter()
    all_attempts: list[dict[str, Any]] = []
    translated_mentions: list[dict[str, Any]] = []
    request_unlocated_mentions: list[dict[str, Any]] = []
    invalid_schema_mentions: list[dict[str, Any]] = []
    discarded_mentions: list[dict[str, Any]] = []
    unlocated_mentions: list[dict[str, Any]] = []
    chunk_requests: list[dict[str, Any]] = []
    failed_requests: list[dict[str, Any]] = []
    split_events: list[dict[str, Any]] = []
    budget_expansion_events: list[dict[str, Any]] = []
    for unit in request_plan:
        execution = _execute_request_unit_with_adaptive_bisection(
            unit, language=language, args=args
        )
        all_attempts.extend(execution["attempts"])
        chunk_requests.extend(execution["request_records"])
        split_event_offset = len(split_events)
        split_events.extend(
            {
                **event,
                "split_event_index": split_event_offset
                + int(event["split_event_index"]),
            }
            for event in execution["split_events"]
        )
        budget_event_offset = len(budget_expansion_events)
        budget_expansion_events.extend(
            {
                **event,
                "budget_expansion_event_index": budget_event_offset
                + int(event["budget_expansion_event_index"]),
            }
            for event in execution["budget_expansion_events"]
        )
        failed_requests.extend(execution["terminal_failures"])

        # Only successful terminal leaves contribute candidates.  In
        # particular, a failed parent response is never parsed or salvaged
        # after its text has been split into children.
        for leaf, result in sorted(
            execution["successful_leaves"],
            key=lambda item: (
                int(item[0]["projection_start_char"]),
                int(item[0]["projection_end_char"]),
                str(item[0]["adaptive_request_id"]),
            ),
        ):
            translated_mentions.extend(
                _translate_request_mentions(
                    list(result.get("located_code_mentions") or []), leaf
                )
            )
            request_unlocated_mentions.extend(
                _translate_request_mentions(
                    list(result.get("unlocated_mentions") or []), leaf
                )
            )
        # Invalid/discarded/unlocated candidates are audit data, not
        # predictions. Preserve them from every response, including terminal
        # content failures, while attaching the exact adaptive request range.
        for outcome_unit, result in execution["all_outcomes"]:
            descriptor = _request_unit_descriptor(outcome_unit)
            invalid_schema_mentions.extend(
                {**item, **descriptor}
                for item in (result.get("invalid_schema_mentions") or [])
            )
            discarded_mentions.extend(
                {**item, **descriptor}
                for item in (result.get("discarded_mentions") or [])
            )
            if not result.get("ok"):
                unlocated_mentions.extend(
                    _translate_request_mentions(
                        list(result.get("unlocated_mentions") or []), outcome_unit
                    )
                )
    # Guessing an offset from a unique name could accept the wrong occurrence after a context mismatch.
    unlocated_mentions.extend(request_unlocated_mentions)
    mapped_mentions = map_mentions_to_display(translated_mentions, chunks)
    mapping_failures = [item for item in mapped_mentions if not item.get("located")]
    ok = not failed_requests and not mapping_failures
    request_latency_seconds = sum(
        float(item.get("latency_seconds") or 0.0) for item in all_attempts
    )
    wall_clock_latency_seconds = time.perf_counter() - started_at
    return {
        **metadata,
        "request_max_tokens": max(
            int(unit["capacity"]["request_max_tokens"]) for unit in request_plan
        ),
        "request_timeout": float(args.timeout),
        "retry_count": sum(len(item["attempts"]) - 1 for item in chunk_requests),
        "attempts": all_attempts,
        "chunk_requests": chunk_requests,
        "executed_request_count": len(chunk_requests),
        "adaptive_chunking_triggered": bool(split_events),
        "adaptive_split_count": len(split_events),
        "adaptive_split_events": split_events,
        "output_budget_expansion_count": len(budget_expansion_events),
        "output_budget_expansion_events": budget_expansion_events,
        "ok": ok,
        "error": (
            "chunk_request_failed"
            if failed_requests
            and (bool(chunk_metadata["chunking_triggered"]) or bool(split_events))
            else failed_requests[0]["error"]
            if failed_requests
            else "projection_mapping_failed"
            if mapping_failures
            else None
        ),
        "failed_requests": failed_requests,
        "location_status": "complete" if ok else "failed",
        "latency_seconds": wall_clock_latency_seconds,
        "wall_clock_latency_seconds": wall_clock_latency_seconds,
        "request_latency_seconds_sum": request_latency_seconds,
        "located_code_mentions": mapped_mentions if ok else [],
        "invalid_schema_mentions": invalid_schema_mentions,
        "discarded_mentions": discarded_mentions,
        "unlocated_mentions": unlocated_mentions + mapping_failures,
    }


def stage3_resume_matches(
    child: dict[str, Any], parent: dict[str, Any], *, args: Any
) -> bool:
    llm = child["report_projection"]["llm"]
    projection_text = parent["report_projection"]["text"]
    prompt = build_code_mention_prompt(projection_text, language=args.language)
    return (
        child_matches_parent(child, parent, stage="stage3")
        and llm.get("ok") is True
        and llm.get("prompt_sha256") == hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        and llm.get("system_prompt_sha256")
        == hashlib.sha256(
            build_code_mention_system_prompt(args.language).encode("utf-8")
        ).hexdigest()
        and llm.get("response_schema_name") == CODE_MENTION_RESPONSE_SCHEMA_NAME
        and llm.get("model") == str(args.model)
        and llm.get("model_revision") == str(args.model_revision)
        and llm.get("tokenizer_revision") == str(args.tokenizer_revision)
        and llm.get("inference_engine") == str(args.inference_engine)
        and llm.get("inference_engine_version") == str(args.inference_engine_version)
        and type(llm.get("sampling_seed")) is int
        and llm.get("sampling_seed") == int(args.seed)
        and float(llm.get("temperature", -1.0)) == float(args.temperature)
        and llm.get("top_p") == args.top_p
        and llm.get("top_k") == args.top_k
        and llm.get("min_p") == args.min_p
        and llm.get("presence_penalty") == args.presence_penalty
        and llm.get("repetition_penalty") == args.repetition_penalty
        and int(llm.get("configured_max_output_tokens", -1)) == int(args.max_tokens)
        and int(llm.get("configured_min_output_tokens", -1))
        == int(getattr(args, "min_output_tokens", 8192))
        and int(llm.get("context_window_tokens", -1))
        == int(getattr(args, "context_window_tokens", 32768))
        and int(llm.get("context_reserve_tokens", -1))
        == int(getattr(args, "context_reserve_tokens", 1024))
        and int(llm.get("configured_chunk_trigger_input_tokens", -1))
        == int(
            getattr(
                args,
                "chunk_trigger_input_tokens",
                DEFAULT_CHUNK_TRIGGER_INPUT_TOKENS,
            )
        )
        and int(llm.get("configured_chunk_target_chars", -1))
        == int(getattr(args, "chunk_target_chars", DEFAULT_CHUNK_TARGET_CHARS))
        and int(llm.get("configured_chunk_max_output_tokens", -1))
        == int(getattr(args, "chunk_max_tokens", DEFAULT_CHUNK_MAX_TOKENS))
        and int(llm.get("configured_request_retries", -1))
        == int(getattr(args, "request_retries", 1))
        and float(llm.get("configured_timeout", -1.0)) == float(args.timeout)
        and float(llm.get("retry_timeout_multiplier", -1.0))
        == float(getattr(args, "retry_timeout_multiplier", 2.0))
        and int(llm.get("configured_adaptive_chunk_workers", -1))
        == int(
            getattr(
                args,
                "adaptive_chunk_workers",
                DEFAULT_ADAPTIVE_CHUNK_WORKERS,
            )
        )
    )


def build_stage3_record(record: dict[str, Any], args: Any) -> dict[str, Any]:
    projection = record["report_projection"]
    llm = extract_projection_mentions(
        projection["text"],
        chunks=projection["chunks"],
        args=args,
        language=args.language,
    )
    next_record = dict(record)
    next_record.update(
        {
            "pipeline": PIPELINE_NAME,
            "stage": "stage3",
            "stage_contract": STAGE_CONTRACTS["stage3"],
            "parent_record_sha256": record_sha256(record),
            "mention_schema": MENTION_SCHEMA,
            "report_projection": {**projection, "llm": llm},
        }
    )
    return next_record


def run_stage3(args: Any) -> list[dict[str, Any]]:
    """Execute Stage 3 over a Stage 2 JSONL file."""

    started_at = time.perf_counter()
    records = load_jsonl(Path(args.input))
    require_input_stage(records, "stage2", command="stage3")
    args.language = require_input_language(records, args.language, stage="stage3")
    output_records = process_and_write(
        records,
        output=Path(args.output),
        workers=args.workers,
        process_item=lambda record: build_stage3_record(record, args),
        resume=args.resume,
        reuse_record=lambda existing, parent: stage3_resume_matches(existing, parent, args=args),
    )
    print(
        json.dumps(
            {
                "stage": "stage3",
                "input": args.input,
                "output": args.output,
                "reports": len(output_records),
                "ok": sum(
                    1
                    for record in output_records
                    if ((record.get("report_projection") or {}).get("llm") or {}).get("ok")
                ),
                "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            },
            ensure_ascii=False,
        )
    )
    return output_records
