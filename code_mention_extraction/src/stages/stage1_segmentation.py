from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from shared.parsers import (
    Segment,
    canonicalize_language,
)
from shared.llm import request_json_completion
from shared.prompts import (
    SEGMENTATION_SYSTEM_PROMPT,
    SEGMENTATION_USER_PROMPT_TEMPLATE,
    build_segmentation_prompt,
)
from shared.contracts import (
    MENTION_SCHEMA,
    PIPELINE_NAME,
    STAGE_CONTRACTS,
    display_text_for_report,
    require_valid_report_identity,
)
from shared.io import base_record, collect_reports, process_and_write, segment_to_record


DEFAULT_STAGE1_CAPACITY_CHUNK_MAX_DEPTH = 32


def line_number_for_offset(text: str, offset: int, base_line: int = 1) -> int:
    return base_line + text[: max(0, offset)].count("\n")


def _line_range_to_offsets(text: str, start_line: int, end_line: int) -> tuple[int, int] | None:
    if start_line <= 0 or end_line < start_line:
        return None
    lines = text.splitlines(keepends=True)
    if start_line > len(lines) or end_line > len(lines):
        return None
    return sum(map(len, lines[: start_line - 1])), sum(map(len, lines[:end_line]))


def _parse_line_label(value: Any) -> int | None:
    label = str(value or "").strip().strip("[]")
    return int(label[1:]) if label.startswith("L") and label[1:].isdigit() else None


def find_structural_blocks(
    text: str, blocks: list[dict[str, Any]], kind: str
) -> list[tuple[int, int, str]]:
    """Map model-reported blocks back to character spans."""

    spans: list[tuple[int, int, str]] = []
    for block in blocks:
        start_line = _parse_line_label(block.get("start_line"))
        end_line = _parse_line_label(block.get("end_line"))
        if start_line is not None and end_line is not None:
            offsets = _line_range_to_offsets(text, start_line, end_line)
            if offsets and text[offsets[0] : offsets[1]].strip():
                spans.append((offsets[0], offsets[1], kind))
    return spans


def merge_labeled_spans(
    spans: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    """Resolve overlaps deterministically, preferring stack frames over code."""

    valid = [(start, end, kind) for start, end, kind in spans if start < end]
    boundaries = sorted({point for start, end, _kind in valid for point in (start, end)})
    priority = {"stack_trace": 0, "code_snippet": 1}
    merged: list[tuple[int, int, str]] = []
    for start, end in zip(boundaries, boundaries[1:]):
        covering = [span for span in valid if span[0] < end and span[1] > start]
        if not covering:
            continue
        kind = min(covering, key=lambda span: priority[span[2]])[2]
        if merged and merged[-1][1] == start and merged[-1][2] == kind:
            merged[-1] = (merged[-1][0], end, kind)
        else:
            merged.append((start, end, kind))
    return merged


def call_segmentation_llm(
    *,
    prompt: str,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    response = request_json_completion(
        system_prompt=SEGMENTATION_SYSTEM_PROMPT,
        user_prompt=prompt,
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        timeout=timeout,
    )
    if not response.get("ok"):
        return response
    content = str(response.get("content") or "")
    try:
        parsed = json.loads(content, parse_int=str)
    except (json.JSONDecodeError, ValueError):
        parsed = None
    if not isinstance(parsed, dict):
        return {**response, "ok": False, "error": "empty_response" if not content else "parse_failed"}
    return {**response, "raw_text": content, "segments": parsed}


def is_context_capacity_failure(result: dict[str, Any]) -> bool:
    """Return whether the request exceeded the model context capacity."""

    try:
        status = int(result.get("http_status"))
    except (TypeError, ValueError):
        status = 0
    parameter = str(result.get("error_param") or "").strip().casefold()
    message = str(result.get("error_message") or result.get("error") or "").casefold()
    return (
        status == 400
        and parameter == "input_tokens"
        and "maximum context length" in message
    )


def _field_lines(text: str) -> list[str]:
    """Return lossless physical lines using the same line model as Stage 1."""

    return text.splitlines(keepends=True) or ([text] if text else [])


def _format_numbered_field_chunk(
    field: str,
    lines: list[str],
    *,
    start_line: int,
    total_lines: int,
) -> str:
    """Format a field slice while retaining its original field-local labels."""

    width = max(3, len(str(max(1, total_lines))))
    numbered = "\n".join(
        f"[L{line_number:0{width}d}] {line.rstrip(chr(10) + chr(13))}"
        for line_number, line in enumerate(lines, start=start_line)
    )
    return f"[{field}]\n{numbered}"


def build_segmentation_chunk_prompt(
    report: dict[str, str], unit: dict[str, Any], language: str
) -> str:
    """Build one field-scoped prompt without renumbering the source field."""

    field = str(unit["field"])
    formatted = _format_numbered_field_chunk(
        field,
        list(unit["lines"]),
        start_line=int(unit["start_line"]),
        total_lines=int(unit["total_lines"]),
    )
    return SEGMENTATION_USER_PROMPT_TEMPLATE.format(
        language=language,
        summary=formatted if field == "summary" else "",
        description=formatted if field == "description" else "",
    )


def _bisect_field_unit(unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bisect near the character midpoint without cutting a physical line."""

    lines = list(unit["lines"])
    if len(lines) < 2:
        raise ValueError("a single physical line cannot be bisected losslessly")
    total_chars = sum(len(line) for line in lines)
    running = 0
    split_at = 1
    best_distance: int | None = None
    for index, line in enumerate(lines[:-1], start=1):
        running += len(line)
        distance = abs(total_chars - 2 * running)
        if best_distance is None or distance < best_distance:
            split_at = index
            best_distance = distance
    start_line = int(unit["start_line"])
    common = {
        "field": unit["field"],
        "total_lines": int(unit["total_lines"]),
    }
    left = {
        **common,
        "start_line": start_line,
        "end_line": start_line + split_at - 1,
        "lines": lines[:split_at],
    }
    right = {
        **common,
        "start_line": start_line + split_at,
        "end_line": int(unit["end_line"]),
        "lines": lines[split_at:],
    }
    return left, right


def _chunk_request_provenance(
    *,
    request_id: str,
    prompt: str,
    result: dict[str, Any],
    args: Any,
    unit: dict[str, Any] | None,
) -> dict[str, Any]:
    """Record one chunk request and its response for auditing."""

    record: dict[str, Any] = {
        "request_id": request_id,
        "prompt_chars": len(prompt),
        "base_url": str(args.base_url),
        "model": str(args.model),
        "model_revision": str(getattr(args, "model_revision", "")),
        "tokenizer_revision": str(getattr(args, "tokenizer_revision", "")),
        "inference_engine": str(getattr(args, "inference_engine", "")),
        "inference_engine_version": str(
            getattr(args, "inference_engine_version", "")
        ),
        "max_tokens": int(args.max_tokens),
        "temperature": float(args.temperature),
        "seed": int(getattr(args, "seed", 42)),
        "timeout_seconds": float(args.timeout),
        "ok": bool(result.get("ok")),
        "error": result.get("error"),
        "error_message": result.get("error_message"),
        "http_status": result.get("http_status"),
        "error_code": result.get("error_code"),
        "error_type": result.get("error_type"),
        "error_param": result.get("error_param"),
        "finish_reason": result.get("finish_reason"),
        "usage": result.get("usage"),
        "latency_seconds": result.get("latency_seconds"),
        "raw_text": result.get("raw_text"),
        "parsed": result.get("segments"),
    }
    if unit is None:
        record["scope"] = "whole_report"
    else:
        record.update(
            {
                "scope": "field_chunk",
                "field": str(unit["field"]),
                "start_line": int(unit["start_line"]),
                "end_line": int(unit["end_line"]),
                "physical_line_count": len(unit["lines"]),
                "source_chars": sum(len(line) for line in unit["lines"]),
            }
        )
    return record


def _blocks_within_unit(
    result: dict[str, Any], unit: dict[str, Any]
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Accept only ranges that the field-scoped request actually observed."""

    parsed = result.get("segments") or {}
    accepted: dict[str, list[dict[str, Any]]] = {
        "stack_trace_blocks": [],
        "code_snippet_blocks": [],
    }
    discarded = 0
    for key in accepted:
        for block in parsed.get(key, []) or []:
            start = _parse_line_label(block.get("start_line"))
            end = _parse_line_label(block.get("end_line"))
            if (
                block.get("field") == unit["field"]
                and start is not None
                and end is not None
                and int(unit["start_line"]) <= start <= end <= int(unit["end_line"])
            ):
                accepted[key].append(block)
            else:
                discarded += 1
    return accepted, discarded


def call_capacity_chunked_segmentation(
    *,
    report: dict[str, str],
    args: Any,
    initial_prompt: str,
    initial_result: dict[str, Any],
) -> dict[str, Any]:
    language = canonicalize_language(args.language)
    max_depth = int(
        getattr(
            args,
            "capacity_chunk_max_depth",
            DEFAULT_STAGE1_CAPACITY_CHUNK_MAX_DEPTH,
        )
    )
    if max_depth <= 0:
        raise ValueError("Stage 1 capacity chunk max depth must be positive")
    request_records = [
        _chunk_request_provenance(
            request_id="whole",
            prompt=initial_prompt,
            result=initial_result,
            args=args,
            unit=None,
        )
    ]
    split_events: list[dict[str, Any]] = []
    aggregate: dict[str, list[dict[str, Any]]] = {
        "stack_trace_blocks": [],
        "code_snippet_blocks": [],
    }

    def execute(unit: dict[str, Any], *, request_id: str, depth: int) -> None:
        prompt = build_segmentation_chunk_prompt(report, unit, language)
        result = call_segmentation_llm(
            prompt=prompt,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=int(getattr(args, "seed", 42)),
            timeout=args.timeout,
        )
        provenance = _chunk_request_provenance(
            request_id=request_id,
            prompt=prompt,
            result=result,
            args=args,
            unit=unit,
        )
        request_records.append(provenance)
        if result.get("ok"):
            blocks, discarded = _blocks_within_unit(result, unit)
            provenance["discarded_out_of_scope_blocks"] = discarded
            for key, values in blocks.items():
                aggregate[key].extend(values)
            return
        if not is_context_capacity_failure(result):
            raise RuntimeError(
                "Stage 1 capacity fallback received a non-capacity failure for "
                f"{unit['field']} lines {unit['start_line']}-{unit['end_line']}: "
                f"{result.get('error') or 'unknown_error'}"
            )
        if len(unit["lines"]) == 1:
            raise RuntimeError(
                "stage1_single_physical_line_context_capacity_exceeded: "
                f"{unit['field']} line {unit['start_line']} has "
                f"{sum(len(line) for line in unit['lines'])} characters"
            )
        if depth >= max_depth:
            raise RuntimeError(
                "stage1_capacity_chunk_max_depth_exceeded: "
                f"{unit['field']} lines {unit['start_line']}-{unit['end_line']}"
            )
        left, right = _bisect_field_unit(unit)
        split_events.append(
            {
                "request_id": request_id,
                "failure_class": "context_capacity_exceeded",
                "field": unit["field"],
                "start_line": int(unit["start_line"]),
                "end_line": int(unit["end_line"]),
                "children": [
                    {
                        "request_id": request_id + ".0",
                        "start_line": int(left["start_line"]),
                        "end_line": int(left["end_line"]),
                    },
                    {
                        "request_id": request_id + ".1",
                        "start_line": int(right["start_line"]),
                        "end_line": int(right["end_line"]),
                    },
                ],
            }
        )
        execute(left, request_id=request_id + ".0", depth=depth + 1)
        execute(right, request_id=request_id + ".1", depth=depth + 1)

    for field_index, field in enumerate(("summary", "description")):
        lines = _field_lines(str(report.get(field) or ""))
        if not lines:
            continue
        unit = {
            "field": field,
            "start_line": 1,
            "end_line": len(lines),
            "total_lines": len(lines),
            "lines": lines,
        }
        execute(unit, request_id=f"field-{field_index}", depth=0)

    return {
        "ok": True,
        "error": None,
        "raw_text": None,
        "segments": aggregate,
        "chunking_triggered": True,
        "configured_capacity_chunk_max_depth": max_depth,
        "chunk_requests": request_records,
        "chunk_split_events": split_events,
    }


def report_segments_from_llm_result(report: dict[str, str], result: dict[str, Any]) -> list[tuple[Segment, int, int]]:
    display_text = display_text_for_report(report)
    summary = report.get("summary", "")
    description = report.get("description", "")
    description_offset = len(summary) + 2 if summary and description else 0
    parsed = result.get("segments") or {}
    raw_spans: list[tuple[int, int, str]] = []
    field_texts = {"summary": summary, "description": description}
    field_offsets = {"summary": 0, "description": description_offset}
    for key, kind in (("stack_trace_blocks", "stack_trace"), ("code_snippet_blocks", "code_snippet")):
        for block in parsed.get(key, []) or []:
            field = block.get("field")
            if field not in field_texts:
                continue
            local_spans = find_structural_blocks(field_texts[field], [block], kind)
            for start, end, label in local_spans:
                raw_spans.append((field_offsets[field] + start, field_offsets[field] + end, label))
    return segments_from_display_spans(display_text, raw_spans)


def segments_from_display_spans(
    display_text: str,
    spans: list[tuple[int, int, str]],
) -> list[tuple[Segment, int, int]]:
    if not display_text:
        return []
    segments: list[tuple[Segment, int, int]] = []
    cursor = 0
    for start, end, kind in merge_labeled_spans(spans):
        if cursor < start and display_text[cursor:start].strip():
            segments.append(
                (
                    Segment(
                        "natural_language",
                        display_text[cursor:start],
                        line_number_for_offset(display_text, cursor, 1),
                        line_number_for_offset(display_text, start, 1),
                    ),
                    cursor,
                    start,
                )
            )
        if start < end and display_text[start:end].strip():
            segments.append(
                (
                    Segment(
                        kind,
                        display_text[start:end],
                        line_number_for_offset(display_text, start, 1),
                        line_number_for_offset(display_text, end, 1),
                    ),
                    start,
                    end,
                )
            )
        cursor = max(cursor, end)
    if cursor < len(display_text) and display_text[cursor:].strip():
        segments.append(
            (
                Segment(
                    "natural_language",
                    display_text[cursor:],
                    line_number_for_offset(display_text, cursor, 1),
                    line_number_for_offset(display_text, len(display_text), 1),
                ),
                cursor,
                len(display_text),
            )
        )
    return merge_adjacent_located_segments(segments)


def merge_adjacent_located_segments(
    segments: list[tuple[Segment, int, int]],
) -> list[tuple[Segment, int, int]]:
    merged: list[tuple[Segment, int, int]] = []
    for segment, start, end in segments:
        if merged and merged[-1][0].kind == segment.kind and start == merged[-1][2]:
            previous, previous_start, _previous_end = merged[-1]
            merged[-1] = (
                Segment(
                    previous.kind,
                    previous.text + segment.text,
                    previous.start_line,
                    segment.end_line,
                ),
                previous_start,
                end,
            )
        else:
            merged.append((segment, start, end))
    return merged


def candidate_segments_for_report(
    report: dict[str, str],
    args: Any,
) -> tuple[list[tuple[Segment, int, int]], dict[str, Any]]:
    language = canonicalize_language(args.language)
    prompt = build_segmentation_prompt(report, language)
    metadata: dict[str, Any] = {
        "language": language,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "ok": None,
        "error": None,
        "raw_text": None,
        "parsed": None,
    }
    result = call_segmentation_llm(
        prompt=prompt,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=int(getattr(args, "seed", 42)),
        timeout=args.timeout,
    )
    if not result.get("ok") and is_context_capacity_failure(result):
        result = call_capacity_chunked_segmentation(
            report=report,
            args=args,
            initial_prompt=prompt,
            initial_result=result,
        )
    metadata.update(
        {
            "ok": result.get("ok"),
            "error": result.get("error"),
            "latency_seconds": result.get("latency_seconds"),
            "raw_text": result.get("raw_text"),
            "parsed": result.get("segments"),
        }
    )
    if result.get("chunking_triggered"):
        metadata.update(
            {
                "chunking_triggered": True,
                "configured_capacity_chunk_max_depth": result.get(
                    "configured_capacity_chunk_max_depth"
                ),
                "chunk_requests": result.get("chunk_requests"),
                "chunk_split_events": result.get("chunk_split_events"),
            }
        )
    if not result.get("ok"):
        raise RuntimeError(
            "segmentation LLM failed for "
            f"{report['instance_id']}: "
            f"{result.get('error') or 'unknown_error'}"
        )
    return report_segments_from_llm_result(report, result), metadata


def stage1_resume_matches(record: dict[str, Any], report: dict[str, Any], args: Any) -> bool:
    """Reuse Stage 1 output only when its input and inference provenance match."""

    require_valid_report_identity(record, label="stage1 resume record")
    segmentation = record.get("segmentation") or {}
    prompt = build_segmentation_prompt(report, canonicalize_language(args.language))
    expected_display = display_text_for_report(report)
    if not segmentation.get("chunking_triggered"):
        chunk_configuration_matches = True
    else:
        chunk_configuration_matches = (
            segmentation.get("chunking_triggered") is True
            and int(segmentation.get("configured_capacity_chunk_max_depth", -1))
            == int(
                getattr(
                    args,
                    "capacity_chunk_max_depth",
                    DEFAULT_STAGE1_CAPACITY_CHUNK_MAX_DEPTH,
                )
            )
        )
    return (
        record.get("stage") == "stage1"
        and record.get("pipeline") == PIPELINE_NAME
        and record.get("mention_schema") == MENTION_SCHEMA
        and record.get("stage_contract") == STAGE_CONTRACTS["stage1"]
        and canonicalize_language(str(record.get("language") or ""))
        == canonicalize_language(args.language)
        and record.get("instance_id") == report.get("instance_id", "")
        and record.get("display_text") == expected_display
        and segmentation.get("prompt_sha256")
        == hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        and segmentation.get("system_prompt_sha256")
        == hashlib.sha256(SEGMENTATION_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        and segmentation.get("model") == str(getattr(args, "model", ""))
        and segmentation.get("model_revision") == str(getattr(args, "model_revision", ""))
        and segmentation.get("tokenizer_revision")
        == str(getattr(args, "tokenizer_revision", ""))
        and segmentation.get("inference_engine")
        == str(getattr(args, "inference_engine", ""))
        and segmentation.get("inference_engine_version")
        == str(getattr(args, "inference_engine_version", ""))
        and type(segmentation.get("seed")) is int
        and segmentation.get("seed") == int(getattr(args, "seed", 42))
        and float(segmentation.get("temperature", -1.0)) == float(args.temperature)
        and int(segmentation.get("configured_max_tokens", -1)) == int(args.max_tokens)
        and chunk_configuration_matches
    )


def build_stage1_record(
    report: dict[str, str],
    args: Any,
) -> dict[str, Any]:
    language = canonicalize_language(args.language)
    candidates, segmentation = candidate_segments_for_report(report, args)
    segmentation = {
        **segmentation,
        "system_prompt_sha256": hashlib.sha256(
            SEGMENTATION_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "model": str(getattr(args, "model", "")),
        "model_revision": str(getattr(args, "model_revision", "")),
        "tokenizer_revision": str(getattr(args, "tokenizer_revision", "")),
        "inference_engine": str(getattr(args, "inference_engine", "")),
        "inference_engine_version": str(getattr(args, "inference_engine_version", "")),
        "seed": int(getattr(args, "seed", 42)),
        "temperature": float(getattr(args, "temperature", 0.0)),
        "configured_max_tokens": int(getattr(args, "max_tokens", 0)),
    }
    record = base_record(report, pipeline=PIPELINE_NAME, language=language)
    record.update(
        {
            "stage": "stage1",
            "stage_contract": STAGE_CONTRACTS["stage1"],
            "mention_schema": MENTION_SCHEMA,
            "segments": [
                segment_to_record(segment, start, end) for segment, start, end in candidates
            ],
            "segmentation": segmentation,
            "machine_code_mentions": [],
            "stack_trace": {"segments": []},
            "code_snippet": {"segments": []},
        }
    )
    return record


def run_stage1(args: Any) -> list[dict[str, Any]]:
    """Execute Stage 1: segment reports into the three declared region kinds."""

    started_at = time.perf_counter()
    reports = collect_reports(args)
    try:
        records = process_and_write(
            reports,
            output=Path(args.output),
            workers=args.workers,
            process_item=lambda report: build_stage1_record(report, args),
            resume=args.resume,
            reuse_record=lambda existing, report: stage1_resume_matches(existing, report, args),
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        json.dumps(
            {
                "stage": "stage1",
                "output": args.output,
                "reports": len(records),
                "ok": sum(
                    1 for record in records if (record.get("segmentation") or {}).get("ok")
                ),
                "language": canonicalize_language(args.language),
                "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            },
            ensure_ascii=False,
        )
    )
    return records
