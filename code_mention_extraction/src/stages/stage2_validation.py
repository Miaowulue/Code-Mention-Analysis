from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from shared.parsers import (
    Segment,
    extract_code_mentions,
    extract_stack_mentions,
    get_invalid_code_mention_text_reason,
)
from shared.contracts import (
    MENTION_SCHEMA,
    PIPELINE_NAME,
    STAGE_CONTRACTS,
    STRUCTURAL_LABELS,
    child_matches_parent,
    record_sha256,
    require_input_language,
    require_input_stage,
)
from shared.io import load_jsonl, process_and_write, segment_from_record
from shared.mention_contract import (
    canonicalize_locator_mention,
    is_python_explicit_line_join_identifier_span,
)


ValidatedSegment = tuple[Segment, int, int, dict[str, Any] | None, dict[str, Any]]


def validate_candidate_segments(
    candidates: list[tuple[Segment, int, int]], *, language: str
) -> tuple[list[ValidatedSegment], dict[str, int]]:
    validated: list[ValidatedSegment] = []
    stats = {
        "candidate_natural_language": 0,
        "candidate_stack_trace": 0,
        "candidate_code_snippet": 0,
        "accepted_stack_trace": 0,
        "accepted_code_snippet": 0,
        "demoted_stack_trace": 0,
        "demoted_code_snippet": 0,
    }
    for segment, start, end in candidates:
        candidate_kind = segment.kind if segment.kind in STRUCTURAL_LABELS else "natural_language"
        stats[f"candidate_{candidate_kind}"] += 1
        extraction: dict[str, Any] | None = None
        validation: dict[str, Any] = {
            "candidate_kind": candidate_kind,
            "accepted": True,
            "validator": None,
            "reason": "natural_language",
        }
        final_kind = candidate_kind
        if candidate_kind == "stack_trace":
            extraction = extract_stack_mentions(segment.text, language=language)
            trace_evidence = extraction.get("trace_evidence") or []
            # A complete trace frame validates the segment
            # https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/StackTraceElement.html#toString()
            # https://docs.oracle.com/javase/specs/jvms/se25/html/jvms-4.html#jvms-4.3
            # https://docs.python.org/3/library/traceback.html
            segment_evidence = [
                item for item in trace_evidence if item.get("accepts_segment") is True
            ]
            accepted = bool(segment_evidence)
            validation.update(
                {
                    "accepted": accepted,
                    "validator": "documented_trace_grammar",
                    "reason": (
                        "complete_trace_frame"
                        if accepted
                        else "no_complete_trace_frame"
                    ),
                    "evidence_count": len(trace_evidence),
                    "evidence_kinds": sorted(
                        {str(item.get("kind")) for item in trace_evidence if item.get("kind")}
                    ),
                    "segment_evidence_count": len(segment_evidence),
                }
            )
            stats["accepted_stack_trace" if accepted else "demoted_stack_trace"] += 1
            if not accepted:
                final_kind = "stack_unparsed"
        elif candidate_kind == "code_snippet":
            extraction = extract_code_mentions(segment.text, language=language)
            parse_error = str(extraction.get("parse_error") or "")
            if parse_error in {
                "tree_sitter_java_unavailable",
                "tree_sitter_python_unavailable",
            } or parse_error.startswith(
                ("ModuleNotFoundError:", "ImportError:")
            ):
                raise RuntimeError(f"required language parser unavailable: {parse_error}")
            accepted = (
                extraction.get("parser") in {"tree_sitter_python", "tree_sitter_java"}
                and not bool(extraction.get("has_error"))
                and extraction.get("has_code_syntax") is True
            )
            validation.update(
                {
                    "accepted": accepted,
                    "validator": extraction.get("parser") or "language_parser",
                    "reason": "language_parser_accepted" if accepted else "language_parser_rejected",
                    "parse_error": extraction.get("parse_error"),
                    "has_error": extraction.get("has_error"),
                    "has_code_syntax": extraction.get("has_code_syntax"),
                    "wrapper": extraction.get("wrapper"),
                }
            )
            stats["accepted_code_snippet" if accepted else "demoted_code_snippet"] += 1
            if not accepted:
                final_kind = "code_unparsed"
        validated.append(
            (
                Segment(final_kind, segment.text, segment.start_line, segment.end_line),
                start,
                end,
                extraction,
                validation,
            )
        )
    return validated, stats


def _empty_mentions() -> dict[str, list[str]]:
    return {"mentions": []}


def _merge_values(target: dict[str, list[str]], values: dict[str, list[str]]) -> None:
    seen = set(target["mentions"])
    for value in values.get("mentions", []) or []:
        if value not in seen:
            target["mentions"].append(value)
            seen.add(value)


def _locate_structural_mentions(
    mentions: list[dict[str, Any]],
    *,
    segment: Segment,
    segment_start: int,
    source: str,
    parser: str,
    language: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    located: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    for mention in mentions:
        start = int(mention.get("start_char", 0))
        end = int(mention.get("end_char", 0))
        if end <= start:
            continue
        item = dict(mention)
        if (
            language == "python"
            and parser == "tree_sitter_python"
            and mention.get("structural_evidence") is None
            and is_python_explicit_line_join_identifier_span(
                segment.text, start, end
            )
        ):
            # Preserve the tokenizer span so an explicit line join is not
            # treated as a path separator.
            item.setdefault(
                "structural_evidence",
                "python_tree_sitter_explicit_line_join_identifier",
            )
        else:
            item = canonicalize_locator_mention(item, segment.text)
        surface = str(
            item.get("normalized_text")
            or item.get("raw_text")
            or item.get("text")
            or ""
        )
        reason = get_invalid_code_mention_text_reason(surface, language=language)
        original_kind = str(
            item.get("entity_kind")
            or item.get("mention_type")
            or item.get("type")
            or ""
        )
        item.pop("type", None)
        item.update(
            {
                "mention_type": "code_mention",
                "start_char": segment_start + int(item["start_char"]),
                "end_char": segment_start + int(item["end_char"]),
                "source": source,
                "extractor": mention.get("extractor") or parser,
                "language": language,
                "segment_start_line": segment.start_line,
                "segment_end_line": segment.end_line,
            }
        )
        if original_kind and original_kind != "code_mention":
            item["entity_kind"] = original_kind
        if reason:
            discarded.append({**item, "reason": reason})
        else:
            located.append(item)
    return located, discarded


def _extract_candidate_mentions(
    segment: Segment,
    start: int,
    extraction: dict[str, Any],
    candidate_kind: str,
    *,
    language: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_mentions = extraction.get("located_code_mentions") or []
    if candidate_kind == "stack_trace":
        # A header or other partial trace production cannot publish mentions
        # unless the candidate also contains a complete standard frame.
        supported = (
            [item for item in raw_mentions if item.get("structural_evidence")]
            if segment.kind == "stack_trace"
            else []
        )
        parser, source = "documented_trace_grammar", "stack_trace"
    elif segment.kind == "code_snippet":
        supported = raw_mentions
        parser, source = extraction.get("parser") or "language_parser", "code_snippet"
    else:
        supported = [item for item in raw_mentions if item.get("structural_evidence")]
        parser, source = "documented_local_grammar", "code_unparsed"

    return _locate_structural_mentions(
        supported,
        segment=segment,
        segment_start=start,
        source=source,
        parser=str(parser),
        language=language,
    )


def _mention_values(mentions: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {
        "mentions": sorted(
            {
                str(
                    item.get("normalized_text")
                    or item.get("raw_text")
                    or item.get("selected_text")
                )
                for item in mentions
                if item.get("normalized_text")
                or item.get("raw_text")
                or item.get("selected_text")
            }
        )
    }


def _merge_exact_stage2_mentions(
    mentions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Represent each report span once while retaining all parser evidence."""

    by_span: dict[tuple[int, int], dict[str, Any]] = {}
    for mention in mentions:
        key = (int(mention["start_char"]), int(mention["end_char"]))
        sources = {
            str(value)
            for value in [mention.get("source"), *(mention.get("sources") or [])]
            if value
        }
        extractors = {
            str(value)
            for value in [mention.get("extractor"), *(mention.get("extractors") or [])]
            if value
        }
        evidences = {
            str(value)
            for value in [
                mention.get("structural_evidence"),
                *(mention.get("structural_evidences") or []),
            ]
            if value
        }
        entity_kinds = {
            str(value)
            for value in [
                mention.get("entity_kind"),
                *(mention.get("entity_kinds") or []),
            ]
            if value
        }
        existing = by_span.get(key)
        if existing is None:
            existing = dict(mention)
            existing["sources"] = sorted(sources)
            existing["extractors"] = sorted(extractors)
            existing["structural_evidences"] = sorted(evidences)
            existing["entity_kinds"] = sorted(entity_kinds)
            by_span[key] = existing
            continue
        existing["sources"] = sorted(set(existing.get("sources") or []) | sources)
        existing["extractors"] = sorted(
            set(existing.get("extractors") or []) | extractors
        )
        existing["structural_evidences"] = sorted(
            set(existing.get("structural_evidences") or []) | evidences
        )
        existing["entity_kinds"] = sorted(
            set(existing.get("entity_kinds") or []) | entity_kinds
        )
    return sorted(
        by_span.values(),
        key=lambda item: (int(item["start_char"]), int(item["end_char"])),
    )


def extract_structural_mentions(
    validated_segments: list[ValidatedSegment], *, language: str
) -> dict[str, Any]:
    stack_values, code_values = _empty_mentions(), _empty_mentions()
    located: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    stack_segments: list[dict[str, Any]] = []
    code_segments: list[dict[str, Any]] = []
    output_segments: list[dict[str, Any]] = []
    for segment, start, end, extraction, validation in validated_segments:
        record = {
            "kind": segment.kind,
            "candidate_kind": validation["candidate_kind"],
            "text": segment.text,
            "start_char": start,
            "end_char": end,
            "start_line": segment.start_line,
            "end_line": segment.end_line,
            "validation": validation,
        }
        output_segments.append(record)
        candidate_kind = str(validation.get("candidate_kind") or segment.kind)
        if candidate_kind == "natural_language":
            # Prose goes to the model because it lacks the grammar evidence required for structural extraction.
            accepted, rejected = [], []
        elif extraction is not None:
            accepted, rejected = _extract_candidate_mentions(
                segment, start, extraction, candidate_kind, language=language
            )
        else:
            continue
        located.extend(accepted)
        discarded.extend(rejected)
        if candidate_kind == "stack_trace":
            _merge_values(stack_values, _mention_values(accepted))
            if segment.kind == "stack_trace":
                stack_segments.append(record)
        elif candidate_kind == "code_snippet":
            _merge_values(code_values, _mention_values(accepted))
            if segment.kind == "code_snippet":
                code_segments.append(record)
    located = _merge_exact_stage2_mentions(located)

    def has_source(mention: dict[str, Any], source: str) -> bool:
        return mention.get("source") == source or source in (
            mention.get("sources") or []
        )

    return {
        "segments": output_segments,
        "machine_code_mentions": located,
        "discarded_mentions": discarded,
        "stack_trace": {
            "segments": stack_segments,
            "code_mentions": stack_values,
            "located_code_mentions": [m for m in located if has_source(m, "stack_trace")],
            "discarded_mentions": [m for m in discarded if m.get("source") == "stack_trace"],
        },
        "code_snippet": {
            "segments": code_segments,
            "code_mentions": code_values,
            "located_code_mentions": [m for m in located if has_source(m, "code_snippet")],
            "discarded_mentions": [m for m in discarded if m.get("source") == "code_snippet"],
        },
    }


def build_report_projection(
    validated_segments: list[ValidatedSegment],
    display_text: str,
) -> tuple[str, list[dict[str, int | str]]]:
    """Build an exact Stage 3 replay and map every offset back to the report.

    Stage 3 audits parser misses; Stage 4 resolves duplicate spans.
    """

    pieces: list[str] = []
    chunks: list[dict[str, int | str]] = []
    cursor = 0
    previous_end = 0

    def append_piece(text: str, display_start: int, display_end: int, kind: str) -> None:
        nonlocal cursor
        if not text:
            return
        piece_start = cursor
        pieces.append(text)
        cursor += len(text)
        chunks.append(
            {
                "projection_start_char": piece_start,
                "projection_end_char": cursor,
                "display_start_char": display_start,
                "display_end_char": display_end,
                "source_kind": kind,
            }
        )

    for segment, start, end, _extraction, _validation in validated_segments:
        if not (0 <= start <= end <= len(display_text)):
            raise ValueError(f"segment bounds outside display_text: {start}:{end}")
        if start < previous_end:
            raise ValueError(f"overlapping or unordered segments at {start}:{end}")
        if segment.text != display_text[start:end]:
            raise ValueError(f"segment text does not replay display_text at {start}:{end}")
        append_piece(
            display_text[previous_end:start],
            previous_end,
            start,
            "unsegmented_gap",
        )
        append_piece(segment.text, start, end, segment.kind)
        previous_end = end
    append_piece(
        display_text[previous_end:],
        previous_end,
        len(display_text),
        "unsegmented_gap",
    )
    projection = "".join(pieces)
    if projection != display_text:
        raise ValueError("report projection is not an exact display_text replay")
    return projection, chunks


def build_stage2_record(record: dict[str, Any], *, language: str) -> dict[str, Any]:
    candidates = [segment_from_record(segment) for segment in record["segments"]]
    validated, validation_stats = validate_candidate_segments(candidates, language=language)
    structural = extract_structural_mentions(validated, language=language)
    projection_text, projection_chunks = build_report_projection(
        validated, str(record["display_text"])
    )
    next_record = dict(record)
    next_record.update(
        {
            "pipeline": PIPELINE_NAME,
            "stage": "stage2",
            "stage_contract": STAGE_CONTRACTS["stage2"],
            "parent_record_sha256": record_sha256(record),
            "language": language,
            "mention_schema": MENTION_SCHEMA,
            "segments": structural["segments"],
            "validation_stats": validation_stats,
            "machine_code_mentions": structural["machine_code_mentions"],
            "discarded_mentions": structural["discarded_mentions"],
            "report_projection": {
                "text": projection_text,
                "chunks": projection_chunks,
            },
            "stack_trace": structural["stack_trace"],
            "code_snippet": structural["code_snippet"],
        }
    )
    return next_record


def run_stage2(args: Any) -> list[dict[str, Any]]:
    started_at = time.perf_counter()
    records = load_jsonl(Path(args.input))
    require_input_stage(records, "stage1", command="stage2")
    language = require_input_language(records, args.language, stage="stage2")
    output_records = process_and_write(
        records,
        output=Path(args.output),
        workers=args.workers,
        process_item=lambda record: build_stage2_record(record, language=language),
        resume=args.resume,
        reuse_record=lambda existing, parent: child_matches_parent(existing, parent, stage="stage2"),
    )
    print(
        json.dumps(
            {
                "stage": "stage2",
                "input": args.input,
                "output": args.output,
                "reports": len(output_records),
                "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            },
            ensure_ascii=False,
        )
    )
    return output_records
