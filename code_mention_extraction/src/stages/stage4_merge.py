from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shared.parsers import (
    extract_code_mentions,
    get_invalid_code_mention_text_reason,
)
from shared.contracts import (
    MENTION_SCHEMA,
    PIPELINE_NAME,
    STAGE_CONTRACTS,
    child_matches_parent,
    record_sha256,
    require_input_stage,
)
from shared.io import load_jsonl, process_and_write
from shared.mention_contract import canonicalize_locator_mention


_LOCATOR_ENTITY_KINDS = frozenset(
    {"file", "path", "package", "module", "configuration_key"}
)


def _span(mention: dict[str, Any]) -> tuple[int, int]:
    return int(mention.get("start_char", -1)), int(mention.get("end_char", -1))


def _identifier_character(character: str) -> bool:
    """Return whether a character can occur inside a Java/Python identifier.

    Stage 4 must not retain a parser or model span that starts or ends in the
    middle of an identifier.  Both languages treat letters, digits and
    underscores as identifier constituents; Java additionally permits ``$``.
    This conservative shared subset is a boundary check, not a vocabulary of
    software names.  See JLS 3.8 and the Python lexical analysis reference:
    https://docs.oracle.com/javase/specs/jls/se25/html/jls-3.html#jls-3.8
    https://docs.python.org/3/reference/lexical_analysis.html#identifiers
    """

    return character == "$" or character == "_" or character.isalnum()


def _cuts_identifier_token(text: str, start: int, end: int) -> bool:
    """Return whether span boundaries select a strict substring of one token."""

    if not (0 <= start < end <= len(text)):
        return False
    starts_inside = (
        start > 0
        and _identifier_character(text[start - 1])
        and _identifier_character(text[start])
    )
    ends_inside = (
        end < len(text)
        and _identifier_character(text[end - 1])
        and _identifier_character(text[end])
    )
    return starts_inside or ends_inside


def _has_grammar_delimited_identifier_boundary(mention: dict[str, Any]) -> bool:
    """Return whether a language grammar proves the selected token boundary.

    A JVM object descriptor uses ``L`` as a terminal before its internal class
    name (JVMS 4.3.2).  Consequently the package in ``Ljava/lang/String;``
    begins after ``L`` even though both adjacent characters are valid Java
    identifier characters.  Stage 2 publishes this evidence only after a full
    descriptor production matches, so Stage 4 must not reinterpret ``L`` as
    part of the package identifier with its language-independent boundary
    heuristic.
    """

    return (
        mention.get("structural_evidence") == "jvms_object_descriptor"
        and mention.get("extractor") == "jvms_object_descriptor"
        and mention.get("entity_kind") in {"package", "class"}
    )


def _llm_mentions(
    record: dict[str, Any],
    *,
    locator_protected_spans: frozenset[tuple[int, int]] = frozenset(),
) -> list[dict[str, Any]]:
    located = record["report_projection"]["llm"]["located_code_mentions"]
    display_text = str(record.get("display_text") or "")
    mentions: list[dict[str, Any]] = []
    for mention in located:
        item = dict(mention)
        item.pop("type", None)
        item.update(
            {
                "mention_type": "code_mention",
                "source": "report_projection_llm",
                "extractor": "llm",
            }
        )
        mentions.append(
            item
            if _span(item) in locator_protected_spans
            else canonicalize_locator_mention(item, display_text)
        )
    return mentions


def _physical_line_bounds(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Return the one physical line containing a valid mention span."""

    if not (0 <= start < end <= len(text)) or "\n" in text[start:end] or "\r" in text[start:end]:
        return None
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    if line_end > line_start and text[line_end - 1] == "\r":
        line_end -= 1
    return line_start, line_end


def _parser_backed_submentions(
    display_text: str,
    mention: dict[str, Any],
    *,
    language: str,
) -> list[dict[str, Any]] | None:
    """Atomize an LLM span only when its whole line has a complete parse.

    This is the sole compound-span canonicalizer.  It contains no list of
    qualified-reference shapes: the same Java/Python parser used by Stage 2
    supplies all replacement spans, and every replacement must lie inside the
    selected occurrence.
    """

    # Locators and stable keys are maximal reusable names under the mention
    # contract.  A complete-line program parser may legitimately read
    # ``test.py`` as attribute syntax, but that does not supersede independent
    # lexical evidence that the selected surface is a filename.
    if mention.get("entity_kind") in _LOCATOR_ENTITY_KINDS:
        return None

    start, end = _span(mention)
    bounds = _physical_line_bounds(display_text, start, end)
    if bounds is None:
        return None
    line_start, line_end = bounds
    extraction = extract_code_mentions(display_text[line_start:line_end], language)
    if extraction.get("has_error") or extraction.get("parse_error"):
        return None

    replacements: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for parsed in extraction.get("located_code_mentions") or []:
        parsed_start = line_start + int(parsed.get("start_char", -1))
        parsed_end = line_start + int(parsed.get("end_char", -1))
        if not (start <= parsed_start < parsed_end <= end):
            continue
        entity_kind = str(parsed.get("mention_type") or "identifier")
        key = (parsed_start, parsed_end, entity_kind)
        if key in seen:
            continue
        seen.add(key)
        surface = display_text[parsed_start:parsed_end]
        replacements.append(
            {
                **mention,
                "start_char": parsed_start,
                "end_char": parsed_end,
                "raw_text": surface,
                "selected_text": surface,
                "normalized_text": str(parsed.get("normalized_text") or surface),
                "entity_kind": entity_kind,
                "extractor": str(extraction.get("parser") or "language_parser"),
                "structural_evidence": "complete_line_language_parse",
            }
        )
    replacements.sort(key=lambda item: (*_span(item), str(item.get("entity_kind") or "")))
    if len(replacements) == 1 and _span(replacements[0]) == (start, end):
        return None
    return replacements or None


def _merge_exact_spans(mentions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # One occurrence may come from both parser and LLM; merge provenance, not counts.
    by_span: dict[tuple[int, int], dict[str, Any]] = {}
    for mention in mentions:
        key = _span(mention)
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
        if key not in by_span:
            by_span[key] = {
                **mention,
                "sources": sorted(sources),
                "extractors": sorted(extractors),
            }
            continue
        existing = by_span[key]
        existing["sources"] = sorted(set(existing.get("sources") or []) | sources)
        existing["extractors"] = sorted(set(existing.get("extractors") or []) | extractors)
        if not existing.get("entity_kind") and mention.get("entity_kind"):
            existing["entity_kind"] = mention["entity_kind"]
    return list(by_span.values())


def _resolve_overlaps(
    mentions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prefer parser-backed atoms; for LLM-only overlaps prefer the shorter atom."""

    # Keep locators/keys maximal while preferring smaller atoms for program entities.
    def priority(mention: dict[str, Any]) -> tuple[int, int, int]:
        start, end = _span(mention)
        structural_rank = 1 if set(mention.get("sources") or []) == {"report_projection_llm"} else 0
        length = end - start
        atomic_length = (
            -length
            if mention.get("entity_kind")
            in {"path", "file", "package", "module", "configuration_key"}
            else length
        )
        return structural_rank, atomic_length, start

    accepted: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    for mention in sorted(mentions, key=priority):
        start, end = _span(mention)
        conflict = next(
            (
                item
                for item in accepted
                if start < _span(item)[1] and _span(item)[0] < end
            ),
            None,
        )
        if conflict is None:
            accepted.append(mention)
        else:
            discarded.append(
                {
                    **mention,
                    "discard_reason": "overlap_with_higher_priority_atomic_span",
                    "conflicts_with": {
                        "start_char": conflict.get("start_char"),
                        "end_char": conflict.get("end_char"),
                        "text": conflict.get("raw_text") or conflict.get("selected_text"),
                    },
                }
            )
    accepted.sort(key=lambda item: (*_span(item), str(item.get("raw_text") or "")))
    return accepted, discarded


def build_stage4_record(record: dict[str, Any]) -> dict[str, Any]:
    language = str(record.get("language") or "java")
    display_text = str(record.get("display_text") or "")
    candidates: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    # A Python line-continuation backslash can resemble a path separator. Preserve spans
    # confirmed by both parsers so merging an LLM candidate cannot expand the path again.
    # https://docs.python.org/3/reference/lexical_analysis.html#explicit-line-joining
    python_line_join_identifier_spans = frozenset(
        _span(mention)
        for mention in record["machine_code_mentions"]
        if mention.get("structural_evidence")
        == "python_tree_sitter_explicit_line_join_identifier"
    )
    structural = [
        canonicalize_locator_mention(mention, display_text)
        for mention in record["machine_code_mentions"]
    ]
    canonicalized_llm: list[dict[str, Any]] = []
    for mention in _llm_mentions(
        record,
        locator_protected_spans=python_line_join_identifier_spans,
    ):
        replacements = _parser_backed_submentions(
            display_text,
            mention,
            language=language,
        )
        if replacements is None:
            canonicalized_llm.append(mention)
            continue
        discarded.append(
            {
                **mention,
                "discard_reason": "canonicalized_by_complete_line_parse",
                "canonicalization_evidence": replacements[0].get(
                    "structural_evidence"
                ),
                "replacement_spans": [
                    {
                        "start_char": replacement["start_char"],
                        "end_char": replacement["end_char"],
                        "text": replacement["raw_text"],
                    }
                    for replacement in replacements
                ],
            }
        )
        canonicalized_llm.extend(replacements)
    for mention in [*structural, *canonicalized_llm]:
        item = dict(mention)
        item.pop("type", None)
        item["mention_type"] = "code_mention"
        start, end = _span(item)
        surface = str(item.get("raw_text") or item.get("selected_text") or "")
        if start < 0 or end <= start:
            discarded.append({**item, "discard_reason": "invalid_offset_range"})
            continue
        if _cuts_identifier_token(
            display_text, start, end
        ) and not _has_grammar_delimited_identifier_boundary(item):
            # A proper substring of an identifier is not an occurrence of a
            # code entity.  Filtering it before overlap resolution also
            # prevents a malformed short span from suppressing its complete
            # parser-backed counterpart.
            discarded.append({**item, "discard_reason": "cuts_identifier_token"})
            continue
        reason = get_invalid_code_mention_text_reason(surface, language=language)
        if reason:
            discarded.append({**item, "discard_reason": reason})
        else:
            candidates.append(item)
    mentions, overlaps = _resolve_overlaps(_merge_exact_spans(candidates))
    next_record = dict(record)
    next_record.update(
        {
            "pipeline": PIPELINE_NAME,
            "stage": "stage4",
            "stage_contract": STAGE_CONTRACTS["stage4"],
            "parent_record_sha256": record_sha256(record),
            "mention_schema": MENTION_SCHEMA,
            "final_code_mentions": mentions,
            "discarded_semantic_mentions": sorted(
                discarded, key=lambda item: (*_span(item), str(item.get("raw_text") or ""))
            ),
            "discarded_overlap_mentions": overlaps,
        }
    )
    return next_record


def run_stage4(args: Any) -> list[dict[str, Any]]:
    """Execute Stage 4 over a complete Stage 3 JSONL file."""

    records = load_jsonl(Path(args.input))
    require_input_stage(records, "stage3", command="stage4")
    incomplete = [
        str(record["instance_id"])
        for record in records
        if record["report_projection"]["llm"].get("ok") is not True
    ]
    if incomplete:
        raise SystemExit(f"merge requires complete Stage 3; first: {incomplete[:5]}")
    output_records = process_and_write(
        records,
        output=Path(args.output),
        workers=args.workers,
        process_item=build_stage4_record,
        resume=args.resume,
        reuse_record=lambda child, parent: child_matches_parent(child, parent, stage="stage4"),
    )
    print(
        json.dumps(
            {
                "stage": "stage4",
                "output": args.output,
                "reports": len(output_records),
                "mentions": sum(len(record.get("final_code_mentions") or []) for record in output_records),
            },
            ensure_ascii=False,
        )
    )
    return output_records
