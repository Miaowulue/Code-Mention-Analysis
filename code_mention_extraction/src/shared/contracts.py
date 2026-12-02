from __future__ import annotations

import hashlib
import json
from typing import Any

from shared.parsers import canonicalize_language


PIPELINE_NAME = "rq1_code_mentions"
MENTION_SCHEMA = "semantic_code_mention"
STAGE_CONTRACTS = {
    "stage1": "structure_segmentation",
    "stage2": "general_grammar_validation_and_projection",
    "stage3": "exact_replay_report_projection",
    "stage4": "parser_backed_canonical_merge",
}

STRUCTURAL_LABELS = frozenset({"natural_language", "stack_trace", "code_snippet"})


def display_text_for_report(report: dict[str, str]) -> str:
    """Return the single character-offset space used by every stage."""

    summary = report.get("summary", "")
    description = report.get("description", "")
    if summary and description:
        return f"{summary}\n\n{description}"
    return summary or description


def require_valid_report_identity(record: dict[str, Any], *, label: str) -> None:
    for field in ("dataset", "project", "instance_id", "source_id", "language"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise ValueError(f"{label} has no {field}")
    canonicalize_language(record["language"])
    text = record.get("display_text")
    if not isinstance(text, str):
        raise ValueError(f"{label} has no display text")
    if record.get("report_text_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest():
        raise ValueError(f"{label} has inconsistent display text")


def record_sha256(record: dict[str, Any]) -> str:
    payload = json.dumps(
        record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_stage_payload(record: dict[str, Any], stage: str, *, label: str) -> None:
    if stage == "stage1" and not isinstance(record.get("segments"), list):
        raise ValueError(f"{label} has no segments")
    if stage in {"stage2", "stage3"}:
        if not isinstance(record.get("machine_code_mentions"), list):
            raise ValueError(f"{label} has no machine_code_mentions")
        projection = record.get("report_projection")
        if not isinstance(projection, dict):
            raise ValueError(f"{label} has no report_projection")
        if not isinstance(projection.get("text"), str) or not isinstance(
            projection.get("chunks"), list
        ):
            raise ValueError(f"{label} has an invalid report_projection")
    if stage == "stage3":
        llm = record["report_projection"].get("llm")
        if not isinstance(llm, dict) or not isinstance(
            llm.get("located_code_mentions"), list
        ):
            raise ValueError(f"{label} has an invalid Stage 3 response")


def require_input_stage(records: list[dict[str, Any]], expected: str, *, command: str) -> str:
    for record in records:
        require_valid_report_identity(record, label=f"{command} input")
        require_stage_payload(record, expected, label=f"{command} input")
    observed = sorted({str(record.get("stage") or "<missing>") for record in records})
    if observed != [expected]:
        raise SystemExit(
            f"{command} requires input stage={expected}; observed: "
            f"{', '.join(observed) or '<empty>'}"
        )
    invalid_contract = [
        str(record.get("instance_id") or "<unknown>")
        for record in records
        if record.get("mention_schema") != MENTION_SCHEMA
        or record.get("stage_contract") != STAGE_CONTRACTS[expected]
    ]
    if invalid_contract:
        raise SystemExit(
            f"{command} rejects incompatible {expected} input; first: {invalid_contract[:5]}"
        )
    return expected


def child_matches_parent(child: dict[str, Any], parent: dict[str, Any], *, stage: str) -> bool:
    return (
        child.get("stage") == stage
        and child.get("mention_schema") == MENTION_SCHEMA
        and child.get("stage_contract") == STAGE_CONTRACTS[stage]
        and child.get("instance_id") == parent.get("instance_id")
        and child.get("report_text_sha256") == parent.get("report_text_sha256")
        and child.get("parent_record_sha256") == record_sha256(parent)
    )


def require_input_language(records: list[dict[str, Any]], language: str, *, stage: str) -> str:
    requested = canonicalize_language(language)
    missing = [
        str(record.get("instance_id") or "<unknown>")
        for record in records
        if not isinstance(record.get("language"), str) or not str(record.get("language")).strip()
    ]
    if missing:
        raise SystemExit(f"{stage} input is missing language; first: {missing[:5]}")
    observed = {canonicalize_language(str(record["language"])) for record in records}
    mismatched = sorted(item for item in observed if item != requested)
    if mismatched:
        raise SystemExit(
            f"{stage} --language={requested} does not match input language(s): "
            f"{', '.join(mismatched)}"
        )
    return requested
