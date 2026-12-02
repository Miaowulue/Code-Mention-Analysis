from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, TextIO


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from shared.contracts import MENTION_SCHEMA, STAGE_CONTRACTS


SCHEMA_VERSION = "rq1-code-mention"
STAGE4_CONTRACT = STAGE_CONTRACTS["stage4"]

FINAL_RECORD_KEYS = (
    "schema_version",
    "dataset",
    "project",
    "instance_id",
    "source_id",
    "language",
    "report_text_sha256",
    "has_code_mentions",
    "mentions",
)
FINAL_MENTION_KEYS = (
    "mention_id",
    "code_mention",
    "start_char",
    "end_char",
    "text",
)


class FinalMentionExportError(ValueError):
    """Raised when a Stage 4 record cannot be exported without ambiguity."""


def _nonempty_string(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise FinalMentionExportError(f"{label} must be a non-empty string")
    return value


def _integer(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FinalMentionExportError(f"{label} must be an integer")
    return value


def _mention_id(instance_id: str, start: int, end: int) -> str:
    payload = f"{instance_id}:{start}:{end}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _clean_mentions(
    mentions: Any,
    *,
    instance_id: str,
    display_text: str,
    label: str,
) -> list[dict[str, Any]]:
    if not isinstance(mentions, list):
        raise FinalMentionExportError(f"{label}.final_code_mentions must be an array")

    cleaned: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    for index, mention in enumerate(mentions):
        mention_label = f"{label}.final_code_mentions[{index}]"
        if not isinstance(mention, dict):
            raise FinalMentionExportError(f"{mention_label} must be an object")
        if mention.get("mention_type") != "code_mention":
            raise FinalMentionExportError(
                f"{mention_label}.mention_type must equal 'code_mention'"
            )
        start = _integer(mention.get("start_char"), label=f"{mention_label}.start_char")
        end = _integer(mention.get("end_char"), label=f"{mention_label}.end_char")
        if start < 0 or end <= start or end > len(display_text):
            raise FinalMentionExportError(f"{mention_label} has invalid character bounds")
        span = (start, end)
        if span in seen_spans:
            raise FinalMentionExportError(f"{mention_label} duplicates span {span}")
        seen_spans.add(span)

        text = display_text[start:end]
        selected_surfaces = [
            mention[key]
            for key in ("raw_text", "selected_text")
            if isinstance(mention.get(key), str)
        ]
        if not selected_surfaces or text not in selected_surfaces:
            raise FinalMentionExportError(
                f"{mention_label} text does not match its display_text slice"
            )
        cleaned.append(
            {
                "mention_id": _mention_id(instance_id, start, end),
                "code_mention": True,
                "start_char": start,
                "end_char": end,
                "text": text,
            }
        )

    cleaned.sort(key=lambda item: (item["start_char"], item["end_char"], item["text"]))
    previous_end = -1
    for mention in cleaned:
        if mention["start_char"] < previous_end:
            raise FinalMentionExportError(
                f"{label}.final_code_mentions contains overlapping spans"
            )
        previous_end = mention["end_char"]
    return cleaned


def clean_stage4_record(record: Any, *, record_number: int) -> dict[str, Any]:
    """Return one exact-key final record from one complete Stage 4 record."""

    label = f"stage4 record {record_number}"
    if not isinstance(record, dict):
        raise FinalMentionExportError(f"{label} must be an object")
    if record.get("stage") != "stage4":
        raise FinalMentionExportError(f"{label}.stage must equal 'stage4'")
    if record.get("stage_contract") != STAGE4_CONTRACT:
        raise FinalMentionExportError(
            f"{label}.stage_contract must equal {STAGE4_CONTRACT!r}"
        )
    if record.get("mention_schema") != MENTION_SCHEMA:
        raise FinalMentionExportError(
            f"{label}.mention_schema must equal {MENTION_SCHEMA!r}"
        )

    display_text = record.get("display_text")
    if not isinstance(display_text, str):
        raise FinalMentionExportError(f"{label}.display_text must be a string")
    report_hash = _nonempty_string(
        record.get("report_text_sha256"), label=f"{label}.report_text_sha256"
    )
    expected_hash = hashlib.sha256(display_text.encode("utf-8")).hexdigest()
    if report_hash != expected_hash:
        raise FinalMentionExportError(
            f"{label}.report_text_sha256 does not match display_text"
        )
    instance_id = _nonempty_string(
        record.get("instance_id"), label=f"{label}.instance_id"
    )
    language = _nonempty_string(record.get("language"), label=f"{label}.language")
    if language not in {"java", "python"}:
        raise FinalMentionExportError(f"{label}.language must be 'java' or 'python'")
    mentions = _clean_mentions(
        record.get("final_code_mentions"),
        instance_id=instance_id,
        display_text=display_text,
        label=label,
    )
    cleaned = {
        "schema_version": SCHEMA_VERSION,
        "dataset": _nonempty_string(record.get("dataset"), label=f"{label}.dataset"),
        "project": _nonempty_string(record.get("project"), label=f"{label}.project"),
        "instance_id": instance_id,
        "source_id": _nonempty_string(
            record.get("source_id"), label=f"{label}.source_id"
        ),
        "language": language,
        "report_text_sha256": report_hash,
        "has_code_mentions": bool(mentions),
        "mentions": mentions,
    }
    if tuple(cleaned) != FINAL_RECORD_KEYS:
        raise AssertionError("internal final-record field order changed")
    if any(tuple(mention) != FINAL_MENTION_KEYS for mention in mentions):
        raise AssertionError("internal final-mention field order changed")
    return cleaned


def _write_records(source: TextIO, destination: TextIO) -> tuple[int, int]:
    instance_ids: set[str] = set()
    record_count = 0
    mention_count = 0
    for line_number, line in enumerate(source, start=1):
        if not line.strip():
            raise FinalMentionExportError(f"stage4 line {line_number} is blank")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FinalMentionExportError(
                f"stage4 line {line_number} is invalid JSON: {exc}"
            ) from exc
        cleaned = clean_stage4_record(record, record_number=line_number)
        instance_id = cleaned["instance_id"]
        if instance_id in instance_ids:
            raise FinalMentionExportError(f"duplicate instance_id {instance_id!r}")
        instance_ids.add(instance_id)
        destination.write(
            json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        record_count += 1
        mention_count += len(cleaned["mentions"])
    return record_count, mention_count


def export_final_code_mentions(
    input_path: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream a Stage 4 JSONL file to an atomically replaced fixed-schema file."""

    if output_path.exists() and not overwrite:
        raise FinalMentionExportError(
            f"output already exists: {output_path}; pass --overwrite to replace it"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        with input_path.open("r", encoding="utf-8") as source, temporary_path.open(
            "x", encoding="utf-8"
        ) as destination:
            records, mentions = _write_records(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_path, output_path)
    except Exception:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return {
        "schema_version": SCHEMA_VERSION,
        "input": str(input_path),
        "output": str(output_path),
        "records": records,
        "mentions": mentions,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Stage 4 records to the fixed final prediction schema."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Stage 4 JSONL input."
    )
    parser.add_argument("--output", type=Path, required=True, help="Final JSONL output.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace an existing output file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = export_final_code_mentions(
            args.input, args.output, overwrite=args.overwrite
        )
    except (FinalMentionExportError, OSError) as exc:
        print(f"final export failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
