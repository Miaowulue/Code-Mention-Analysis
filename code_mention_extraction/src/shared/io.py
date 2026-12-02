from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from shared.parsers import (
    Segment,
    canonicalize_language,
    line_start_offsets,
)
from shared.contracts import display_text_for_report


def add_common_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--report-input",
        type=Path,
        nargs="+",
        required=True,
        help="Prepared report JSONL input.",
    )
    parser.add_argument("--language", choices=("java", "python"), default="java")
    parser.add_argument("--workers", type=int, default=1)


def collect_reports(args: argparse.Namespace) -> list[dict[str, str]]:
    reports = [record for path in args.report_input for record in load_jsonl(Path(path))]
    for index, report in enumerate(reports):
        identity_fields = ("dataset", "project", "instance_id", "source_id", "language")
        invalid = [
            field
            for field in identity_fields
            if not isinstance(report.get(field), str) or not report[field]
        ]
        invalid += [
            field
            for field in ("summary", "description", "display_text")
            if not isinstance(report.get(field), str)
        ]
        if invalid:
            raise ValueError(f"report input record {index} has invalid fields: {invalid}")
        if report["display_text"] != display_text_for_report(report):
            raise ValueError(f"report input record {index} has a stale display_text")
        if canonicalize_language(str(report["language"])) != canonicalize_language(args.language):
            raise ValueError(f"report input record {index} language disagrees with --language")
        source_sha = report.get("source_record_sha256")
        if source_sha is not None and (
            not isinstance(source_sha, str)
            or len(source_sha) != 64
            or any(character not in "0123456789abcdef" for character in source_sha)
        ):
            raise ValueError(f"report input record {index} has an invalid source_record_sha256")
    return reports


def base_record(report: dict[str, Any], *, pipeline: str, language: str) -> dict[str, Any]:
    display_text = display_text_for_report(report)
    record = {
        "dataset": report["dataset"],
        "project": report["project"],
        "instance_id": report["instance_id"],
        "source_id": report["source_id"],
        "summary": report["summary"],
        "description": report["description"],
        "display_text": display_text,
        "report_text_sha256": hashlib.sha256(display_text.encode("utf-8")).hexdigest(),
        "pipeline": pipeline,
        "language": canonicalize_language(language),
        "line_start_offsets": line_start_offsets(display_text),
    }
    if report.get("source_record_sha256"):
        record["input_source_record_sha256"] = report["source_record_sha256"]
    if type(report.get("sample_order")) is int:
        record["sample_order"] = report["sample_order"]
    return record


def segment_to_record(segment: Segment, start: int, end: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    record = {
        "kind": segment.kind,
        "text": segment.text,
        "start_char": start,
        "end_char": end,
        "start_line": segment.start_line,
        "end_line": segment.end_line,
    }
    if extra:
        record.update(extra)
    return record


def segment_from_record(record: dict[str, Any]) -> tuple[Segment, int, int]:
    return (
        Segment(
            str(record["kind"]),
            str(record["text"]),
            int(record["start_line"]),
            int(record["end_line"]),
        ),
        int(record["start_char"]),
        int(record["end_char"]),
    )


def _json_object_without_duplicate_fields(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON field: {key!r}")
        value[key] = item
    return value


def _reject_nonstandard_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant: {value}")


def _load_jsonl_records(path: Path, *, label: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(
                    f"{label} JSONL contains a blank record at line {line_number}"
                )
            try:
                # RFC 8259 requires standard JSON values and says object names SHOULD be unique;
                # rejecting duplicates makes every experiment record unambiguous.
                # https://www.rfc-editor.org/rfc/rfc8259#section-4
                record = json.loads(
                    line,
                    object_pairs_hook=_json_object_without_duplicate_fields,
                    parse_constant=_reject_nonstandard_json_constant,
                )
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{label} JSONL contains malformed JSON at line {line_number}: "
                    f"{exc.msg}"
                ) from exc
            except ValueError as exc:
                raise ValueError(
                    f"{label} JSONL contains invalid JSON at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"{label} JSONL record at line {line_number} is not an object"
                )
            key = record_key(record)
            if key in seen:
                raise ValueError(
                    f"{label} JSONL contains duplicate identity {key!r} "
                    f"at line {line_number}"
                )
            seen.add(key)
            records.append(record)
    return records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return _load_jsonl_records(path, label="input")


def process_and_write(
    items: list[Any],
    *,
    output: Path,
    workers: int,
    process_item: Callable[[Any], dict[str, Any]],
    resume: bool = False,
    reuse_record: Callable[[dict[str, Any], Any], bool] | None = None,
) -> list[dict[str, Any]]:
    output.parent.mkdir(parents=True, exist_ok=True)
    item_keys = {record_key(item) for item in items}
    if len(item_keys) != len(items):
        raise ValueError("input contains duplicate experiment record identities")
    item_by_key = {record_key(item): item for item in items}
    existing_records = [
        record
        for record in (load_resume_records(output) if resume else [])
        if record_key(record) in item_keys
        and (reuse_record is None or reuse_record(record, item_by_key[record_key(record)]))
    ]
    existing_keys = {record_key(record) for record in existing_records}
    pending_items = [item for item in items if record_key(item) not in existing_keys]
    records: list[dict[str, Any]] = list(existing_records)
    total = len(items)
    if resume and output.exists():
        rewrite_jsonl(output, existing_records)
    mode = "a" if resume else "w"

    with output.open(mode, encoding="utf-8") as handle:
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(process_item, item): item for item in pending_items
                }
                for offset, future in enumerate(as_completed(futures), start=1):
                    record = future.result()
                    write_record(handle, record)
                    records.append(record)
                    completed = len(existing_keys) + offset
                    print_progress(record, completed, total)
        else:
            for offset, item in enumerate(pending_items, start=1):
                record = process_item(item)
                write_record(handle, record)
                records.append(record)
                completed = len(existing_keys) + offset
                print_progress(record, completed, total)
    records_by_key = {record_key(record): record for record in records}
    missing_keys = item_keys - set(records_by_key)
    if missing_keys:
        raise ValueError(
            f"processing did not produce records for identities: {sorted(missing_keys)[:5]}"
        )
    ordered_records = [
        records_by_key[record_key(item)]
        for item in items
        if record_key(item) in records_by_key
    ]
    rewrite_jsonl(output, ordered_records)
    return ordered_records


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    dataset = str(record.get("dataset") or "")
    instance_id = str(record.get("instance_id") or "")
    return dataset, instance_id


def load_resume_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return _load_jsonl_records(path, label="resume")


def rewrite_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            write_record(handle, record)
    tmp_path.replace(path)


def write_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def print_progress(record: dict[str, Any], completed: int, total: int) -> None:
    print(f"[{completed}/{total}] {record['instance_id']}", file=sys.stderr, flush=True)
