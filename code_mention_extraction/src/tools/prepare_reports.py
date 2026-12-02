from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flatten unified bug-report records for code mention extraction."
    )
    parser.add_argument("--language", required=True, choices=("java", "python"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", type=Path, nargs="+")
    return parser.parse_args()


def report_record(
    raw: dict[str, Any],
    raw_line: bytes,
    source_file: Path,
    line_number: int,
    language: str,
) -> dict[str, Any]:
    """Validate and normalize one input without changing report text.

    ``display_text`` is the experiment's sole coordinate space.  Its
    conditional separator is mirrored by ``shared.contracts.display_text_for_report``
    so every stored character offset can be reproduced from the source fields.
    """

    summary = raw.get("summary")
    description = raw.get("description")
    summary = "" if summary is None else summary
    description = "" if description is None else description
    required = {
        "dataset": raw.get("dataset"),
        "project": raw.get("project"),
        "instance_id": raw.get("instance_id"),
        "source_id": raw.get("source_id"),
        "summary": summary,
        "description": description,
    }
    missing = sorted(key for key, value in required.items() if not isinstance(value, str))
    if missing:
        raise ValueError(f"{source_file}:{line_number}: missing string fields {missing}")
    # Keep this construction identical to shared.contracts.display_text_for_report.
    display_text = (
        f"{summary}\n\n{description}"
        if summary and description
        else summary or description
    )
    return {
        "dataset": raw["dataset"],
        "language": language,
        "project": raw["project"],
        "instance_id": raw["instance_id"],
        "source_id": raw["source_id"],
        "summary": summary,
        "description": description,
        "display_text": display_text,
        "source_file": str(source_file),
        "source_line": line_number,
        "source_record_sha256": hashlib.sha256(raw_line).hexdigest(),
    }


def main() -> None:
    args = parse_args()
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source_file in sorted(args.inputs):
        for line_number, raw_line in enumerate(source_file.read_bytes().splitlines(), start=1):
            if not raw_line.strip():
                continue
            raw = json.loads(raw_line)
            record = report_record(raw, raw_line, source_file, line_number, args.language)
            instance_id = record["instance_id"]
            if instance_id in seen:
                raise ValueError(f"duplicate instance_id {instance_id!r}")
            seen.add(instance_id)
            records.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "reports": len(records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
