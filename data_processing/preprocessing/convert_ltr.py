from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


PROJECT_FILES = (
    "AspectJ.xml",
    "Birt.xml",
    "Eclipse_Platform_UI.xml",
    "JDT.xml",
    "SWT.xml",
    "Tomcat.xml",
)

INVALID_XML_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SUMMARY_BUG_PREFIX_RE = re.compile(
    r"^\s*bug\s*#?\s*(?P<bug_id>\d+)\s*(?:[-:]+|\s+)?\s*",
    re.IGNORECASE,
)


def clean_xml_text(raw_xml: str) -> str:
    return INVALID_XML_CHAR_RE.sub("", raw_xml)


def clean_summary(summary: str, bug_id: str) -> str:
    cleaned = summary.strip()
    while True:
        match = SUMMARY_BUG_PREFIX_RE.match(cleaned)
        if not match:
            return cleaned
        if bug_id and match.group("bug_id") != bug_id:
            return cleaned
        cleaned = cleaned[match.end() :].strip()


def iter_ltr_rows(xml_path: Path) -> list[dict[str, str]]:
    raw_xml = xml_path.read_text(encoding="utf-8", errors="replace")
    root = ElementTree.fromstring(clean_xml_text(raw_xml))
    database = root.find("database")
    if database is None:
        return []

    rows: list[dict[str, str]] = []
    for table in database.findall("table"):
        row: dict[str, str] = {}
        for column in table.findall("column"):
            name = column.attrib.get("name", "")
            row[name] = column.text or ""
        if row:
            rows.append(row)
    return rows


def normalize_ltr_record(project: str, row: dict[str, str]) -> dict[str, Any]:
    bug_id = str(row.get("bug_id", "")).strip()
    return {
        "project": project,
        "bug_id": bug_id,
        "summary": clean_summary(str(row.get("summary", "")), bug_id),
        "description": str(row.get("description", "")).strip(),
        "fix_commit": str(row.get("commit", "")).strip() or None,
        "fix_commit_timestamp": str(row.get("commit_timestamp", "")).strip() or None,
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def process_ltr(dataset_dir: Path, output_dir: Path) -> list[dict[str, Any]]:
    all_records: list[dict[str, Any]] = []
    for project_file in PROJECT_FILES:
        xml_path = dataset_dir / project_file
        project = xml_path.stem
        project_records = [
            normalize_ltr_record(project, row)
            for row in iter_ltr_rows(xml_path)
        ]
        all_records.extend(project_records)

    all_records.sort(
        key=lambda record: (
            str(record["project"]),
            int(record["bug_id"] or 0),
        )
    )
    write_jsonl(output_dir / "reports.jsonl", all_records)
    return all_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize LTR bug reports into processed JSONL files.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data_processing/LTR-dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("data_processing/preprocessing/intermediate/ltr"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = process_ltr(args.dataset_dir, args.output_dir)
    print(f"Wrote {len(records)} records to {args.output_dir / 'reports.jsonl'}")


if __name__ == "__main__":
    main()
