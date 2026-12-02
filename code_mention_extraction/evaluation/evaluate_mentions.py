from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


class EvaluationError(ValueError):
    """Raised when an input cannot be evaluated unambiguously."""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise EvaluationError(f"{path} contains a blank line at {line_number}")
            record = json.loads(line)
            if not isinstance(record, dict):
                raise EvaluationError(f"{path} line {line_number} is not an object")
            records.append(record)
    return records


def index_records(records: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for line_number, record in enumerate(records, start=1):
        instance_id = record.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise EvaluationError(f"{label} line {line_number} has no instance_id")
        if instance_id in indexed:
            raise EvaluationError(f"{label} contains duplicate instance_id {instance_id!r}")
        indexed[instance_id] = record
    return indexed


def load_predictions(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        return load_jsonl(path)
    files = sorted(path.glob("*/*/final_code_mentions.jsonl"))
    if not files:
        raise EvaluationError(f"no final_code_mentions.jsonl files found under {path}")
    return [record for file in files for record in load_jsonl(file)]


def mention_spans(
    record: dict[str, Any],
    report_text: str,
    *,
    label: str,
) -> set[tuple[int, int]]:
    mentions = record.get("mentions")
    if not isinstance(mentions, list):
        raise EvaluationError(f"{label}.mentions must be an array")

    spans: set[tuple[int, int]] = set()
    for index, mention in enumerate(mentions):
        mention_label = f"{label}.mentions[{index}]"
        if not isinstance(mention, dict):
            raise EvaluationError(f"{mention_label} must be an object")
        start = mention.get("start_char")
        end = mention.get("end_char")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(report_text)
        ):
            raise EvaluationError(f"{mention_label} has invalid character bounds")
        span = (start, end)
        if span in spans:
            raise EvaluationError(f"{mention_label} duplicates span {span}")
        selected_text = mention.get("text")
        if isinstance(selected_text, str) and report_text[start:end] != selected_text:
            raise EvaluationError(f"{mention_label}.text does not match the report")
        spans.add(span)
    return spans


def evaluate(
    reports_path: Path,
    gold_path: Path,
    predictions_path: Path,
) -> dict[str, Any]:
    reports = index_records(load_jsonl(reports_path), "reports")
    gold = index_records(load_jsonl(gold_path), "gold")
    predictions = index_records(load_predictions(predictions_path), "predictions")

    report_ids = set(reports)
    if set(gold) != report_ids:
        raise EvaluationError("gold instance IDs do not match the reports")
    if set(predictions) != report_ids:
        missing = sorted(report_ids - set(predictions))
        extra = sorted(set(predictions) - report_ids)
        raise EvaluationError(
            f"prediction instance IDs do not match the reports; missing={missing}, extra={extra}"
        )

    gold_spans: set[tuple[str, int, int]] = set()
    predicted_spans: set[tuple[str, int, int]] = set()
    for instance_id, report in reports.items():
        report_text = report.get("display_text")
        if not isinstance(report_text, str):
            raise EvaluationError(f"report {instance_id!r} has no display_text")
        report_hash = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
        for label, record in (("gold", gold[instance_id]), ("prediction", predictions[instance_id])):
            if record.get("report_text_sha256") != report_hash:
                raise EvaluationError(
                    f"{label} record {instance_id!r} does not match the report text"
                )
        gold_spans.update(
            (instance_id, start, end)
            for start, end in mention_spans(
                gold[instance_id], report_text, label=f"gold {instance_id!r}"
            )
        )
        predicted_spans.update(
            (instance_id, start, end)
            for start, end in mention_spans(
                predictions[instance_id],
                report_text,
                label=f"prediction {instance_id!r}",
            )
        )

    true_positives = len(gold_spans & predicted_spans)
    false_positives = len(predicted_spans - gold_spans)
    false_negatives = len(gold_spans - predicted_spans)
    precision = true_positives / (true_positives + false_positives) if predicted_spans else 0.0
    recall = true_positives / (true_positives + false_negatives) if gold_spans else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "match": "instance_id+start_char+end_char",
        "instances": len(reports),
        "gold_mentions": len(gold_spans),
        "predicted_mentions": len(predicted_spans),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate RQ1 predictions using exact instance-local character spans.')
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="A final_code_mentions.jsonl file or a run directory.",
    )
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        metrics = evaluate(args.reports, args.gold, args.predictions)
    except (EvaluationError, json.JSONDecodeError, OSError) as error:
        print(f"evaluation failed: {error}", file=sys.stderr)
        return 1
    output = json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
