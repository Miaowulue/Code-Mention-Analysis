from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


DATASETS = (
    ("ltr", "java", 305),
    ("ablots", "java", 75),
    ("swe_bench_lite", "python", 169),
)


def load_projects(dataset_dir: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    projects: list[tuple[str, list[dict[str, Any]]]] = []
    for path in sorted(dataset_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        if not records:
            continue
        records.sort(key=lambda record: record["instance_id"])
        projects.append((str(records[0]["project"]), records))
    return sorted(projects)


def allocate(projects: list[tuple[str, list[Any]]], sample_size: int) -> list[int]:
    """Allocate proportional project quotas with Hamilton's method."""

    total = sum(len(records) for _, records in projects)
    quotas = [sample_size * len(records) / total for _, records in projects]
    allocation = [int(quota) for quota in quotas]
    remaining = sample_size - sum(allocation)
    order = sorted(
        range(len(projects)),
        key=lambda index: (-(quotas[index] - allocation[index]), projects[index][0]),
    )
    for index in order[:remaining]:
        allocation[index] += 1
    return allocation


def stratum_seed(seed: int, dataset: str, project: str) -> int:
    material = f"{seed}:{dataset}:{project}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def report_record(record: dict[str, Any], language: str) -> dict[str, Any]:
    summary = str(record.get("summary") or "")
    description = str(record.get("description") or "")
    display_text = (
        f"{summary}\n\n{description}" if summary and description else summary or description
    )
    return {
        "sample_order": 0,
        "dataset": record["dataset"],
        "language": language,
        "project": record["project"],
        "instance_id": record["instance_id"],
        "source_id": str(record["source_id"]),
        "summary": summary,
        "description": description,
        "display_text": display_text,
    }


def build_sample(input_root: Path, seed: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for dataset, language, sample_size in DATASETS:
        projects = load_projects(input_root / dataset)
        allocation = allocate(projects, sample_size)
        for (project, records), size in zip(projects, allocation):
            rng = random.Random(stratum_seed(seed, dataset, project))
            chosen = sorted(
                rng.sample(records, size), key=lambda record: record["instance_id"]
            )
            selected.extend(report_record(record, language) for record in chosen)

    selected.sort(
        key=lambda record: (
            record["dataset"],
            record["project"],
            record["instance_id"],
        )
    )
    for index, record in enumerate(selected, start=1):
        record["sample_order"] = index
    return selected


def main() -> None:
    samples_dir = Path(__file__).resolve().parent
    project_root = samples_dir.parents[1]
    parser = argparse.ArgumentParser(description='Rebuild the fixed 549-report RQ1 validation sample.')
    parser.add_argument(
        "--input-root",
        type=Path,
        default=project_root / "data_processing" / "preprocessing" / "unified",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=samples_dir / "sample_549_seed42.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = build_sample(args.input_root, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "reports": len(records)}))


if __name__ == "__main__":
    main()
