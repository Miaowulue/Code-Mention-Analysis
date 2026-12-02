from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from shared.contracts import (
    MENTION_SCHEMA,
    STAGE_CONTRACTS,
    record_sha256,
    require_stage_payload,
    require_valid_report_identity,
)
from tools.export_final_code_mentions import export_final_code_mentions


STAGES = ("stage1", "stage2", "stage3", "stage4")
DATASETS = ("ablots", "ltr", "swe_bench_lite")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Merge project shards and export one complete extraction run.')
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def project_directories(run_dir: Path) -> list[Path]:
    dataset_directories = [run_dir / dataset for dataset in DATASETS]
    missing_datasets = [path.name for path in dataset_directories if not path.is_dir()]
    if missing_datasets:
        raise ValueError(f"missing dataset outputs: {', '.join(missing_datasets)}")
    projects = [
        project_dir
        for dataset_dir in dataset_directories
        for project_dir in sorted(dataset_dir.iterdir())
        if project_dir.is_dir()
    ]
    if not projects:
        raise ValueError(f"no project outputs found under {run_dir}")
    for project_dir in projects:
        missing = [
            stage
            for stage in STAGES
            if not (project_dir / f"{stage}.jsonl").is_file()
        ]
        if missing:
            raise ValueError(f"{project_dir} is missing stages: {', '.join(missing)}")
    return projects


def output_path(run_dir: Path, name: str, *, overwrite: bool) -> Path:
    path = run_dir / name
    if path.exists() and not overwrite:
        raise ValueError(f"output already exists: {path}; pass --overwrite to replace it")
    return path


def merge_stage(
    run_dir: Path,
    projects: list[Path],
    stage: str,
    previous: dict[tuple[str, str], tuple[str, str]] | None,
    previous_order: list[tuple[str, str]] | None,
    *,
    overwrite: bool,
) -> tuple[
    dict[str, Any],
    dict[tuple[str, str], tuple[str, str]],
    list[tuple[str, str]],
]:
    destination = output_path(run_dir, f"{stage}.jsonl", overwrite=overwrite)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    digest = hashlib.sha256()
    current: dict[tuple[str, str], tuple[str, str]] = {}
    order: list[tuple[str, str]] = []
    try:
        with temporary.open("x", encoding="utf-8") as output:
            for project_dir in projects:
                source_path = project_dir / f"{stage}.jsonl"
                with source_path.open(encoding="utf-8") as source:
                    for line_number, line in enumerate(source, start=1):
                        if not line.strip():
                            raise ValueError(f"{source_path}:{line_number}: blank JSONL record")
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            raise ValueError(f"{source_path}:{line_number}: object required")
                        require_valid_report_identity(record, label=f"{stage} record")
                        require_stage_payload(record, stage, label=f"{stage} record")
                        if record.get("stage") != stage:
                            raise ValueError(f"{source_path}:{line_number}: wrong stage")
                        if record.get("stage_contract") != STAGE_CONTRACTS[stage]:
                            raise ValueError(f"{source_path}:{line_number}: wrong stage contract")
                        if record.get("mention_schema") != MENTION_SCHEMA:
                            raise ValueError(f"{source_path}:{line_number}: wrong mention schema")
                        key = (str(record["dataset"]), str(record["instance_id"]))
                        if key in current:
                            raise ValueError(f"duplicate report identity: {key!r}")
                        report_hash = str(record["report_text_sha256"])
                        if previous is not None:
                            parent = previous.get(key)
                            if parent is None:
                                raise ValueError(f"{stage} has no parent for {key!r}")
                            if report_hash != parent[0]:
                                raise ValueError(f"{stage} changes report text for {key!r}")
                            if record.get("parent_record_sha256") != parent[1]:
                                raise ValueError(f"{stage} has a stale parent hash for {key!r}")
                        current[key] = (report_hash, record_sha256(record))
                        order.append(key)
                        rendered = line if line.endswith("\n") else f"{line}\n"
                        output.write(rendered)
                        digest.update(rendered.encode("utf-8"))
            if previous_order is not None and order != previous_order:
                raise ValueError(f"{stage} report order differs from the preceding stage")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return {"records": len(order), "sha256": digest.hexdigest()}, current, order


def main() -> None:
    args = parse_args()
    projects = project_directories(args.run_dir)
    outputs: dict[str, dict[str, Any]] = {}
    previous = None
    previous_order = None
    for stage in STAGES:
        summary, previous, previous_order = merge_stage(
            args.run_dir,
            projects,
            stage,
            previous,
            previous_order,
            overwrite=args.overwrite,
        )
        outputs[f"{stage}.jsonl"] = summary

    final_path = output_path(
        args.run_dir, "final_code_mentions.jsonl", overwrite=args.overwrite
    )
    export = export_final_code_mentions(
        args.run_dir / "stage4.jsonl", final_path, overwrite=args.overwrite
    )
    print(
        json.dumps(
            {
                "run_dir": str(args.run_dir),
                "projects": len(projects),
                "reports": export["records"],
                "mentions": export["mentions"],
                "stages": outputs,
                "final": str(final_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
