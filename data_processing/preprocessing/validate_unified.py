from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "data_processing" / "preprocessing" / "unified"
DATASETS = {"ltr", "ablots", "swe_bench_lite"}
TOP_KEYS = {
    "dataset", "project", "instance_id", "source_id", "summary",
    "description", "repository", "patches",
}
PATCH_KEYS = {
    "base_commit", "fix_commit", "patch", "changed_files",
    "fixed_files", "fixed_methods",
}


def validate_record(record: dict[str, Any], dataset: str, errors: Counter[str]) -> None:
    if set(record) != TOP_KEYS:
        errors["top_level_keys"] += 1
    if record.get("dataset") != dataset or dataset not in DATASETS:
        errors["dataset"] += 1
    if not all(record.get(key) for key in ("project", "instance_id", "source_id", "repository")):
        errors["required_identifier"] += 1
    if not record.get("summary") and not record.get("description"):
        errors["empty_report"] += 1
    patches = record.get("patches")
    if not isinstance(patches, list):
        errors["patches_type"] += 1
        return
    for patch in patches:
        if set(patch) != PATCH_KEYS:
            errors["patch_keys"] += 1
            continue
        if patch.get("base_commit") and patch.get("base_commit") == patch.get("fix_commit"):
            errors["identical_base_fix_commit"] += 1
        if not isinstance(patch.get("patch"), str) or not patch["patch"]:
            errors["empty_patch"] += 1
        changed_files = patch.get("changed_files")
        if not isinstance(changed_files, list) or not changed_files:
            errors["empty_changed_files"] += 1
        elif any(not item.get("old_path") and not item.get("new_path") for item in changed_files):
            errors["changed_file_without_path"] += 1
        fixed_files = patch.get("fixed_files")
        fixed_methods = patch.get("fixed_methods")
        if not isinstance(fixed_files, list) or len(fixed_files) != len(set(fixed_files)):
            errors["fixed_files"] += 1
            fixed_files = []
        if not isinstance(fixed_methods, list):
            errors["fixed_methods"] += 1
            continue
        if any(method.get("file_path") not in fixed_files for method in fixed_methods):
            errors["fixed_method_without_file"] += 1
        if any(method.get("start_line", 0) > method.get("end_line", 0) for method in fixed_methods):
            errors["fixed_method_line_range"] += 1


def validate_dataset(dataset_dir: Path, dataset: str) -> dict[str, Any]:
    errors: Counter[str] = Counter()
    ids: set[str] = set()
    records = 0
    paths = sorted(dataset_dir.glob("*.jsonl"))
    if not paths:
        errors["missing_project_files"] += 1
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    errors["invalid_json"] += 1
                    continue
                records += 1
                instance_id = record.get("instance_id")
                if instance_id in ids:
                    errors["duplicate_instance_id"] += 1
                ids.add(instance_id)
                validate_record(record, dataset, errors)
    return {"dataset": dataset, "records": records, "valid": not errors, "errors": dict(sorted(errors.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description='Validate the minimal cleaned JSONL dataset.')
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    args = parser.parse_args()
    results = [
        validate_dataset(args.root / dataset, dataset)
        if (args.root / dataset).exists()
        else {"dataset": dataset, "records": 0, "valid": False, "errors": {"missing_dataset_dir": 1}}
        for dataset in args.datasets
    ]
    report = {"valid": all(item["valid"] for item in results), "datasets": results}
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
