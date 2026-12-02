from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator

from fixed_targets import attach_fixed_targets


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = Path(os.environ.get("CMA_ARTIFACT_ROOT", str(ROOT)))
PROCESSED = ARTIFACT_ROOT / "data_processing" / "preprocessing"
DEFAULT_OUTPUT = PROCESSED / "unified"
RECORD_WORKERS = 8
DESCRIPTION_HEADING_RE = re.compile(r"^\s*#{0,6}\s*description\s*:?\s*$", re.IGNORECASE)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc


def text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def exact_text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value)
    return value if value.strip() else None


def normalize_swe_description(value: str | None) -> tuple[str | None, bool]:
    if not value:
        return value, False
    lines = value.splitlines()
    if not lines or not DESCRIPTION_HEADING_RE.fullmatch(lines[0]):
        return value, False
    normalized = "\n".join(lines[1:]).strip() or None
    return normalized, True


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def resolve_commit_and_parent(
    repo: Path,
    revision: str | None,
    expected_timestamp: Any = None,
) -> tuple[str | None, str | None]:
    if not revision or not (repo / ".git").exists():
        return None, None
    result = git(repo, "rev-parse", f"{revision}^{{commit}}", f"{revision}^1^{{commit}}")
    values = result.stdout.splitlines()
    if result.returncode == 0 and len(values) == 2:
        return values[0], values[1]
    if not re.fullmatch(r"[0-9a-fA-F]{4,39}", revision):
        return None, None
    candidates_result = git(repo, "rev-parse", f"--disambiguate={revision}")
    candidates: list[tuple[str, int, str]] = []
    for candidate in candidates_result.stdout.splitlines():
        metadata = git(repo, "show", "-s", "--format=%H%x09%ct%x09%P", candidate)
        parts = metadata.stdout.strip().split("\t")
        if metadata.returncode == 0 and len(parts) == 3 and parts[2].split():
            candidates.append((parts[0], int(parts[1]), parts[2].split()[0]))
    if not candidates:
        return None, None
    try:
        timestamp = int(str(expected_timestamp))
    except (TypeError, ValueError):
        timestamp = min(item[1] for item in candidates)
    commit, _, parent = min(candidates, key=lambda item: (abs(item[1] - timestamp), item[0]))
    return commit, parent


def git_patch(
    repo: Path,
    base_commit: str,
    head_commit: str,
) -> str | None:
    args = [
        "diff", "--no-ext-diff", "--no-color", "--binary",
        "--find-renames", "--find-copies", base_commit, head_commit,
    ]
    result = git(repo, *args)
    if result.returncode != 0:
        return None
    return result.stdout if result.stdout else None


def patch_changed_files(text: str | None) -> list[dict[str, Any]]:
    if not text:
        return []
    files: list[dict[str, Any]] = []
    blocks = re.split(r"(?=^diff --git )", text, flags=re.M)
    for block in blocks:
        match = re.match(r"^diff --git a/(.+?) b/(.+?)\n", block)
        if not match:
            continue
        old_path, new_path = match.group(1), match.group(2)
        if re.search(r"^new file mode ", block, re.M):
            old_path, change_type = None, "added"
        elif re.search(r"^deleted file mode ", block, re.M):
            new_path, change_type = None, "deleted"
        elif re.search(r"^rename from ", block, re.M):
            change_type = "renamed"
        elif re.search(r"^copy from ", block, re.M):
            change_type = "copied"
        else:
            change_type = "modified"
        files.append({"old_path": old_path, "new_path": new_path, "change_type": change_type})
    return files


def patch_unit(
    *,
    base_commit: str | None,
    fix_commit: str | None,
    patch: str,
    changed_files: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "base_commit": base_commit,
        "fix_commit": fix_commit,
        "patch": patch,
        "changed_files": changed_files,
        "fixed_files": [],
        "fixed_methods": [],
    }


def canonical_record(
    *,
    dataset: str,
    project: str,
    instance_id: str,
    source_id: str,
    summary: str | None,
    description: str | None,
    repository: str,
    patches: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "project": project,
        "instance_id": instance_id,
        "source_id": source_id,
        "summary": summary,
        "description": description,
        "repository": repository,
        "patches": patches,
    }


def ltr_reports() -> list[dict[str, Any]]:
    path = PROCESSED / "intermediate" / "ltr" / "reports.jsonl"
    reports: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for record in read_jsonl(path):
        key = (str(record["project"]), str(record["bug_id"]))
        if key in seen:
            raise ValueError(f"duplicate LTR report key: {key}")
        seen.add(key)
        reports.append(record)
    return reports


def threaded_records(function: Any, items: Iterable[Any]) -> Iterator[dict[str, Any]]:
    if RECORD_WORKERS <= 1:
        for item in items:
            yield function(item)
        return
    with ThreadPoolExecutor(max_workers=RECORD_WORKERS) as executor:
        yield from executor.map(function, items)


def build_ltr_record(report: dict[str, Any]) -> dict[str, Any]:
    project, bug_id = str(report["project"]), str(report["bug_id"])
    repo_dir = f"data_processing/sources/ltr/{project}"
    repo_path = ROOT / repo_dir
    raw_fix_commit = text_or_none(report.get("fix_commit"))
    fix_commit, base_commit = resolve_commit_and_parent(
        repo_path, raw_fix_commit, report.get("fix_commit_timestamp")
    )
    patch = git_patch(repo_path, base_commit, fix_commit) if base_commit and fix_commit else None
    changed_files = patch_changed_files(patch) if patch else []
    patches = [
        patch_unit(
            base_commit=base_commit, fix_commit=fix_commit,
            patch=patch, changed_files=changed_files,
        )
    ] if base_commit and fix_commit and patch is not None and changed_files else []
    return canonical_record(
        dataset="ltr", project=project, instance_id=f"ltr::{project}::{bug_id}", source_id=bug_id,
        summary=text_or_none(report.get("summary")),
        description=text_or_none(report.get("description")),
        repository=repo_dir, patches=patches,
    )


def iter_ltr() -> Iterator[dict[str, Any]]:
    yield from threaded_records(build_ltr_record, ltr_reports())


def abl_inputs() -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    for path in sorted((PROCESSED / "intermediate" / "ablots" / "commits").glob("*_bug_reports.jsonl")):
        project = path.name.removesuffix("_bug_reports.jsonl")
        raw_path = PROCESSED / "intermediate" / "ablots" / "raw_reports" / f"{project}.json"
        reports = json.loads(raw_path.read_text(encoding="utf-8"))[project]
        for old in read_jsonl(path):
            issue_id = str(old["issue_id"])
            yield project, old, reports[issue_id]


def build_ablots_record(item: tuple[str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    project, old, report = item
    issue_id = str(old["issue_id"])
    commits = old.get("commits", [])
    repo_dir = f"data_processing/sources/ablots/{project}"
    repo_path = ROOT / repo_dir
    patches: list[dict[str, Any]] = []
    for commit in commits:
        base_commit = text_or_none(commit.get("buggy_commit"))
        fix_commit = text_or_none(commit.get("fix_commit"))
        if not base_commit or not fix_commit:
            continue
        diff = git_patch(repo_path, base_commit, fix_commit)
        if diff is None:
            continue
        changed_files = patch_changed_files(diff)
        if changed_files:
            patches.append(patch_unit(
                base_commit=base_commit, fix_commit=fix_commit,
                patch=diff, changed_files=changed_files,
            ))
    return canonical_record(
        dataset="ablots", project=project,
        instance_id=str(old.get("instance_id") or f"ablots::{project}::{issue_id}"), source_id=issue_id,
        summary=text_or_none(report.get("summary")),
        description=text_or_none(report.get("description")),
        repository=repo_dir, patches=patches,
    )


def iter_ablots() -> Iterator[dict[str, Any]]:
    yield from threaded_records(build_ablots_record, abl_inputs())


def iter_swe_bench() -> Iterator[dict[str, Any]]:
    parquet = ROOT / "data_processing" / "SWE-bench_Lite" / "data" / "test-00000-of-00001.parquet"
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "SWE-bench conversion requires pyarrow; install "
            "requirements.txt"
        ) from exc
    table = pq.ParquetFile(parquet)
    index = 0
    for batch in table.iter_batches(batch_size=64):
        for old in batch.to_pylist():
            instance = str(old["instance_id"])
            repo_dir = f"data_processing/sources/swe/{str(old['repo']).split('/')[-1]}"
            repo_path = ROOT / repo_dir
            statement = text_or_none(old.get("problem_statement"))
            lines = statement.splitlines() if statement else []
            summary = lines[0].strip() if lines else None
            description = "\n".join(lines[1:]).strip() or None if lines else None
            description, _ = normalize_swe_description(description)
            patch = exact_text_or_none(old.get("patch"))
            changed_files = patch_changed_files(patch)
            patches = [
                patch_unit(
                    base_commit=text_or_none(old.get("base_commit")),
                    fix_commit=None,
                    patch=patch,
                    changed_files=changed_files,
                )
            ] if patch and changed_files else []
            yield canonical_record(
                dataset="swe_bench_lite",
                project=str(old["repo"]),
                instance_id=f"swe_bench_lite::{instance}",
                source_id=instance,
                summary=summary,
                description=description,
                repository=repo_dir,
                patches=patches,
            )
            index += 1


BUILDERS = {"ltr": iter_ltr, "ablots": iter_ablots, "swe_bench_lite": iter_swe_bench}


def add_fixed_targets(record: dict[str, Any]) -> dict[str, Any]:
    repo_path = ROOT / record["repository"]
    language_scope = "python" if record["dataset"] == "swe_bench_lite" else "java"
    attach_fixed_targets(repo_path, record["patches"], language_scope)
    return record


def with_fixed_targets(
    records: Iterable[dict[str, Any]],
    workers: int,
) -> Iterator[dict[str, Any]]:
    """Attach fixed targets concurrently with bounded memory and stable order."""
    if workers <= 1:
        for record in records:
            yield add_fixed_targets(record)
        return
    iterator = iter(records)
    pending: deque[Future[dict[str, Any]]] = deque()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in range(workers * 2):
            try:
                pending.append(executor.submit(add_fixed_targets, next(iterator)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft().result()
            try:
                pending.append(executor.submit(add_fixed_targets, next(iterator)))
            except StopIteration:
                pass


def write_dataset(name: str, records: Iterable[dict[str, Any]], output_root: Path) -> int:
    output_dir = output_root / name
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in output_dir.glob("*.jsonl"):
        stale_path.unlink()
    seen: set[str] = set()
    handles: dict[str, Any] = {}
    used_filenames: set[str] = set()
    try:
        for record in records:
            instance_id = str(record["instance_id"])
            if instance_id in seen:
                raise ValueError(f"duplicate instance_id in {name}: {instance_id}")
            seen.add(instance_id)
            project = str(record["project"])
            filename = re.sub(r"[^A-Za-z0-9._-]+", "__", project).strip("._") + ".jsonl"
            if project not in handles:
                path = output_dir / filename
                if filename in used_filenames:
                    raise ValueError(f"project filename collision in {name}: {project} -> {filename}")
                handles[project] = path.open("w", encoding="utf-8")
                used_filenames.add(filename)
            handles[project].write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            if len(seen) % 500 == 0:
                print(f"{name}: processed {len(seen)} records", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    return len(seen)


def main() -> None:
    parser = argparse.ArgumentParser(description='Build the minimal cleaned input shared by RQ1 and RQ2.')
    parser.add_argument("--datasets", nargs="+", choices=sorted(BUILDERS), default=sorted(BUILDERS))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=0, help="Build at most N records per dataset (for validation only).")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent fixed-target extraction workers.")
    parser.add_argument("--record-workers", type=int, default=1, help="Concurrent Git patch extraction workers per repository.")
    args = parser.parse_args()
    global RECORD_WORKERS
    RECORD_WORKERS = max(1, args.record_workers)
    for name in args.datasets:
        print(f"building {name}...", flush=True)
        records = BUILDERS[name]()
        if args.limit > 0:
            records = islice(records, args.limit)
        records = with_fixed_targets(records, max(1, args.workers))
        count = write_dataset(name, records, args.output_root)
        print(f"{name}: wrote {count} records", flush=True)


if __name__ == "__main__":
    main()
