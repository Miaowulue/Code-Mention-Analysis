from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data_processing" / "ABLoTS-dataset"
REPO_DIR = ROOT / "data_processing" / "sources" / "ablots"
RAW_REPORT_DIR = ROOT / "data_processing" / "preprocessing" / "intermediate" / "ablots" / "raw_reports"
OUTPUT_DIR = ROOT / "data_processing" / "preprocessing" / "intermediate" / "ablots" / "commits"
DEFAULT_PROJECTS = ("derby", "drools", "log4j2", "teiid", "weld")


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def base_commit(repo: Path, fix_commit: str) -> str | None:
    result = git(repo, "rev-parse", f"{fix_commit}^{{commit}}", f"{fix_commit}^1^{{commit}}")
    values = result.stdout.splitlines()
    return values[1] if result.returncode == 0 and len(values) == 2 else None


def raw_reports(project: str, raw_report_dir: Path) -> dict[str, dict[str, Any]]:
    path = raw_report_dir / f"{project}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    reports = data.get(project)
    if not isinstance(reports, dict):
        raise ValueError(f"expected top-level project key {project!r} in {path}")
    return reports


def extract_project(project: str, raw_report_dir: Path, output_dir: Path) -> dict[str, int]:
    db_path = DATASET_DIR / f"{project}.sqlite3"
    repo = REPO_DIR / project
    if not db_path.exists():
        raise FileNotFoundError(db_path)
    if not (repo / ".git").exists():
        raise FileNotFoundError(repo)

    reports = raw_reports(project, raw_report_dir)
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            """
            SELECT link.issue_id, link.commit_hash, changes.committed_date
            FROM change_set_link AS link
            JOIN change_set AS changes ON changes.commit_hash = link.commit_hash
            JOIN issue ON issue.issue_id = link.issue_id
            WHERE lower(issue.issue_type) = 'bug'
            ORDER BY link.issue_id, changes.committed_date, link.commit_hash
            """
        ).fetchall()

    by_issue: dict[str, list[str]] = defaultdict(list)
    for issue_id, commit_hash, _ in rows:
        by_issue[str(issue_id)].append(str(commit_hash))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{project}_bug_reports.jsonl"
    commit_cache: dict[str, str | None] = {}
    written = unresolved = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for issue_id, fix_commits in sorted(by_issue.items()):
            report = reports.get(issue_id)
            if not isinstance(report, dict):
                continue
            commits: list[dict[str, str]] = []
            for fix_commit in fix_commits:
                if fix_commit not in commit_cache:
                    commit_cache[fix_commit] = base_commit(repo, fix_commit)
                buggy_commit = commit_cache[fix_commit]
                if not buggy_commit:
                    unresolved += 1
                    continue
                commits.append({"buggy_commit": buggy_commit, "fix_commit": fix_commit})
            record = {
                "issue_id": issue_id,
                "instance_id": f"ablots::{project}::{issue_id}",
                "commits": commits,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    result = {"source_links": len(rows), "written": written, "unresolved_commits": unresolved}
    print(json.dumps({"project": project, "output": str(output_path), **result}))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description='Extract the minimal verified ABLoTS issue-to-commit mapping.')
    parser.add_argument("--projects", nargs="+", default=list(DEFAULT_PROJECTS))
    parser.add_argument("--raw-report-dir", type=Path, default=RAW_REPORT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    unknown = sorted(set(args.projects) - set(DEFAULT_PROJECTS))
    if unknown:
        raise SystemExit(f"unsupported projects: {', '.join(unknown)}")
    for project in args.projects:
        extract_project(project, args.raw_report_dir, args.output_dir)


if __name__ == "__main__":
    main()
