from __future__ import annotations

import argparse
import base64
import json
import os
import ssl
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data_processing" / "ABLoTS-dataset"
DEFAULT_OUTPUT_DIR = ROOT / "data_processing" / "preprocessing" / "intermediate" / "ablots" / "raw_reports"
DEFAULT_PROJECTS = {"derby", "drools", "log4j2", "teiid", "weld"}
APACHE_KEYS = {"DERBY", "LOG4J2"}
REDHAT_KEYS = {"DROOLS", "JBRULES", "TEIID", "WELD"}


def jira_base(issue_id: str) -> str | None:
    prefix = issue_id.split("-", 1)[0].upper()
    if prefix in APACHE_KEYS:
        return "https://issues.apache.org/jira"
    if prefix in REDHAT_KEYS:
        return "https://redhat.atlassian.net"
    return None


def auth_headers(base: str) -> dict[str, str]:
    host = urllib.parse.urlparse(base).netloc.upper().replace(".", "_").replace("-", "_")
    token = os.environ.get(f"JIRA_TOKEN_{host}") or os.environ.get("JIRA_API_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}
    basic = os.environ.get(f"JIRA_BASIC_{host}") or os.environ.get("JIRA_BASIC_AUTH")
    if basic:
        encoded = base64.b64encode(basic.encode()).decode()
        return {"Authorization": f"Basic {encoded}"}
    return {}


def fetch_json(
    url: str,
    timeout: float,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {
        "Accept": "application/json",
        "Connection": "close",
        "User-Agent": "bug-report-extract/1.0",
        **auth_headers(url),
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    host = urllib.parse.urlparse(url).netloc
    if host == "redhat.atlassian.net":
        context = ssl.create_default_context()
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.maximum_version = ssl.TLSVersion.TLSv1_2
        # The configured localhost proxy truncates TLS to this host. Atlassian
        # is reachable directly, so bypass proxies only for this tracker.
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=context),
        )
    else:
        opener = urllib.request.build_opener()
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with opener.open(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, TimeoutError, ssl.SSLError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(0.5 * (2**attempt))
    assert last_error is not None
    raise last_error


def load_issue_ids(dataset_dir: Path, projects: set[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for db_path in sorted(dataset_dir.glob("*.sqlite3")):
        project = db_path.stem
        if projects and project not in projects:
            continue
        with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            rows = connection.execute(
                """
                SELECT issue.issue_id
                FROM issue
                WHERE lower(issue.issue_type) = 'bug'
                  AND EXISTS (
                      SELECT 1 FROM change_set_link
                      WHERE change_set_link.issue_id = issue.issue_id
                  )
                ORDER BY issue.issue_id
                """
            )
            pairs.extend((project, str(row[0])) for row in rows)
    return pairs


def load_caches(output_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    cache: dict[str, dict[str, dict[str, Any]]] = {}
    if not output_dir.exists():
        return cache
    for path in sorted(output_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        project = path.stem
        reports = data.get(project, data)
        if isinstance(reports, dict):
            cache[project] = reports
    return cache


def save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_project_caches(output_dir: Path, cache: dict[str, dict[str, dict[str, Any]]]) -> None:
    for project, reports in cache.items():
        save(output_dir / f"{project}.json", {project: reports})


def cache_issue(
    cache: dict[str, dict[str, dict[str, Any]]],
    project: str,
    issue_id: str,
    fields: dict[str, Any],
) -> None:
    cache.setdefault(project, {})[issue_id] = {
        "summary": fields.get("summary"),
        "description": fields.get("description"),
    }


def chunks(values: list[tuple[str, str]], size: int) -> list[list[tuple[str, str]]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def fetch_batch(base: str, group: list[tuple[str, str]], timeout: float) -> dict[str, dict[str, Any]]:
    issue_ids = [issue_id for _, issue_id in group]
    jql = f"key in ({', '.join(issue_ids)})"
    if urllib.parse.urlparse(base).netloc == "redhat.atlassian.net":
        query = urllib.parse.urlencode(
            {"jql": jql, "fields": "summary,description", "maxResults": len(issue_ids)}
        )
        response = fetch_json(f"{base}/rest/api/2/search/jql?{query}", timeout)
    else:
        response = fetch_json(
            f"{base}/rest/api/2/search",
            timeout,
            method="POST",
            payload={"jql": jql, "fields": ["summary", "description"], "maxResults": len(issue_ids)},
        )
    return {
        str(issue.get("key")): issue.get("fields") or {}
        for issue in response.get("issues") or []
        if issue.get("key")
    }


def fetch_single(issue_id: str, timeout: float) -> dict[str, Any]:
    base = jira_base(issue_id)
    if not base:
        raise ValueError("unsupported_tracker")
    query = urllib.parse.urlencode({"fields": "summary,description"})
    response = fetch_json(f"{base}/rest/api/2/issue/{issue_id}?{query}", timeout)
    return response.get("fields") or {}


def main() -> int:
    parser = argparse.ArgumentParser(description='Fetch unstemmed ABLoTS issue summaries/descriptions into a resumable cache.')
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--projects", nargs="*", default=sorted(DEFAULT_PROJECTS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=12, help="Concurrent fallback requests per project.")
    parser.add_argument("--refresh", action="store_true", help="Ignore saved reports and fetch them again.")
    args = parser.parse_args()

    unknown = sorted(set(args.projects) - DEFAULT_PROJECTS)
    if unknown:
        raise SystemExit(f"unsupported projects: {', '.join(unknown)}")

    cache = {} if args.refresh else load_caches(args.output_dir)
    pairs = load_issue_ids(args.dataset_dir, set(args.projects))
    if args.limit is not None:
        pairs = pairs[: args.limit]
    pending = [pair for pair in pairs if pair[1] not in cache.get(pair[0], {})]
    skipped = len(pairs) - len(pending)
    failed: list[dict[str, str]] = []
    fetched = 0

    by_base: dict[str, list[tuple[str, str]]] = {}
    for pair in pending:
        base = jira_base(pair[1])
        if base:
            by_base.setdefault(base, []).append(pair)
        else:
            failed.append({"project": pair[0], "issue_id": pair[1], "reason": "unsupported_tracker"})

    for base, base_pairs in by_base.items():
        for group in chunks(base_pairs, args.batch_size):
            found: dict[str, dict[str, Any]] = {}
            try:
                found = fetch_batch(base, group, args.timeout)
            except Exception as exc:  # noqa: BLE001
                failed.append({"project": "*", "issue_id": group[0][1], "reason": f"batch: {exc}"})
            missing = [(project, issue_id) for project, issue_id in group if issue_id not in found]
            if missing:
                with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
                    futures = {
                        executor.submit(fetch_single, issue_id, args.timeout): (project, issue_id)
                        for project, issue_id in missing
                    }
                    for future in as_completed(futures):
                        project, issue_id = futures[future]
                        try:
                            found[issue_id] = future.result()
                        except Exception as exc:  # noqa: BLE001
                            failed.append({"project": project, "issue_id": issue_id, "reason": str(exc)})
            for project, issue_id in group:
                fields = found.get(issue_id)
                if fields is not None:
                    cache_issue(cache, project, issue_id, fields)
                    fetched += 1
            save_project_caches(args.output_dir, cache)
            if args.sleep:
                time.sleep(args.sleep)

    save_project_caches(args.output_dir, cache)
    print(f"fetched={fetched} skipped={skipped} failed={len(failed)} output_dir={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
