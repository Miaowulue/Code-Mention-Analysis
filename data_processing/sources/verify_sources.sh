#!/usr/bin/env bash
set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASETS_ROOT="$(cd "$ROOT/.." && pwd)"
PROJECT_ROOT="$(cd "$ROOT/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
  PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
fi
MODE="quick"
DATASET="all"

usage() {
  cat <<'USAGE'
Usage: bash verify_sources.sh [--dataset all|ltr|ablots|swe] [--mode quick|full]

Checks that cloned source repositories exist and that dataset commit IDs resolve.

Modes:
  quick  Validate one representative commit per repository.
  full   Validate all commits referenced by the dataset for each repository.

Notes:
  - LTR commits come from data_processing/LTR-dataset/*.xml.
  - ABLoTS commits come from data_processing/ABLoTS-dataset/*.sqlite3.
  - SWE commits come from data_processing/SWE-bench_Lite/data/test-00000-of-00001.parquet.
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dataset)
      DATASET="${2:-}"
      shift
      [ "$#" -eq 0 ] || shift
      ;;
    --mode)
      MODE="${2:-}"
      shift
      [ "$#" -eq 0 ] || shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! "$DATASET" =~ ^(all|ltr|ablots|swe)$ ]]; then
  echo "invalid --dataset: $DATASET" >&2
  exit 2
fi
if [[ ! "$MODE" =~ ^(quick|full)$ ]]; then
  echo "invalid --mode: $MODE" >&2
  exit 2
fi

failures=0

check_repo() {
  local label="$1"
  local dir="$2"
  if [ ! -d "$dir/.git" ]; then
    echo "MISS repo $label $dir"
    failures=$((failures + 1))
    return 1
  fi
  echo "OK repo $label $dir"
  return 0
}

check_commit() {
  local label="$1"
  local dir="$2"
  local commit="$3"
  if git -C "$dir" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    echo "OK commit $label $commit"
  else
    echo "MISS commit $label $commit"
    failures=$((failures + 1))
  fi
}

list_ltr_commits() {
  local project="$1"
  local xml="$2"
  "$PYTHON_BIN" - "$project" "$xml" "$MODE" <<'PY'
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

project, xml_path, mode = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", xml_path.read_text(encoding="utf-8", errors="replace"))
root = ElementTree.fromstring(text)
seen = []
for table in root.findall(".//table"):
    row = {column.attrib.get("name", ""): column.text or "" for column in table.findall("column")}
    commit = row.get("commit", "").strip()
    if commit and commit not in seen:
        seen.append(commit)
    if mode == "quick" and seen:
        break
for commit in seen:
    print(commit)
PY
}

verify_ltr() {
  local names=(AspectJ Birt Eclipse_Platform_UI JDT SWT Tomcat)
  local dirs=(AspectJ Birt Eclipse_Platform_UI JDT SWT Tomcat)
  local xmls=(AspectJ.xml Birt.xml Eclipse_Platform_UI.xml JDT.xml SWT.xml Tomcat.xml)
  local i name dir xml commit commits_file
  for i in "${!names[@]}"; do
    name="${names[$i]}"
    dir="$ROOT/ltr/${dirs[$i]}"
    xml="$DATASETS_ROOT/LTR-dataset/${xmls[$i]}"
    check_repo "ltr/$name" "$dir" || continue
    commits_file="$(mktemp)"
    if ! list_ltr_commits "$name" "$xml" >"$commits_file"; then
      echo "ERROR failed to parse LTR commits for $name from $xml" >&2
      failures=$((failures + 1))
      rm -f "$commits_file"
      continue
    fi
    while IFS= read -r commit; do
      [ -n "$commit" ] && check_commit "ltr/$name" "$dir" "$commit"
    done <"$commits_file"
    rm -f "$commits_file"
  done
}

list_ablots_commits() {
  local sqlite_path="$1"
  "$PYTHON_BIN" - "$sqlite_path" "$MODE" <<'PY'
import sqlite3
import sys
from pathlib import Path

path, mode = sys.argv[1], sys.argv[2]
limit = " limit 1" if mode == "quick" else ""
with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as connection:
    rows = connection.execute(
        "select distinct commit_hash from change_set_link "
        "where commit_hash is not null and commit_hash != '' order by commit_hash" + limit
    )
    for row in rows:
        print(row[0])
PY
}

verify_ablots() {
  local projects=(derby drools log4j2 teiid weld)
  local project dir db commit commits_file
  for project in "${projects[@]}"; do
    dir="$ROOT/ablots/$project"
    db="$DATASETS_ROOT/ABLoTS-dataset/$project.sqlite3"
    check_repo "ablots/$project" "$dir" || continue
    commits_file="$(mktemp)"
    if ! list_ablots_commits "$db" >"$commits_file"; then
      echo "ERROR failed to parse ABLoTS commits for $project from $db" >&2
      failures=$((failures + 1))
      rm -f "$commits_file"
      continue
    fi
    while IFS= read -r commit; do
      [ -n "$commit" ] && check_commit "ablots/$project" "$dir" "$commit"
    done <"$commits_file"
    rm -f "$commits_file"
  done
}

list_swe_repo_commits() {
  "$PYTHON_BIN" - "$DATASETS_ROOT/SWE-bench_Lite/data/test-00000-of-00001.parquet" "$MODE" <<'PY'
import sys
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "ERROR pandas is required for SWE parquet verification; "
        "install the dependencies from requirements.txt"
    ) from exc

path, mode = Path(sys.argv[1]), sys.argv[2]
df = pd.read_parquet(path, columns=["repo", "base_commit"])
for repo, group in sorted(df.groupby("repo")):
    commits = []
    for value in group["base_commit"].dropna().astype(str):
        if value and value not in commits:
            commits.append(value)
        if mode == "quick" and commits:
            break
    for commit in commits:
        print(f"{repo}\t{commit}")
PY
}

swe_dir_for_repo() {
  case "$1" in
    astropy/astropy) echo "astropy" ;;
    django/django) echo "django" ;;
    matplotlib/matplotlib) echo "matplotlib" ;;
    mwaskom/seaborn) echo "seaborn" ;;
    pallets/flask) echo "flask" ;;
    psf/requests) echo "requests" ;;
    pydata/xarray) echo "xarray" ;;
    pylint-dev/pylint) echo "pylint" ;;
    pytest-dev/pytest) echo "pytest" ;;
    scikit-learn/scikit-learn) echo "scikit-learn" ;;
    sphinx-doc/sphinx) echo "sphinx" ;;
    sympy/sympy) echo "sympy" ;;
    *) echo "$1" | sed 's#/#__#g' ;;
  esac
}

verify_swe() {
  local repo commit dir_name dir commits_file
  commits_file="$(mktemp)"
  if ! list_swe_repo_commits >"$commits_file"; then
    echo "ERROR failed to parse SWE-bench parquet commit data" >&2
    failures=$((failures + 1))
    rm -f "$commits_file"
    return
  fi
  while IFS=$'\t' read -r repo commit; do
    [ -n "$repo" ] || continue
    dir_name="$(swe_dir_for_repo "$repo")"
    dir="$ROOT/swe/$dir_name"
    check_repo "swe/$repo" "$dir" || continue
    [ -n "$commit" ] && check_commit "swe/$repo" "$dir" "$commit"
  done <"$commits_file"
  rm -f "$commits_file"
}

case "$DATASET" in
  all)
    verify_ltr
    verify_ablots
    verify_swe
    ;;
  ltr)
    verify_ltr
    ;;
  ablots)
    verify_ablots
    ;;
  swe)
    verify_swe
    ;;
esac

if [ "$failures" -eq 0 ]; then
  echo "verify_sources: OK"
else
  echo "verify_sources: $failures failure(s)" >&2
  exit 1
fi
