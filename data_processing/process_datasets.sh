#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROCESSED_ROOT="${CMA_ARTIFACT_ROOT:-$PROJECT_ROOT}/data_processing/preprocessing"
PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
FETCH_REPORTS=false
FORCE=false

LTR_INTERMEDIATE="$PROCESSED_ROOT/intermediate/ltr/reports.jsonl"
ABLOTS_INTERMEDIATE="$PROCESSED_ROOT/intermediate/ablots"
ABLOTS_PROJECTS=(derby drools log4j2 teiid weld)
COMPLETE_MARKER="$PROCESSED_ROOT/unified/.complete"

all_nonempty() {
  local path
  for path in "$@"; do
    [ -s "$path" ] || return 1
  done
}

usage() {
  cat <<'USAGE'
Usage: ./data_processing/process_datasets.sh [--fetch-reports] [--force]

Build the cleaned datasets used by RQ1 and RQ2:
  1. Normalize LTR reports.
  2. Optionally fetch ABLoTS summaries/descriptions from Jira.
  3. Resolve ABLoTS buggy/fix commits.
  4. Build the unified JSONL datasets.
  5. Validate the generated records.

Options:
  --fetch-reports  Fetch missing ABLoTS reports before building. Existing
                   caches are reused; this option requires network access.
  --force          Rebuild derived results even when reusable outputs exist.
  -h, --help       Show this help message.

Set CMA_ARTIFACT_ROOT to an absolute directory to put intermediate and
unified outputs outside the source checkout.
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --fetch-reports)
      FETCH_REPORTS=true
      shift
      ;;
    --force)
      FORCE=true
      shift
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

if [ ! -x "$PYTHON_BIN" ]; then
  echo "error: virtual environment not found; run ./setup_venv.sh first" >&2
  exit 1
fi

cd "$PROJECT_ROOT"

if [ "$FORCE" = false ] && [ -f "$COMPLETE_MARKER" ]; then
  echo "Reusing complete result: $PROCESSED_ROOT/unified"
  echo "Use --force to rebuild it."
  exit 0
fi

if [ "$FORCE" = true ]; then
  rm -f "$COMPLETE_MARKER"
fi

if [ "$FORCE" = false ] && [ -s "$LTR_INTERMEDIATE" ]; then
  echo "[1/5] Reuse normalized LTR reports"
else
  echo "[1/5] Normalize LTR reports"
  "$PYTHON_BIN" data_processing/preprocessing/convert_ltr.py --output-dir "$(dirname "$LTR_INTERMEDIATE")"
fi

ABLOTS_RAW_FILES=()
for project in "${ABLOTS_PROJECTS[@]}"; do
  ABLOTS_RAW_FILES+=("$ABLOTS_INTERMEDIATE/raw_reports/$project.json")
done

if all_nonempty "${ABLOTS_RAW_FILES[@]}"; then
  echo "[2/5] Reuse cached ABLoTS reports"
elif [ "$FETCH_REPORTS" = true ]; then
  echo "[2/5] Fetch missing ABLoTS reports"
  "$PYTHON_BIN" data_processing/preprocessing/fetch_ablots_raw_reports.py --output-dir "$ABLOTS_INTERMEDIATE/raw_reports"
else
  echo "error: ABLoTS report cache is incomplete; rerun with --fetch-reports" >&2
  exit 1
fi

ABLOTS_COMMIT_FILES=()
for project in "${ABLOTS_PROJECTS[@]}"; do
  ABLOTS_COMMIT_FILES+=("$ABLOTS_INTERMEDIATE/commits/${project}_bug_reports.jsonl")
done

if [ "$FORCE" = false ] && all_nonempty "${ABLOTS_COMMIT_FILES[@]}"; then
  echo "[3/5] Reuse ABLoTS commit mappings"
else
  echo "[3/5] Resolve ABLoTS commits"
  "$PYTHON_BIN" data_processing/preprocessing/extract_ablots_commits.py \
    --raw-report-dir "$ABLOTS_INTERMEDIATE/raw_reports" --output-dir "$ABLOTS_INTERMEDIATE/commits"
fi

echo "[4/5] Build unified datasets"
"$PYTHON_BIN" data_processing/preprocessing/build_unified.py

echo "[5/5] Validate unified datasets"
"$PYTHON_BIN" data_processing/preprocessing/validate_unified.py --root "$PROCESSED_ROOT/unified"
touch "$COMPLETE_MARKER"

echo "Dataset processing complete: $PROCESSED_ROOT/unified"
