#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export LC_ALL=C

RQ1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$RQ1_DIR")"
ARTIFACT_ROOT="${CMA_ARTIFACT_ROOT:-$PROJECT_DIR/runs}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="${RQ1_UNIFIED_ROOT:-$ARTIFACT_ROOT/data_processing/preprocessing/unified}"

if [[ $# -lt 2 ]]; then
  echo "usage: bash code_mention_extraction/run_all.sh <run-name> <model> [base-url]" >&2
  exit 2
fi

RUN_NAME="$1"
MODEL="$2"
BASE_URL="${3:-${OPENAI_BASE_URL:-http://127.0.0.1:39999/v1}}"
OUTPUT_ROOT="${RQ1_OUTPUT_ROOT:-$ARTIFACT_ROOT/code_mention_extraction/results}"
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"
WORKERS="${WORKERS:-1}"
TIMEOUT="${TIMEOUT:-1200}"

case "$RUN_NAME" in
  ""|*[!A-Za-z0-9_.-]*)
    echo "error: run name may contain only letters, digits, dot, underscore, and hyphen" >&2
    exit 2
    ;;
esac

if [[ -e "$RUN_DIR" ]]; then
  echo "error: result directory already exists: $RUN_DIR" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "error: project environment not found: $PYTHON" >&2
  exit 2
fi

shopt -s nullglob
for dataset in ablots ltr swe_bench_lite; do
  inputs=("$DATA_DIR/$dataset"/*.jsonl)
  if [[ ${#inputs[@]} -eq 0 ]]; then
    echo "error: no unified project shards in $DATA_DIR/$dataset" >&2
    exit 2
  fi
done

TMP_ROOT="${RQ1_TMP_ROOT:-${TMPDIR:-/tmp}/rq1-inputs}"
INPUT_DIR="$(mktemp -d "${TMP_ROOT}.XXXXXX")"
trap 'rm -r "$INPUT_DIR"' EXIT

run_project() {
  local dataset="$1" language="$2" input="$3"
  local project output prepared
  project="$(basename "$input" .jsonl)"
  output="$RUN_DIR/$dataset/$project"
  prepared="$INPUT_DIR/$dataset/$project.jsonl"
  mkdir -p "$output" "$(dirname "$prepared")"

  echo "extract $dataset/$project"
  "$PYTHON" "$RQ1_DIR/src/tools/prepare_reports.py" \
    --language "$language" --output "$prepared" "$input"

  local common=(
    --base-url "$BASE_URL"
    --model "$MODEL"
    --model-revision "${MODEL_REVISION:-}"
    --tokenizer-revision "${TOKENIZER_REVISION:-}"
    --inference-engine "${INFERENCE_ENGINE:-openai-compatible}"
    --inference-engine-version "${INFERENCE_ENGINE_VERSION:-}"
    --seed "${SEED:-42}"
    --temperature 0
    --timeout "$TIMEOUT"
  )

  PYTHONPATH="$RQ1_DIR/src" "$PYTHON" "$RQ1_DIR/src/pipeline.py" stage1 \
    --report-input "$prepared" --language "$language" \
    --workers "$WORKERS" --output "$output/stage1.jsonl" "${common[@]}"

  PYTHONPATH="$RQ1_DIR/src" "$PYTHON" "$RQ1_DIR/src/pipeline.py" stage2 \
    --input "$output/stage1.jsonl" --output "$output/stage2.jsonl" \
    --language "$language" --workers "$WORKERS"

  PYTHONPATH="$RQ1_DIR/src" "$PYTHON" "$RQ1_DIR/src/pipeline.py" stage3 \
    --input "$output/stage2.jsonl" --output "$output/stage3.jsonl" \
    --language "$language" --workers "$WORKERS" \
    --request-retries "${REQUEST_RETRIES:-1}" \
    --min-output-tokens "${STAGE3_MIN_TOKENS:-8192}" \
    --context-window-tokens "${CONTEXT_WINDOW_TOKENS:-32768}" \
    --context-reserve-tokens "${CONTEXT_RESERVE_TOKENS:-1024}" \
    --retry-timeout-multiplier "${RETRY_TIMEOUT_MULTIPLIER:-2}" \
    --adaptive-chunk-workers "${ADAPTIVE_CHUNK_WORKERS:-2}" \
    --max-tokens "${STAGE3_MAX_TOKENS:-20000}" "${common[@]}"

  PYTHONPATH="$RQ1_DIR/src" "$PYTHON" "$RQ1_DIR/src/pipeline.py" stage4 \
    --input "$output/stage3.jsonl" --output "$output/stage4.jsonl" \
    --workers "$WORKERS"
}

for input in "$DATA_DIR/ablots"/*.jsonl; do
  run_project ablots java "$input"
done
for input in "$DATA_DIR/ltr"/*.jsonl; do
  run_project ltr java "$input"
done
for input in "$DATA_DIR/swe_bench_lite"/*.jsonl; do
  run_project swe_bench_lite python "$input"
done

PYTHONPATH="$RQ1_DIR/src" "$PYTHON" "$RQ1_DIR/src/tools/finalize_run.py" \
  --run-dir "$RUN_DIR"

echo "completed: $RUN_DIR"
