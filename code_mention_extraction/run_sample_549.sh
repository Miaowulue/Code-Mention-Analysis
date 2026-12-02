#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export LC_ALL=C

PUBLISHED_RQ1="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PUBLISHED_ROOT="$(dirname "$PUBLISHED_RQ1")"
ARTIFACT_ROOT="${CMA_ARTIFACT_ROOT:-$PUBLISHED_ROOT/runs}"
PYTHON="$PUBLISHED_ROOT/.venv/bin/python"
SAMPLE_ROOT="${RQ1_SAMPLE_ROOT:-$PUBLISHED_RQ1/evaluation}"
SAMPLE_DIR="$SAMPLE_ROOT/samples_549_seed42_fixed"
REPORTS="$SAMPLE_DIR/reports_549_seed42.jsonl"
GOLD="$SAMPLE_ROOT/human_annotations.jsonl"

DEFAULT_RUN_NAME="sample_549_current_qwen36_seed42_$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${1:-$DEFAULT_RUN_NAME}"
OUTPUT_ROOT="${RQ1_OUTPUT_ROOT:-$ARTIFACT_ROOT/code_mention_extraction/results}"
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"
BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:39998/v1}"
API_KEY="${OPENAI_API_KEY:-EMPTY}"
MODEL="${MODEL:-Qwen3.6-27B}"
MODEL_REVISION="${MODEL_REVISION:-c53c4820996523bb6413f1002e24c5dfb0bad548}"
TOKENIZER_REVISION="${TOKENIZER_REVISION:-c53c4820996523bb6413f1002e24c5dfb0bad548}"
INFERENCE_ENGINE="${INFERENCE_ENGINE:-vllm}"
INFERENCE_ENGINE_VERSION="${INFERENCE_ENGINE_VERSION:-0.19.0}"
WORKERS_PER_DATASET="${WORKERS_PER_DATASET:-4}"
SEED="${SEED:-42}"
TIMEOUT="${TIMEOUT:-1200}"
REQUEST_RETRIES="${REQUEST_RETRIES:-1}"
STAGE3_MAX_TOKENS="${STAGE3_MAX_TOKENS:-20000}"
STAGE3_MIN_TOKENS="${STAGE3_MIN_TOKENS:-8192}"
CONTEXT_WINDOW_TOKENS="${CONTEXT_WINDOW_TOKENS:-32768}"
CONTEXT_RESERVE_TOKENS="${CONTEXT_RESERVE_TOKENS:-1024}"
RETRY_TIMEOUT_MULTIPLIER="${RETRY_TIMEOUT_MULTIPLIER:-2}"
ADAPTIVE_CHUNK_WORKERS="${ADAPTIVE_CHUNK_WORKERS:-2}"

case "$RUN_NAME" in
  ""|*[!A-Za-z0-9_.-]*)
    printf 'Invalid run name: %s\n' "$RUN_NAME" >&2
    exit 2
    ;;
esac
if [[ -e "$RUN_DIR" ]]; then
  printf 'Run directory already exists: %s\n' "$RUN_DIR" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
  printf 'Project Python is missing: %s\n' "$PYTHON" >&2
  exit 2
fi
for path in "$REPORTS" "$GOLD" \
  "$SAMPLE_DIR/ablots.jsonl" "$SAMPLE_DIR/ltr.jsonl" \
  "$SAMPLE_DIR/swe_bench_lite.jsonl"; do
  if [[ ! -f "$path" ]]; then
    printf 'Required sample file is missing: %s\n' "$path" >&2
    exit 2
  fi
done
if ! curl -fsS --max-time 5 --header @- "${BASE_URL%/}/models" \
  <<< "Authorization: Bearer $API_KEY" >/dev/null; then
  printf 'Model endpoint is unavailable: %s\n' "$BASE_URL" >&2
  exit 2
fi

mkdir -p "$RUN_DIR/logs"

run_dataset() {
  local dataset="$1" language="$2" input="$3"
  local output="$RUN_DIR/$dataset/sample"
  local common=(
    --base-url "$BASE_URL"
    --model "$MODEL"
    --model-revision "$MODEL_REVISION"
    --tokenizer-revision "$TOKENIZER_REVISION"
    --inference-engine "$INFERENCE_ENGINE"
    --inference-engine-version "$INFERENCE_ENGINE_VERSION"
    --seed "$SEED"
    --temperature 0.0
    --timeout "$TIMEOUT"
  )
  mkdir -p "$output"
  PYTHONPATH="$PUBLISHED_RQ1/src" "$PYTHON" "$PUBLISHED_RQ1/src/pipeline.py" stage1 \
    --report-input "$input" --language "$language" \
    --workers "$WORKERS_PER_DATASET" --output "$output/stage1.jsonl" \
    "${common[@]}"
  PYTHONPATH="$PUBLISHED_RQ1/src" "$PYTHON" "$PUBLISHED_RQ1/src/pipeline.py" stage2 \
    --input "$output/stage1.jsonl" --language "$language" \
    --workers "$WORKERS_PER_DATASET" --output "$output/stage2.jsonl"
  PYTHONPATH="$PUBLISHED_RQ1/src" "$PYTHON" "$PUBLISHED_RQ1/src/pipeline.py" stage3 \
    --input "$output/stage2.jsonl" --language "$language" \
    --workers "$WORKERS_PER_DATASET" --output "$output/stage3.jsonl" \
    --request-retries "$REQUEST_RETRIES" \
    --min-output-tokens "$STAGE3_MIN_TOKENS" \
    --context-window-tokens "$CONTEXT_WINDOW_TOKENS" \
    --context-reserve-tokens "$CONTEXT_RESERVE_TOKENS" \
    --retry-timeout-multiplier "$RETRY_TIMEOUT_MULTIPLIER" \
    --adaptive-chunk-workers "$ADAPTIVE_CHUNK_WORKERS" \
    --max-tokens "$STAGE3_MAX_TOKENS" "${common[@]}"
  PYTHONPATH="$PUBLISHED_RQ1/src" "$PYTHON" "$PUBLISHED_RQ1/src/pipeline.py" stage4 \
    --input "$output/stage3.jsonl" --workers "$WORKERS_PER_DATASET" \
    --output "$output/stage4.jsonl"
}

run_dataset ablots java "$SAMPLE_DIR/ablots.jsonl" \
  >"$RUN_DIR/logs/ablots.log" 2>&1 &
pid_ablots=$!
run_dataset ltr java "$SAMPLE_DIR/ltr.jsonl" \
  >"$RUN_DIR/logs/ltr.log" 2>&1 &
pid_ltr=$!
run_dataset swe_bench_lite python "$SAMPLE_DIR/swe_bench_lite.jsonl" \
  >"$RUN_DIR/logs/swe_bench_lite.log" 2>&1 &
pid_swe=$!

failed=0
wait "$pid_ablots" || failed=1
wait "$pid_ltr" || failed=1
wait "$pid_swe" || failed=1
if (( failed )); then
  printf 'At least one dataset failed; inspect %s/logs.\n' "$RUN_DIR" >&2
  exit 1
fi

PYTHONPATH="$PUBLISHED_RQ1/src" "$PYTHON" \
  "$PUBLISHED_RQ1/src/tools/finalize_run.py" --run-dir "$RUN_DIR"

PYTHONPATH="$PUBLISHED_RQ1/src" "$PYTHON" \
  "$PUBLISHED_RQ1/evaluation/evaluate_mentions.py" \
  --reports "$REPORTS" --gold "$GOLD" \
  --predictions "$RUN_DIR/final_code_mentions.jsonl" \
  --output "$RUN_DIR/metrics.json"

printf 'Sample 549 completed: %s\n' "$RUN_DIR"
