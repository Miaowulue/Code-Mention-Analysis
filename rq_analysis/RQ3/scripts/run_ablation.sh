#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash rq_analysis/RQ3/scripts/run_ablation.sh [--dry-run] SYSTEM [SYSTEM ...]" >&2
  echo "RQ_VARIANTS may select a paper subset beginning with Raw; use a separate results directory per batch." >&2
  echo "SYSTEM: blia | adaptivebl | flim | kept | cosil | all" >&2
}

rq3_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
analysis_root="${RQ3_ANALYSIS_ROOT:-$(cd "${rq3_root}/../.." && pwd)}"
workspace="${RQ3_WORKSPACE:-$(dirname "${analysis_root}")}"
artifact_root="${CMA_ARTIFACT_ROOT:-${analysis_root}}"
variant_root="${RQ3_VARIANT_ROOT:-${artifact_root}/RQ3/report}"
result_root="${RQ3_RESULTS_ROOT:-${artifact_root}/RQ3/results}"
paper_variants="Raw,No-Mention,Remove-D,Remove-L,Remove-S,Remove-R,Remove-N,Remove-DL,Remove-DLS,Remove-RN"
export RQ_VARIANTS="${RQ_VARIANTS:-$paper_variants}"
export RQ_LEVELS=file
dry_run=0
systems=()

for argument in "$@"; do
  case "${argument}" in
    --dry-run) dry_run=1 ;;
    blia|adaptivebl|flim|kept|cosil) systems+=("${argument}") ;;
    all) systems=(blia adaptivebl flim kept cosil) ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: ${argument}" >&2; usage; exit 2 ;;
  esac
done
if [[ "${#systems[@]}" -eq 0 ]]; then
  usage
  exit 2
fi

require_release() {
  local corpus="$1"
  local manifest="${variant_root}/${corpus}/manifest.json"
  [[ -s "${manifest}" ]] || {
    echo "Missing ${corpus} variant release: ${manifest}" >&2
    echo "Set RQ3_VARIANT_ROOT to prepared variant releases." >&2
    exit 1
  }
  python3 - "${manifest}" "${corpus}" "${paper_variants}" "${RQ_VARIANTS}" <<'PY_GATE'
import json
import sys

path, corpus, paper, selected = sys.argv[1:]
variants = selected.split(",")
if variants[0] != "Raw" or len(variants) != len(set(variants)) or set(variants) - set(paper.split(",")):
    raise SystemExit(f"RQ_VARIANTS must begin with Raw and contain distinct settings from {paper}")
with open(path) as stream:
    manifest = json.load(stream)
if (manifest.get("status") != "complete" or manifest.get("release_gate_pass") is not True
        or manifest.get("rq2_corpus_release_gates", {}).get(corpus, {}).get("status") != "complete"):
    raise SystemExit(f"{path}: incomplete corpus release")
if manifest.get("schema_version") not in {
    "rq3-neutral-removal-dlsran-dla-rn-v3", "rq3-neutral-removal-dlsran-dl-dla-rn-v4",
    "rq3-neutral-removal-dlsran-dl-dls-dla-rn-v5",
}:
    raise SystemExit(f"{path}: unsupported relation schema")
file_variants = manifest.get("variants_by_level", {}).get("file", [])
missing = [v for v in variants if v not in file_variants or v not in manifest.get("variants", [])]
if missing:
    raise SystemExit(f"{path}: missing file-level settings: {', '.join(missing)}")
for variant in variants:
    if variant == "Raw":
        groups = ""
    elif variant == "No-Mention":
        groups = "DLSRANU"
    else:
        groups = variant.removeprefix("Remove-")
    definition = manifest.get("variant_definitions", {}).get(variant, {})
    removed = definition.get("groups_removed")
    if (definition.get("source") != "Raw" or not isinstance(removed, list)
            or sorted(removed) != sorted(groups)):
        raise SystemExit(f"{path}: {variant} must remove {list(groups)} from Raw")
PY_GATE
}

run() {
  printf '[RQ3]'
  printf ' %q' "$@"
  printf '\n'
  if [[ "${dry_run}" -eq 0 ]]; then
    "$@"
  fi
}

run_blia() {
  local root="${workspace}/BLIA"
  export RQ3_LTR_RELEASE="${variant_root}/ltr"
  export RQ3_BLIA_ARTIFACTS="${result_root}/artifacts/blia"
  export RQ3_BLIA_RESULTS="${result_root}/blia"
  run "${root}/.venv/bin/python" "${root}/RQ3/run_ltr_rq3.py" --mode all \
    --projects aspectj,birt,eclipse,jdt,swt,tomcat \
    --project-workers "${RQ3_BLIA_PROJECT_WORKERS:-6}" \
    --report-workers "${RQ3_BLIA_REPORT_WORKERS:-8}" --resume
}

run_adaptivebl() {
  local root="${workspace}/AdaptiveBL"
  export RQ3_ANALYSIS_ROOT="${analysis_root}"
  export RQ3_LTR_RELEASE="${variant_root}/ltr"
  export RQ3_ADAPTIVEBL_ARTIFACTS="${result_root}/artifacts/adaptivebl"
  export RQ3_ADAPTIVEBL_INPUTS="${result_root}/artifacts/adaptivebl/inputs"
  export RQ3_ADAPTIVEBL_RESULTS="${result_root}/adaptivebl"
  run "${root}/.venv-paper/bin/python" "${root}/code_analysis/run_rq3_ablation.py" \
    --projects aspectj,birt,eclipse,jdt,swt,tomcat \
    --project-workers "${RQ3_ADAPTIVEBL_PROJECT_WORKERS:-1}" \
    --workers "${RQ3_ADAPTIVEBL_WORKERS:-8}" --resume
}

run_flim() {
  local root="${workspace}/FLIM"
  export RQ3_ADAPTIVEBL_ARTIFACTS="${result_root}/artifacts/adaptivebl"
  export RQ3_LTR_RELEASE="${variant_root}/ltr"
  export RQ3_FLIM_RESULTS="${result_root}/flim"
  export RQ3_ADAPTIVEBL_RESULTS="${result_root}/adaptivebl"
  export RQ3_FLIM_ARTIFACTS="${result_root}/artifacts/flim"
  export RQ3_FLIM_INPUTS="${result_root}/artifacts/flim/inputs"
  run "${root}/.venv-paper/bin/python" "${root}/reproduction/run_rq3_ablation.py" \
    --gpus "${RQ3_FLIM_GPUS:-0,2,3,4}" --project-workers 4 \
    --report-workers 8 --eval-project-workers 2 --resume
}

run_kept() {
  local root="${workspace}/KEPT"
  local inputs="${result_root}/artifacts/kept/inputs"
  local output="${result_root}/kept"
  local reuse_root="${RQ3_KEPT_REUSE_ROOT:-${result_root}/kept-baseline}"
  local gpus="${RQ3_KEPT_GPUS:-0,2,3,4}"
  run "${root}/.venv/bin/python" "${root}/materialize_rq3_inputs.py" \
    --central-root "${variant_root}/ablots" --output "${inputs}" \
    --projects derby,drools,log4j2,teiid,weld --resume
  run "${root}/.venv/bin/python" "${root}/run_rq3_ablation.py" \
    --input-root "${inputs}" --output-root "${output}" \
    --projects derby,drools,log4j2,teiid,weld \
    --gpus "${gpus}" --stage prepare --resume
  run "${root}/.venv/bin/python" "${root}/verify_rq3_checkpoint_reuse.py" \
    --source-root "${reuse_root}" --output-root "${output}" --install
  run "${root}/.venv/bin/python" "${root}/run_rq3_ablation.py" \
    --input-root "${inputs}" --output-root "${output}" \
    --projects derby,drools,log4j2,teiid,weld \
    --gpus "${gpus}" --stage evaluate \
    --eval-variants "${RQ_VARIANTS}" \
    --eval-workers-per-gpu "${RQ3_KEPT_EVAL_WORKERS_PER_GPU:-1}" \
    --max-concurrent-evals "${RQ3_KEPT_MAX_CONCURRENT_EVALS:-4}" --resume
  run "${root}/.venv/bin/python" "${root}/verify_rq3_checkpoint_reuse.py" \
    --source-root "${reuse_root}" --output-root "${output}" \
    --raw-results-root "${RQ3_KEPT_RAW_RESULTS_ROOT:-${reuse_root}}" \
    --validate-raw-results
  run "${root}/.venv/bin/python" "${root}/run_rq3_ablation.py" \
    --input-root "${inputs}" --output-root "${output}" \
    --projects derby,drools,log4j2,teiid,weld \
    --gpus "${gpus}" --stage summarize --resume
  run "${root}/.venv/bin/python" "${root}/audit_rq3_experiment.py" \
    --central "${variant_root}/ablots" --input-root "${inputs}" \
    --output-root "${output}"
}

run_cosil() {
  local root="${workspace}/CoSIL"
  local inputs="${result_root}/artifacts/cosil/inputs"
  if [[ ! -s "${inputs}/manifest.json" ]]; then
    run "${root}/.venv/bin/python" "${root}/materialize_rq3_inputs.py" \
      --central-root "${variant_root}/swe_bench_lite" --output "${inputs}" \
      --results-root "${result_root}/cosil"
  else
    python3 - "${inputs}" "${variant_root}/swe_bench_lite/manifest.json" "${RQ_VARIANTS}" "${result_root}/cosil" <<'PY_CACHE'
import hashlib
import json
import sys
from pathlib import Path

inputs, release, requested, output = sys.argv[1:]
root = Path(inputs)
cached = json.loads((root / "manifest.json").read_text())
runner = json.loads((root / "file/manifest.json").read_text())
variants = requested.split(",")
if (cached.get("central_manifest_sha256") != hashlib.sha256(Path(release).read_bytes()).hexdigest()
        or cached.get("variants") != variants or runner.get("primary_relation_level") != "file"
        or [v["name"] for v in runner["variants"]] != variants
        or Path(runner["output_root"]).resolve() != Path(output).resolve()):
    raise SystemExit(f"{root}: cached CoSIL inputs differ from this run; use a fresh RQ3_RESULTS_ROOT")
PY_CACHE
  fi
  run "${root}/.venv/bin/python" "${root}/run_rq3_ablation.py" \
    --input-root "${inputs}" --relation-level file --reuse-identical-file-inputs
}

for system in "${systems[@]}"; do
  case "${system}" in
    blia|adaptivebl|flim) require_release ltr ;;
    kept) require_release ablots ;;
    cosil) require_release swe_bench_lite ;;
  esac
done

if [[ "${dry_run}" -eq 0 ]]; then
  mkdir -p "${result_root}"
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

for system in "${systems[@]}"; do
  echo "[RQ3] starting ${system}"
  "run_${system}"
done
