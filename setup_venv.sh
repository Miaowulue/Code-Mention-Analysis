#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
REQUIREMENTS="$PROJECT_ROOT/requirements.txt"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is required; install it from https://docs.astral.sh/uv/" >&2
  exit 1
fi

if [ ! -f "$REQUIREMENTS" ]; then
  echo "error: requirements file not found: $REQUIREMENTS" >&2
  exit 1
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "create $VENV_DIR with Python $PYTHON_VERSION"
  uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
else
  echo "reuse $VENV_DIR"
fi

uv pip install --python "$VENV_DIR/bin/python" --requirement "$REQUIREMENTS"
uv pip check --python "$VENV_DIR/bin/python"

if ! command -v ctags >/dev/null 2>&1; then
  echo "warning: ctags is not installed; Java method-Gold extraction will be unavailable" >&2
fi

echo "environment ready: $VENV_DIR"
echo "activate with: source $VENV_DIR/bin/activate"
echo "process datasets with: ./data_processing/process_datasets.sh"
