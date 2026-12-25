#!/usr/bin/env bash
# Run the test suite on a throwaway data dir, without secrets or network.
#   scripts/test.sh                              all tests (the model tests load EmbeddingGemma from the HF cache)
#   MEMORIA_SKIP_MODEL_TESTS=1 scripts/test.sh   skip the tests that need the model
# PYTHON overrides the interpreter (default: .venv/bin/python, created by `uv sync`).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PYTHON:-.venv/bin/python}
command -v "$PY" >/dev/null || { echo "no $PY: run \`uv sync\` first (or set PYTHON)" >&2; exit 1; }
data=$(mktemp -d "${TMPDIR:-/tmp}/memoria-test.XXXXXX")
trap 'rm -rf "$data"' EXIT
env -u ANTHROPIC_API_KEY MEMORIA_DATA_DIR="$data" MEMORIA_SECRETS_FILE=/dev/null HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTHONPATH=src "$PY" -m unittest discover -s tests -t . "$@"
