#!/usr/bin/env bash
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${EXAMPLE_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
MODEL="${NNVIZ_MODEL:-gpt2-small}"
TEXT="The quick brown fox jumps over the lazy dog."

cd "${REPO_ROOT}"
export PYTHONHASHSEED=0
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false

# Curated examples always use the deterministic rule-based analysis.
unset NN_VIZ_LLM_API_KEY

"${PYTHON_BIN}" -m nnviz.probe \
  --model "${MODEL}" \
  --text "${TEXT}" \
  --out "${EXAMPLE_DIR}/out.json"

"${PYTHON_BIN}" -m nnviz.analyze \
  --in "${EXAMPLE_DIR}/out.json" \
  --out "${EXAMPLE_DIR}/out.json"

"${PYTHON_BIN}" -m nnviz.render \
  --in "${EXAMPLE_DIR}/out.json" \
  --out "${EXAMPLE_DIR}/fig" \
  --format svg,pdf,tex

"${PYTHON_BIN}" -m nnviz.report \
  --in "${EXAMPLE_DIR}/out.json" \
  --out "${EXAMPLE_DIR}/report.html"

if ! command -v pdftoppm >/dev/null 2>&1; then
  echo "pdftoppm is required to regenerate fig.png" >&2
  exit 1
fi

pdftoppm \
  -png \
  -r 180 \
  -singlefile \
  "${EXAMPLE_DIR}/fig.pdf" \
  "${EXAMPLE_DIR}/fig"
