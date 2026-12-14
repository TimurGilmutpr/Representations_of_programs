#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

EXCLUDES=(
    IR2Vec
    SVF
    code2vec
    ml-guided-static-analysis
    dataset
    generated_data
    .git
    .venv
    venv
    __pycache__
    .ipynb_checkpoints
)

autopep8 \
    --in-place \
    --recursive \
    --max-line-length=88 \
    --exclude="$(IFS=,; echo "${EXCLUDES[*]}")" \
    .