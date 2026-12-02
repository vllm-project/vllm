#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

readonly BUCKET="vllm-wheels"
readonly PREFIX="xpu"
readonly S3_PREFIX="s3://${BUCKET}/${PREFIX}/"
readonly DRY_RUN="${DRY_RUN:-0}"

if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
    echo "DRY_RUN must be 0 or 1" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

# Keep temporary files accessible to the Docker Python fallback.
work_dir=$(mktemp -d .xpu-wheel-index.XXXXXX)
trap 'rm -rf "$work_dir"' EXIT

objects_path="$work_dir/objects.json"
index_output_dir="$work_dir/$PREFIX"
index_generator="$work_dir/generate-nightly-index.py"

aws s3api list-objects-v2 \
    --bucket "$BUCKET" \
    --prefix "$PREFIX/" \
    --delimiter / \
    --output json > "$objects_path"

# shellcheck source=../lib/select-python.sh
source .buildkite/scripts/lib/select-python.sh
select_python
sed 's/import regex as re/import re/' \
    .buildkite/scripts/generate-nightly-index.py > "$index_generator"

# shellcheck disable=SC2086
$PYTHON "$index_generator" --version "$PREFIX" --current-objects "$objects_path" \
    --output-dir "$work_dir" --wheel-dir "$index_output_dir" --comment "Shared XPU wheels"

if [[ ! -s "$index_output_dir/index.html" ]]; then
    echo "No wheel index generated for $S3_PREFIX" >&2
    exit 1
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "Dry run succeeded; generated files:"
    find "$index_output_dir" -type f -print | sort
else
    aws s3 cp --recursive "$index_output_dir/" "$S3_PREFIX" --exclude "index.html"
    aws s3 cp "$index_output_dir/index.html" "${S3_PREFIX}index.html"
    echo "Published shared XPU wheel index to https://wheels.vllm.ai/$PREFIX/"
fi
