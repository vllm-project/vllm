#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

readonly BUCKET="vllm-wheels"
readonly PREFIX="xpu"
readonly S3_PREFIX="s3://${BUCKET}/${PREFIX}/"
readonly COMMIT="${BUILDKITE_COMMIT:-}"
readonly DRY_RUN="${DRY_RUN:-0}"

# Each entry is: normalized package name, XPU wheel URL, SHA256.
readonly -a WHEELS=(
    "triton https://github.com/intel/intel-xpu-backend-for-triton/releases/download/v3.9.0/triton-3.9.0+xpu-py3-none-any.whl 52ac246a9ba8ec94efbbd632e95df9016c97e527ed5a260b37daa4285f9611f0"
    "vllm-xpu-kernels https://github.com/vllm-project/vllm-xpu-kernels/releases/download/v0.1.18/vllm_xpu_kernels-0.1.18-cp38-abi3-manylinux_2_28_x86_64.whl 8d05ba2ad69988108408fe6e0c0007de21a5c1c915475cce39efbf44252d0a5e"
)

if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
    echo "DRY_RUN must be 0 or 1" >&2
    exit 2
fi
if [[ "$DRY_RUN" == "0" && ! "$COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "BUILDKITE_COMMIT must be a full lowercase commit hash" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

# Keep temporary files under the repository so the Docker Python fallback,
# which mounts the repository at /app, can access them.
work_dir=$(mktemp -d "$PWD/.xpu-wheel-index.XXXXXX")
work_dir=${work_dir#"$PWD"/}
trap 'rm -rf "$work_dir"' EXIT

objects_path="$work_dir/objects.json"
index_output_dir="$work_dir/$PREFIX"
index_generator="$work_dir/generate-nightly-index.py"

wheel_filenames=()
publish_wheel() {
    local url="$1" expected_sha="$2" filename actual_sha wheel_path
    filename="${url##*/}"
    wheel_path="$work_dir/$filename"

    curl --fail --location --retry 3 --output "$wheel_path" "$url"

    if command -v sha256sum >/dev/null 2>&1; then
        actual_sha=$(sha256sum "$wheel_path")
    else
        actual_sha=$(shasum -a 256 "$wheel_path")
    fi
    actual_sha=${actual_sha%% *}
    if [[ "$actual_sha" != "$expected_sha" ]]; then
        echo "SHA256 mismatch for $filename" >&2
        echo "Expected: $expected_sha" >&2
        echo "Actual:   $actual_sha" >&2
        exit 1
    fi
    wheel_filenames+=("$filename")

    if [[ "$DRY_RUN" == "1" ]]; then
        echo "Verified $filename"
    else
        aws s3 cp "$wheel_path" "$S3_PREFIX"
        aws s3 cp "$S3_PREFIX$filename" "s3://$BUCKET/$COMMIT/$filename"
        echo "Staged $filename for https://wheels.vllm.ai/$COMMIT/xpu/"
    fi
}

for wheel in "${WHEELS[@]}"; do
    read -r package url sha256 <<< "$wheel"
    echo "Preparing $package wheel"
    publish_wheel "$url" "$sha256"
done

if [[ "$DRY_RUN" == "1" ]]; then
    {
        separator=''
        printf '{"Contents":['
        for filename in "${wheel_filenames[@]}"; do
            printf '%s{"Key":"%s/%s"}' "$separator" "$PREFIX" "$filename"
            separator=','
        done
        printf ']}\n'
    } > "$objects_path"
else
    aws s3api list-objects-v2 \
        --bucket "$BUCKET" \
        --prefix "$PREFIX/" \
        --delimiter / \
        --output json > "$objects_path"
fi

# Pick Python >= 3.12 locally or use the container fallback.
# shellcheck source=../lib/select-python.sh
source .buildkite/scripts/lib/select-python.sh
select_python

# The index generator only needs stdlib re here. Keep the tracked source intact.
sed 's/import regex as re/import re/' \
    .buildkite/scripts/generate-nightly-index.py > "$index_generator"

# shellcheck disable=SC2086
$PYTHON "$index_generator" \
    --version "$PREFIX" \
    --wheel-dir "$index_output_dir" \
    --current-objects "$objects_path" \
    --output-dir "$work_dir" \
    --comment "Shared XPU wheels"

for wheel in "${WHEELS[@]}"; do
    read -r package url _ <<< "$wheel"
    filename="${url##*/}"
    encoded_filename="${filename//+/%2B}"
    trap 'printf "Generated index or metadata is missing %s for %s\n" "$filename" "$package" >&2' ERR
    grep -Fq "href=\"$package/\"" "$index_output_dir/index.html"
    grep -Fq "href=\"../$encoded_filename\"" \
        "$index_output_dir/$package/index.html"
    grep -Fq "\"filename\": \"$filename\"" \
        "$index_output_dir/$package/metadata.json"
    trap - ERR
done

if [[ "$DRY_RUN" == "1" ]]; then
    echo "Dry run succeeded; generated files:"
    find "$index_output_dir" -type f -print | sort
else
    aws s3 cp --recursive "$index_output_dir/" "$S3_PREFIX" --exclude "index.html"
    aws s3 cp "$index_output_dir/index.html" "${S3_PREFIX}index.html"
    echo "Published shared XPU wheel index to https://wheels.vllm.ai/$PREFIX/"
fi
