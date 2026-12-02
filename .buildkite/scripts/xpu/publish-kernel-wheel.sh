#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

readonly BUCKET="vllm-wheels"
readonly PREFIX="xpu"
readonly WHEEL_URL="https://github.com/vllm-project/vllm-xpu-kernels/releases/download/v0.1.18/vllm_xpu_kernels-0.1.18-cp38-abi3-manylinux_2_28_x86_64.whl"
readonly WHEEL_SHA256="8d05ba2ad69988108408fe6e0c0007de21a5c1c915475cce39efbf44252d0a5e"
readonly WHEEL_FILENAME="${WHEEL_URL##*/}"
readonly S3_PREFIX="s3://${BUCKET}/${PREFIX}/"
readonly COMMIT="${BUILDKITE_COMMIT:-}"
readonly DRY_RUN="${DRY_RUN:-0}"

if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
    echo "DRY_RUN must be 0 or 1" >&2
    exit 2
fi
if [[ "$DRY_RUN" == "0" && ! "$COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "BUILDKITE_COMMIT must be a full lowercase commit hash" >&2
    exit 2
fi

work_dir=$(mktemp -d)
trap 'rm -rf "$work_dir"' EXIT

wheel_path="$work_dir/$WHEEL_FILENAME"

curl --fail --location --retry 3 --output "$wheel_path" "$WHEEL_URL"

if command -v sha256sum >/dev/null 2>&1; then
    actual_sha=$(sha256sum "$wheel_path")
else
    actual_sha=$(shasum -a 256 "$wheel_path")
fi
actual_sha=${actual_sha%% *}
if [[ "$actual_sha" != "$WHEEL_SHA256" ]]; then
    printf 'SHA256 mismatch for %s\nExpected: %s\nActual:   %s\n' \
        "$WHEEL_FILENAME" "$WHEEL_SHA256" "$actual_sha" >&2
    exit 1
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "Dry run succeeded; verified $WHEEL_FILENAME"
else
    aws s3 cp "$wheel_path" "$S3_PREFIX"
    aws s3 cp "$S3_PREFIX$WHEEL_FILENAME" \
        "s3://$BUCKET/$COMMIT/$WHEEL_FILENAME"
    echo "Staged XPU kernel wheel for https://wheels.vllm.ai/$COMMIT/xpu/"
fi
