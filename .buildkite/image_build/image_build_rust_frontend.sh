#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

artifact_dir=artifacts/rust-frontend/$(uname -m)
mkdir -p "$artifact_dir"
image="local/vllm-rust-frontend:$BUILDKITE_JOB_ID"

# The test image installs the wheel without the serving image's PATH symlink.
docker run --rm -i --entrypoint sh "$1" -e > "$artifact_dir/vllm-rs" <<'SH'
platlib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
cat "$platlib/vllm/vllm-rs"
SH
test -s "$artifact_dir/vllm-rs"

docker buildx build --load -f docker/Dockerfile --target vllm-rust-frontend \
  --build-arg BUILD_BASE_IMAGE=scratch --build-context "rust-frontend-binary=$artifact_dir" \
  -t "$image" .
docker run --rm "$image" --version
