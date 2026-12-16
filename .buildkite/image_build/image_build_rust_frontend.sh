#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
image="local/vllm-rust-frontend:$BUILDKITE_JOB_ID"

# The test image installs the wheel without the serving image's PATH symlink.
docker run --rm -i --entrypoint sh "$1" -e > "$workdir/vllm-rs" <<'SH'
platlib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
cat "$platlib/vllm/vllm-rs"
SH
test -s "$workdir/vllm-rs"

docker buildx build --load -f docker/Dockerfile --target vllm-rust-frontend \
  --build-arg BUILD_BASE_IMAGE=scratch --build-context "rust-frontend-binary=$workdir" \
  -t "$image" .
docker run --rm "$image" --version
