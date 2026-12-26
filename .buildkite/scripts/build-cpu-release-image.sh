#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

image=$1
shift
pipeline=${BUILDKITE_PIPELINE_ID:-${BUILDKITE_PIPELINE_SLUG:-local}}
args=(--progress plain -f docker/Dockerfile.cpu
      --build-arg max_jobs=16 --build-arg GIT_REPO_CHECK=1 "$@")

# Both targets share the cached installation. Only the release target emits an
# image, so its provenance describes the original Dockerfile and base images.
version=$(docker build "${args[@]}" --target vllm-version \
  --output type=tar,dest=- . | tar -xOf - vllm-version.txt)

docker build "${args[@]}" --target vllm-openai --tag "$image" \
  --build-arg VLLM_VERSION="${version:?}" \
  --build-arg VLLM_BUILD_COMMIT="${BUILDKITE_COMMIT:?}" \
  --build-arg VLLM_BUILD_PIPELINE="$pipeline" \
  --build-arg VLLM_BUILD_URL="${BUILDKITE_BUILD_URL:-}" .

# Check the final image even if the installation wasn't served from cache.
installed=$(docker run --rm --pull=never --network none --entrypoint python "$image" \
  -c 'from importlib.metadata import version; print(version("vllm") or "unknown")')
if [[ "$installed" != "$version" ]]; then
  echo "Expected vLLM $version in $image, found $installed" >&2
  exit 1
fi
