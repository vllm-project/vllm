#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Mirror tags just published to Docker Hub to the Hugging Face container registry
# (cr.hf.co/vllm), with uncompressed layers: the registry is Xet-backed, and
# uncompressed layers let it deduplicate what an image shares with previous builds.

set -euo pipefail

# A missing step-level secret would prevent the Docker Hub job from starting.
if [[ -z "${HF_REGISTRY_TOKEN:-}" && -n "${BUILDKITE_JOB_ID:-}" ]]; then
  HF_REGISTRY_TOKEN=$(buildkite-agent secret get VLLM_HF_REGISTRY_TOKEN) || HF_REGISTRY_TOKEN=""
fi

if [ -z "${HF_REGISTRY_TOKEN:-}" ]; then
  echo "HF_REGISTRY_TOKEN not set, skipping the Hugging Face mirror"
  exit 0
fi

SRC_REPO="$1"
TAG="$2"
shift 2  # remaining arguments: other tags of the same image (e.g. v<version> next to latest)
NAME="${SRC_REPO#vllm/}"
NAME="${NAME/-openai/}"
HF_NAMESPACE="${HF_NAMESPACE:-vllm}"
DST_REPO="cr.hf.co/${HF_NAMESPACE}/${NAME}"

echo "${HF_REGISTRY_TOKEN}" | docker login cr.hf.co -u "${HF_NAMESPACE}" --password-stdin

# Pushes don't create the repo, so we create it manually, does nothing if repo exists.
curl -sf -X POST "https://huggingface.co/api/containers/${HF_NAMESPACE}/${NAME}" \
  -H "Authorization: Bearer ${HF_REGISTRY_TOKEN}" -H "Content-Type: application/json" \
  -d '{"private": false}' >/dev/null || true

# A BuildKit container, as the default docker builder cannot write uncompressed layers.
# Fails harmlessly if it already exists (e.g. created by a parallel publish job on the same host).
docker buildx create --name hf-mirror --driver docker-container >/dev/null 2>&1 || true

src="docker.io/${SRC_REPO}:${TAG}"
dst="${DST_REPO}:${TAG}"

# The platforms of the source, so a multi-arch tag stays multi-arch and a
# single-arch one keeps its architecture.
raw=$(docker buildx imagetools inspect --raw "${src}")
if grep -q '"manifests"' <<<"${raw}"; then
  platforms=$(docker buildx imagetools inspect "${src}" --format \
    '{{range .Manifest.Manifests}}{{if ne .Platform.OS "unknown"}}{{.Platform.OS}}/{{.Platform.Architecture}},{{end}}{{end}}')
  platforms="${platforms%,}"
else
  platforms=$(docker buildx imagetools inspect "${src}" --format '{{.Image.OS}}/{{.Image.Architecture}}')
fi

# Push the published image with uncompressed layers
echo "FROM ${src}" | docker buildx build - \
  --builder hf-mirror \
  --platform "${platforms}" \
  --provenance=false \
  --output "type=image,name=${dst},push=true,compression=uncompressed,force-compression=true"

# Other tags of the same image
for tag in "$@"; do
  docker buildx imagetools create -t "${DST_REPO}:${tag}" "${dst}"
done
