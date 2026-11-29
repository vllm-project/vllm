#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Publish a release Docker image family from ECR to DockerHub.
# Pulls per-arch images, tags with latest and versioned tags, pushes them,
# then creates and pushes multi-arch manifests.

set -euo pipefail

TARGET="${1:-all}"
case "${TARGET}" in
  cuda-13-0 | cuda-13-0-efa | rocm | xpu | cpu | rust-frontend | rust-frontend-nightly | all) ;;
  *)
    echo "Usage: $0 {cuda-13-0|cuda-13-0-efa|rocm|xpu|cpu|rust-frontend|rust-frontend-nightly|all}"
    exit 2
    ;;
esac

target_enabled() {
  [ "${TARGET}" = "all" ] || [ "${TARGET}" = "$1" ]
}

# Mirror a published DockerHub image to vllm/vllm, the short alias of every
# vllm/vllm-openai* repo: alias_vllm <family suffix> <src latest> <src versioned>
# tags vllm/vllm:latest<suffix> and vllm/vllm:v<ver><suffix>. Registry-side copy,
# so the digest is kept as long as the source is a manifest list.
alias_vllm() {
  docker buildx imagetools create -t "vllm/vllm:latest$1" "$2"
  docker buildx imagetools create -t "vllm/vllm:v${RELEASE_VERSION}$1" "$3"
}

# Promote one image family from ECR staging to DockerHub: per-arch tags plus the
# latest and versioned multi-arch manifests. $1 is the tag suffix shared by both
# registries: "" for the default CUDA family, else e.g. "-efa".
publish_image_family() {
  local suffix="$1" arch
  local staging="public.ecr.aws/q9t5s3a7/vllm-release-repo"
  local latest="vllm/vllm-openai:latest${suffix}"
  local versioned="vllm/vllm-openai:v${RELEASE_VERSION}${suffix}"

  for arch in x86_64 aarch64; do
    docker pull "${staging}:${COMMIT}-${arch}${suffix}"
  done

  for arch in x86_64 aarch64; do
    docker tag "${staging}:${COMMIT}-${arch}${suffix}" "vllm/vllm-openai:latest-${arch}${suffix}"
    docker tag "${staging}:${COMMIT}-${arch}${suffix}" "vllm/vllm-openai:v${RELEASE_VERSION}-${arch}${suffix}"
    docker push "vllm/vllm-openai:latest-${arch}${suffix}"
    docker push "vllm/vllm-openai:v${RELEASE_VERSION}-${arch}${suffix}"
  done

  docker manifest rm "${latest}" || true
  docker manifest rm "${versioned}" || true
  docker manifest create "${latest}" \
    "vllm/vllm-openai:latest-x86_64${suffix}" \
    "vllm/vllm-openai:latest-aarch64${suffix}"
  docker manifest create "${versioned}" \
    "vllm/vllm-openai:v${RELEASE_VERSION}-x86_64${suffix}" \
    "vllm/vllm-openai:v${RELEASE_VERSION}-aarch64${suffix}"
  docker manifest push "${latest}"
  docker manifest push "${versioned}"
  alias_vllm "${suffix}" "${latest}" "${versioned}"
}

# Publish an opt-in family all-or-nothing, like the CPU images below: skip when
# neither arch was built, fail on a partial build so it is not silenced.
publish_optional_family() {
  local suffix="$1" arch missing=() present=()
  local staging="public.ecr.aws/q9t5s3a7/vllm-release-repo"

  for arch in x86_64 aarch64; do
    if docker manifest inspect "${staging}:${COMMIT}-${arch}${suffix}" >/dev/null 2>&1; then
      present+=("${arch}")
    else
      missing+=("${arch}")
    fi
  done

  if [ "${#present[@]}" -eq 0 ]; then
    echo "WARNING: no ${suffix} images found in ECR for ${COMMIT}, skipping the ${suffix} publish"
  elif [ "${#missing[@]}" -eq 0 ]; then
    publish_image_family "${suffix}"
  else
    echo "ERROR: partial ${suffix} build (present: ${present[*]}; missing: ${missing[*]})." >&2
    echo "       Refusing to publish to avoid per-arch and multi-arch tags disagreeing." >&2
    exit 1
  fi
}

manifest_digest() {
  docker buildx imagetools inspect "$1" --format '{{json .Manifest.Digest}}' | jq -er .
}

publish_rust_frontend() {
  local tag="$1" hub=vllm/vllm-rust-frontend
  local staging=${VLLM_STAGING_IMAGE_REPO:-public.ecr.aws/q9t5s3a7/vllm-release-repo}
  local arch image_digest index index_digest existing
  local -a sources=() aliases
  if [[ $tag == nightly-* ]]; then
    aliases=(-t "$hub:nightly" -t "vllm/vllm:nightly-rust-frontend")
  else
    aliases=(-t "vllm/vllm:$tag-rust-frontend")
    if [[ $tag =~ ^v[0-9]+(\.[0-9]+){2,}(\.post[0-9]+)?$ ]]; then
      aliases+=(-t "$hub:latest" -t "vllm/vllm:latest-rust-frontend")
    fi
  fi
  for arch in x86_64 aarch64; do
    image_digest=$(buildkite-agent meta-data get "rust-frontend-$arch")
    [[ $image_digest =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "Invalid staged digest for $arch" >&2; return 1; }
    sources+=("$staging@$image_digest")
  done

  aws ecr-public get-login-password --region us-east-1 | docker login --username AWS --password-stdin "${staging%/*}"
  index="$staging:$BUILDKITE_BUILD_ID-rust-frontend"
  docker buildx imagetools create -t "$index" "${sources[@]}"
  index_digest=$(manifest_digest "$index")
  index="$staging@$index_digest"
  docker buildx imagetools inspect "$index" --raw | jq -e \
    --arg amd "${sources[0]##*@}" --arg arm "${sources[1]##*@}" \
    '([.manifests[] | [.platform.os, .platform.architecture, .digest]] | sort)
     == [["linux","amd64",$amd],["linux","arm64",$arm]]'

  # A retry may repair an alias, but must never replace a published version.
  if existing=$(manifest_digest "$hub:$tag" 2>&1); then
    if [[ $existing != "$index_digest" ]]; then
      echo "$hub:$tag already points to $existing, refusing to replace it" >&2
      return 1
    fi
  elif [[ $existing == *"not found"* || $existing == *"manifest unknown"* ]]; then
    docker buildx imagetools create -t "$hub:$tag" "$index"
  else
    echo "$existing" >&2
    return 1
  fi
  test "$(manifest_digest "$hub:$tag")" = "$index_digest"
  docker buildx imagetools create "${aliases[@]}" "$hub@$index_digest"
}

if [[ $TARGET == rust-frontend-nightly ]]; then
  publish_rust_frontend "nightly-$BUILDKITE_COMMIT"
  exit 0
fi

RELEASE_VERSION=$(buildkite-agent meta-data get release-version --default "" | sed 's/^v//')
if [ -z "${RELEASE_VERSION}" ]; then
  echo "ERROR: release-version metadata not set"
  exit 1
fi

COMMIT="$BUILDKITE_COMMIT"

echo "========================================"
echo "Publishing ${TARGET} release images v${RELEASE_VERSION}"
echo "  Commit: ${COMMIT}"
echo "========================================"

# Login to ECR to pull staging images
if [[ $TARGET != rust-frontend ]]; then
  aws ecr-public get-login-password --region us-east-1 | \
    docker login --username AWS --password-stdin public.ecr.aws/q9t5s3a7
fi

# ---- CUDA (default: 13.0) ----

if target_enabled cuda-13-0; then
  publish_image_family ""

  ZSTD_DIGEST=$(docker buildx imagetools inspect \
    "public.ecr.aws/q9t5s3a7/vllm-release-repo:${COMMIT}-x86_64" \
    --format '{{json .Manifest.Digest}}' | tr -d '"')
  .buildkite/scripts/publish-zstd-image.sh \
    "public.ecr.aws/q9t5s3a7/vllm-release-repo@${ZSTD_DIGEST}" \
    "vllm/vllm-openai:v${RELEASE_VERSION}-x86_64-zstd"
fi

# ---- AWS EFA variant (docker/Dockerfile.efa) ----
# No cu135 entry: Rubin CUDA 13.5 is nightly-only and is not promoted to
# DockerHub for the base variant either.

if target_enabled cuda-13-0-efa; then
  publish_optional_family "-efa"
fi

# ---- ROCm ----
# Copied from ECR (publish.sh) to vllm/vllm-openai-rocm and its short name vllm/vllm-rocm.
# The default stack (rocm) also owns the plain :latest / :v<ver> tags.

# pin_rocm <ref>  — <ref>@<digest>, so what was checked is what is published
pin_rocm() {
  local d
  d=$(docker buildx imagetools inspect "$1" | awk '$1 == "Digest:" { print $2; exit }')
  [[ $d =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "cannot resolve the digest of $1" >&2; return 1; }
  echo "$1@$d"
}

publish_rocm_stack() {
  local v s sfx img base ver ecr=public.ecr.aws/q9t5s3a7/vllm-release-repo:${COMMIT} hub=vllm/vllm-openai-rocm short=vllm/vllm-rocm
  v=$(buildkite-agent meta-data get "rocm-$1-variant")
  img=$(pin_rocm "$ecr-$v")
  base=$(pin_rocm "$ecr-$v-base")
  # Another build of this commit (e.g. a branch push) may have retagged it with its own version.
  ver=$(docker buildx imagetools inspect "$img" \
    --format '{{index .Image.Config.Labels "org.opencontainers.image.version"}}')
  if [[ ${ver%%+*} != "$RELEASE_VERSION" ]]; then
    echo "ERROR: $img is version '$ver', not $RELEASE_VERSION" >&2
    exit 1
  fi
  sfx=("-$v"); if [[ $1 == rocm ]]; then sfx+=(""); fi
  # One create per image tags every repo: copying the single-arch result again
  # (alias_vllm) would wrap it in a new manifest list with a different digest.
  for s in "${sfx[@]}"; do
    docker buildx imagetools create -t "$hub:latest$s" -t "$hub:v${RELEASE_VERSION}$s" \
      -t "$short:latest$s" -t "$short:v${RELEASE_VERSION}$s" \
      -t "vllm/vllm:latest${s:--rocm}" -t "vllm/vllm:v${RELEASE_VERSION}${s:--rocm}" "$img"
    docker buildx imagetools create -t "$hub:latest$s-base" -t "$hub:v${RELEASE_VERSION}$s-base" \
      -t "$short:latest$s-base" -t "$short:v${RELEASE_VERSION}$s-base" "$base"
  done
}

if target_enabled rocm; then
  publish_rocm_stack rocm
fi

# ---- XPU ----

if target_enabled xpu; then
  XPU_TAG=public.ecr.aws/q9t5s3a7/vllm-release-repo:${COMMIT}-x86_64-xpu
  docker pull "${XPU_TAG}"

  # vllm/vllm-xpu is the short name of vllm/vllm-openai-xpu, with the same tags.
  for repo in vllm/vllm-openai-xpu vllm/vllm-xpu; do
    docker tag "${XPU_TAG}" "${repo}:latest-x86_64"
    docker tag "${XPU_TAG}" "${repo}:v${RELEASE_VERSION}-x86_64"
    docker push "${repo}:latest-x86_64"
    docker push "${repo}:v${RELEASE_VERSION}-x86_64"

    docker manifest rm "${repo}:latest" || true
    docker manifest rm "${repo}:v${RELEASE_VERSION}" || true
    docker manifest create "${repo}:latest" "${repo}:latest-x86_64" --amend
    docker manifest create "${repo}:v${RELEASE_VERSION}" "${repo}:v${RELEASE_VERSION}-x86_64" --amend
    docker manifest push "${repo}:latest"
    docker manifest push "${repo}:v${RELEASE_VERSION}"
  done
  alias_vllm -xpu vllm/vllm-openai-xpu:latest "vllm/vllm-openai-xpu:v${RELEASE_VERSION}"
fi

# ---- CPU ----
# CPU images are behind separate block steps and may not have been built.
# All-or-nothing: inspect both arches first, then either publish everything
# (per-arch + multi-arch manifest) or skip everything. Publishing only one
# arch would leave `:latest-x86_64` pointing at the new release while the
# `:latest` multi-arch manifest still resolves to the previous release.

if target_enabled cpu; then
  CPU_X86_TAG=public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo:${COMMIT}-x86_64
  CPU_ARM_TAG=public.ecr.aws/q9t5s3a7/vllm-arm64-cpu-release-repo:${COMMIT}-arm64

  CPU_X86_AVAILABLE=false
  CPU_ARM_AVAILABLE=false
  docker manifest inspect "${CPU_X86_TAG}" >/dev/null 2>&1 && CPU_X86_AVAILABLE=true
  docker manifest inspect "${CPU_ARM_TAG}" >/dev/null 2>&1 && CPU_ARM_AVAILABLE=true

  if [ "$CPU_X86_AVAILABLE" = "true" ] && [ "$CPU_ARM_AVAILABLE" = "true" ]; then
    docker pull "${CPU_X86_TAG}"
    docker tag "${CPU_X86_TAG}" vllm/vllm-openai-cpu:latest-x86_64
    docker tag "${CPU_X86_TAG}" "vllm/vllm-openai-cpu:v${RELEASE_VERSION}-x86_64"
    docker push vllm/vllm-openai-cpu:latest-x86_64
    docker push "vllm/vllm-openai-cpu:v${RELEASE_VERSION}-x86_64"

    docker pull "${CPU_ARM_TAG}"
    docker tag "${CPU_ARM_TAG}" vllm/vllm-openai-cpu:latest-arm64
    docker tag "${CPU_ARM_TAG}" "vllm/vllm-openai-cpu:v${RELEASE_VERSION}-arm64"
    docker push vllm/vllm-openai-cpu:latest-arm64
    docker push "vllm/vllm-openai-cpu:v${RELEASE_VERSION}-arm64"

    docker manifest rm vllm/vllm-openai-cpu:latest || true
    docker manifest rm "vllm/vllm-openai-cpu:v${RELEASE_VERSION}" || true
    docker manifest create vllm/vllm-openai-cpu:latest vllm/vllm-openai-cpu:latest-x86_64 vllm/vllm-openai-cpu:latest-arm64
    docker manifest create "vllm/vllm-openai-cpu:v${RELEASE_VERSION}" "vllm/vllm-openai-cpu:v${RELEASE_VERSION}-x86_64" "vllm/vllm-openai-cpu:v${RELEASE_VERSION}-arm64"
    docker manifest push vllm/vllm-openai-cpu:latest
    docker manifest push "vllm/vllm-openai-cpu:v${RELEASE_VERSION}"
    alias_vllm -cpu vllm/vllm-openai-cpu:latest "vllm/vllm-openai-cpu:v${RELEASE_VERSION}"
  elif [ "$CPU_X86_AVAILABLE" = "false" ] && [ "$CPU_ARM_AVAILABLE" = "false" ]; then
    echo "WARNING: Neither CPU image found in ECR, skipping CPU publish (ensure block-cpu-release-image-build and block-arm64-cpu-release-image-build were unblocked and the builds finished pushing)"
  else
    # Partial state: one arch built, the other did not. Fail loudly rather than
    # ship a Docker Hub state where `:latest-${arch}` and `:latest` (multi-arch)
    # disagree on which release they point at.
    echo "ERROR: Partial CPU build detected (x86_64=${CPU_X86_AVAILABLE}, arm64=${CPU_ARM_AVAILABLE})."
    echo "       Refusing to publish to avoid split-tag drift between per-arch and multi-arch tags."
    echo "       Re-run the missing CPU build and retry, or manually publish if a single-arch release is intended."
    exit 1
  fi
fi

if target_enabled rust-frontend; then
  publish_rust_frontend "v${RELEASE_VERSION}"
fi

echo ""
echo "Successfully published ${TARGET} release images for v${RELEASE_VERSION}"
