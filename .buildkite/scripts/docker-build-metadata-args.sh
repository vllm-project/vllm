#!/bin/bash
# Emit docker build flags for release image provenance metadata.
# Keep this helper best-effort: missing Buildkite metadata should fall back to
# local/default values instead of blocking the Docker build.

# Variant examples: "", "cu135", "ubuntu2404", "xpu".
variant="${1:-}"
variant_suffix="${variant:+-${variant}}"

image_name="${VLLM_DOCKER_IMAGE_NAME:-vllm/vllm-openai}"
staging_repo="${VLLM_STAGING_IMAGE_REPO:-public.ecr.aws/q9t5s3a7/vllm-release-repo}"
build_commit="${VLLM_BUILD_COMMIT:-${BUILDKITE_COMMIT:-unknown}}"
build_pipeline="${VLLM_BUILD_PIPELINE:-${BUILDKITE_PIPELINE_ID:-${BUILDKITE_PIPELINE_SLUG:-local}}}"
build_url="${VLLM_BUILD_URL:-${BUILDKITE_BUILD_URL:-}}"
tag_commit="${BUILDKITE_COMMIT:-${build_commit}}"

if [[ -n "${BUILDKITE:-}" || -n "${BUILDKITE_COMMIT:-}" ]]; then
  release_version="${RELEASE_VERSION:-}"
  if command -v buildkite-agent >/dev/null 2>&1; then
    release_version="${release_version:-$(buildkite-agent meta-data get release-version 2>/dev/null)}"
  fi
  release_version="${release_version#v}"
  release_version="${release_version:-${tag_commit}}"

  staging_image_ref="${staging_repo}:${tag_commit}-$(uname -m)${variant_suffix}"

  if [[ "${variant}" == "rust-frontend" ]]; then
    image_name="${VLLM_DOCKER_IMAGE_NAME:-vllm/vllm-rust-frontend}"
    variant_suffix=""
  fi

  if [[ "${NIGHTLY:-}" == "1" ]]; then
    if [[ -z "${variant}" ]]; then
      image_tag="${image_name}:nightly-${tag_commit}"
    elif [[ "${variant}" == cu* || "${variant}" == efa ]]; then
      # Matches push-nightly-builds.sh, which publishes these as <variant>-nightly-*.
      prefix_variant="${variant%%-*}"
      remaining_variant="${variant#"${prefix_variant}"}"
      image_tag="${image_name}:${prefix_variant}-nightly-${tag_commit}${remaining_variant}"
    else
      image_tag="${image_name}:nightly-${tag_commit}${variant_suffix}"
    fi
  else
    image_tag="${image_name}:v${release_version}${variant_suffix}"
  fi
else
  image_tag="${VLLM_IMAGE_TAG:-local/vllm-openai:dev}"
  staging_image_ref="${image_tag}"
fi

# A second argument selects the Bake target that receives these same values.
bake_target="${2:-}"
emit_arg() {
  if [[ -n "$bake_target" ]]; then
    printf -- "--set %s.args.%s=%s " "$bake_target" "$1" "$2"
    return
  fi
  printf -- "--build-arg %s=%s " "$1" "$2"
}

emit_arg VLLM_BUILD_COMMIT "${build_commit}"
emit_arg VLLM_BUILD_PIPELINE "${build_pipeline}"
emit_arg VLLM_BUILD_URL "${build_url}"
# This is the intended public tag. The final digest is only known after push.
emit_arg VLLM_IMAGE_TAG "${image_tag}"
if [[ -n "$bake_target" ]]; then
  printf -- "--set %s.tags=%s " "$bake_target" "$staging_image_ref"
else
  printf -- "--tag %s " "${staging_image_ref}"
fi
