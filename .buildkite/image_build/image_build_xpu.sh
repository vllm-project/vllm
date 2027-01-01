#!/bin/bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <registry> <repo> <commit>"
  exit 1
fi

REGISTRY=$1
REPO=$2
BUILDKITE_COMMIT=$3
IMAGE="$REGISTRY/$REPO:$BUILDKITE_COMMIT-xpu"

# Retry registry errors as in .buildkite/scripts/rocm/build.sh, but not missing images.
image_digest() {
  local output digest attempt
  for attempt in 1 2 3; do
    if output=$(docker buildx imagetools inspect "$1" 2>&1); then
      digest=$(awk '$1 == "Digest:" { print $2; exit }' <<<"$output")
      if [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo "$digest"
        return 0
      fi
    elif grep -qiE 'manifest unknown|no such manifest|name unknown|manifest for .* not found|: not found' <<<"$output"; then
      return 1
    fi
    echo "Failed to inspect $1 (attempt $attempt/3): $output" >&2
    (( attempt == 3 )) || sleep 5
  done
  return 2
}

# authenticate with AWS ECR
aws ecr-public get-login-password --region us-east-1 | docker login --username AWS --password-stdin "$REGISTRY" || true
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 936637512419.dkr.ecr.us-east-1.amazonaws.com || true

publish_base=false
if [[ ${BUILDKITE_PULL_REQUEST:-} == false && ${BUILDKITE_BRANCH:-} == "${BUILDKITE_PIPELINE_DEFAULT_BRANCH:-main}" ]]; then
  publish_base=true
fi

build_dpclang_image() (
  local context=${DPCLANG_BUILD_CONTEXT:-}
  local run_id=${DPCLANG_ARTIFACT_RUN_ID:-41099398586}
  local wheel_dir=${DPCLANG_WHEEL_DIR:-Torch-XPU-Wheel-5950-41099398586-1-dpclang}
  local api=https://api.github.com/repos/intel/torch-xpu-ops/actions
  local token=${DPCLANG_GITHUB_TOKEN:-}
  local artifacts artifact artifact_id archive

  if [[ -z $context ]]; then
    if [[ -z $token && ${BUILDKITE_BRANCH:-} == add_dpclang_nightly &&
          ${BUILDKITE_PULL_REQUEST:-} == false && ${NIGHTLY:-} == 1 ]]; then
      if ! token=$(buildkite-agent secret get DPCLANG_GITHUB_TOKEN) || [[ -z $token ]]; then
        echo "Unable to read the Buildkite secret DPCLANG_GITHUB_TOKEN" >&2
        return 1
      fi
    fi
    if [[ -z $token ]]; then
      echo "Set DPCLANG_GITHUB_TOKEN for artifact downloads or DPCLANG_BUILD_CONTEXT for pre-downloaded artifacts" >&2
      return 1
    fi
    context=$(mktemp -d)
    trap 'rm -rf -- "$context"' EXIT
    artifacts=$(curl -fsS --retry 3 --header @- "$api/runs/$run_id/artifacts?per_page=100" \
      <<< "Authorization: Bearer $token")
    archive="$context/artifact.zip"
    for artifact in dpclang "$wheel_dir"; do
      if ! artifact_id=$(jq -er --arg name "$artifact" \
        '.artifacts[] | select(.name == $name and .expired == false) | .id' <<< "$artifacts"); then
        echo "Artifact $artifact is missing or expired in Intel CI run $run_id" >&2
        return 1
      fi
      echo "Downloading $artifact from Intel CI run $run_id"
      curl -fsSL --retry 3 --header @- --output "$archive" "$api/artifacts/$artifact_id/zip" \
        <<< "Authorization: Bearer $token"
      unzip -q "$archive" -d "$context/$artifact"
      rm -- "$archive"
    done
  fi

  if [[ ! -f $context/dpclang/install-dpclang.tgz ]] ||
      ! compgen -G "$context/$wheel_dir/torch-*.whl" > /dev/null ||
      ! compgen -G "$context/$wheel_dir/triton_xpu-*.whl" > /dev/null; then
    echo "Missing compiler or wheel artifacts in $context (wheel directory: $wheel_dir)" >&2
    return 1
  fi
  docker buildx build --file docker/Dockerfile.dpclang --target vllm-ci --load \
    --build-context vllm-source=. \
    --build-arg "BUILDKITE_COMMIT=$BUILDKITE_COMMIT" \
    --build-arg "WHEEL_DIR=$wheel_dir" \
    --tag "$IMAGE" --progress plain "$context"
  docker push "$IMAGE"
)

build_xpu_image() {
  local image_exists=false base_key base_image base_digest="" metadata_file status

  if image_digest "$IMAGE" > /dev/null; then
    echo "Image found"
    image_exists=true
  else
    status=$?
    (( status == 1 )) || return "$status"
    echo "Image not found, proceeding with build..."
  fi

  # Main still needs to publish the base if the final image already exists.
  if [[ $image_exists == true && $publish_base == false ]]; then
    return
  fi

  if [[ ${BUILDKITE_BRANCH:-} == add_dpclang_nightly ||
        ( ${BUILDKITE_BRANCH:-} == wendyliu235:add_dpclang_nightly &&
          ${BUILDKITE_PULL_REQUEST:-} == 78196 ) ]]; then
    build_dpclang_image
    return
  fi

  # Hash only the base stage, not the application stages.
  base_key=$(
    { awk '
        /^FROM[[:space:]]/ {
          if (in_base) exit
          seen_from = 1
          if ($0 ~ /[[:space:]]AS[[:space:]]vllm-base[[:space:]]*$/) in_base = 1
        }
        !seen_from && /^ARG[[:space:]]/ { print }
        in_base { print }
        END {
          if (!in_base) {
            print "Missing vllm-base stage in docker/Dockerfile.xpu" > "/dev/stderr"
            exit 1
          }
        }
      ' docker/Dockerfile.xpu && printf 'linux/amd64\n'; } |
      sha256sum | cut -c1-32
  )
  base_image="$REGISTRY/$REPO:xpu-base-$base_key"
  if base_digest=$(image_digest "$base_image"); then
    echo "XPU base image found: $base_image@$base_digest"
  else
    status=$?
    (( status == 1 )) || return "$status"
    if [[ $publish_base == true ]]; then
      # Only main publishes a shared base; PRs build it locally on a miss.
      echo "Building and publishing $base_image"
      metadata_file=$(mktemp)
      docker buildx build --file docker/Dockerfile.xpu --target vllm-base \
        --tag "$base_image" --push --metadata-file "$metadata_file" --progress plain . || {
        status=$?
        rm -f "$metadata_file"
        return "$status"
      }
      base_digest=$(awk -F'"' '$2 == "containerimage.digest" {print $4; exit}' "$metadata_file")
      rm -f "$metadata_file"
      if [[ ! $base_digest =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo "Cannot resolve the pushed XPU base image digest" >&2
        return 1
      fi
      echo "Published $base_image@$base_digest"
    else
      echo "XPU base image not found; building from the Dockerfile"
    fi
  fi

  if [[ $image_exists == true ]]; then
    return
  fi

  if [[ -n $base_digest ]]; then
    # Pin the base so later tag updates cannot change this build.
    docker buildx bake \
      --file docker/docker-bake-xpu.hcl --load \
      --set vllm-openai.args.max_jobs=16 \
      --set "vllm-openai.args.buildkite_commit=$BUILDKITE_COMMIT" \
      --set "vllm-openai.tags=$IMAGE" \
      --set "vllm-openai.contexts.vllm-base=docker-image://$base_image@$base_digest" \
      --progress plain vllm-openai
  else
    docker build \
      --file docker/Dockerfile.xpu \
      --build-arg max_jobs=16 \
      --build-arg "buildkite_commit=$BUILDKITE_COMMIT" \
      --tag "$IMAGE" \
      --progress plain .
  fi
  docker push "$IMAGE"
}

build_xpu_image
.buildkite/scripts/annotate-image-build.sh "$IMAGE"
