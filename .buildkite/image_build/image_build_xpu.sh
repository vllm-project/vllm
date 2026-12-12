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
IMAGE_BUILT=0

if [[ -n "${VLLM_WHEEL_URL:-}" && -z "${VLLM_WHEEL_VERSION:-}" ]]; then
  echo "VLLM_WHEEL_VERSION is required when VLLM_WHEEL_URL is set" >&2
  exit 1
fi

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

build_xpu_image() {
  local image_exists=false base_key base_image base_digest="" metadata_file status

  if image_digest "$IMAGE" > /dev/null; then
    echo "Image found"
    docker pull "$IMAGE"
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
      --set "vllm-openai.args.VLLM_WHEEL_URL=${VLLM_WHEEL_URL:-}" \
      --set "vllm-openai.tags=$IMAGE" \
      --set "vllm-openai.contexts.vllm-base=docker-image://$base_image@$base_digest" \
      --progress plain vllm-openai
  else
    docker build \
      --file docker/Dockerfile.xpu \
      --build-arg max_jobs=16 \
      --build-arg "buildkite_commit=$BUILDKITE_COMMIT" \
      --build-arg "VLLM_WHEEL_URL=${VLLM_WHEEL_URL:-}" \
      --tag "$IMAGE" \
      --progress plain .
  fi
  IMAGE_BUILT=1
}

build_xpu_image
VLLM_VERSION=$(docker run --rm --entrypoint /opt/venv/bin/python "$IMAGE" \
  -c 'import importlib.metadata; print(importlib.metadata.version("vllm"))')
if [[ -n "${VLLM_WHEEL_VERSION:-}" && "$VLLM_VERSION" != "$VLLM_WHEEL_VERSION" ]]; then
  echo "Installed vLLm version $VLLM_VERSION does not match expected $VLLM_WHEEL_VERSION" >&2
  exit 1
fi
if [[ "$IMAGE_BUILT" == "1" ]]; then
  docker push "$IMAGE"
fi
WHEEL_COMMIT="${VLLM_WHEEL_COMMIT:-$(python3 -c 'import re, sys; match = re.search(r"\+g([0-9a-f]{7,40})", sys.argv[1]); print(match.group(1) if match else "unknown")' "$VLLM_VERSION")}"

if command -v buildkite-agent >/dev/null 2>&1; then
  if ! printf '### Installed XPU vLLM wheel\n\n- **Version:** \140%s\140\n- **Wheel source commit:** [\140%s\140](https://github.com/vllm-project/vllm/commit/%s)\n- **Image:** \140%s\140\n' \
    "$VLLM_VERSION" "$WHEEL_COMMIT" "$WHEEL_COMMIT" "$IMAGE" \
    | buildkite-agent annotate --append --style info --context xpu-installed-wheel; then
    echo "warning: failed to annotate the installed XPU vLLM wheel"
  fi
fi

.buildkite/scripts/annotate-image-build.sh "$IMAGE"
