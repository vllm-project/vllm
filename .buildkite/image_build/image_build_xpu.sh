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
kernel_nightly="${VLLM_XPU_KERNEL_NIGHTLY:-0}"
build_context_args=()
bake_context_args=()
case "$kernel_nightly" in
  0|1) ;;
  *)
    echo "VLLM_XPU_KERNEL_NIGHTLY must be 0 or 1, got: $kernel_nightly" >&2
    exit 1
    ;;
esac

if [[ "$kernel_nightly" == "1" ]]; then
  : "${BUILDKITE_JOB_ID:?Kernel nightly requires a Buildkite job}"
  # Invalidate a previous successful attempt before retrying this step.
  buildkite-agent meta-data set xpu-kernel-nightly-image pending
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    export UV_INSTALL_DIR="$HOME/.local/bin"
    curl --fail --show-error --silent --location --retry 3 \
      https://astral.sh/uv/0.11.1/install.sh | sh
  fi
  kernel_tmp_dir="$(mktemp -d)"
  cleanup_kernel_nightly() {
    status=$?
    rm -f "$kernel_tmp_dir/report.json" "$kernel_tmp_dir/selection.txt" "$kernel_tmp_dir/xpu.txt"
    rmdir "$kernel_tmp_dir"
    return "$status"
  }
  trap cleanup_kernel_nightly EXIT
  uv run --isolated --no-project --python 3.12 --with pip --with packaging \
    python - "$kernel_tmp_dir" "${VLLM_XPU_KERNEL_VERSION:-}" <<'PY'
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from packaging.utils import parse_wheel_filename
from packaging.version import Version

directory = Path(sys.argv[1])
requested = sys.argv[2]
requirement = "vllm-xpu-kernels"
if requested:
    if not Version(requested).is_devrelease:
        sys.exit("VLLM_XPU_KERNEL_VERSION must be a development version")
    requirement += f"=={requested}"
subprocess.run(
    [sys.executable, "-m", "pip", "--isolated", "install", "--dry-run",
     "--ignore-installed", "--pre", "--no-deps", "--only-binary=:all:",
     "--retries", "10", "--timeout", "120",
     "--index-url",
     "https://vllm-project.github.io/vllm-xpu-kernels/whl/nightly/",
     "--report", str(directory / "report.json"), requirement],
    check=True,
)
report = json.loads((directory / "report.json").read_text())
items = report["install"]
if len(items) != 1:
    sys.exit("Expected exactly one kernel wheel")
item = items[0]
url = item["download_info"]["url"]
wheel = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
name, version, _, _ = parse_wheel_filename(wheel)
sha256 = item["download_info"]["archive_info"]["hashes"]["sha256"]
if (name != "vllm-xpu-kernels" or not version.is_devrelease
        or str(version) != item["metadata"]["version"]
        or urlsplit(url).scheme != "https"
        or not re.fullmatch(r"[0-9a-f]{64}", sha256)):
    sys.exit("Invalid kernel nightly wheel metadata")
(directory / "selection.txt").write_text(
    "\n".join([wheel, str(version), url, sha256]) + "\n"
)
PY
  mapfile -t selection < "$kernel_tmp_dir/selection.txt"
  wheel_name="${selection[0]}"
  kernel_version="${selection[1]}"
  wheel_url="${selection[2]}"
  wheel_sha256="${selection[3]}"
  IMAGE="$REGISTRY/$REPO:${BUILDKITE_COMMIT}-kernel-${wheel_sha256:0:12}-${BUILDKITE_JOB_ID}-xpu"
  mkdir -p build/xpu-kernel-wheel
  info_file="build/xpu-kernel-wheel/kernel-wheel-info.txt"
  printf 'wheel=%s\nversion=%s\nurl=%s\nsha256=%s\nimage=%s\n' \
    "$wheel_name" "$kernel_version" "$wheel_url" "$wheel_sha256" "$IMAGE" \
    | tee "$info_file"
  buildkite-agent artifact upload "$info_file"
  annotate_kernel_wheel() {
    printf "### XPU Kernel Nightly: %s\n\nWheel: \`%s\`\n\nVersion: \`%s\`\n\n[Download wheel](%s)\n\nSHA256: \`%s\`\n\nImage: \`%s\`\n" \
      "$1" "$wheel_name" "$kernel_version" "$wheel_url" "$wheel_sha256" "$IMAGE" \
      | buildkite-agent annotate --style info --context "kernel-nightly-${BUILDKITE_JOB_ID}"
  }
  annotate_kernel_wheel "selected; image not yet published"
  if [[ "$(grep -Ec '^vllm[-_]xpu[-_]kernels==' requirements/xpu.txt)" != "1" ]]; then
    echo "Expected exactly one vllm-xpu-kernels pin in requirements/xpu.txt" >&2
    exit 1
  fi
  sed -E \
    "s|^vllm[-_]xpu[-_]kernels==.*$|vllm-xpu-kernels @ ${wheel_url}#sha256=${wheel_sha256}|" \
    requirements/xpu.txt > "$kernel_tmp_dir/xpu.txt"
  build_context_args=(--build-context "xpu-requirements=$kernel_tmp_dir")
  bake_context_args=(--set "vllm-openai.contexts.xpu-requirements=$kernel_tmp_dir")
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
if [[ "$kernel_nightly" == "0" && ${BUILDKITE_PULL_REQUEST:-} == false && ${BUILDKITE_BRANCH:-} == "${BUILDKITE_PIPELINE_DEFAULT_BRANCH:-main}" ]]; then
  publish_base=true
fi

build_xpu_image() {
  local image_exists=false base_key base_image base_digest="" metadata_file status

  if [[ "$kernel_nightly" == "1" ]]; then
    echo "Building kernel nightly image"
  elif image_digest "$IMAGE" > /dev/null; then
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
      "${bake_context_args[@]}" \
      --set "vllm-openai.tags=$IMAGE" \
      --set "vllm-openai.contexts.vllm-base=docker-image://$base_image@$base_digest" \
      --progress plain vllm-openai
  else
    docker build \
      --file docker/Dockerfile.xpu \
      "${build_context_args[@]}" \
      --build-arg max_jobs=16 \
      --build-arg "buildkite_commit=$BUILDKITE_COMMIT" \
      --tag "$IMAGE" \
      --progress plain .
  fi
  if [[ "$kernel_nightly" == "1" ]]; then
    docker run --rm --env "EXPECTED_KERNEL_VERSION=${kernel_version}" \
      --entrypoint /bin/bash "$IMAGE" -c '
        set -eo pipefail
        uv pip show vllm-xpu-kernels | grep -Fx "Version: $EXPECTED_KERNEL_VERSION"
        /opt/venv/bin/python -c "import torch; import vllm_xpu_kernels._C"
      '
  fi
  docker push "$IMAGE"
}

build_xpu_image
if [[ "$kernel_nightly" == "1" ]]; then
  annotate_kernel_wheel "image verified and published"
  buildkite-agent meta-data set xpu-kernel-nightly-image "$IMAGE"
fi

.buildkite/scripts/annotate-image-build.sh "$IMAGE"
