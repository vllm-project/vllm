#!/bin/bash
set -euo pipefail

# replace invalid characters in Docker image tags and truncate to 128 chars
clean_docker_tag() {
    local input="$1"
    echo "$input" | sed 's/[^a-zA-Z0-9._-]/_/g' | cut -c1-128
}

print_usage_and_exit() {
    echo "Usage: $0 <registry> <repo> <commit> <branch> <image_tag> [<image_tag_latest>]"
    exit 1
}

print_instance_info() {
    echo ""
    echo "=== Debug: Instance Information ==="
    # Get IMDSv2 token
    if TOKEN=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" \
            -H "X-aws-ec2-metadata-token-ttl-seconds: 21600" 2>/dev/null); then
        AMI_ID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
            http://169.254.169.254/latest/meta-data/ami-id 2>/dev/null || echo "unknown")
        INSTANCE_TYPE=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
            http://169.254.169.254/latest/meta-data/instance-type 2>/dev/null || echo "unknown")
        INSTANCE_ID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
            http://169.254.169.254/latest/meta-data/instance-id 2>/dev/null || echo "unknown")
        AZ=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
            http://169.254.169.254/latest/meta-data/placement/availability-zone 2>/dev/null || echo "unknown")
        echo "AMI ID:        ${AMI_ID}"
        echo "Instance Type: ${INSTANCE_TYPE}"
        echo "Instance ID:   ${INSTANCE_ID}"
        echo "AZ:            ${AZ}"
    else
        echo "Not running on EC2 or IMDS not available"
    fi
    # Check for warm cache AMI (marker file baked into custom AMI)
    if [[ -f /etc/vllm-ami-info ]]; then
        echo "Cache:         warm (custom vLLM AMI)"
        cat /etc/vllm-ami-info
    else
        echo "Cache:         cold (standard AMI)"
    fi
    echo "==================================="
    echo ""
}

setup_buildx_builder() {
    echo "--- :buildkite: Setting up buildx builder"
    if [[ -S "${BUILDKIT_SOCKET}" ]]; then
        # Custom AMI with standalone buildkitd - use remote driver for warm cache
        echo "✅ Found local buildkitd socket at ${BUILDKIT_SOCKET}"
        echo "Using remote driver to connect to buildkitd (warm cache available)"
        if docker buildx inspect baked-vllm-builder >/dev/null 2>&1; then
            echo "Using existing baked-vllm-builder"
            docker buildx use baked-vllm-builder
        else
            echo "Creating baked-vllm-builder with remote driver"
            docker buildx create \
                --name baked-vllm-builder \
                --driver remote \
                --use \
                "unix://${BUILDKIT_SOCKET}"
        fi
        docker buildx inspect --bootstrap
    elif docker buildx inspect "${BUILDER_NAME}" >/dev/null 2>&1; then
        # Existing builder available
        echo "Using existing builder: ${BUILDER_NAME}"
        docker buildx use "${BUILDER_NAME}"
        docker buildx inspect --bootstrap
    else
        # No local buildkitd, no existing builder - create new docker-container builder.
        # network=host so RUN steps can reach the EC2 instance metadata service
        # for sccache's S3 credentials, as in image_build_cpu.sh.
        echo "No local buildkitd found, using docker-container driver"
        docker buildx create --name "${BUILDER_NAME}" --driver docker-container \
            --driver-opt network=host --use
        docker buildx inspect --bootstrap
    fi

    # builder info
    echo "Active builder:"
    docker buildx ls | grep -E '^\*|^NAME' || docker buildx ls
}

download_ci_hcl() {
    # Returns non-zero instead of exiting: the optional export path must be
    # able to give up without failing a build whose image already exists.
    echo "--- :arrow_down: Downloading ci.hcl"
    curl -sSfL -o "${CI_HCL_PATH}" "${CI_HCL_URL}" || return $?
    echo "Downloaded to ${CI_HCL_PATH}"

    if [[ ! -f "${CI_HCL_PATH}" ]]; then
        echo "Error: ci.hcl not found at ${CI_HCL_PATH}"
        return 1
    fi
}

export_kernel_symbol_map_from_cache() {
    # The existing-image path: everything here is best effort. Called as
    # `... || echo`, so errexit is suspended inside and any failure just
    # returns; the build keeps the image it already has.
    local rc=0
    download_ci_hcl \
        && setup_buildx_builder \
        && resolve_parent_commit \
        && export PARENT_COMMIT \
        && BUILD_TMP_DIR="$(mktemp -d)" \
        && export_kernel_symbol_map || rc=$?
    rm -rf -- "${BUILD_TMP_DIR:-}"
    return "${rc}"
}

export_kernel_symbol_map() {
    # Only when the build asked for it (nightly/post-merge). The main bake
    # already produced the map; this second bake of the scratch stage is a
    # cache hit that just writes the file out. Without a main bake (the image
    # exists), it runs the map step itself.
    if [[ "${VLLM_KERNEL_SYMBOL_MAP:-0}" != "1" ]]; then
        return 0
    fi
    echo "--- :world_map: Exporting kernel symbol map"
    local out_dir="${BUILD_TMP_DIR}/kernel-symbol-map"
    mkdir -p "${out_dir}"
    if docker buildx bake -f "${VLLM_BAKE_FILE_PATH}" -f "${CI_HCL_PATH}" --progress plain \
        --set "kernel-symbol-map.output=type=local,dest=${out_dir}" kernel-symbol-map \
        && [[ -s "${out_dir}/kernel_symbol_map.json.gz" ]]; then
        ls -la "${out_dir}"
        (cd "${out_dir}" && buildkite-agent artifact upload "kernel_symbol_map.json.gz")
    else
        echo "kernel symbol map export failed; continuing without it" >&2
    fi
}

annotate_image_tags() {
    .buildkite/scripts/annotate-image-build.sh \
        "${IMAGE_TAG:-}" "${IMAGE_TAG_LATEST:-}"
}

check_and_skip_if_image_exists() {
    if [[ -n "${IMAGE_TAG:-}" ]]; then
        echo "--- :mag: Checking if image exists"
        if docker manifest inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
            echo "Image already exists: ${IMAGE_TAG}"
            echo "Skipping build"
            if [[ "${VLLM_KERNEL_SYMBOL_MAP:-0}" == "1" ]]; then
                # The image is reused, but the symbol map is an artifact of
                # this build. Bake just the export target: its layers come
                # from the registry cache, and the map step itself reruns
                # if the cached image was built without the arg. Never
                # fails the build: the image is already there.
                export_kernel_symbol_map_from_cache \
                    || echo "kernel symbol map: export from the cached image failed; continuing" >&2
            fi
            annotate_image_tags
            exit 0
        fi
        echo "Image not found, proceeding with build"
    fi
}

ecr_login() {
    aws ecr-public get-login-password --region us-east-1 | docker login --username AWS --password-stdin "$REGISTRY" || true
    aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 936637512419.dkr.ecr.us-east-1.amazonaws.com || true
}

prepare_cache_tags() {
    # resolve and set: CACHE_TO, CACHE_FROM, CACHE_FROM_BASE_BRANCH, CACHE_FROM_MAIN
    TEST_CACHE_ECR="936637512419.dkr.ecr.us-east-1.amazonaws.com/vllm-ci-test-cache"
    MAIN_CACHE_ECR="936637512419.dkr.ecr.us-east-1.amazonaws.com/vllm-ci-postmerge-cache"

    if [[ "${TAG_SUFFIX}" == "-torch-nightly-arm64" ]]; then
        # A cache hit would keep an older torch nightly: build cold, as before.
        CACHE_TO="" CACHE_FROM="" CACHE_FROM_BASE_BRANCH="" CACHE_FROM_MAIN=""
        export CACHE_TO CACHE_FROM CACHE_FROM_BASE_BRANCH CACHE_FROM_MAIN
        return 0
    fi

    if [[ "$BUILDKITE_PULL_REQUEST" == "false" ]]; then
        if [[ "$BUILDKITE_BRANCH" == "main" ]]; then
            cache="${MAIN_CACHE_ECR}:latest${TAG_SUFFIX}"
        else
            clean_branch=$(clean_docker_tag "$BUILDKITE_BRANCH")
            cache="${TEST_CACHE_ECR}:${clean_branch}${TAG_SUFFIX}"
        fi
        CACHE_TO="$cache"
        CACHE_FROM="$cache"
        CACHE_FROM_BASE_BRANCH="$cache"
    else
        CACHE_TO="${TEST_CACHE_ECR}:pr-${BUILDKITE_PULL_REQUEST}${TAG_SUFFIX}"
        CACHE_FROM="${TEST_CACHE_ECR}:pr-${BUILDKITE_PULL_REQUEST}${TAG_SUFFIX}"
        if [[ "$BUILDKITE_PULL_REQUEST_BASE_BRANCH" == "main" ]]; then
            CACHE_FROM_BASE_BRANCH="${MAIN_CACHE_ECR}:latest${TAG_SUFFIX}"
        else
            clean_base=$(clean_docker_tag "$BUILDKITE_PULL_REQUEST_BASE_BRANCH")
            CACHE_FROM_BASE_BRANCH="${TEST_CACHE_ECR}:${clean_base}${TAG_SUFFIX}"
        fi
    fi

    CACHE_FROM_MAIN="${MAIN_CACHE_ECR}:latest${TAG_SUFFIX}"
    export CACHE_TO CACHE_FROM CACHE_FROM_BASE_BRANCH CACHE_FROM_MAIN
}

prepare_content_cache_overlay() {
    # Add content-addressed stage cache tags (csrc/deps/rust) so builds hit
    # matching layers across PR skew, reverts, and skipped ancestor builds.
    # PR builds read from MAIN_CACHE_ECR only; only postmerge main writes them.
    if [[ -z "${CACHE_FROM:-}" || ! -f "tools/ci/image_cache_keys.py" ]] ||
        ! command -v python3 >/dev/null 2>&1; then
        return 0
    fi

    local key_exports
    if ! key_exports="$(python3 tools/ci/image_cache_keys.py --format shell)"; then
        echo "Warning: failed to compute content cache keys; continuing without them" >&2
        return 0
    fi
    # Assign the three recognized keys, ignore any other output, then require
    # each to be exactly 12 lowercase hex chars. Missing or bad values warn
    # and the build continues without the overlay; extra output (e.g. a future
    # fourth key) must not disable it.
    local VLLM_CACHE_KEY_CSRC="" VLLM_CACHE_KEY_DEPS="" VLLM_CACHE_KEY_RUST=""
    local key_line key_value
    while IFS= read -r key_line; do
        case "${key_line}" in
            VLLM_CACHE_KEY_CSRC=*) VLLM_CACHE_KEY_CSRC="${key_line#*=}" ;;
            VLLM_CACHE_KEY_DEPS=*) VLLM_CACHE_KEY_DEPS="${key_line#*=}" ;;
            VLLM_CACHE_KEY_RUST=*) VLLM_CACHE_KEY_RUST="${key_line#*=}" ;;
        esac
    done <<< "${key_exports}"
    for key_value in "${VLLM_CACHE_KEY_CSRC}" "${VLLM_CACHE_KEY_DEPS}" \
        "${VLLM_CACHE_KEY_RUST}"; do
        if [[ ! "${key_value}" =~ ^[0-9a-f]{12}$ ]]; then
            echo "Warning: malformed content cache key output; continuing without the overlay" >&2
            return 0
        fi
    done

    local csrc_ref="${MAIN_CACHE_ECR}:csrc-${VLLM_CACHE_KEY_CSRC}${TAG_SUFFIX}"
    local deps_ref="${MAIN_CACHE_ECR}:deps-${VLLM_CACHE_KEY_DEPS}${TAG_SUFFIX}"
    local rust_ref="${MAIN_CACHE_ECR}:rust-${VLLM_CACHE_KEY_RUST}${TAG_SUFFIX}"
    echo "--- :key: Content-addressed stage cache keys"
    echo "CSRC: ${csrc_ref}"
    echo "DEPS: ${deps_ref}"
    echo "RUST: ${rust_ref}"

    local overlay="${BUILD_TMP_DIR}/cache-keys.hcl"
    {
        echo "target \"${TARGET}\" {"
        echo "  cache-from = ["
        echo "    \"type=registry,ref=${csrc_ref},mode=max\","
        echo "    \"type=registry,ref=${deps_ref},mode=max\","
        echo "    \"type=registry,ref=${rust_ref},mode=max\","
        echo "  ]"
        if [[ "${BUILDKITE_PULL_REQUEST:-false}" == "false" && "${BUILDKITE_BRANCH:-}" == "main" ]]; then
            local missing_refs=()
            local ref
            for ref in "${csrc_ref}" "${deps_ref}" "${rust_ref}"; do
                if ! docker manifest inspect "${ref}" >/dev/null 2>&1; then
                    missing_refs+=("${ref}")
                fi
            done
            if ((${#missing_refs[@]} > 0)); then
                echo "  cache-to = compact(["
                if [[ "${TARGET}" == "test-ci-arm64" ]]; then
                    echo "    CACHE_TO != \"\" ? \"type=registry,ref=\${CACHE_TO},mode=max,compression=zstd,compression-level=1,ignore-error=true\" : \"\","
                else
                    echo "    CACHE_TO != \"\" ? \"type=registry,ref=\${CACHE_TO},mode=max,compression=zstd,compression-level=1\" : \"\","
                    echo "    BUILDKITE_COMMIT != \"\" ? \"type=registry,ref=\${REGISTRY}/vllm-ci-test-cache:\${BUILDKITE_COMMIT},mode=max,compression=zstd,compression-level=1\" : \"\","
                fi
                for ref in "${missing_refs[@]}"; do
                    echo "    \"type=registry,ref=${ref},mode=max,compression=zstd,compression-level=1,ignore-error=true\","
                done
                echo "  ])"
            fi
        fi
        echo "}"
    } > "${overlay}"
    BAKE_FILES+=(-f "${overlay}")
}

resolve_parent_commit() {
    if [[ -z "${PARENT_COMMIT:-}" ]]; then
        PARENT_COMMIT=$(git rev-parse HEAD~1 2>/dev/null || echo "")
        if [[ -n "${PARENT_COMMIT}" ]]; then
            echo "Computed parent commit for cache fallback: ${PARENT_COMMIT}"
            export PARENT_COMMIT
        else
            echo "Could not determine parent commit (may be first commit in repo)"
        fi
    else
        echo "Using provided PARENT_COMMIT: ${PARENT_COMMIT}"
    fi
}

resolve_merge_base_cache_commit() {
    # PR builds: the commit the PR branched from, whose build pushed
    # vllm-ci-test-cache:<commit>. A cache source only (see ci.hcl), unlike
    # the VLLM_MERGE_BASE_COMMIT build arg, which would change the cache key.
    if [[ "${BUILDKITE_PULL_REQUEST:-false}" == "false" ]]; then
        return 0
    fi
    if [[ -n "${VLLM_CACHE_MERGE_BASE_COMMIT:-}" ]]; then
        echo "Using provided VLLM_CACHE_MERGE_BASE_COMMIT: ${VLLM_CACHE_MERGE_BASE_COMMIT}"
        return 0
    fi
    local base_branch="${BUILDKITE_PULL_REQUEST_BASE_BRANCH:-main}"
    local base_ref="refs/remotes/vllm-cache-base/${base_branch}"
    git fetch --quiet --no-tags --depth=200 origin \
        "+refs/heads/${base_branch}:${base_ref}" 2>/dev/null || true
    VLLM_CACHE_MERGE_BASE_COMMIT=$(git merge-base HEAD "${base_ref}" 2>/dev/null || echo "")
    if [[ -z "${VLLM_CACHE_MERGE_BASE_COMMIT}" ]]; then
        git fetch --quiet --no-tags --deepen=1000 origin \
            "+refs/heads/${base_branch}:${base_ref}" 2>/dev/null || true
        VLLM_CACHE_MERGE_BASE_COMMIT=$(git merge-base HEAD "${base_ref}" 2>/dev/null || echo "")
    fi
    if [[ -n "${VLLM_CACHE_MERGE_BASE_COMMIT}" ]]; then
        echo "Computed merge base with ${base_branch} for cache fallback: ${VLLM_CACHE_MERGE_BASE_COMMIT}"
        export VLLM_CACHE_MERGE_BASE_COMMIT
    else
        echo "Could not determine merge base with ${base_branch}; skipping that cache source"
    fi
}

print_bake_config() {
    echo "--- :page_facing_up: Resolved bake configuration"
    # Write to a temp directory to avoid polluting the repo root (which is the
    # Docker build context). Files left in the repo root get COPY'd into the
    # image and can cause duplicate artifact uploads from downstream steps.
    local bake_tmp
    bake_tmp="$(mktemp -d)"
    BAKE_CONFIG_FILE="${bake_tmp}/bake-config-build-${BUILDKITE_BUILD_NUMBER:-local}.json"
    docker buildx bake "${BAKE_FILES[@]}" --print "${TARGET}" | tee "${BAKE_CONFIG_FILE}" || true
    echo "Saved bake config to ${BAKE_CONFIG_FILE}"
    echo "--- :arrow_down: Uploading bake config to Buildkite"
    (cd "$(dirname "${BAKE_CONFIG_FILE}")" && buildkite-agent artifact upload "$(basename "${BAKE_CONFIG_FILE}")")
}

is_registry_rate_limited() {
    # BuildKit's final error, e.g. "ERROR: failed to solve: failed to push
    # public.ecr.aws/...: toomanyrequests: Rate exceeded". Only that line is
    # checked, so a 429 printed by a RUN step does not count.
    grep -qiE '^ERROR: .*failed to solve: .*(toomanyrequests|too many requests)' "$1"
}

bake_with_rate_limit_retry() {
    # A registry throttle on push (or on a base image pull) is retried after a
    # backoff. Each retry reruns the same bake against the same builder, whose
    # local cache still holds every layer, so it re-exports and re-pushes
    # without recompiling.
    local max_attempts="${IMAGE_BUILD_RATE_LIMIT_ATTEMPTS:-4}"
    local base_delay="${IMAGE_BUILD_RATE_LIMIT_BASE_DELAY:-60}"
    local log_file="${BUILD_TMP_DIR}/bake.log"
    local attempt=1 status delay

    while true; do
        status=0
        "$@" 2>&1 | tee "${log_file}" || status=$?
        if [[ "${status}" -eq 0 ]]; then
            return 0
        fi
        if ((attempt >= max_attempts)) || ! is_registry_rate_limited "${log_file}"; then
            return "${status}"
        fi
        delay=$((base_delay * 2 ** (attempt - 1) + RANDOM % (base_delay + 1)))
        attempt=$((attempt + 1))
        echo "--- :repeat: Registry rate limit; retrying bake in ${delay}s (attempt ${attempt}/${max_attempts}, built layers are cached)"
        sleep "${delay}"
    done
}

record_buildkit_trace() (
    local metadata_file="$1"
    local helper=".buildkite/scripts/ci-otel/ci_otel.py"
    local trace_file="${BUILD_TMP_DIR}/buildkit-trace.json"
    local build_ref record_id

    if [[ "${BUILDKITE:-}" != "true" || ! -f "${helper}" ]] ||
        ! command -v timeout >/dev/null 2>&1 ||
        ! command -v python3 >/dev/null 2>&1; then
        return 0
    fi
    build_ref="$(timeout 3s python3 "${helper}" build-ref "${metadata_file}" "${TARGET}" 2>/dev/null)" || {
        echo "vLLM CI OTel: BuildKit metadata unavailable; trace skipped" >&2
        return 0
    }
    record_id="${build_ref##*/}"
    if [[ -z "${record_id}" ]]; then
        return 0
    fi

    echo "--- :mag: Recording BuildKit trace"
    if ! timeout 20s docker buildx history trace "${record_id}" >"${trace_file}"; then
        echo "vLLM CI OTel: BuildKit history trace unavailable; upload skipped" >&2
        return 0
    fi

    export CI_INFRA_BUILDX_REF="${build_ref}"
    export CI_INFRA_OTEL_SPOOL_DIR="${BUILD_TMP_DIR}/otel-spans"
    timeout 5s python3 "${helper}" record-buildkit "${trace_file}" || {
        echo "vLLM CI OTel: BuildKit trace conversion skipped" >&2
        return 0
    }
    timeout 5s python3 "${helper}" flush ||
        echo "vLLM CI OTel: BuildKit trace upload skipped" >&2
)

#################################
#         Main Script           #
#################################
print_instance_info

if [[ $# -lt 5 ]]; then
    print_usage_and_exit
fi

# input args
REGISTRY=$1
REPO=$2
BUILDKITE_COMMIT=$3
BRANCH=$4
IMAGE_TAG=$5
IMAGE_TAG_LATEST=${6:-} # only used for main branch, optional

# The tag's suffix after the commit names the image variant. The cache refs
# carry it too: a cache ref keeps only its last export, so the x86 and arm64
# (GH200/DGX Spark, arm64.hcl) images must not share one.
TAG_SUFFIX="${IMAGE_TAG##*:"${BUILDKITE_COMMIT}"}"
case "${TAG_SUFFIX}" in
    "" | -torch-nightly | -arm64 | -torch-nightly-arm64) ;;
    *)
        echo "Unexpected image tag ${IMAGE_TAG}: expected <repo>:${BUILDKITE_COMMIT}[-torch-nightly][-arm64]" >&2
        exit 1
        ;;
esac

# When TORCH_NIGHTLY=1, build the base CI image against PyTorch nightly so the
# entire existing pipeline runs on nightly torch (CUDA/GPU lane only). Delegate
# to the dedicated nightly build (PYTORCH_NIGHTLY=1, CUDA 13.0) and tag it at the
# normal IMAGE_TAG that every test step already pulls -- no separate image tag,
# no duplicate "vLLM Against PyTorch Nightly" pipeline section. The arm64 image
# stays on bake: arm64.hcl passes PYTORCH_NIGHTLY itself.
if [[ "${TORCH_NIGHTLY:-0}" == "1" && "${TAG_SUFFIX}" != *-arm64 ]]; then
    echo "--- :warning: TORCH_NIGHTLY=1 -- building base image on PyTorch nightly"
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    exec "${SCRIPT_DIR}/image_build_torch_nightly.sh" \
        "${REGISTRY}" "${REPO}" "${BUILDKITE_COMMIT}" "${BRANCH}" "${IMAGE_TAG}"
fi

# build config
TARGET="test-ci"
VLLM_BAKE_FILE_PATH="${VLLM_BAKE_FILE_PATH:-docker/docker-bake.hcl}"
BUILDER_NAME="${BUILDER_NAME:-vllm-builder}"
CI_HCL_URL="${CI_HCL_URL:-https://raw.githubusercontent.com/vllm-project/ci-infra/main/docker/ci.hcl}"
CI_HCL_PATH="${CI_HCL_PATH:-/tmp/ci.hcl}"
ZSTD_HCL_PATH="${ZSTD_HCL_PATH:-.buildkite/image_build/zstd.hcl}"
BUILDKIT_SOCKET="/run/buildkit/buildkitd.sock"
BAKE_FILES=(-f "${VLLM_BAKE_FILE_PATH}" -f "${CI_HCL_PATH}" -f "${ZSTD_HCL_PATH}")
if [[ "${TAG_SUFFIX}" == *-arm64 ]]; then
    TARGET="test-ci-arm64"
    BAKE_FILES+=(-f .buildkite/image_build/arm64.hcl)
fi

prepare_cache_tags
ecr_login

# Environment info (for docs and human readers)
#   VLLM_CI_BRANCH      - ci-infra branch to use (default: main)
#   VLLM_BAKE_FILE_PATH      - Path to vLLM's bake file (default: docker/docker-bake.hcl)
#   BUILDER_NAME        - Name for buildx builder (default: vllm-builder)
#
# Build configuration (exported as environment variables for bake):
export BUILDKITE_COMMIT
export PARENT_COMMIT
export IMAGE_TAG
export IMAGE_TAG_LATEST
export COMMIT="${COMMIT:-${BUILDKITE_COMMIT}}"
export CACHE_FROM
export CACHE_FROM_BASE_BRANCH
export CACHE_FROM_MAIN
export CACHE_TO

# print args
echo "--- :mag: Arguments"
echo "REGISTRY: ${REGISTRY}"
echo "REPO: ${REPO}"
echo "BUILDKITE_COMMIT: ${BUILDKITE_COMMIT}"
echo "BRANCH: ${BRANCH}"
echo "IMAGE_TAG: ${IMAGE_TAG}"
echo "IMAGE_TAG_LATEST: ${IMAGE_TAG_LATEST}"

# print build configuration
echo "--- :mag: Build configuration"
echo "TARGET: ${TARGET}"
echo "vLLM bake file: ${VLLM_BAKE_FILE_PATH}"
echo "BUILDER_NAME: ${BUILDER_NAME}"
echo "CI_HCL_URL: ${CI_HCL_URL}"
echo "BUILDKIT_SOCKET: ${BUILDKIT_SOCKET}"

echo "--- :mag: Cache tags"
echo "CACHE_TO: ${CACHE_TO}"
echo "CACHE_FROM: ${CACHE_FROM}"
echo "CACHE_FROM_BASE_BRANCH: ${CACHE_FROM_BASE_BRANCH}"
echo "CACHE_FROM_MAIN: ${CACHE_FROM_MAIN}"

check_and_skip_if_image_exists

echo "--- :docker: Setting up Docker buildx bake"
echo "Target: ${TARGET}"
echo "vLLM bake file: ${VLLM_BAKE_FILE_PATH}"
echo "CI HCL path: ${CI_HCL_PATH}"

if [[ ! -f "${VLLM_BAKE_FILE_PATH}" ]]; then
    echo "Error: vLLM bake file not found at ${VLLM_BAKE_FILE_PATH}"
    echo "Make sure you're running from the vLLM repository root"
    exit 1
fi

download_ci_hcl || exit 1

setup_buildx_builder

resolve_parent_commit
export PARENT_COMMIT
resolve_merge_base_cache_commit

BUILD_TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "${BUILD_TMP_DIR}"' EXIT
prepare_content_cache_overlay

print_bake_config

echo "--- :docker: Building ${TARGET}"
BUILD_METADATA_FILE="${BUILD_TMP_DIR}/build-metadata.json"
BUILD_STATUS=0
TARGET_ARGS=("${TARGET}")
if [[ "${VLLM_KERNEL_SYMBOL_MAP:-0}" == "1" ]]; then
    # Build the map beside the image, as main did inside csrc-build, so the
    # export below is a cache hit instead of a serial step after the image.
    # buildx asks before writing a local output to a new directory outside the
    # checkout; under a TTY that prompt would hang the job, so grant it here.
    TARGET_ARGS+=(--allow "fs.write=${BUILD_TMP_DIR}"
        --set "kernel-symbol-map.output=type=local,dest=${BUILD_TMP_DIR}/kernel-symbol-map"
        kernel-symbol-map)
fi
bake_with_rate_limit_retry docker --debug buildx bake "${BAKE_FILES[@]}" \
    --progress plain --metadata-file "${BUILD_METADATA_FILE}" "${TARGET_ARGS[@]}" || BUILD_STATUS=$?

record_buildkit_trace "${BUILD_METADATA_FILE}" || true

if [[ "${BUILD_STATUS}" -ne 0 ]]; then
    exit "${BUILD_STATUS}"
fi

echo "--- :white_check_mark: Build complete"
export_kernel_symbol_map || true

annotate_image_tags
