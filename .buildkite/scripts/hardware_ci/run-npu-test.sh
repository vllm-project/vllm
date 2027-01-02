#!/bin/bash

# This script build the Ascend NPU docker image and run the offline inference inside the container.
# It serves a sanity check for compilation and basic model usage.
set -ex

# Prebuilt official vllm-ascend image with the full CPU runtime stack already
# installed (CANN, CPU torch, torch_npu, triton-ascend, and all third-party deps),
# pinned by an immutable digest (nightly-main, the A2/910b default matching this
# job's SOC_VERSION=ascend910b1, built 2026-12-29). The job mounts
# the PR's vLLM and the resolved ascend main source over the image's preinstalled
# editable links with zero-network --no-deps installs, so no third-party packages
# are downloaded at runtime. Bump this digest via PR when ascend's requirements
# drift (e.g. a torch-npu bump); a soft_fail ModuleNotFoundError is the signal.
BASE_IMAGE="quay.io/ascend/vllm-ascend@sha256:8bd877e7b0819136cbb288695e7326c11717d693440ec39ce0259e100c3ef248"

VLLM_ASCEND_REPO="https://github.com/vllm-project/vllm-ascend.git"
GH_PROXY_REWRITE="url.https://gh-proxy.test.osinfra.cn/https://github.com/.insteadOf=https://github.com/"

# No runtime package indexes are needed: the base image already ships the full
# CPU runtime stack, and the source mounts below use --no-deps (zero download).

# Resolve vllm-ascend main to an exact commit so each run checks out one fixed
# revision and the docker layer cache cannot reuse a checkout of another one.
VLLM_ASCEND_SHA=$(git -c "${GH_PROXY_REWRITE}" ls-remote "${VLLM_ASCEND_REPO}" refs/heads/main | cut -f1)
echo "vllm-ascend @ ${VLLM_ASCEND_SHA}"

image_name="npu/vllm-ci:${BUILDKITE_COMMIT}_${EPOCHSECONDS}"
container_name="npu_${BUILDKITE_COMMIT}_$(tr -dc A-Za-z0-9 < /dev/urandom | head -c 10; echo)"

# BUILDKITE_AGENT_NAME format is {hostname}-{agent_idx}-{npu_card_num}cards
agent_idx=$(echo "${BUILDKITE_AGENT_NAME}" | awk -F'-' '{print $(NF-1)}')
echo "agent_idx: ${agent_idx}"
builder_name="cachebuilder${agent_idx}"
builder_cache_dir="/mnt/docker-cache${agent_idx}"
mkdir -p "${builder_cache_dir}"

# Try building the docker image
cat <<EOF | DOCKER_BUILDKIT=1 docker build \
    --add-host cache-service-vllm.nginx-pypi-cache.svc.cluster.local:"${PYPI_CACHE_HOST}" \
    --builder "${builder_name}" --cache-from type=local,src="${builder_cache_dir}" \
                           --cache-to type=local,dest="${builder_cache_dir}",mode=max \
    --progress=plain --load -t "${image_name}" -f - .
FROM ${BASE_IMAGE}

# Define environments
ENV DEBIAN_FRONTEND=noninteractive
ENV SOC_VERSION="ascend910b1"
# torch 2.13 auto-loads the torch_npu backend on import, which needs libascend_hal.so
# from the host driver (mounted only at runtime, not during image build). Disable
# auto-loading so the CPU-only editable installs and tests import torch cleanly;
# torch_npu is still imported explicitly by the tests that need it.
ENV TORCH_DEVICE_BACKEND_AUTOLOAD=0

RUN pip config set global.index-url http://cache-service-vllm.nginx-pypi-cache.svc.cluster.local:${PYPI_CACHE_PORT}/pypi/simple && \
    pip config set global.trusted-host cache-service-vllm.nginx-pypi-cache.svc.cluster.local

# Install pytest from an inline hash-locked set; kept before COPY . . so the
# layer stays cacheable. Regenerate the hashes with:
#   uv pip compile --generate-hashes --no-annotate --python-version 3.12 \
#     --python-platform x86_64-manylinux_2_28 <<< 'pytest==<version>'
RUN --mount=type=cache,target=/root/.cache/pip \
    printf '%s\n' \
    'iniconfig==2.3.1 --hash=sha256:67f4b9c50da0dedf52af349e7749a80a9057a5031199791b906c3bb3ae878960 --hash=sha256:9121e2c1fdb355232495be3194c8dfe87ccc2d5dee45947b78e68f499790d7a7' \
    'packaging==26.4 --hash=sha256:81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2 --hash=sha256:c4b671c41ddb9bf26e543c37723610d28fb6bf7affc4da17cf048d419d2c062a' \
    'pluggy==1.7.0 --hash=sha256:7dd7b0d8832ba3cb632c306926ded123429211b83641b35dc5c41ad2d34f9bec --hash=sha256:d1eaa46ebb595891b860ab086b4d09c8588af65ebd4361b8e8f4bb8920b90ba8' \
    'pygments==2.21.0 --hash=sha256:2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9 --hash=sha256:610ca751c9bc2492b38eb9a38a7fbc93edbbb2d7182edaf34e66ae493dee5c8c' \
    'pytest==8.4.2 --hash=sha256:86c0d0b93306b961d58d62a4db4879f27fe25513d4b969df351abdddb3c30e01 --hash=sha256:872f880de3fc3a5bdc88a11b39c9710c3497a547cfa9320bc3c5e62fbf272e79' \
    > /tmp/pytest-lock.txt \
    && pip install --require-hashes -r /tmp/pytest-lock.txt

WORKDIR /workspace/vllm

COPY . .

# Install vllm-ascend, fetched at the commit resolved above
WORKDIR /workspace
RUN git config --global url."https://gh-proxy.test.osinfra.cn/https://github.com/".insteadOf "https://github.com/" && \
    git init -q /workspace/vllm-ascend && \
    git -C /workspace/vllm-ascend fetch --depth 1 "${VLLM_ASCEND_REPO}" "${VLLM_ASCEND_SHA}" && \
    git -C /workspace/vllm-ascend checkout --detach FETCH_HEAD

# Mount the PR's vLLM and the resolved ascend main source over the image's
# preinstalled editable links. The base image already provides every third-party
# dependency (CPU torch, torch_npu, triton-ascend, ...), so these installs use
# --no-deps --no-build-isolation and download nothing. vLLM is built CPU-only
# (VLLM_TARGET_DEVICE=empty) and vllm-ascend pure-Python (COMPILE_CUSTOM_KERNELS=0);
# the behavioral tests under tests/e2e/vllm_interface/ import vllm / vllm_ascend
# but never touch an NPU card. The hash-locked pytest layer above keeps the same
# mechanism (packaging bumped to 26.4 to match the preinstalled image).
RUN pip uninstall -y vllm vllm-ascend && \
    VLLM_TARGET_DEVICE=empty pip install --no-deps --no-build-isolation -e /workspace/vllm && \
    COMPILE_CUSTOM_KERNELS=0 pip install --no-deps --no-build-isolation -e /workspace/vllm-ascend

ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV VLLM_USE_MODELSCOPE=True

WORKDIR /workspace/vllm-ascend

CMD ["/bin/bash"]

EOF

# Setup cleanup
remove_docker_container() {
  docker rm -f "${container_name}" || true;
  docker image rm -f "${image_name}" || true;
  docker system prune -f || true;
}
trap remove_docker_container EXIT

# Generate corresponding --device args based on BUILDKITE_AGENT_NAME
# Ascend NPU BUILDKITE_AGENT_NAME format is {hostname}-{agent_idx}-{npu_card_num}cards, and agent_idx starts from 1.
#   e.g. atlas-a2-001-1-2cards means this is the 1-th agent on atlas-a2-001 host, and it has 2 NPU cards.
#   returns one argument per line: --device, /dev/davinciX, ...
parse_and_gen_devices() {
    local input="$1"
    local index cards_num
    if [[ "$input" =~ ([0-9]+)-([0-9]+)cards$ ]]; then
        index="${BASH_REMATCH[1]}"
        cards_num="${BASH_REMATCH[2]}"
    else
        echo "parse error" >&2
        return 1
    fi

    local i=0
    while (( i < cards_num )); do
        local dev_idx=$(((index - 1)*cards_num + i ))
        printf '%s\n' "--device"
        printf '%s\n' "/dev/davinci${dev_idx}"
        ((i++))
    done
}

mapfile -t device_args < <(parse_and_gen_devices "${BUILDKITE_AGENT_NAME}") || exit 1

# Run the image and execute tests/e2e/vllm_interface/ in TWO pytest processes to
# isolate import-time patch pollution: process 1 is the clean upstream world (the
# source-only analyzer + neutral contract tests + pure-upstream platform sentinels,
# zero vllm_ascend.patch imports); process 2 is the platform-patch world (adapters
# that import vllm_ascend and trigger module-level _patch_*() at collection time).
# All collected tests are CPU-only. Both processes run even if the first is red.
model_cache_dir=/mnt/modelscope${agent_idx}
mkdir -p "${model_cache_dir}"
docker run \
    "${device_args[@]}" \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v "${model_cache_dir}":/root/.cache/modelscope \
    --entrypoint="" \
    --name "${container_name}" \
    "${image_name}" \
    bash -c '
    set -e
    . /usr/local/Ascend/ascend-toolkit/set_env.sh
    [ -f /usr/local/Ascend/nnal/atb/set_env.sh ] && . /usr/local/Ascend/nnal/atb/set_env.sh
    set +e
    pytest --noconftest -v -s \
        tests/e2e/vllm_interface/test_vllm_pr_interface_compatibility.py \
        tests/e2e/vllm_interface/contract_incubation/ \
        tests/e2e/vllm_interface/platform_ut/
    rc_clean=$?
    pytest --noconftest -v -s tests/e2e/vllm_interface/adapters/
    rc_adapters=$?
    exit $((rc_clean | rc_adapters))
'
