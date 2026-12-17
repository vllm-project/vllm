# syntax=docker/dockerfile:1.27@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e
# The vLLM Dockerfile is used to construct vLLM image that can be directly used
# to run the OpenAI compatible server.

# Please update any changes made here to
# docs/contributing/dockerfile/dockerfile.md and
# docs/assets/contributing/dockerfile-stages-dependency.png

# =============================================================================
# STAGE MAP
# =============================================================================
# The file is five phases, in this order. A `# ====` banner opens each phase
# and a `####` banner opens each stage, so searching for `STAGE: <name>` or
# `PHASE <n>` jumps to it. Stages appear in the order listed here.
#
# PHASE 1, build environment (manylinux):
#   toolchain            compilers, sccache, uv venv           (no Python packages)
#   ├─ requirement-pins  PyTorch/FlashInfer/Rubin pins plus [tool.uv]
#   │                    cut out of pyproject.toml (each cached by content)
#   └─ base              + PyTorch                             (changes only with the pins)
#
# PHASE 2, build artifacts (each top-level stage names its phase 1 parent):
#   hybrid-test-wheels  [base]       mamba-ssm / causal-conv1d wheels for the test image
#   rust-build-cache    [toolchain]  compiles the Rust frontend           (changes with rust/)
#   layer-tools         [python]     small image for laying out vLLM's files
#   └─ rust-build                    stamps the commit's version          (reruns on every commit)
#   build-deps          [base]       + build requirements
#   ├─ csrc-build                    compiles the C++/CUDA extensions     (slow; changes with csrc/, cmake/)
#   │  └─ kernel-symbol-map-build → kernel-symbol-map  CI artifact, only built by its own bake target
#   └─ build                         packages the full vLLM wheel for PyPI (not used by the images)
#   extensions-build    [base]       DeepEP wheels
#   dev                 [base]       + all runtime and dev requirements   (not used by CI)
#   native-files        [layer-tools]  compiled extensions                  (changes with csrc-build)
#   rust-files          [layer-tools]  Rust frontend                        (reruns on every commit)
#   python-files        [layer-tools]  Python files and package metadata    (reruns on every commit)
#
# PHASE 3, runtime base (FROM the nvidia/cuda image):
#   vllm-runtime-base    Python, CUDA JIT tools, PyTorch, FlashInfer kernels, runtime requirements
#
# PHASE 4, CI test image (`--target test`):
#   test-deps  [vllm-runtime-base]  + every test requirement, DeepEP  (changes with requirements/)
#   test-check [layer-tools]       checks test-deps against vLLM's requirements
#   test-src   [layer-tools]       records the merge base for the Python-only install test
#   test       [test-deps]         links in vLLM's three file layers and the source tree
#
# PHASE 5, release image (`--target vllm-openai`):
#   release-deps  [vllm-runtime-base]  + DeepEP, optional KV connectors and EFA, Rubin overrides
#   release-check [layer-tools]        checks release-deps against vLLM's requirements
#   vllm-base     [release-deps]       links in vLLM's three file layers; no RUN from here on
#   └─ vllm-openai-base  + labels
#      ├─ vllm-sagemaker
#      └─ vllm-openai          release image (default `docker-bake.hcl` target)
#         └─ vllm-openai-nonroot  opt-in non-root variant (last stage in file)
#
# Start with phase 3, then follow phase 4 for CI or phase 5 for release.
# Both paths use pins and PyTorch versions from phase 1, and DeepEP and vLLM's
# native, Rust and Python files from phase 2. CI also uses the hybrid test wheels.
#
# Ordering rule: within a stage, steps that change rarely come first. A step
# reruns when its own inputs change or when any step above it reran, so keep
# per-commit inputs (the wheel, `COPY .`, `.git`) at the bottom.
# =============================================================================

# =============================================================================
# VERSION MANAGEMENT
# =============================================================================
# ARG defaults in this Dockerfile are the source of truth for pinned versions.
# docker/versions.json is auto-generated for use with docker buildx bake.
#
# When updating versions:
# 1. Edit the ARG defaults below
# 2. Run: python tools/generate_versions_json.py
#
# To query versions programmatically:
#   jq -r '.variable.CUDA_VERSION.default' docker/versions.json
#
# To build with bake:
#   docker buildx bake -f docker/docker-bake.hcl -f docker/versions.json
# =============================================================================

ARG CUDA_VERSION=13.2.1
ARG PYTHON_VERSION=3.14
ARG UBUNTU_VERSION=24.04
ARG INSTALL_RUBIN_PRERELEASE=false
# DeepEPv2 requires NCCL >= 2.30.4 (GIN backend).
# This version is used for CUDA 12+ builds to keep the DeepEP build and
# runtime NCCL versions compatible.
# DeepEPv2 GDA over EFA requires NCCL 2.31.x or later.
# NCCL >= 2.32.3 fixes P2P IPC registration reuse across multi-segment VMM
# allocations under expandable_segments (NVIDIA/nccl#2362).
ARG NCCL_VERSION=2.32.3
# cuBLAS bug 6854729: under concurrent GPU load, some GEMMs with beta != 0 can
# return wrong results on Blackwell, Blackwell Ultra and Rubin (introduced in
# 12.8.3, fixed in 13.6.3 and 13.8.2). torch pins an older nvidia-cublas as a
# transitive dep, so override it for CUDA 13+ builds. Set empty to disable.
# https://docs.nvidia.com/cuda/cublas-patch-release-notes/index.html
ARG CUBLAS_VERSION=13.8.2.12
# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
ARG EFA_INSTALLER_VERSION=1.51.0
ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c

# By parameterizing the base images, we allow third-party to use their own
# base images. One use case is hermetic builds with base images stored in
# private registries that use a different repository naming conventions.
#
# Example:
# docker build --build-arg BUILD_BASE_IMAGE=registry.acme.org/mirror/pytorch/manylinux2_28-builder:cuda13.2

# Build wheels against the same glibc floor as PyTorch's published wheels.
ARG BUILD_BASE_IMAGE=pytorch/manylinux2_28-builder:cuda13.2-9f3983c9d680f3cc243dfa0524efcb881be7869e
# Using cuda base image with minimal dependencies necessary for JIT compilation (FlashInfer, DeepGEMM, EP kernels)
ARG FINAL_BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION}
# Lays out vLLM's files. Must have the runtime image's Python version.
ARG PYTHON_BASE_IMAGE=python:${PYTHON_VERSION}-slim

# By parameterizing the Deadsnakes repository URL, we allow third-party to use
# their own mirror. When doing so, we don't benefit from the transparent
# installation of the GPG key of the PPA, as done by add-apt-repository, so we
# also need a URL for the GPG key.
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL

# The PyPA get-pip.py script is a self contained script+zip file, that provides
# both the installer script and the pip base85-encoded zip archive. This allows
# bootstrapping pip in environment where a distribution package does not exist.
#
# By parameterizing the URL for get-pip.py installation script, we allow
# third-party to use their own copy of the script stored in a private mirror.
# We set the default value to the PyPA owned get-pip.py script.
#
# Reference: https://pip.pypa.io/en/stable/installation/#get-pip-py
ARG GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"

# PIP supports fetching the packages from custom indexes, allowing third-party
# to host the packages in private mirrors. The PIP_INDEX_URL and
# PIP_EXTRA_INDEX_URL are standard PIP environment variables to override the
# default indexes. By letting them empty by default, PIP will use its default
# indexes if the build process doesn't override the indexes.
#
# Uv uses different variables. We set them by default to the same values as
# PIP, but they can be overridden.
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG UV_INDEX_URL=${PIP_INDEX_URL}
ARG UV_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}

# PyTorch provides its own indexes for standard and nightly builds
ARG PYTORCH_CUDA_INDEX_BASE_URL=https://download.pytorch.org/whl

# PIP supports multiple authentication schemes, including keyring
# By parameterizing the PIP_KEYRING_PROVIDER variable and setting it to
# disabled by default, we allow third-party to use keyring authentication for
# their private Python indexes, while not changing the default behavior which
# is no authentication.
#
# Reference: https://pip.pypa.io/en/stable/topics/authentication/#keyring-support
ARG PIP_KEYRING_PROVIDER=disabled
ARG UV_KEYRING_PROVIDER=${PIP_KEYRING_PROVIDER}

# Flag enables built-in KV-connector dependency libs into docker images
ARG INSTALL_KV_CONNECTORS=false

# =============================================================================
# PHASE 1 of 5: BUILD ENVIRONMENT
# Stages: toolchain, requirement-pins, base.
# Rust uses the toolchain directly. CUDA builds also need the pinned PyTorch.
# =============================================================================

#################### STAGE: toolchain ####################
# Keep the compiler toolchain independent of Python requirements.
FROM ${BUILD_BASE_IMAGE} AS toolchain

ARG TARGETPLATFORM
ARG PYTHON_VERSION
ARG USE_SCCACHE
ARG SCCACHE_DOWNLOAD_URL
ARG SCCACHE_ENDPOINT
ARG SCCACHE_BUCKET_NAME=vllm-build-sccache
ARG SCCACHE_REGION_NAME=us-west-2
ARG SCCACHE_S3_NO_CREDENTIALS=0

# Environment for uv
# Declared BEFORE the installer + `uv venv` invocations below so the uv
# binary, managed Python, download cache, and /opt/venv all land under
# /opt/uv instead of /root/.local/. Without this, the venv created at
# build time hardlinks back to /root/.local/share/uv/python and
# descendants of this stage (`build`, `dev`, `csrc-build`,
# `extensions-build`) inherit a root-owned, non-root-unreadable layout.
# See #15174, #15359, #31959. Child stages inherit these via Dockerfile
# `ENV` unless they override them explicitly.
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
ENV UV_INSTALL_DIR=/opt/uv/bin
ENV PATH="/opt/venv/bin:/opt/uv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/venv"

# Install system dependencies including build tools. The PyTorch manylinux
# image enables EPEL, which provides ccache.
RUN dnf install -y --setopt=install_weak_deps=False \
        ccache \
        git \
        curl \
        sudo \
        elfutils-devel \
        rdma-core-devel \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# Install sccache once in base so Rust and CMake/CUDA build stages share the
# same binary and remote cache configuration.
RUN if [ "$USE_SCCACHE" = "1" ]; then \
        echo "Installing sccache..." \
        && case "${TARGETPLATFORM}" in \
          linux/arm64) SCCACHE_ARCH="aarch64" ;; \
          linux/amd64) SCCACHE_ARCH="x86_64" ;; \
          *) echo "Unsupported TARGETPLATFORM for sccache: ${TARGETPLATFORM}" >&2; exit 1 ;; \
        esac \
        && export SCCACHE_DOWNLOAD_URL="${SCCACHE_DOWNLOAD_URL:-https://github.com/mozilla/sccache/releases/download/v0.8.1/sccache-v0.8.1-${SCCACHE_ARCH}-unknown-linux-musl.tar.gz}" \
        && curl -L -o sccache.tar.gz ${SCCACHE_DOWNLOAD_URL} \
        && tar -xzf sccache.tar.gz \
        && mv sccache-v0.8.1-${SCCACHE_ARCH}-unknown-linux-musl/sccache /usr/bin/sccache \
        && rm -rf sccache.tar.gz sccache-v0.8.1-${SCCACHE_ARCH}-unknown-linux-musl; \
    fi

ENV SCCACHE_BUCKET=${USE_SCCACHE:+${SCCACHE_BUCKET_NAME}}
ENV SCCACHE_REGION=${USE_SCCACHE:+${SCCACHE_REGION_NAME}}
ENV SCCACHE_S3_NO_CREDENTIALS=${USE_SCCACHE:+${SCCACHE_S3_NO_CREDENTIALS}}
ENV SCCACHE_IDLE_TIMEOUT=${USE_SCCACHE:+0}

# Install uv and bootstrap /opt/venv from the Python interpreter included in
# the manylinux image.
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" "${UV_INSTALL_DIR}" \
    && chmod -R a+rX /opt/uv \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    # `--seed` installs pip/setuptools/wheel into the venv so `python3 -m
    # pip` works regardless of how uv happens to link the venv back to the
    # managed Python install (which, at a non-default UV_PYTHON_INSTALL_DIR,
    # doesn't always expose ensurepip via the default venv layout).
    && PYV_NODOT=$(echo ${PYTHON_VERSION} | tr -d '.') \
    && MANYLINUX_PY=/opt/python/cp${PYV_NODOT}-cp${PYV_NODOT}/bin/python${PYTHON_VERSION} \
    && uv venv --seed /opt/venv --python "$MANYLINUX_PY" \
    && rm -f /usr/bin/python3 /usr/bin/python3-config /usr/bin/pip \
    && ln -sf /opt/venv/bin/python3 /usr/bin/python3 \
    && ln -sf /opt/venv/bin/python3-config /usr/bin/python3-config \
    && ln -sf /opt/venv/bin/pip /usr/bin/pip \
    && python3 --version && python3 -m pip --version

# UV_LINK_MODE=copy applies to subsequent `uv pip install` RUNs (avoids
# hardlink failures with BuildKit cache mounts); it must not be set during
# `uv venv` above, which relies on hardlinking /opt/venv back to the
# managed Python source so ensurepip / `python3 -m pip` still resolve.
ENV UV_LINK_MODE=copy

# Verify GCC version
RUN gcc --version

# Enable CUDA forward compatibility by setting '-e VLLM_ENABLE_CUDA_COMPATIBILITY=1'
# Only needed for datacenter/professional GPUs with older drivers.
# See: https://docs.nvidia.com/deploy/cuda-compatibility/
ENV VLLM_ENABLE_CUDA_COMPATIBILITY=0

WORKDIR /workspace

#################### STAGE: requirement-pins ####################
# Extract pins so each stage copies only the versions it needs.
FROM toolchain AS requirement-pins
ARG CUDA_VERSION
ARG INSTALL_RUBIN_PRERELEASE
COPY requirements/cuda.txt /tmp/cuda.txt
# flashinfer.txt also carries the pins of the FlashInfer dependencies that
# requirements/cuda.txt pins, so they are installed once, at the pinned version.
RUN mkdir /pins \
    && if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' /tmp/cuda.txt; \
    fi \
    && grep -E '^(torch|torchaudio|torchvision)==' /tmp/cuda.txt \
        | sed 's/[[:space:]]*#.*$//' > /pins/torch.txt \
    && test "$(wc -l < /pins/torch.txt)" -eq 3 \
    && grep -E '^(flashinfer-python|nvidia-cutlass-dsl(\[cu13\])?|apache-tvm-ffi|nvidia-cudnn-frontend)[=<>!~]' /tmp/cuda.txt \
        | sed 's/[[:space:]]*#.*$//' > /pins/flashinfer.txt \
    && test "$(wc -l < /pins/flashinfer.txt)" -eq 4
# Keep this file empty for builds that don't use Rubin pins.
COPY requirements/rubin-prerelease.txt /tmp/rubin-prerelease.txt
RUN if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        cp /tmp/rubin-prerelease.txt /pins/rubin-prerelease.txt; \
    else \
        : > /pins/rubin-prerelease.txt; \
    fi
# Extract only the uv settings that affect test dependencies.
COPY pyproject.toml tools/ci/extract_uv_config.py /tmp/
RUN python3 /tmp/extract_uv_config.py /tmp/pyproject.toml /pins/uv-pyproject.toml

#################### STAGE: base ####################
# Install PyTorch here and defer other runtime dependencies until after compilation.
FROM toolchain AS base

ARG INSTALL_RUBIN_PRERELEASE
ARG CUDA_VERSION
ARG PYTORCH_CUDA_INDEX_BASE_URL

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=requirement-pins /pins/rubin-prerelease.txt /tmp/vllm-requirements/rubin-prerelease.txt
# setup.py reads this path when packaging the compiled extensions.
COPY --from=requirement-pins /pins/torch.txt requirements/cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease PyTorch..." \
        && uv pip install --python /opt/venv/bin/python3 \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 torch torchaudio torchvision --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        # uv searches --extra-index-url before --index-url, so the CUDA-specific
        # PyTorch index goes in --extra-index-url to be searched first. With
        # unsafe-first-match, PyTorch packages then come from that index rather
        # than PyPI's default CUDA build (for example cu130 in a cu132 image).
        uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

# Track PyTorch lib versions used during build and match in downstream instances.
# We do this for both nightly and release so we can strip dependencies/*.txt as needed.
# Otherwise library dependencies can upgrade/downgrade torch incorrectly.
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip freeze | grep -i "^torch=\|^torchvision=\|^torchaudio=" > torch_lib_versions.txt \
    && TORCH_LIB_VERSIONS=$(cat torch_lib_versions.txt | xargs) \
    && echo "Installed torch libs: ${TORCH_LIB_VERSIONS}"

# CUDA arch list used by torch. Keep this explicit so GPU-less container builds
# do not depend on PyTorch's changing common-architecture fallback.
# From versions.json: .torch.cuda_arch_list
# Do not add +PTX here: vLLM filters torch's top-level PTX flag when it
# converts global gencode flags into per-kernel arch lists. If a specific
# kernel needs PTX, add +PTX to that kernel's CMake arch list instead.
ARG torch_cuda_arch_list='7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}

# =============================================================================
# PHASE 2 of 5: BUILD ARTIFACTS
# Stages: hybrid-test-wheels, rust-build-cache, layer-tools, rust-build,
# build-deps, csrc-build, kernel-symbol-map-build, kernel-symbol-map, build,
# extensions-build, dev, native-files, rust-files, python-files.
# Build the wheels and file layers that phases 4 and 5 install.
# =============================================================================

#################### STAGE: hybrid-test-wheels ####################
# mamba-ssm and causal-conv1d for the hybrid-model tests, built from pinned
# commits against base's torch. It rebuilds with base, in parallel with the
# longer csrc-build, so it adds no time to the image build. No arm64 or Rubin
# job runs these tests, so those builds leave /wheels empty. A failed build
# fails the image, except on torch nightly: its torch changes every run, so it
# warns, and only the hybrid jobs fail (in check-hybrid-test-deps.py) instead
# of the whole nightly run.
FROM base AS hybrid-test-wheels
ARG max_jobs=2
WORKDIR /workspace
COPY requirements/build/hybrid-test-deps.txt requirements/build/hybrid-test-deps.txt
COPY tools/build_hybrid_test_wheels.sh tools/build_hybrid_test_wheels.sh
RUN --mount=type=cache,target=/opt/uv/cache \
    mkdir -p /wheels \
    && if [ "$TARGETPLATFORM" = "linux/arm64" ] || [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then exit 0; fi \
    && uv pip install --python /opt/venv/bin/python3 --require-hashes --reinstall \
        -r requirements/build/hybrid-test-deps.txt \
    && { MAX_JOBS=${max_jobs} bash tools/build_hybrid_test_wheels.sh /wheels \
         || { [ "${PYTORCH_NIGHTLY}" = "1" ] \
              && echo "WARNING: mamba-ssm/causal-conv1d failed to build against torch nightly" \
              && rm -rf /wheels/*; }; }

#################### STAGE: rust-build-cache ####################
# Rust can build alongside the CUDA extensions without PyTorch.
FROM toolchain AS rust-build-cache

# Install native tools needed only for Rust builds.
RUN dnf install -y --setopt=install_weak_deps=False make perl-core \
    && dnf clean all \
    && rm -rf /var/cache/dnf

WORKDIR /workspace

COPY requirements/build/rust.txt requirements/build/rust.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 -r requirements/build/rust.txt

# Copy only the Rust build inputs; tools/build_rust.sh publishes artifacts needed
# by the wheel build stage.
COPY rust rust
COPY rust-toolchain.toml rust-toolchain.toml
COPY tools/build_rust.py tools/build_rust.py
COPY tools/build_rust.sh tools/build_rust.sh

# Cap cargo parallelism to avoid exhausting the CI host's open-file limit
# (rustc spawns enough concurrent processes to hit RLIMIT_NOFILE otherwise).
ENV CARGO_BUILD_JOBS=4

# BuildKit can run this stage in parallel with csrc-build. Keep Rust on a
# separate local sccache daemon while sharing the same remote cache backend.
ENV SCCACHE_SERVER_PORT=4227

# Build with a stable version so this target snapshot is keyed only by Rust
# inputs. The rust-build stage stamps the exact version into the binary.
RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    if [ "$USE_SCCACHE" = "1" ]; then \
        if [ -n "${SCCACHE_ENDPOINT}" ]; then export SCCACHE_ENDPOINT="${SCCACHE_ENDPOINT}"; fi; \
        export RUSTC_WRAPPER=sccache; \
        sccache --show-stats; \
    fi \
    && SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+docker.cache" bash tools/build_rust.sh \
    && if [ "$USE_SCCACHE" = "1" ]; then \
        sccache --show-stats; \
    fi

#################### STAGE: layer-tools ####################
# Small image for rust-build, the *-files and *-check stages and test-src, so a
# Python edit on a fresh builder pulls neither the compilers nor the runtime image.
FROM ${PYTHON_BASE_IMAGE} AS layer-tools

ARG PYTHON_VERSION
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL

RUN python3 -c "import sys; v = '%d.%d' % sys.version_info[:2]; \
        sys.exit(v != '${PYTHON_VERSION}' and f'PYTHON_BASE_IMAGE has Python {v}')" \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*' \
    && pip install --no-cache-dir --root-user-action=ignore \
        'packaging>=24.2' \
        pybase64 \
        'setuptools>=77.0.3,<81.0.0' \
        'setuptools-scm>=8.0' \
        'setuptools-rust>=1.9.0' \
        wheel

WORKDIR /workspace
COPY tools/ci/image_layers.py tools/ci/image_layers.py

#################### STAGE: rust-build ####################
# Stamp the exact Git-derived package version into the cached binary.
FROM layer-tools AS rust-build
COPY tools/build_rust.py tools/build_rust.py
COPY --from=rust-build-cache /workspace/vllm/vllm-rs /workspace/vllm/_rust_*.so vllm/
RUN --mount=type=bind,source=.git,target=.git \
    SETUPTOOLS_SCM_PRETEND_METADATA="{dirty=false}" \
    python3 tools/build_rust.py --stamp vllm/vllm-rs

#################### STAGE: build-deps ####################
# Share build requirements between csrc-build and build.
FROM base AS build-deps

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL

COPY requirements/build/cuda.txt requirements/build/cuda.txt

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing build requirements with Rubin prerelease PyTorch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing build requirements without torch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        && echo "Installing torch nightly..." \
        && grep -i "^torch=" torch_lib_versions.txt > /tmp/torch-only.txt \
        && test -s /tmp/torch-only.txt \
        && uv pip install --python /opt/venv/bin/python3 -r /tmp/torch-only.txt --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && rm -f /tmp/torch-only.txt; \
    else \
        echo "Installing build requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

#################### STAGE: csrc-build ####################
# A fixed wheel version keeps Git metadata out of the native build cache key.
FROM build-deps AS csrc-build

WORKDIR /workspace

COPY pyproject.toml setup.py CMakeLists.txt ./
COPY tools/build_rust.py tools/build_deepgemm_C.py tools/
COPY cmake cmake/
COPY csrc csrc/
COPY vllm/envs.py vllm/envs.py
COPY vllm/__init__.py vllm/__init__.py

# max jobs used by Ninja to build extensions
ARG max_jobs=2
ENV MAX_JOBS=${max_jobs}
# number of threads used by nvcc
ARG nvcc_threads=8
ENV NVCC_THREADS=$nvcc_threads

# Flag to control whether to use pre-built vLLM wheels
ARG VLLM_USE_PRECOMPILED=""
ARG VLLM_MERGE_BASE_COMMIT=""
ARG VLLM_MAIN_CUDA_VERSION=""

# Use dummy version for csrc-build wheel (only .so files are extracted, version doesn't matter)
ENV SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+csrc.build"

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 tools/use_existing_torch.py --prefix; \
    fi

# Build the vLLM wheel
# if USE_SCCACHE is set, use sccache to speed up compilation
# AWS credentials mounted at ~/.aws/credentials for sccache S3 auth (optional)
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    if [ "$USE_SCCACHE" = "1" ]; then \
        if [ -n "${SCCACHE_ENDPOINT}" ]; then export SCCACHE_ENDPOINT="${SCCACHE_ENDPOINT}"; fi \
        && export CMAKE_BUILD_TYPE=Release \
        && export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED}" \
        && export VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_MERGE_BASE_COMMIT}" \
        && export VLLM_MAIN_CUDA_VERSION="${VLLM_MAIN_CUDA_VERSION}" \
        && export VLLM_DOCKER_BUILD_CONTEXT=1 \
        && sccache --show-stats \
        && python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311 \
        && sccache --show-stats; \
    fi

ARG vllm_target_device="cuda"
ENV VLLM_TARGET_DEVICE=${vllm_target_device}
ENV CCACHE_DIR=/root/.cache/ccache
RUN --mount=type=cache,target=/root/.cache/ccache \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "$USE_SCCACHE" != "1" ]; then \
        # Clean any existing CMake artifacts
        rm -rf .deps && \
        mkdir -p .deps && \
        export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED}" && \
        export VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_MERGE_BASE_COMMIT}" && \
        export VLLM_DOCKER_BUILD_CONTEXT=1 && \
        python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311; \
    fi

#################### STAGE: kernel-symbol-map-build, kernel-symbol-map ####################
# Keep the per-commit CI symbol map outside the image build path.
FROM csrc-build AS kernel-symbol-map-build
ARG VLLM_KERNEL_SYMBOL_MAP=""
ARG buildkite_commit=""
COPY tools/ci/kernel_symbol_map.py tools/ci/kernel_symbol_map.py
# The optional map generator can leave the export directory empty.
RUN mkdir -p /kernel-symbol-map \
    && if [ "${VLLM_KERNEL_SYMBOL_MAP}" = "1" ]; then \
        python3 tools/ci/kernel_symbol_map.py \
            --build-root build --source-root . --commit "${buildkite_commit}" \
            --out /kernel-symbol-map/kernel_symbol_map.json.gz; \
    else echo "Skipping kernel symbol map (VLLM_KERNEL_SYMBOL_MAP != 1)"; fi

FROM scratch AS kernel-symbol-map
COPY --from=kernel-symbol-map-build /kernel-symbol-map/ /

#################### STAGE: build ####################
# Packages the wheel for PyPI from the source tree plus the prebuilt native and
# Rust artifacts. The images use native-files, rust-files and python-files.
FROM build-deps AS build

WORKDIR /workspace

# Copy pre-built csrc wheel directly
COPY --from=csrc-build /workspace/dist /precompiled-wheels
COPY --exclude=.git . .

# Drop the pre-built Rust artifacts into the source tree. setup.py detects
# them and ships them as-is, skipping the local Rust build.
COPY --from=rust-build /workspace/vllm/vllm-rs vllm/vllm-rs
COPY --from=rust-build /workspace/vllm/_rust_*.so vllm/

ARG GIT_REPO_CHECK=0
RUN --mount=type=bind,source=.git,target=.git \
    if [ "$GIT_REPO_CHECK" != "0" ]; then bash tools/check_repo.sh ; fi

ARG vllm_target_device="cuda"
ENV VLLM_TARGET_DEVICE=${vllm_target_device}

# Skip adding +precompiled suffix to version (preserves git-derived version)
ENV VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 tools/use_existing_torch.py --prefix; \
    fi

# Build the vLLM wheel
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=.git,target=.git \
    if [ "${vllm_target_device}" = "cuda" ]; then \
        export VLLM_USE_PRECOMPILED=1; \
        export VLLM_PRECOMPILED_WHEEL_LOCATION=$(ls /precompiled-wheels/*.whl); \
    fi && \
    python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311

# Check the size of the CUDA 13 wheel uploaded to PyPI
COPY .buildkite/check-wheel-size.py check-wheel-size.py
# sync the default value with .buildkite/check-wheel-size.py
ARG VLLM_MAX_SIZE_MB=500
ENV VLLM_MAX_SIZE_MB=$VLLM_MAX_SIZE_MB
ARG RUN_WHEEL_CHECK=true
RUN if [ "$RUN_WHEEL_CHECK" = "true" ] && \
        [ "${CUDA_VERSION%%.*}" = "13" ]; then \
        python3 check-wheel-size.py dist; \
    else \
        echo "Skipping wheel size check."; \
    fi

#################### STAGE: extensions-build ####################
# DeepEP wheels. Runs in parallel with csrc-build.
FROM base AS extensions-build

# Build DeepEP wheels
COPY tools/ep_kernels/install_python_libraries.sh /tmp/install_python_libraries.sh
COPY tools/ep_kernels/patches /tmp/patches
# Defaults moved here from tools/ep_kernels/install_python_libraries.sh for centralized version management
ARG DEEPEP_COMMIT_HASH=a56d6156febcd9976e55adc85b5155bfac9f28f8
ARG NVSHMEM_VER
ARG NCCL_VERSION
RUN --mount=type=cache,target=/opt/uv/cache \
    mkdir -p /tmp/ep_kernels_workspace/dist && \
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            > /tmp/nccl-override.txt && \
        export UV_OVERRIDE=/tmp/nccl-override.txt; \
    fi && \
    DEEPEP_ARCH_LIST='9.0a 10.0a' && \
    if [ "$(printf '%s\n' 12.9 "$CUDA_VERSION" | sort -V | head -n1)" = 12.9 ]; then \
        DEEPEP_ARCH_LIST="$DEEPEP_ARCH_LIST 10.3a"; \
    fi && \
    if nvcc --list-gpu-code | grep -Fx 'sm_107a' >/dev/null; then \
        DEEPEP_ARCH_LIST="$DEEPEP_ARCH_LIST 10.7a"; \
    fi && \
    export TORCH_CUDA_ARCH_LIST="$DEEPEP_ARCH_LIST" && \
    /tmp/install_python_libraries.sh \
        --workspace /tmp/ep_kernels_workspace \
        --mode wheel \
        ${DEEPEP_COMMIT_HASH:+--deepep-ref "$DEEPEP_COMMIT_HASH"} \
        ${NVSHMEM_VER:+--nvshmem-ver "$NVSHMEM_VER"} && \
    find /tmp/ep_kernels_workspace/nvshmem -name '*.a' -delete

# The checksum invalidates installs when the mounted wheels change.
RUN sha256sum /tmp/ep_kernels_workspace/dist/*.whl \
    > /tmp/ep_kernels_workspace/dist/wheels.sha256

#################### STAGE: dev ####################
# Development image: base plus all runtime and dev requirements. On the path
# to neither shipped image.
FROM base AS dev

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL

# Install libnuma-dev, required by fastsafetensors (fixes #20384)
RUN dnf install -y numactl-devel \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# Install the full runtime requirements (base carries PyTorch only).
COPY requirements/common.txt requirements/common.txt
COPY requirements/cuda.txt requirements/cuda.txt
COPY pyproject.toml pyproject.toml
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' requirements/cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' requirements/cuda.txt; \
    fi \
    && if [ "$(uname -m)" = "aarch64" ]; then \
        # Install these wheels on Ubuntu. They require a newer glibc on Arm.
        sed -i '/^PyNvVideoCodec\b/d; /^tilelang\b/d' requirements/cuda.txt; \
    fi \
    && if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] || [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        /opt/venv/bin/python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt; \
    else \
        uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

# Install development dependencies
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/test/cuda.in requirements/test/cuda.in
COPY requirements/test/cuda.txt requirements/test/cuda.txt
COPY requirements/dev.txt requirements/dev.txt
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing dev requirements plus torch nightly..." \
        && python3 tools/use_existing_torch.py --prefix \
        && test -s torch_lib_versions.txt \
        && cat torch_lib_versions.txt >> requirements/test/cuda.in \
        && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && uv pip install --python /opt/venv/bin/python3 -r torch_lib_versions.txt --pre \
        -r requirements/dev.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing dev requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/dev.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

#################### STAGE: native-files ####################
# The compiled extensions and the sources vendored with them.
FROM layer-tools AS native-files
COPY --from=csrc-build /workspace/dist /csrc-wheel
COPY .buildkite/check-wheel-size.py check-wheel-size.py
# Catch most oversized PyPI wheels here. The build stage checks the full wheel.
ARG CUDA_VERSION
ARG VLLM_MAX_SIZE_MB=500
ARG RUN_WHEEL_CHECK=true
RUN if [ "$RUN_WHEEL_CHECK" = "true" ] && [ "${CUDA_VERSION%%.*}" = "13" ]; then \
        VLLM_MAX_SIZE_MB="${VLLM_MAX_SIZE_MB}" python3 check-wheel-size.py /csrc-wheel; \
    fi \
    && python3 tools/ci/image_layers.py native /csrc-wheel/*.whl /out /record.csv

#################### STAGE: rust-files ####################
FROM layer-tools AS rust-files
# Copied, so that a named build context can replace rust-build.
COPY --from=rust-build /workspace/vllm/ vllm/
RUN python3 tools/ci/image_layers.py rust vllm /out /record.csv \
    && vllm/vllm-rs --version

#################### STAGE: python-files ####################
# Python files, package metadata and console scripts.
FROM layer-tools AS python-files

ARG CUDA_VERSION
ARG PYTORCH_NIGHTLY
ARG INSTALL_RUBIN_PRERELEASE

COPY --from=native-files /record.csv /records/native.csv
COPY --from=rust-files /record.csv /records/rust.csv
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY pyproject.toml setup.py README.md LICENSE ./
COPY requirements requirements/
COPY vllm vllm/

# The source copy is partial, so ask the full checkout whether it is dirty.
ARG GIT_REPO_CHECK=0
RUN --mount=type=bind,source=.git,target=.git \
    --mount=type=bind,target=/src \
    if [ "$GIT_REPO_CHECK" != "0" ]; then (cd /src && bash tools/check_repo.sh); fi \
    && DIRTY=$(git -C /src diff --quiet && echo false || echo true) \
    && export SETUPTOOLS_SCM_PRETEND_METADATA="{dirty=${DIRTY}}" \
    && if [ "${PYTORCH_NIGHTLY}" = "1" ] || [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 tools/use_existing_torch.py --prefix; \
    fi \
    && VLLM_SKIP_NATIVE_BUILD=1 VLLM_TARGET_DEVICE=cuda VLLM_CUDA_VERSION="${CUDA_VERSION}" \
        python3 setup.py bdist_wheel --dist-dir=dist \
    && pip install --no-index --no-deps --no-compile --root-user-action=ignore \
        --prefix /out/usr/local dist/*.whl \
    && python3 tools/ci/image_layers.py python /out /records/native.csv /records/rust.csv \
    && cp /out/usr/local/lib/python*/dist-packages/vllm-*.dist-info/METADATA /METADATA

# =============================================================================
# PHASE 3 of 5: RUNTIME BASE
# Stage: vllm-runtime-base.
# What the release image and the CI test image share: OS packages, Python,
# CUDA JIT tools and the runtime Python requirements. No vLLM code yet.
# =============================================================================

#################### STAGE: vllm-runtime-base ####################
FROM ${FINAL_BASE_IMAGE} AS vllm-runtime-base

ARG INSTALL_RUBIN_PRERELEASE
ARG TARGETPLATFORM
ARG max_jobs=2
ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG NCCL_VERSION
ARG CUBLAS_VERSION
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL
ARG GET_PIP_URL

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /vllm-workspace

# Python version string for paths (e.g., "314" for 3.14)
RUN PYTHON_VERSION_STR=$(echo ${PYTHON_VERSION} | sed 's/\.//g') && \
    echo "export PYTHON_VERSION_STR=${PYTHON_VERSION_STR}" >> /etc/environment

# Install Python and system dependencies
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        software-properties-common \
        curl \
        sudo \
        ffmpeg \
        libturbojpeg \
        libwebp7 \
        libsm6 \
        libxext6 \
        libgl1 \
    && if [ ! -z ${DEADSNAKES_MIRROR_URL} ] ; then \
        if [ ! -z "${DEADSNAKES_GPGKEY_URL}" ] ; then \
            mkdir -p -m 0755 /etc/apt/keyrings ; \
            curl -L ${DEADSNAKES_GPGKEY_URL} | gpg --dearmor > /etc/apt/keyrings/deadsnakes.gpg ; \
            sudo chmod 644 /etc/apt/keyrings/deadsnakes.gpg ; \
            echo "deb [signed-by=/etc/apt/keyrings/deadsnakes.gpg] ${DEADSNAKES_MIRROR_URL} $(lsb_release -cs) main" > /etc/apt/sources.list.d/deadsnakes.list ; \
        fi ; \
    else \
        for i in 1 2 3; do \
            add-apt-repository -y ppa:deadsnakes/ppa && break || \
            { echo "Attempt $i failed, retrying in 5s..."; sleep 5; }; \
        done ; \
    fi \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv \
        libibverbs-dev \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1 \
    && update-alternatives --set python3 /usr/bin/python${PYTHON_VERSION} \
    && ln -sf /usr/bin/python${PYTHON_VERSION}-config /usr/bin/python3-config \
    && rm -f /usr/lib/python${PYTHON_VERSION}/EXTERNALLY-MANAGED \
    && curl -sS ${GET_PIP_URL} | python${PYTHON_VERSION} \
    && python3 --version && python3 -m pip --version

# Install CUDA development tools for runtime JIT compilation
# (FlashInfer, DeepGEMM, EP kernels all require compilation at runtime)
RUN CUDA_VERSION_DASH=$(echo $CUDA_VERSION | cut -d. -f1,2 | tr '.' '-') && \
    apt-get update -y && \
    apt-get install -y --no-install-recommends --allow-change-held-packages \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cudart-${CUDA_VERSION_DASH} \
        cuda-nvrtc-${CUDA_VERSION_DASH} \
        # FlashInfer's runtime JIT-compiled kernels (e.g. trtllm_fmha_kernel_launcher.cu)
        # #include <nvrtc.h>, which only the -dev package ships.
        cuda-nvrtc-dev-${CUDA_VERSION_DASH} \
        cuda-cuobjdump-${CUDA_VERSION_DASH} \
        libcurand-dev-${CUDA_VERSION_DASH} \
        libcublas-dev-${CUDA_VERSION_DASH} \
        # Required by fastsafetensors (fixes #20384)
        libnuma-dev \
        # numactl CLI for NUMA binding at runtime
        numactl && \
    rm -rf /var/lib/apt/lists/* && \
    # Drop six large CUDA static archives (~1.2 GB) that vLLM and FlashInfer
    # runtime JIT do not link (they link the shared CUDA libraries instead).
    # Exact filenames, NOT a *_static.a wildcard: nvcc links libcudart_static.a
    # by default and -rdc device linking needs libcudadevrt.a, so both stay.
    # CUDA packages vary by version, so some archives may be absent.
    rm -f /usr/local/cuda/lib64/libcublas_static.a \
          /usr/local/cuda/lib64/libcublasLt_static.a \
          /usr/local/cuda/lib64/libcurand_static.a \
          /usr/local/cuda/lib64/libnvrtc_static.a \
          /usr/local/cuda/lib64/libnvrtc-builtins_static.a \
          /usr/local/cuda/lib64/libnvptxcompiler_static.a

# Ensures nvcc/ptxas (installed above, needed at runtime for FlashInfer/
# DeepGEMM/EP kernel JIT compilation) are reachable on PATH. Harmless no-op
# if already set by FINAL_BASE_IMAGE.
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# Install the initialized-snapshot runtime on the architecture supported by
# `vllm snapshot`. CRIU and its CUDA plugin are built from the same pinned
# source. The `cuda-checkpoint`-compatible helper is built from NVIDIA Dynamo's
# Apache-2.0 source against the public CUDA Driver checkpoint APIs instead of
# redistributing NVIDIA's proprietary cuda-checkpoint binary. The helper uses
# checkpoint APIs (CUcheckpointGpuPair) that first appear in the CUDA 13
# headers, so CUDA 12.x images skip the snapshot runtime.
COPY tools/install_snapshot_runtime.sh /usr/local/bin/install_snapshot_runtime.sh
RUN if [ "${TARGETPLATFORM}" = "linux/amd64" ] \
        && [ "${CUDA_VERSION%%.*}" -ge 13 ]; then \
        MAX_JOBS="${max_jobs}" /usr/local/bin/install_snapshot_runtime.sh; \
    else \
        echo "Initialized snapshots are not installed for ${TARGETPLATFORM} with CUDA ${CUDA_VERSION}"; \
    fi

ENV CRIU_CUDA_PLUGIN_DIR=/usr/local/lib/criu

# Install uv for faster pip installs (--no-cache-dir avoids baking pip's wheel cache)
RUN python3 -m pip install --no-cache-dir uv

# Environment for uv
# Redirect uv's managed Python and download cache out of /root/ so downstream
# images (`FROM vllm/vllm-openai` + `USER <uid>`) and direct non-root runs
# (`docker run --user <uid>:<gid>`) can read and execute them. See #15174,
# #15359, #31959.
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_LINK_MODE=copy
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
ENV UV_COMPILE_BYTECODE=1
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" \
    && chgrp -R 0 /opt/uv \
    && chmod -R g+rwX,a+rX /opt/uv

# DeepEPv2 GIN requires NCCL >= 2.30.4 at both compile and runtime. torch pins
# an older version as a transitive dep; this override forces uv to use our
# pinned version whenever nvidia-nccl-cu* is resolved.
RUN CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    : > /etc/uv-overrides.txt && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            >> /etc/uv-overrides.txt; \
    fi && \
    if [ -n "$CUBLAS_VERSION" ] && [ "$CUDA_MAJOR" -ge 13 ]; then \
        echo "nvidia-cublas==${CUBLAS_VERSION}" \
            >> /etc/uv-overrides.txt; \
    fi
ENV UV_OVERRIDE=/etc/uv-overrides.txt

# ----------------------------------------------------------------------
# Non-root support (opt-in)
# ----------------------------------------------------------------------
# Create a conventional `vllm` user (UID 2000, GID 0) so the image can be
# run under `--user 2000:0` or the opt-in `vllm-openai-nonroot` target.
#
# Design notes:
#   * GID 0 + group-writable cache dirs follow the OpenShift arbitrary-UID
#     pattern, so any UID that is a member of group 0 at runtime can write
#     to /home/vllm and /opt/uv without additional chown work.
#   * The default `vllm-openai` image keeps `USER root`, so every existing
#     `docker run vllm/vllm-openai ...` / K8s manifest / `FROM vllm/vllm-openai`
#     + `RUN uv pip install --system ...` flow is unchanged.
#   * The entrypoint wrapper below is only used by `vllm-openai-nonroot`; it
#     handles the OpenShift arbitrary-UID case (UID not in /etc/passwd).
# See #31959 and docs/deployment/docker.md.
RUN useradd --uid 2000 --gid 0 --create-home --home-dir /home/vllm \
        --shell /bin/bash vllm \
    && mkdir -p /home/vllm/.cache /home/vllm/.config \
    && chown -R 2000:0 /home/vllm \
    && chmod -R g+rwX /home/vllm \
    # Allow the entrypoint wrapper to append a /etc/passwd entry for an
    # arbitrary runtime UID that shares GID 0. Without this, `whoami`, bash's
    # `\u` prompt, `id -un`, and anything else that calls `getpwuid()`
    # directly return "I have no name!" for OpenShift-style arbitrary UIDs.
    # This matches the convention used by Red Hat UBI base images.
    && chgrp 0 /etc/passwd /etc/group \
    && chmod g=u /etc/passwd /etc/group
COPY docker/entrypoints/vllm-nonroot-entrypoint.sh \
    /usr/local/bin/vllm-nonroot-entrypoint.sh
RUN chmod 0755 /usr/local/bin/vllm-nonroot-entrypoint.sh

# Enable CUDA forward compatibility by setting '-e VLLM_ENABLE_CUDA_COMPATIBILITY=1'
# Only needed for datacenter/professional GPUs with older drivers.
# See: https://docs.nvidia.com/deploy/cuda-compatibility/
ENV VLLM_ENABLE_CUDA_COMPATIBILITY=0
# The final image's compat libraries, which can be newer than torch's CUDA.
ENV VLLM_CUDA_COMPATIBILITY_PATH=/usr/local/cuda/compat

# The three installs below go from largest and rarest to change to smallest
# and most often changed, so a routine dependency bump reruns only the last
# one and hosts do not pull PyTorch or the FlashInfer kernels again.
ARG PYTORCH_CUDA_INDEX_BASE_URL

# 1. PyTorch and its CUDA libraries. Reruns only when a PyTorch pin changes.
COPY --from=requirement-pins /pins/torch.txt /tmp/pins/torch.txt
COPY --from=requirement-pins /pins/rubin-prerelease.txt /tmp/vllm-requirements/rubin-prerelease.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    else \
        # The CUDA-specific index goes in --extra-index-url, which uv ranks
        # above --index-url: see the same install in the base stage.
        uv pip install --system \
            -r /tmp/pins/torch.txt \
            --index-url https://pypi.org/simple \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            --index-strategy unsafe-first-match; \
    fi

# 2. FlashInfer with its precompiled kernels for all GPU architectures (the
# default). Keep the installed torch and CUDA bindings: resolving FlashInfer
# alone can replace the CUDA 13 torch wheel with a CUDA 12 build.
# `vllm download-kernels` wraps this command but vLLM is only installed in later
# stages, and running it there would rebuild this large layer for every wheel.
COPY --from=requirement-pins /pins/flashinfer.txt /tmp/pins/flashinfer.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=cache,target=/opt/pip/cache \
    uv pip freeze --system > /tmp/pins/installed.txt \
    && if ! grep -q '^torch==' /tmp/pins/installed.txt; then \
        echo "Expected an installed torch version before installing FlashInfer" >&2; \
        exit 1; \
    fi \
    && grep -E '^(torch|cuda-bindings)==' /tmp/pins/installed.txt > /tmp/pins/constraints.txt \
    && uv pip install --system -c /tmp/pins/constraints.txt \
        -r /tmp/pins/flashinfer.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match \
    && PIP_CACHE_DIR=/opt/pip/cache flashinfer download-kernels

# 3. Every other runtime requirement. The packages installed above already
# satisfy their pins, so this adds only the rest.
COPY requirements/common.txt /tmp/common.txt
COPY requirements/cuda.txt /tmp/requirements-cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' /tmp/requirements-cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' /tmp/requirements-cuda.txt; \
    fi && \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        sed -Ei '/^[[:space:]]*(torch|torchvision|torchaudio)[[:space:]]*==/Id' \
            /tmp/requirements-cuda.txt \
        && uv pip install --system -r /tmp/requirements-cuda.txt \
        && uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    else \
        uv pip install --system \
            -r /tmp/requirements-cuda.txt \
            --index-url https://pypi.org/simple \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            --index-strategy unsafe-first-match; \
    fi && \
    rm -r /tmp/requirements-cuda.txt /tmp/common.txt /tmp/vllm-requirements /tmp/pins

# FlashInfer's PyPI wheel leaves out the sources of its experimental kernels.
# vLLM JIT-compiles one of them, the Cake NVFP4 MLA decode (`nvfp4` KV cache on
# MLA), which needs CUDA 13.4+. Copy its sources from the same release's sdist
# into the installed package, where FlashInfer looks for them. pip does not
# track these files, so rerun this after changing FlashInfer in a derived image.
RUN if [ "$(printf '%s\n' 13.4 "${CUDA_VERSION}" | sort -V | head -n1)" = "13.4" ]; then \
        src=flashinfer/experimental/cake_mla_nvfp4_paged_decode/csrc \
        && ver=$(python3 -c 'from importlib.metadata import version; print(version("flashinfer-python"))') \
        && site=$(python3 -c 'from importlib.metadata import distribution; print(distribution("flashinfer-python").locate_file(""))') \
        && curl -fsSL --retry 3 -o /tmp/flashinfer-sdist.tar.gz \
            "https://files.pythonhosted.org/packages/source/f/flashinfer-python/flashinfer_python-${ver}.tar.gz" \
        && rm -rf "${site:?}/${src}" \
        && tar -xzf /tmp/flashinfer-sdist.tar.gz --no-same-owner -C "${site}" --strip-components=1 \
            "flashinfer_python-${ver}/${src}" \
        && rm /tmp/flashinfer-sdist.tar.gz; \
    fi

# ============================================================
# OPENAI API SERVER DEPENDENCIES
# Pre-install these to avoid reinstalling on every vLLM wheel rebuild
# ============================================================

# Install gdrcopy (saves ~6s per build)
# TODO (huydhn): There is no prebuilt gdrcopy package on 12.9 at the moment
ARG GDRCOPY_CUDA_VERSION=12.8
ARG GDRCOPY_OS_VERSION=Ubuntu24_04
ARG TARGETPLATFORM
COPY tools/install_gdrcopy.sh /tmp/install_gdrcopy.sh
RUN set -eux; \
    case "${TARGETPLATFORM}" in \
      linux/arm64) UUARCH="aarch64" ;; \
      linux/amd64) UUARCH="x64" ;; \
      *) echo "Unsupported TARGETPLATFORM: ${TARGETPLATFORM}" >&2; exit 1 ;; \
    esac; \
    /tmp/install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "${GDRCOPY_CUDA_VERSION}" "${UUARCH}" && \
    rm /tmp/install_gdrcopy.sh

# Install vllm-openai dependencies (saves ~2.6s per build)
# These are stable packages that don't depend on vLLM itself
# From versions.json: .openai_server_extras.timm, .openai_server_extras.runai_model_streamer,
# .openai_server_extras.gguf (NVFP4 GGUF checkpoints, e.g. RecursiveSI/flint-nvfp4-gguf)
ARG TIMM_VERSION=">=1.0.17"
ARG RUNAI_MODEL_STREAMER_VERSION=">=0.17.1"
ARG GGUF_VERSION=">=0.19.0"
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system accelerate 'modelscope<1.38' \
        "timm${TIMM_VERSION}" "runai-model-streamer[s3,gcs,azure]${RUNAI_MODEL_STREAMER_VERSION}" \
        "gguf${GGUF_VERSION}"

# CUDA image changed from /usr/local/nvidia to /usr/local/cuda in 12.8 but will
# return to /usr/local/nvidia in 13.0 to allow container providers to mount drivers
# consistently from the host (see https://github.com/vllm-project/vllm/issues/18859).
# Until then, add /usr/local/nvidia/lib64 before the image cuda path (already on
# LD_LIBRARY_PATH via CUDA_HOME above) to allow override.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}

# =============================================================================
# PHASE 4 of 5: CI TEST IMAGE
# Stages: test-deps, test-packages, test-check, test-src, test.
# The per-commit CI image (`--target test`). Nothing in the release image
# comes from this phase.
# =============================================================================

#################### STAGE: test-deps ####################
# Stable dependencies for the unit testing image
FROM vllm-runtime-base AS test-deps

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

RUN apt-get update -y \
    && apt-get install -y git \
    && rm -rf /var/lib/apt/lists/*

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install hybrid test wheels offline. The test lock supplies their dependencies.
RUN --mount=type=bind,from=hybrid-test-wheels,source=/wheels,target=/tmp/hybrid-test-wheels \
    --mount=type=cache,target=/opt/uv/cache \
    if ls /tmp/hybrid-test-wheels/*.whl >/dev/null 2>&1; then \
        uv pip install --system --no-deps --offline /tmp/hybrid-test-wheels/*.whl \
        && cp /tmp/hybrid-test-wheels/commits.txt /opt/hybrid-test-deps-commits.txt; \
    fi

# Install development dependencies (for testing)
COPY requirements/common.txt requirements/common.txt
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/test/cuda.in requirements/test/cuda.in
COPY requirements/test/cuda.txt requirements/test/cuda.txt
COPY requirements/dev.txt requirements/dev.txt
# Use the extracted uv settings when installing test dependencies.
COPY --from=requirement-pins /pins/uv-pyproject.toml pyproject.toml
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    CUDA_MAJOR="${CUDA_VERSION%%.*}"; \
    if [ "$CUDA_MAJOR" -ge 12 ]; then \
        if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
            echo "Installing dev requirements plus torch nightly..." \
            && python3 tools/use_existing_torch.py --prefix \
            && test -s torch_lib_versions.txt \
            && cat torch_lib_versions.txt >> requirements/test/cuda.in \
            && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            && uv pip install --system -r torch_lib_versions.txt --pre \
            -r requirements/dev.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
        else \
            echo "Installing dev requirements..." \
            && if [ "$TARGETPLATFORM" = "linux/arm64" ]; then \
                echo "Recompiling test requirements for arm64..." \
                && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
                --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
            fi \
            && uv pip install --system -r requirements/dev.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
        fi \
    fi

# Install missing KV connectors from the lock on stable x86 CUDA 13.
COPY requirements/test/kv_connectors_cuda.txt requirements/test/kv_connectors_cuda.txt
COPY tools/kv_connector_lock.py tools/kv_connector_lock.py
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "${PYTORCH_NIGHTLY}" != "1" ] \
        && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        uv pip freeze --system | sort > /tmp/kv-before.txt \
        && python3 tools/kv_connector_lock.py plan \
            requirements/test/kv_connectors_cuda.txt /tmp/kv-new.txt \
        # The NCCL UV_OVERRIDE would enter --require-hashes as an unhashed requirement.
        && env -u UV_OVERRIDE uv pip install --system --require-hashes --no-deps \
            -r /tmp/kv-new.txt \
        && uv pip freeze --system | sort > /tmp/kv-after.txt \
        && if comm -23 /tmp/kv-before.txt /tmp/kv-after.txt | grep .; then \
            echo "kv_connectors_cuda.txt changed the packages above; recompile it" >&2; \
            exit 1; \
        fi \
        && rm -f /tmp/kv-before.txt /tmp/kv-after.txt /tmp/kv-new.txt; \
    fi

# Resolve runtime dependencies here so installing the wheel cannot change them.
COPY requirements/cuda.txt requirements/cuda.txt
RUN --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    # The same CUDA 12 substitutions setup.py makes in the wheel's requirements.
    if [ "${CUDA_VERSION%%.*}" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' requirements/cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' requirements/cuda.txt; \
    fi \
    && if [ "${PYTORCH_NIGHTLY}" = "1" ]; then python3 tools/use_existing_torch.py --prefix; fi \
    && /tmp/uv_install_cuda.sh "${PYTORCH_NIGHTLY}" "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" -r requirements/cuda.txt

# torchao and conch for the Quantization steps, which put /opt/quantization-deps on
# PYTHONPATH. Kept out of site-packages so other jobs never see them (see
# requirements/test/quantization_deps.in): importing torchao initializes CUDA, which
# breaks tests that fork, and an installed conch changes vLLM's kernel choice.
COPY requirements/test/quantization_deps_cuda.txt requirements/test/quantization_deps_cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        # The NCCL UV_OVERRIDE would enter --require-hashes as an unhashed requirement.
        env -u UV_OVERRIDE uv pip install --python python3 --require-hashes --no-deps \
            --target /opt/quantization-deps -r requirements/test/quantization_deps_cuda.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu132; \
    fi \
    && if ! python3 -c "import importlib.util, sys; sys.exit(any(importlib.util.find_spec(m) for m in ('torchao', 'conch')))"; then \
        echo "torchao or conch is importable from the default path; keep them in /opt/quantization-deps only" >&2; \
        exit 1; \
    fi

# Install the test helpers at their final source paths.
COPY tests/vllm_test_utils tests/vllm_test_utils
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system -e tests/vllm_test_utils

# Install DeepEP last so wheel changes leave other test dependencies cached.
COPY --from=extensions-build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=extensions-build,src=/tmp/ep_kernels_workspace/dist,target=/tmp/ep-kernels-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    /tmp/uv_install_cuda.sh 0 "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/ep-kernels-dist/*.whl

# Nothing installed after the lock may change its packages.
RUN if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "${PYTORCH_NIGHTLY}" != "1" ] \
        && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        python3 tools/kv_connector_lock.py verify requirements/test/kv_connectors_cuda.txt; \
    fi

#################### STAGE: test-packages, test-check ####################
# vLLM's files are copied in without resolving dependencies, so check them here.
FROM test-deps AS test-packages
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')" \
    && mkdir /packages && cp --parents ./*.dist-info/METADATA /packages

FROM layer-tools AS test-check
COPY --from=test-packages /packages /packages
COPY --from=python-files /METADATA /METADATA
RUN python3 tools/ci/image_layers.py check /METADATA /packages \
        || { echo "Add them to requirements/test/cuda.in and recompile the lock" >&2; exit 1; } \
    && mkdir /ok

#################### STAGE: test-src ####################
# The merge base, which the Python-only install test reads because the image has
# no Git history. A shallow checkout may lack origin/main or a common ancestor
# (exit 1).
FROM layer-tools AS test-src
WORKDIR /src
RUN --mount=type=bind,source=.git,target=/git \
    git --git-dir=/git show-ref --verify --quiet refs/remotes/origin/main \
    && git --git-dir=/git merge-base HEAD origin/main > .ci-merge-base \
    || { test "$?" = 1 && rm -f .ci-merge-base; }

#################### STAGE: test ####################
# Link each tree separately so Python edits can reuse compiled layers.
FROM test-deps AS test

# An empty directory, copied so that a failed check fails the build.
COPY --link --from=test-check /ok/ /
COPY --link --from=native-files /out/ /
COPY --link --from=rust-files /out/ /
COPY --link --from=python-files /out/ /
# Keep the vllm package off the import path, and in its own layer so a Python
# edit reuses the rest of the checkout.
COPY --link --exclude=.git --exclude=.ci-merge-base --exclude=vllm . /vllm-workspace/
COPY --link vllm /vllm-workspace/src/vllm/
COPY --link --from=test-src /src/ /vllm-workspace/

# enable fast downloads from hf (for testing)
ENV HF_XET_HIGH_PERFORMANCE 1

# increase timeout for hf downloads (for testing)
ENV HF_HUB_DOWNLOAD_TIMEOUT 60

# Catch GPU<->CPU syncs in execute_model/sample_tokens
ENV VLLM_GPU_SYNC_CHECK=error

# =============================================================================
# PHASE 5 of 5: RELEASE IMAGE
# Stages: release-deps, release-packages, release-check, vllm-base,
# vllm-openai-base, vllm-sagemaker, vllm-openai, vllm-openai-nonroot.
# From here to the end of the file: the image users run
# (`--target vllm-openai`).
# =============================================================================

#################### STAGE: release-deps ####################
# Everything the release image installs besides vLLM itself.
FROM vllm-runtime-base AS release-deps

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

ARG PYTORCH_NIGHTLY

# A nightly build first installs the torch that the extensions compiled against.
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
COPY --from=extensions-build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=extensions-build,src=/tmp/ep_kernels_workspace/dist,target=/tmp/ep-kernels-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    /tmp/uv_install_cuda.sh "${PYTORCH_NIGHTLY}" "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/ep-kernels-dist/*.whl

ARG INSTALL_KV_CONNECTORS=false
ARG EFA_INSTALLER_VERSION
ARG EFA_INSTALLER_SHA256

# install kv_connectors if requested
# Do not add +PTX here; see the main TORCH_CUDA_ARCH_LIST comment above.
ARG torch_cuda_arch_list='7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/kv_connectors.txt,target=/tmp/vllm-requirements/kv_connectors.txt,ro \
    --mount=type=bind,source=requirements/kv_connectors_cu12.txt,target=/tmp/vllm-requirements/kv_connectors_cu12.txt,ro \
    --mount=type=bind,source=requirements/test/kv_connectors_cuda.overrides,target=/tmp/vllm-requirements/kv_connectors.overrides,ro \
    --mount=type=bind,source=tools/install_kv_connectors.sh,target=/tmp/install_kv_connectors.sh,ro \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then \
        /tmp/install_kv_connectors.sh /tmp/vllm-requirements; \
    fi

# Install the AWS EFA userspace with the KV connectors: NIXL's LIBFABRIC plugin
# and Mooncake's EFA transport load libfabric at runtime.
RUN --mount=type=bind,source=tools/install_efa.sh,target=/tmp/install_efa.sh,ro \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then /tmp/install_efa.sh "${EFA_INSTALLER_VERSION}" "${EFA_INSTALLER_SHA256}"; fi
# Mooncake registers GPU memory for RDMA via nvidia-peermem by default. Hosts
# without that module loaded (e.g. GB200) must pass WITH_NVIDIA_PEERMEM=0 at run
# time; see docs/features/mooncake_connector_usage.md. Deliberately not an ENV
# here so the image does not override mooncake's own default.

# Install Rubin prerelease dependencies when explicitly requested. Keep this the
# last install that resolves dependencies: it restores the torch nightly and the
# Triton it requires after the installs above. Only the nixl-cu12 cleanup below
# may follow it.
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,from=requirement-pins,source=/pins/rubin-prerelease.txt,target=/tmp/vllm-requirements/rubin-prerelease.txt,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease requirements..." \
        && uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    fi

# The nixl meta-package depends on both nixl-cu12 and nixl-cu13 and imports the
# one matching torch's CUDA major, so on CUDA 13 nixl-cu12 is unused. Drop it,
# as the CI image does (kv_connectors_cuda.txt omits nixl-cu12). This runs after
# every install that resolves nixl's dependencies: both the KV connector and the
# Rubin prerelease requirements pin nixl, and either would reinstall nixl-cu12.
# Both wheels install the same example scripts and asio.pc, which the uninstall
# removes, so reinstall nixl-cu13 to restore them.
RUN --mount=type=cache,target=/opt/uv/cache \
    set -eu; \
    NIXL_CU12_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('nixl-cu12'))" 2>/dev/null || true); \
    NIXL_CU13_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('nixl-cu13'))" 2>/dev/null || true); \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ -n "${NIXL_CU12_VERSION}" ] && [ -n "${NIXL_CU13_VERSION}" ]; then \
        uv pip uninstall --system nixl-cu12; \
        uv pip install --system --no-deps --reinstall "nixl-cu13==${NIXL_CU13_VERSION}"; \
    fi

#################### STAGE: release-packages, release-check ####################
FROM release-deps AS release-packages
RUN uv pip list
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')" \
    && mkdir /packages && cp --parents ./*.dist-info/METADATA /packages

FROM layer-tools AS release-check
COPY --from=release-packages /packages /packages
COPY --from=python-files /METADATA /METADATA
RUN python3 tools/ci/image_layers.py check /METADATA /packages \
    && mkdir /ok

#################### STAGE: vllm-base ####################
# Use only `COPY --link` from here on. A RUN makes the builder pull the image
# below it, even when only Python files changed.
FROM release-deps AS vllm-base

# An empty directory, copied so that a failed check fails the build.
COPY --link --from=release-check /ok/ /
COPY --link --from=native-files /out/ /
COPY --link --from=rust-files /out/ /
COPY --link --from=python-files /out/ /
COPY --link examples /vllm-workspace/examples
COPY --link benchmarks /vllm-workspace/benchmarks
COPY --link vllm/collect_env.py /vllm-workspace/

#################### STAGE: vllm-openai-base ####################
# Build metadata shared by the openai-style images.
FROM vllm-base AS vllm-openai-base

ARG VLLM_BUILD_COMMIT
ARG VLLM_BUILD_PIPELINE
ARG VLLM_BUILD_URL
ARG VLLM_IMAGE_TAG
ENV VLLM_USAGE_SOURCE production-docker-image
ENV VLLM_BUILD_COMMIT=${VLLM_BUILD_COMMIT:-unknown} \
    VLLM_BUILD_PIPELINE=${VLLM_BUILD_PIPELINE:-local} \
    VLLM_BUILD_URL=${VLLM_BUILD_URL:-} \
    VLLM_IMAGE_TAG=${VLLM_IMAGE_TAG:-local/vllm-openai:dev}
LABEL org.opencontainers.image.source="https://github.com/vllm-project/vllm" \
      org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
      org.opencontainers.image.version="${VLLM_IMAGE_TAG}" \
      org.opencontainers.image.url="${VLLM_BUILD_URL}" \
      ai.vllm.build.commit="${VLLM_BUILD_COMMIT}" \
      ai.vllm.build.pipeline="${VLLM_BUILD_PIPELINE}" \
      ai.vllm.build.url="${VLLM_BUILD_URL}" \
      ai.vllm.image.tag="${VLLM_IMAGE_TAG}"

#################### STAGE: vllm-sagemaker ####################
# define sagemaker first, so it is not default from `docker build`
FROM vllm-openai-base AS vllm-sagemaker

COPY --link --chmod=755 examples/deployment/sagemaker-entrypoint.sh /vllm-workspace/
ENTRYPOINT ["./sagemaker-entrypoint.sh"]

#################### STAGE: vllm-openai ####################
FROM vllm-openai-base AS vllm-openai

# To run the image as non-root, either build the `vllm-openai-nonroot` target
# below, or in a derived Dockerfile uncomment the following line and ensure
# any additional layers chgrp-0 / chmod-g+rwX paths they write to. The `vllm`
# user (UID 2000, GID 0) is already created in the `vllm-runtime-base` stage.
# See docs/deployment/docker.md.
# USER vllm
ENTRYPOINT ["vllm", "serve"]

#################### STAGE: vllm-openai-nonroot ####################
# Non-root-ready variant of `vllm-openai`. Built via:
#   docker build --target vllm-openai-nonroot -t vllm:openai-nonroot \
#       -f docker/Dockerfile .
#
# Runtime behavior:
#   * Default USER is `vllm` (UID 2000, GID 0) created in `vllm-runtime-base`.
#   * HOME is /home/vllm, pre-created group-0-writable so arbitrary UIDs in
#     group 0 (OpenShift / `--user <uid>:0`) can also use the image.
#   * Entrypoint wrapper handles the "UID not in /etc/passwd" case for truly
#     arbitrary UIDs by falling back HOME/USER to sane writable defaults.
#   * All cache/config envs (HF_HOME, VLLM_CACHE_ROOT, TRITON_CACHE_DIR, ...)
#     remain unset so their library defaults resolve to $HOME/.cache/... ,
#     which is writable.
FROM vllm-openai AS vllm-openai-nonroot

USER vllm
WORKDIR /home/vllm
ENTRYPOINT ["/usr/local/bin/vllm-nonroot-entrypoint.sh"]
