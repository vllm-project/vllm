#!/usr/bin/env bash
# Build the CUDA 13 mooncake-transfer-engine wheel from a Git commit, with the
# build profile of Mooncake's own release workflow
# (.github/workflows/_build-wheel.yaml, variant cuda13). Run as root in a PyTorch
# manylinux builder image with CUDA 13.
#
# Usage: build_mooncake_wheel.sh <repo_url> <commit> <output_dir> [patch_dir]
#   patch_dir  *.patch files to apply on top of the commit
# Env: PYTHON_VERSION (e.g. 3.14)
set -euo pipefail

repo=$1
commit=$2
output_dir=$3
patch_dir=${4:+$(realpath "$4")}
PYBIN="/opt/python/cp${PYTHON_VERSION//./}-cp${PYTHON_VERSION//./}/bin"
LIBFABRIC_HEADERS_VERSION=1.18.3

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git init -q "$work/mooncake"
cd "$work/mooncake"
git fetch -q --depth 1 "$repo" "$commit"
git checkout -q FETCH_HEAD
if [ -n "$patch_dir" ]; then
    git apply --verbose "$patch_dir"/*.patch
fi
# A local version label tells this wheel from the release it is based on.
sed -i -E "s/^version = \"([^\"]+)\"/version = \"\1+g${commit:0:10}${patch_dir:+.patched}\"/" \
    mooncake-wheel/pyproject.toml

export PATH="$PYBIN:$PATH:/usr/local/go/bin" CUDA_HOME=/usr/local/cuda
unset VIRTUAL_ENV
python3 -m pip install --quiet "cmake<4" ninja setuptools wheel

# The EFA transport needs only libfabric's headers at build time.
mkdir "$work/libfabric"
curl --retry 3 -fsSL "https://github.com/ofiwg/libfabric/archive/refs/tags/v${LIBFABRIC_HEADERS_VERSION}.tar.gz" |
    tar xz -C "$work/libfabric" --strip-components=1 \
        "libfabric-${LIBFABRIC_HEADERS_VERSION}/include/rdma"

cmake_args=(-DBUILD_UNIT_TESTS=OFF -DUSE_HTTP=ON -DUSE_CUDA=ON -DWITH_EP=ON
    -DENABLE_KV_EVENTS=ON -DUSE_EFA=ON
    "-DLIBFABRIC_INCLUDE_DIR=$work/libfabric/include"
    -DCMAKE_BUILD_TYPE=Release -DENABLE_DEBUG_SYMBOLS=OFF)
if [ "$(uname -m)" = "aarch64" ]; then
    export TORCH_CUDA_ARCH_LIST="9.0;10.3"
    cmake_args+=(-DUSE_MNNVL=ON -DWITH_STORE_RUST=OFF)
else
    export TORCH_CUDA_ARCH_LIST="8.0;9.0;10.3"
    cmake_args+=(-DUSE_ETCD=ON -DSTORE_USE_ETCD=ON -DUSE_INTRA_NVLINK=ON)
fi

bash dependencies.sh -y
for dir in "$CUDA_HOME"/lib64/stubs "$CUDA_HOME"/targets/*/lib/stubs; do
    [ -d "$dir" ] && export LIBRARY_PATH="$dir:${LIBRARY_PATH:-}"
done
cmake -G Ninja -S . -B build "${cmake_args[@]}" -DPython3_EXECUTABLE="$PYBIN/python3"
MAX_JOBS=2 cmake --build build -j"$(nproc)"
cmake --install build
if [ "$(uname -m)" != "aarch64" ]; then
    mkdir -p build/mooncake-transfer-engine/nvlink-allocator
    (cd mooncake-transfer-engine/nvlink-allocator &&
        bash build.sh ../../build/mooncake-transfer-engine/nvlink-allocator/)
fi
LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/lib" CU13_BUILD=1 \
    OUTPUT_DIR=dist ./scripts/build_wheel.sh

mkdir -p "$output_dir"
cp mooncake-wheel/dist/*.whl "$output_dir"
