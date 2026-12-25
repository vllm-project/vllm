#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -eu

cd /usr/local/cuda/lib64
for archive in libcublas_static.a libcublasLt_static.a libcurand_static.a \
    libnvrtc_static.a libnvrtc-builtins_static.a libnvptxcompiler_static.a; do
    if [ -e "$archive" ]; then
        echo "Unexpected CUDA static archive: $archive" >&2
        exit 1
    fi
done

# Device linking needs libcudadevrt and the default static CUDA runtime.
# Use explicit paths so nvcc cannot fall back to the toolkit stub libraries.
printf '%s\n' '__global__ void probe() {}' 'int main() { probe<<<1, 1>>>(); }' |
    nvcc -x cu -rdc=true - -o /tmp/probe \
        -Xlinker=--no-as-needed,./libcublas.so,./libcublasLt.so \
        -Xlinker=./libcurand.so,./libnvrtc.so
echo "CUDA device link passed"
