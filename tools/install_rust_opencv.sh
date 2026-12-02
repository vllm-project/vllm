#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

# This revision includes threaded swscale conversion in VideoCapture, while
# retaining the OpenCV 4 ABI supported by the Rust bindings.
revision=99c35458fe27a0d74f0ea36a0435c18f02dcfc0e
prefix=${1:?Usage: install_rust_opencv.sh INSTALL_PREFIX [BUILD_DIRECTORY]}
build_dir=${2:-${TMPDIR:-/tmp}/vllm-rust-opencv-$revision}
if ! pkg-config --exists libavcodec libavformat libavutil 'libswscale >= 6.4.100'; then
    echo 'FFmpeg development libraries with libswscale >= 6.4.100 are required.' >&2
    exit 1
fi
mkdir -p "$prefix" "$build_dir"
prefix=$(cd "$prefix" && pwd)
build_dir=$(cd "$build_dir" && pwd)

if [[ ! -d "$build_dir/source/.git" ]]; then
    git init "$build_dir/source"
fi
git -C "$build_dir/source" fetch --depth 1 https://github.com/opencv/opencv.git "$revision"
git -C "$build_dir/source" checkout --detach "$revision"

cmake -S "$build_dir/source" -B "$build_dir/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DOPENCV_GENERATE_PKGCONFIG=ON -DBUILD_LIST=core,imgproc,videoio \
    -DBUILD_SHARED_LIBS=ON -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF \
    -DBUILD_opencv_python3=OFF -DWITH_FFMPEG=ON -DWITH_GSTREAMER=OFF \
    -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_OPENCL=OFF -DWITH_V4L=OFF \
    -DWITH_ITT=OFF -DWITH_IPP=OFF -DWITH_TBB=OFF -DWITH_OPENMP=OFF
cmake --build "$build_dir/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
cmake --install "$build_dir/build"
