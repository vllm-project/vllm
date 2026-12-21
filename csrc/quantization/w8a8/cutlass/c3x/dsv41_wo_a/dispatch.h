// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda_runtime.h>
#include <functional>

namespace vllm::dsv41_wo_a {

constexpr int kGroups = 8, kInput = 4096, kOutput = 1024;
using Workspace = std::function<void*(size_t)>;
using Launch = const char*(const void*, const float*, const void*, const float*,
                           void*, int, int, int, const Workspace&,
                           cudaStream_t);

template <int TileN, bool Swap>
Launch project;

}  // namespace vllm::dsv41_wo_a
