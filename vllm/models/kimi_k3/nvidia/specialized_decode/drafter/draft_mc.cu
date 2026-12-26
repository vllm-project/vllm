/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */



// Adapted from FlashInfer's rmsNormLamport. Consume the eight original
// producer shards in the same order as twoshotAllreduceKernel.
#include "flashinfer/comm/trtllm_mnnvl_allreduce.cuh"
#include "tvm_ffi_utils.h"

namespace flashinfer::trtllm_mnnvl_allreduce {
template <typename T, QuantType QType = QuantType::kNone, bool UseCGA = false,
          int LoadsPerThread = 1, typename PackedType = float4>
__global__ __launch_bounds__(1024) void draftRms(AllReduceKernelParams<T> params) {
  constexpr int kELTS_PER_LOAD = sizeof(PackedType) / sizeof(T);
  constexpr uint32_t kELT_SIZE = sizeof(T);

  uint32_t const token = blockIdx.x;
  uint32_t const blockSize = blockDim.x;
  uint32_t const threadOffset = threadIdx.x;

  uint32_t numThreads = blockSize;
  uint32_t clusterSize = 1;
  uint32_t clusterBlockRank = 0;
  if constexpr (UseCGA) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    numThreads = cluster.num_threads();
    clusterSize = cluster.num_blocks();
    clusterBlockRank = cluster.block_rank();
  }

  uint32_t const dimPadded = round_up(params.tokenDim, kELTS_PER_LOAD * numThreads);
  uint32_t const elemsPerThread = dimPadded / numThreads;
  uint32_t const loadStride = blockSize;
  uint32_t const blockChunkSize =
      ceil_div(params.tokenDim, clusterSize * kELTS_PER_LOAD) * kELTS_PER_LOAD;
  uint32_t const baseTokenOffset = clusterBlockRank * blockChunkSize;

  extern __shared__ __align__(alignof(float4)) uint8_t smem[];
  uint32_t const smemBufferSize = blockSize * elemsPerThread * sizeof(T);
  T* smemInput = reinterpret_cast<T*>(&smem[0]);
  T* smemResidual = reinterpret_cast<T*>(&smem[smemBufferSize]);
  T* smemGamma = reinterpret_cast<T*>(&smem[2 * smemBufferSize]);

  cudaTriggerProgrammaticLaunchCompletion();

  // Input is the rows x 8 x 7168 BF16 UC mapping of this parity.
  T* input = const_cast<T*>(params.shardPtr);
  cudaGridDependencySynchronize();

#pragma unroll
  for (uint32_t i = 0; i < LoadsPerThread; i++) {
    uint32_t const chunkOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
    uint32_t const tokenOffset = baseTokenOffset + chunkOffset;
    if (tokenOffset < params.tokenDim) {
      copyF4(&smemResidual[chunkOffset],
             &params.residualInPtr[token * params.tokenDim + tokenOffset]);
    }
  }
  __pipeline_commit();
#pragma unroll
  for (uint32_t i = 0; i < LoadsPerThread; i++) {
    uint32_t const chunkOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
    uint32_t const tokenOffset = baseTokenOffset + chunkOffset;
    if (tokenOffset < params.tokenDim) {
      copyF4(&smemGamma[chunkOffset], &params.gammaPtr[tokenOffset]);
    }
  }
  __pipeline_commit();

#pragma unroll
  for (uint32_t i = 0; i < LoadsPerThread; i++) {
    uint32_t const chunkOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
    uint32_t const tokenOffset = baseTokenOffset + chunkOffset;
    if (tokenOffset < params.tokenDim) {
      auto sum = utils::reduceLamportRanksChunked<8, 8, T, PackedType, kELTS_PER_LOAD>(
          input, token, params.tokenDim, tokenOffset);
      sanitizeLamportPayload<PackedType, T>(sum);
      reinterpret_cast<PackedType*>(&smemInput[chunkOffset])[0] = sum.packed;
      // All eight payloads consumed. A later projection reuses this parity
      // only after the intervening reduction has seen all eight peers.
#pragma unroll
      for (int rr=0; rr<8; ++rr) {
        auto dest = &input[(token*8+rr)*params.tokenDim+tokenOffset];
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %1, %1, %1};"
                     :: "l"(dest), "r"(0x80000000u) : "memory");
      }
    }
  }

  float rInput[LoadsPerThread * kELTS_PER_LOAD];
  float threadSum = 0.f;

  // Residual and gamma staging use normal cp.async groups; residual is consumed first.
  __pipeline_wait_prior(1);

#pragma unroll
  for (uint32_t i = 0; i < LoadsPerThread; i++) {
    uint32_t const chunkOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
    uint32_t const tokenOffset = baseTokenOffset + chunkOffset;
    if (tokenOffset < params.tokenDim) {
      PackedVec<PackedType, T> inp{.packed = loadPacked<PackedType>(&smemInput[chunkOffset])};
      PackedVec<PackedType, T> res{.packed = loadPacked<PackedType>(&smemResidual[chunkOffset])};
      PackedVec<PackedType, T> inpPlusRes = inp + res;
      if (params.prenormedPtr != nullptr) {
        reinterpret_cast<PackedType*>(
            &params.prenormedPtr[token * params.tokenDim + tokenOffset])[0] = inpPlusRes.packed;
      }

#pragma unroll
      for (int j = 0; j < kELTS_PER_LOAD; j++) {
        float const value = toFloat<T>(inpPlusRes.elements[j]);
        rInput[i * kELTS_PER_LOAD + j] = value;
        threadSum += value * value;
      }
    }
  }

  __pipeline_wait_prior(0);

  float blockSum = blockReduceSum<float, true>(threadSum);
  float fullSum = blockSum;
  __shared__ float sharedVal[8];
  if constexpr (UseCGA) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    int const numBlocks = cluster.num_blocks();
    if (numBlocks > 1) {
      fullSum = 0.F;
      int const blockRank = cluster.block_rank();
      if (threadIdx.x < numBlocks) {
        cluster.map_shared_rank(&sharedVal[0], threadIdx.x)[blockRank] = blockSum;
      }
      cluster.barrier_wait(cluster.barrier_arrive());
      for (int i = 0; i < numBlocks; ++i) {
        fullSum += sharedVal[i];
      }
    }
  }

  float const rcpRms = rsqrtf(fullSum / params.tokenDim + params.epsilon);
#pragma unroll
  for (uint32_t i = 0; i < LoadsPerThread; i++) {
    uint32_t const chunkOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
    uint32_t const tokenOffset = baseTokenOffset + chunkOffset;
    if (tokenOffset < params.tokenDim) {
      PackedVec<PackedType, T> gamma{.packed = loadPacked<PackedType>(&smemGamma[chunkOffset])};
      PackedVec<PackedType, T> out;
#pragma unroll
      for (int j = 0; j < kELTS_PER_LOAD; j++) {
        float normVal = (params.weightBias + toFloat<T>(gamma.elements[j])) *
                        rInput[i * kELTS_PER_LOAD + j] * rcpRms;
        out.elements[j] = fromFloat<T>(normVal);
      }
      if (params.outputPtr != nullptr) {
        reinterpret_cast<PackedType*>(&params.outputPtr[token * params.tokenDim + tokenOffset])[0] =
            out.packed;
      }
    }
  }
}

}  // namespace flashinfer::trtllm_mnnvl_allreduce

using namespace flashinfer::trtllm_mnnvl_allreduce;

void draft_mc_norm(TensorView box, TensorView out, TensorView next, TensorView res,
                   TensorView gamma, double eps) {
  ffi::CUDADeviceGuard guard(box.device().device_id);
  TVM_FFI_ICHECK(box.ndim() == 3 && (box.size(0) == 10 || box.size(0) == 15));
  uint32_t const rows = static_cast<uint32_t>(box.size(0));
  TVM_FFI_ICHECK(box.size(1) == 8 &&
                 box.size(2) == 7168 && box.stride(0) == 8 * 7168 &&
                 box.stride(1) == 7168 && box.stride(2) == 1);
  for (auto t : {out, next, res}) {
    TVM_FFI_ICHECK(t.ndim() == 2 && t.size(0) == rows && t.size(1) == 7168 &&
                   t.stride(0) == 7168 && t.stride(1) == 1);
  }
  TVM_FFI_ICHECK(gamma.ndim() == 1 && gamma.size(0) == 7168 && gamma.stride(0) == 1);
  for (auto t : {box, out, next, res, gamma}) {
    TVM_FFI_ICHECK(encode_dlpack_dtype(t.dtype()) == bfloat16_code &&
                   t.device().device_type == kDLCUDA &&
                   t.device().device_id == box.device().device_id &&
                   reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0);
  }
  using T = __nv_bfloat16;
  AllReduceKernelParams<T> params{};
  params.outputPtr = static_cast<T*>(out.data_ptr());
  params.prenormedPtr = static_cast<T*>(next.data_ptr());
  params.shardPtr = static_cast<T const*>(box.data_ptr());
  params.residualInPtr = static_cast<T const*>(res.data_ptr());
  params.gammaPtr = static_cast<T const*>(gamma.data_ptr());
  params.nRanks = 8;
  params.numTokens = rows;
  params.tokenDim = 7168;
  params.epsilon = static_cast<float>(eps);
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = 1;
  attrs[1].val.clusterDim.y = 8;
  attrs[1].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{};
  cfg.stream = get_stream(box.device());
  cfg.gridDim = dim3(rows, 8, 1);
  cfg.blockDim = dim3(112, 1, 1);
  cfg.dynamicSmemBytes = 3 * 112 * 8 * sizeof(T);
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  auto rc = cudaLaunchKernelEx(&cfg, &draftRms<T, QuantType::kNone, true, 1>, params);
  TVM_FFI_ICHECK(rc == cudaSuccess) << cudaGetErrorString(rc);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(draft_mc_norm, draft_mc_norm);
