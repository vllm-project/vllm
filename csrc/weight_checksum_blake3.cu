// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "torch_utils.h"
#include <torch/csrc/stable/library.h>
#include <algorithm>
#include <stdint.h>
#include <string.h>

namespace {
constexpr int kBlock = 64;
constexpr int kChunk = 1024;
constexpr int kThreads = 128;
constexpr int kMaxHeader = 640;
// A power-of-two subtree keeps workspace bounded for large tensors.
constexpr uint64_t kGroupChunks = 1 << 17;
constexpr uint32_t kStart = 1, kEnd = 2, kParent = 4, kRoot = 8;
struct Header {
  uint32_t words[kMaxHeader / 4];
};

__device__ __forceinline__ void init_iv(uint32_t* v) {
  v[0] = 0x6A09E667;
  v[1] = 0xBB67AE85;
  v[2] = 0x3C6EF372;
  v[3] = 0xA54FF53A;
  v[4] = 0x510E527F;
  v[5] = 0x9B05688C;
  v[6] = 0x1F83D9AB;
  v[7] = 0x5BE0CD19;
}

__device__ __forceinline__ uint32_t rotr(uint32_t x, int n) {
  return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ void mix(uint32_t* v, int a, int b, int c, int d,
                                    uint32_t x, uint32_t y) {
  v[a] += v[b] + x;
  v[d] = rotr(v[d] ^ v[a], 16);
  v[c] += v[d];
  v[b] = rotr(v[b] ^ v[c], 12);
  v[a] += v[b] + y;
  v[d] = rotr(v[d] ^ v[a], 8);
  v[c] += v[d];
  v[b] = rotr(v[b] ^ v[c], 7);
}

// The first 8 words are the chaining value or (with ROOT) the 32-byte digest.
__device__ __forceinline__ void compress(uint32_t* cv, uint32_t* m,
                                         uint64_t counter, uint32_t len,
                                         uint32_t flags) {
  uint32_t v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = cv[i];
  v[8] = 0x6A09E667;
  v[9] = 0xBB67AE85;
  v[10] = 0x3C6EF372;
  v[11] = 0xA54FF53A;
  v[12] = uint32_t(counter);
  v[13] = uint32_t(counter >> 32);
  v[14] = len;
  v[15] = flags;
  constexpr int p[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
#pragma unroll
  for (int round = 0; round < 7; ++round) {
    mix(v, 0, 4, 8, 12, m[0], m[1]);
    mix(v, 1, 5, 9, 13, m[2], m[3]);
    mix(v, 2, 6, 10, 14, m[4], m[5]);
    mix(v, 3, 7, 11, 15, m[6], m[7]);
    mix(v, 0, 5, 10, 15, m[8], m[9]);
    mix(v, 1, 6, 11, 12, m[10], m[11]);
    mix(v, 2, 7, 8, 13, m[12], m[13]);
    mix(v, 3, 4, 9, 14, m[14], m[15]);
    if (round < 6) {
      uint32_t next[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) next[i] = m[p[i]];
#pragma unroll
      for (int i = 0; i < 16; ++i) m[i] = next[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = v[i] ^ v[i + 8];
}

__device__ __forceinline__ uint32_t load_word(const uint8_t* data,
                                              uint64_t size, uint64_t offset) {
  if (offset >= size) return 0;
  if (size - offset >= 4 && (reinterpret_cast<uintptr_t>(data) & 3) == 0) {
    return reinterpret_cast<const uint32_t*>(data)[offset / 4];
  }
  uint32_t word = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (offset + i < size) word |= uint32_t(data[offset + i]) << (8 * i);
  }
  return word;
}

__global__ void chunk_cvs(const uint8_t* data, uint64_t size, Header header,
                          uint32_t prefix, uint64_t total_chunks,
                          uint64_t first_chunk, uint64_t group_chunks,
                          uint32_t* out) {
  uint64_t local = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local >= group_chunks) return;
  uint64_t index = first_chunk + local;
  uint64_t start = index * kChunk;
  uint64_t remaining = size + prefix - start;
  uint32_t chunk_len = remaining < kChunk ? remaining : kChunk;
  uint32_t blocks = chunk_len ? (chunk_len + kBlock - 1) / kBlock : 1;
  uint32_t cv[8];
  init_iv(cv);
  for (uint32_t b = 0; b < blocks; ++b) {
    uint64_t offset = start + uint64_t(b) * kBlock;
    uint32_t len = chunk_len - b * kBlock;
    if (len > kBlock) len = kBlock;
    uint32_t message[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint64_t pos = offset + i * 4;
      message[i] = pos < prefix ? header.words[pos / 4]
                                : load_word(data, size, pos - prefix);
    }
    uint32_t flags = b == 0 ? kStart : 0;
    if (b + 1 == blocks) flags |= kEnd | (total_chunks == 1 ? kRoot : 0);
    compress(cv, message, index, len, flags);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) out[local * 8 + i] = cv[i];
}

__global__ void reduce_cvs(const uint32_t* in, uint64_t count, uint32_t* out,
                           bool root) {
  uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t left = index * 2;
  if (left >= count) return;
  if (left + 1 == count) {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[index * 8 + i] = in[left * 8 + i];
    return;
  }
  uint32_t message[16], cv[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) message[i] = in[left * 8 + i];
  init_iv(cv);
  compress(cv, message, 0, kBlock, kParent | (root && count == 2 ? kRoot : 0));
#pragma unroll
  for (int i = 0; i < 8; ++i) out[index * 8 + i] = cv[i];
}
// Reduce a subtree with the canonical odd-node promotion rule.
void reduce_tree(uint32_t* in, uint64_t count, uint32_t* next, uint32_t* digest,
                 bool root, cudaStream_t stream) {
  while (count > 1) {
    uint64_t parents = (count + 1) / 2;
    uint32_t* out = parents == 1 ? digest : next;
    reduce_cvs<<<(parents + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        in, count, out, root);
    auto status = cudaGetLastError();
    STD_TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
    next = in;
    in = out;
    count = parents;
  }
}
}  // namespace

// Hash a contiguous byte tensor on its current stream. Metadata is
// CPU-resident; the caller owns the GPU workspace and output, and reads the
// digest after sync.
void blake3_weight_checksum(const torch::stable::Tensor& data,
                            const torch::stable::Tensor& metadata,
                            torch::stable::Tensor& workspace,
                            torch::stable::Tensor& output) {
  using torch::headeronly::ScalarType;
  const auto byte_tensor = [](const torch::stable::Tensor& t) {
    return t.scalar_type() == ScalarType::Byte && t.is_contiguous();
  };
  STD_TORCH_CHECK(data.device().is_cuda() && byte_tensor(data),
                  "BLAKE3 input must be contiguous CUDA bytes");
  STD_TORCH_CHECK(metadata.device().is_cpu() && byte_tensor(metadata),
                  "BLAKE3 metadata must be contiguous CPU bytes");
  STD_TORCH_CHECK(
      workspace.device() == data.device() && byte_tensor(workspace) &&
          output.device() == data.device() && byte_tensor(output),
      "BLAKE3 workspace and output must be CUDA bytes on input device");
  uint64_t size = data.numel(), prefix_len = metadata.numel();
  STD_TORCH_CHECK(prefix_len <= kMaxHeader && prefix_len % kBlock == 0,
                  "Invalid BLAKE3 metadata size");
  STD_TORCH_CHECK(output.numel() == 32, "BLAKE3 output must be 32 bytes");
  Header header{};
  if (prefix_len) memcpy(&header, metadata.const_data_ptr(), prefix_len);
  uint64_t total = size + prefix_len;
  uint64_t count = total ? (total - 1) / kChunk + 1 : 1;
  uint64_t group_size = std::min(count, kGroupChunks);
  uint64_t groups = (count - 1) / kGroupChunks + 1;
  uint64_t scratch_a_count = group_size;
  uint64_t scratch_b_count = (group_size + 1) / 2;
  STD_TORCH_CHECK(groups <= group_size &&
                      workspace.numel() >=
                          (scratch_a_count + scratch_b_count + groups) * 32,
                  "Insufficient BLAKE3 workspace");
  auto* scratch_a = reinterpret_cast<uint32_t*>(workspace.mutable_data_ptr());
  auto* scratch_b = scratch_a + scratch_a_count * 8;
  auto* group_cvs = scratch_b + scratch_b_count * 8;
  auto* digest = reinterpret_cast<uint32_t*>(output.mutable_data_ptr());
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(scratch_a) % alignof(uint32_t) == 0 &&
          reinterpret_cast<uintptr_t>(digest) % alignof(uint32_t) == 0,
      "Misaligned BLAKE3 workspace or output");
  const torch::stable::accelerator::DeviceGuard guard(data.get_device_index());
  auto stream = get_current_cuda_stream();
  for (uint64_t group = 0; group < groups; ++group) {
    uint64_t first = group * kGroupChunks;
    uint64_t n = std::min(count - first, kGroupChunks);
    auto* target = groups == 1 ? digest : group_cvs + group * 8;
    auto* in = n == 1 ? target : scratch_a;
    chunk_cvs<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        data.const_data_ptr<uint8_t>(), size, header, prefix_len, count, first,
        n, in);
    auto status = cudaGetLastError();
    STD_TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
    if (n > 1) reduce_tree(in, n, scratch_b, target, groups == 1, stream);
  }
  if (groups > 1)
    reduce_tree(group_cvs, groups, scratch_a, digest, true, stream);
}

STABLE_TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "blake3_weight_checksum(Tensor data, Tensor metadata, Tensor(a!) "
      "workspace, Tensor(b!) output) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("blake3_weight_checksum", TORCH_BOX(&blake3_weight_checksum));
}
