// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "ops.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <algorithm>
#include <cmath>
#include <optional>

#include "kernels.h"
#include "../../torch_utils.h"

namespace octave_rdna4 {
namespace {

using torch::headeronly::IntHeaderOnlyArrayRef;
using torch::headeronly::ScalarType;
using torch::stable::Device;
constexpr int kHeadDim = 256;

Activation activation(const Tensor& tensor, const Device& device,
                      ScalarType dtype, int dim = kHeadDim) {
  STD_TORCH_CHECK(
      tensor.is_cuda() && tensor.device() == device &&
          tensor.scalar_type() == dtype &&
          (dtype == ScalarType::Half || dtype == ScalarType::BFloat16) &&
          tensor.dim() == 3 && tensor.size(2) == dim && tensor.stride(2) == 1,
      "Expected (tokens, heads, head_dim) FP16 or BF16 on one ROCm device");
  return {tensor.const_data_ptr(), tensor.stride(0), tensor.stride(1)};
}

PagedCache paged_cache(const Tensor& tensor, const Device& device, int64_t fmt,
                       int dim = kHeadDim) {
  const int slot_bytes = dim == 128 ? geometry::Dense<128>::slot_bytes(fmt)
                                    : cache_slot_bytes(fmt);
  STD_TORCH_CHECK(slot_bytes > 0, "Unsupported RDNA4 Octave format ", fmt);
  STD_TORCH_CHECK(
      tensor.device() == device && tensor.scalar_type() == ScalarType::Byte &&
          tensor.dim() == 4 && tensor.size(3) == slot_bytes &&
          tensor.size(1) > 0 && tensor.size(2) > 0 && tensor.stride(3) == 1 &&
          tensor.stride(0) % 4 == 0 && tensor.stride(1) % 4 == 0 &&
          tensor.stride(2) % 4 == 0 &&
          reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 4 == 0,
      "Expected aligned uint8 cache (pages, KV heads, page size, slot)");
  return {tensor.mutable_data_ptr<uint8_t>(),
          tensor.stride(0),
          tensor.stride(1),
          tensor.stride(2),
          static_cast<int>(tensor.size(2)),
          static_cast<int>(tensor.size(1))};
}

template <typename T>
T* vector_data(const Tensor& tensor, int64_t length, const Device& device) {
  constexpr ScalarType dtype = torch::headeronly::CppTypeToScalarType<T>::value;
  STD_TORCH_CHECK(tensor.dim() == 1 && tensor.size(0) == length &&
                      tensor.is_contiguous() && tensor.device() == device &&
                      tensor.scalar_type() == dtype,
                  "Expected a contiguous ", dtype, " vector with ", length,
                  " entries on ", device_str(device));
  return tensor.mutable_data_ptr<T>();
}

const uint32_t* sign_words(const Tensor& signs, const Device& device,
                           int dim = kHeadDim) {
  return reinterpret_cast<const uint32_t*>(
      vector_data<int32_t>(signs, dim / 32, device));
}

const int32_t* int_rows(const Tensor& tensor, const Device& device,
                        const char* name) {
  STD_TORCH_CHECK(
      tensor.dim() == 2 && tensor.stride(1) == 1 &&
          tensor.scalar_type() == ScalarType::Int && tensor.device() == device,
      "Expected ", name, " with contiguous int32 rows on ", device_str(device));
  return tensor.const_data_ptr<int32_t>();
}

void check_buffer(const Tensor& tensor, IntHeaderOnlyArrayRef shape,
                  ScalarType dtype, const Device& device) {
  STD_TORCH_CHECK(tensor.sizes().equals(shape) &&
                      tensor.scalar_type() == dtype &&
                      tensor.device() == device && tensor.is_contiguous(),
                  "Expected contiguous ", dtype, " buffer of shape ",
                  dims_str(shape), " on ", device_str(device));
}

Shadow shadow_table(const Tensor& table, const Tensor& tags,
                    const Tensor* locks, const Device& device, ScalarType dtype,
                    int64_t heads) {
  STD_TORCH_CHECK(table.dim() == 3, "Expected a 3D exact K/V table");
  const int64_t entries = table.size(0);
  STD_TORCH_CHECK(entries > 0 && (entries & (entries - 1)) == 0,
                  "Expected a power-of-two exact K/V table");
  check_buffer(table, {entries, heads, 2 * kHeadDim}, dtype, device);
  return {table.mutable_data_ptr(), vector_data<int32_t>(tags, entries, device),
          locks ? vector_data<int32_t>(*locks, entries, device) : nullptr,
          static_cast<int>(entries)};
}

struct AttentionInputs {
  Activation query;
  PagedCache cache;
  const int32_t* table;
  const uint32_t* signs;
  float* out;
  float* partials;
  int tokens, heads, dtype;
};

AttentionInputs attention_inputs(const Tensor& out, const Tensor& query,
                                 const Tensor& cache, const Tensor& block_table,
                                 const std::optional<Tensor>& scratch,
                                 const Tensor& signs, int64_t splits,
                                 int64_t fmt, int max_splits,
                                 int dim = kHeadDim) {
  const auto device = query.device();
  const auto dtype = query.scalar_type();
  const auto q = activation(query, device, dtype, dim);
  const auto pages = paged_cache(cache, device, fmt, dim);
  const auto tokens = query.size(0), heads = query.size(1);
  STD_TORCH_CHECK(heads > 0 && heads % pages.heads == 0 && splits >= 1 &&
                      splits <= max_splits,
                  "Invalid RDNA4 Octave GQA group or split count");
  check_buffer(out, query.sizes(), ScalarType::Float, device);
  float* partials = nullptr;
  if (splits > 1) {
    STD_TORCH_CHECK(scratch.has_value(), "Split attention requires scratch");
    check_buffer(*scratch, {tokens, heads, splits, dim + 2}, ScalarType::Float,
                 device);
    partials = scratch->mutable_data_ptr<float>();
  }
  return {q,
          pages,
          int_rows(block_table, device, "page table"),
          sign_words(signs, device, dim),
          out.mutable_data_ptr<float>(),
          partials,
          static_cast<int>(tokens),
          static_cast<int>(heads),
          dtype == ScalarType::BFloat16};
}

void check_chunk(const Tensor& key, const Tensor& value, const Tensor& table,
                 const AttentionInputs& args, int64_t requests,
                 int dim = kHeadDim) {
  STD_TORCH_CHECK(key.sizes().equals({args.tokens, args.cache.heads, dim}) &&
                      value.sizes().equals(key.sizes()),
                  "Expected one unquantized chunk K/V row per query");
  STD_TORCH_CHECK(
      requests == table.size(0) && (args.tokens == 0 || requests > 0),
      "Prefill sequence lengths must match the page table");
}

void check_launch(int status) {
  STD_TORCH_CHECK(status == hipSuccess, "RDNA4 Octave launch failed: ",
                  hipGetErrorString(static_cast<hipError_t>(status)));
}

int dense_dim(const Tensor& x, bool geometry) {
  STD_TORCH_CHECK(
      x.dim() == 3 && (x.size(2) == kHeadDim || (geometry && x.size(2) == 128)),
      "Unsupported RDNA4 Octave head dimension");
  return x.size(2);
}

auto grouped_decode_kernel(int tokens, int64_t requests, int64_t splits,
                           const PagedCache& cache) {
  using geometry::GroupedDecode;
  if (cache.non_causal_lens) return GroupedDecode<4, true>::launch;
  if (tokens < 8 * requests) return GroupedDecode<1>::launch;
  // Prefer 16-position tiles for complete groups of 32 workgroups.
  const int64_t blocks = requests * cache.heads * splits;
  if (tokens == 16 * requests && blocks % 32 == 0)
    return GroupedDecode<16>::launch;
  return GroupedDecode<8>::launch;
}

}  // namespace

void cache_store(const Tensor& key, const Tensor& value, const Tensor& cache,
                 const Tensor& slot_mapping, const Tensor& signs, int64_t fmt,
                 bool use_geometry) {
  const int dim = dense_dim(key, use_geometry);
  const auto device = key.device();
  const auto dtype = key.scalar_type();
  const auto k = activation(key, device, dtype, dim),
             v = activation(value, device, dtype, dim);
  const auto pages = paged_cache(cache, device, fmt, dim);
  const auto tokens = slot_mapping.numel();
  STD_TORCH_CHECK(key.sizes().equals(value.sizes()) &&
                      key.size(1) == pages.heads && tokens <= key.size(0),
                  "Cache head count or slot count does not match K/V");
  const torch::stable::accelerator::DeviceGuard guard(device.index());
  const auto launch = dim == 128     ? geometry::Dense<128>::launch_store
                      : use_geometry ? geometry::Dense<256>::launch_store
                                     : launch_store;
  check_launch(launch(
      k, v, pages, vector_data<int64_t>(slot_mapping, tokens, device),
      sign_words(signs, device, dim), tokens, dtype == ScalarType::BFloat16,
      fmt, get_current_cuda_stream(device.index())));
}

void decode(const Tensor& out, const Tensor& query, const Tensor& cache,
            const Tensor& block_table, const Tensor& q_to_req,
            const Tensor& q_to_klen, const std::optional<Tensor>& scratch,
            const Tensor& signs, double scale, int64_t splits, int64_t fmt,
            bool use_geometry, int64_t window,
            const std::optional<Tensor>& non_causal_lens) {
  const int dim = dense_dim(query, use_geometry);
  STD_TORCH_CHECK(window >= 0 && window <= INT32_MAX &&
                      (use_geometry || (!window && !non_causal_lens)),
                  "Windowed or non-causal attention requires geometry kernels");
  auto x = attention_inputs(out, query, cache, block_table, scratch, signs,
                            splits, fmt, 256, dim);
  x.cache.window = window;
  const auto device = query.device();
  const torch::stable::accelerator::DeviceGuard guard(device.index());
  if (non_causal_lens)
    x.cache.non_causal_lens =
        vector_data<int32_t>(*non_causal_lens, block_table.size(0), device);
  const auto* map = vector_data<int32_t>(q_to_req, x.tokens, device);
  const auto* lengths = vector_data<int32_t>(q_to_klen, x.tokens, device);
  auto stream = get_current_cuda_stream(device.index());
  // The split pass reuses the aligned FP32 output for rotated queries.
  const auto requests = block_table.size(0);
  const bool grouped = non_causal_lens
                           ? x.cache.heads == 8 && x.tokens >= 8 * requests
                           : x.cache.heads == 2;
  if (dim == 128 && fmt == 4 && x.heads == 32 && grouped && splits > 1 &&
      x.tokens && requests && x.cache.page_size >= 16 &&
      !(x.cache.page_size & (x.cache.page_size - 1)) &&
      reinterpret_cast<uintptr_t>(x.out) % 16 == 0 && std::isfinite(scale) &&
      scale > 0) {
    const auto launch =
        grouped_decode_kernel(x.tokens, requests, splits, x.cache);
    check_launch(launch(x.out, x.partials, x.query, x.cache, x.table,
                        block_table.stride(0), map, lengths, x.signs, x.tokens,
                        splits, scale, x.dtype, stream));
    return;
  }
  const auto launch = dim == 128     ? geometry::Dense<128>::launch_decode
                      : use_geometry ? geometry::Dense<256>::launch_decode
                                     : launch_decode;
  check_launch(launch(x.out, x.partials, x.query, x.cache, x.table,
                      block_table.stride(0), map, lengths, x.signs, x.tokens,
                      x.heads, splits, scale, x.dtype, fmt, stream));
}

void prefill(const Tensor& out, const Tensor& query, const Tensor& key,
             const Tensor& value, const Tensor& cache,
             const Tensor& block_table, const Tensor& starts,
             const Tensor& lengths, const std::optional<Tensor>& scratch,
             const Tensor& signs, double scale, int64_t splits, int64_t fmt,
             bool use_geometry, int64_t window, bool causal,
             const std::optional<Tensor>& tiles) {
  const int dim = dense_dim(query, use_geometry);
  STD_TORCH_CHECK(window >= 0 && window <= INT32_MAX &&
                      (use_geometry || (!window && causal)),
                  "Windowed or non-causal attention requires geometry kernels");
  auto x = attention_inputs(out, query, cache, block_table, scratch, signs,
                            splits, fmt, 256, dim);
  x.cache.window = window;
  const auto device = query.device();
  const auto dtype = query.scalar_type();
  const auto k = activation(key, device, dtype, dim),
             v = activation(value, device, dtype, dim);
  const auto requests = lengths.numel();
  check_chunk(key, value, block_table, x, requests, dim);
  const torch::stable::accelerator::DeviceGuard guard(device.index());
  if (tiles) {
    STD_TORCH_CHECK(dim == 128 && fmt == 4 && x.heads == 32 &&
                        x.cache.heads == 2 && splits == 1 && causal &&
                        std::isfinite(scale) && scale > 0 && tiles->dim() == 4,
                    "Tiled prefill requires causal D128 K3V4 GQA16");
    const int64_t buffers = tiles->size(0), capacity = tiles->size(2);
    check_buffer(*tiles, {buffers, 2, capacity, 256}, ScalarType::Half, device);
    STD_TORCH_CHECK(
        buffers > 0 && buffers <= requests && capacity > 0 &&
            capacity <= INT32_MAX && capacity % 32 == 0 &&
            reinterpret_cast<uintptr_t>(tiles->const_data_ptr()) % 16 == 0,
        "Expected aligned FP16 staging with a multiple of 32 keys");
    if (x.tokens == 0) return;
    const auto launch = window || x.tokens <= 128
                            ? geometry::TiledPrefill<4>::launch
                            : geometry::TiledPrefill<8>::launch;
    check_launch(launch(x.out,
                        static_cast<_Float16*>(tiles->mutable_data_ptr()),
                        x.query, k, v, x.cache, x.table, block_table.stride(0),
                        vector_data<int32_t>(starts, requests + 1, device),
                        vector_data<int32_t>(lengths, requests, device),
                        x.signs, requests, x.tokens, buffers, capacity, scale,
                        x.dtype, get_current_cuda_stream(device.index())));
    return;
  }
  if (!causal)
    x.cache.non_causal_lens = vector_data<int32_t>(lengths, requests, device);
  const auto launch = dim == 128     ? geometry::Dense<128>::launch_prefill
                      : use_geometry ? geometry::Dense<256>::launch_prefill
                                     : launch_prefill;
  check_launch(launch(x.out, x.partials, x.query, k, v, x.cache, x.table,
                      block_table.stride(0),
                      vector_data<int32_t>(starts, requests + 1, device),
                      vector_data<int32_t>(lengths, requests, device), requests,
                      x.signs, x.tokens, x.heads, splits, scale, x.dtype, fmt,
                      get_current_cuda_stream(device.index())));
}

void prefill_expanded(const Tensor& out, const Tensor& query, const Tensor& key,
                      const Tensor& value, const Tensor& cache,
                      const Tensor& block_table, const Tensor& starts,
                      const Tensor& lengths, const Tensor& key_tmp,
                      const Tensor& value_tmp, const Tensor& query_tmp,
                      const Tensor& signs, double scale, int64_t fmt,
                      const std::optional<Tensor>& repair_buffer,
                      const std::optional<Tensor>& correction_buffer) {
  const auto x = attention_inputs(out, query, cache, block_table, std::nullopt,
                                  signs, 1, fmt, 1);
  const auto device = query.device();
  const auto dtype = query.scalar_type();
  const auto k = activation(key, device, dtype),
             v = activation(value, device, dtype);
  const auto requests = lengths.numel();
  check_chunk(key, value, block_table, x, requests);
  STD_TORCH_CHECK(std::isfinite(scale) && scale > 0 && key_tmp.dim() == 4,
                  "Invalid RDNA4 expanded prefill arguments");
  const auto capacity = key_tmp.size(2);
  STD_TORCH_CHECK(capacity > 0 && capacity % 32 == 0,
                  "Expected capacity aligned to 32 KV tokens");
  const int64_t kv_shape[] = {requests, x.cache.heads, capacity, kHeadDim};
  check_buffer(key_tmp, kv_shape, ScalarType::Half, device);
  check_buffer(value_tmp, kv_shape, ScalarType::Half, device);
  check_buffer(query_tmp, query.sizes(), ScalarType::Half, device);
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(key_tmp.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(value_tmp.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(query_tmp.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(x.out) % 32 == 0,
      "Expected aligned RDNA4 expanded prefill buffers");
  if (x.tokens == 0) return;
  const auto* start_data = vector_data<int32_t>(starts, requests + 1, device);
  const auto* length_data = vector_data<int32_t>(lengths, requests, device);
  const torch::stable::accelerator::DeviceGuard guard(device.index());
  const auto repair =
      repair_buffer
          ? *repair_buffer
          : torch::stable::empty({x.tokens, x.heads, 2}, ScalarType::Byte,
                                 std::nullopt, device);
  check_buffer(repair, {x.tokens, x.heads, 2}, ScalarType::Byte, device);
  // Half-precision key residuals followed by 32 FP32 maxima per KV head.
  const int64_t correction_bytes =
      (capacity * kHeadDim * 2 + 32 * sizeof(float)) * requests * x.cache.heads;
  const auto correction =
      correction_buffer
          ? *correction_buffer
          : torch::stable::empty({correction_bytes}, ScalarType::Byte,
                                 std::nullopt, device);
  check_buffer(correction, {correction_bytes}, ScalarType::Byte, device);
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(correction.const_data_ptr()) % 16 == 0,
      "Expected aligned expanded key correction buffer");
  Tensor query_dst = query_tmp;
  torch::stable::copy_(query_dst, query);
  check_launch(launch_prefill_expanded(
      x.out, key_tmp.mutable_data_ptr(), value_tmp.mutable_data_ptr(),
      query_tmp.const_data_ptr(), x.query, k, v, x.cache, x.table,
      block_table.stride(0), start_data, length_data, requests, capacity,
      x.signs, x.tokens, x.heads, scale, x.dtype, fmt,
      correction.mutable_data_ptr(), repair.mutable_data_ptr<uint8_t>(),
      get_current_cuda_stream(device.index())));
}

void prefill_streamed(const Tensor& out, const Tensor& query, const Tensor& key,
                      const Tensor& value, const Tensor& cache,
                      const Tensor& table, const Tensor& starts,
                      const Tensor& lengths, const Tensor& partials,
                      const Tensor& staging, const Tensor& chunk_lse,
                      const Tensor& repair, const Tensor& signs, double scale,
                      int64_t fmt) {
  const auto x = attention_inputs(out, query, cache, table, std::nullopt, signs,
                                  1, fmt, 1);
  const auto device = query.device();
  const auto k = activation(key, device, query.scalar_type());
  const auto v = activation(value, device, query.scalar_type());
  const int requests = lengths.numel();
  check_chunk(key, value, table, x, requests);
  STD_TORCH_CHECK(partials.dim() == 4 && partials.size(0) >= 1 &&
                      partials.size(0) <= 32 && x.cache.page_size % 16 == 0 &&
                      std::isfinite(scale) && scale > 0,
                  "Invalid streamed prefill geometry");
  const int splits = partials.size(0);
  check_buffer(partials, {splits, x.tokens, x.heads, kHeadDim + 2},
               ScalarType::Float, device);
  const int64_t query_bytes = int64_t(x.tokens) * x.heads * 2 * kHeadDim;
  const int64_t chunk_bytes =
      int64_t(x.tokens / 32 + requests) * 32 * x.cache.heads * kHeadDim * 4;
  // <int64_t>: hipify rewrites plain std::max calls to ::max, whose only host
  // overload takes int.
  check_buffer(staging, {std::max<int64_t>(query_bytes, chunk_bytes)},
               ScalarType::Char, device);
  if (chunk_lse.dim() == 3)
    check_buffer(chunk_lse, {2, x.tokens, x.heads}, ScalarType::Float, device);
  else
    check_buffer(chunk_lse, {x.tokens, x.heads}, ScalarType::Float, device);
  check_buffer(repair, {x.tokens, x.heads}, ScalarType::Byte, device);
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(staging.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(x.out) % 32 == 0,
      "Expected aligned streamed prefill buffers");
  const auto* start_data = vector_data<int32_t>(starts, requests + 1, device);
  const auto* length_data = vector_data<int32_t>(lengths, requests, device);
  if (!x.tokens) return;
  const torch::stable::accelerator::DeviceGuard guard(device.index());
  check_launch(launch_prefill_streamed(
      x.out, x.query, k, v, x.cache, x.table, table.stride(0),
      table.size(1) * x.cache.page_size, start_data, length_data, requests,
      x.signs, x.tokens, x.heads, scale, x.dtype, fmt, splits,
      partials.mutable_data_ptr<float>(), staging.mutable_data_ptr<int8_t>(),
      chunk_lse.mutable_data_ptr<float>(), repair.mutable_data_ptr<uint8_t>(),
      get_current_cuda_stream(device.index())));
}

void window_store(const Tensor& key, const Tensor& value,
                  const Tensor& slot_mapping, const Tensor& positions,
                  const Tensor& wtab, const Tensor& wtags, const Tensor& wlocks,
                  const Tensor& stab, const Tensor& stags,
                  const Tensor& slocks) {
  const auto device = key.device();
  const auto dtype = key.scalar_type();
  const auto k = activation(key, device, dtype),
             v = activation(value, device, dtype);
  const auto tokens = slot_mapping.numel(), heads = key.size(1);
  STD_TORCH_CHECK(key.sizes().equals(value.sizes()) && tokens <= key.size(0),
                  "Exact K/V rows and slot counts must match");
  const auto recent = shadow_table(wtab, wtags, &wlocks, device, dtype, heads);
  const auto sinks = shadow_table(stab, stags, &slocks, device, dtype, heads);
  const torch::stable::accelerator::DeviceGuard guard(device.index());
  check_launch(geometry::launch_window_store(
      k, v, vector_data<int64_t>(slot_mapping, tokens, device),
      vector_data<int32_t>(positions, tokens, device), recent, sinks, tokens,
      heads, dtype == ScalarType::BFloat16,
      get_current_cuda_stream(device.index())));
}

void decode_sparse(const Tensor& out, const Tensor& query, const Tensor& cache,
                   const Tensor& block_table, const Tensor& q_to_req,
                   const Tensor& indices, const std::optional<Tensor>& scratch,
                   const Tensor& signs, double scale, int64_t splits,
                   int64_t fmt, const std::optional<Tensor>& positions,
                   const std::optional<Tensor>& wtab,
                   const std::optional<Tensor>& wtags,
                   const std::optional<Tensor>& stab,
                   const std::optional<Tensor>& stags) {
  const auto x = attention_inputs(out, query, cache, block_table, scratch,
                                  signs, splits, fmt, 1024);
  const auto device = query.device();
  const auto dtype = query.scalar_type();
  const auto* selected = int_rows(indices, device, "sparse index table");
  STD_TORCH_CHECK(indices.size(0) == x.tokens,
                  "Expected one sparse index row per query");
  const int32_t* position_data = nullptr;
  Shadow recent{}, sinks{};
  if (positions) {
    STD_TORCH_CHECK(wtab && wtags && stab && stags,
                    "Exact sparse attention requires both tagged tables");
    position_data = vector_data<int32_t>(*positions, x.tokens, device);
    recent = shadow_table(*wtab, *wtags, nullptr, device, dtype, x.cache.heads);
    sinks = shadow_table(*stab, *stags, nullptr, device, dtype, x.cache.heads);
  }
  const torch::stable::accelerator::DeviceGuard guard(device.index());
  check_launch(geometry::launch_decode_sparse(
      x.out, x.partials, x.query, x.cache, x.table, block_table.stride(0),
      block_table.size(1), block_table.size(0), cache.size(0),
      vector_data<int32_t>(q_to_req, x.tokens, device), selected,
      indices.stride(0), indices.size(1), x.signs, position_data, recent, sinks,
      x.tokens, x.heads, splits, scale, x.dtype, fmt,
      get_current_cuda_stream(device.index())));
}

}  // namespace octave_rdna4
