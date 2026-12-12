// Persistent TopK kernel for DeepSeek V3 sparse attention indexer.
// See persistent_topk.cuh for kernel implementation.

#include <cuda_runtime.h>
#include <algorithm>

#include "ops.h"
#include "torch_utils.h"

#include "persistent_topk.cuh"
#ifndef USE_ROCM
  #include "bounded_radix_topk.h"
#endif
#include "sampled_topk.cuh"

namespace {

template <int TopK>
void fallback_to_top_k_per_row_decode(const torch::stable::Tensor& logits,
                                      const torch::stable::Tensor& lengths,
                                      torch::stable::Tensor& output,
                                      int64_t num_rows, int64_t max_seq_len,
                                      cudaStream_t stream) {
  const int64_t clamped_max_cols =
      std::min<int64_t>(std::max<int64_t>(max_seq_len, 0), logits.size(1));
  if (clamped_max_cols == 0) {
    cudaError_t err = cudaMemsetAsync(
        output.mutable_data_ptr<int32_t>(), 0xFF,
        static_cast<size_t>(num_rows) * TopK * sizeof(int32_t), stream);
    STD_TORCH_CHECK(err == cudaSuccess,
                    "top_k_per_row_decode zero-length memset failed: ",
                    cudaGetErrorString(err));
    return;
  }
  torch::stable::Tensor view = logits;
  if (clamped_max_cols < view.size(1)) {
    view = torch::stable::narrow(view, 1, 0, clamped_max_cols);
  }
  const int64_t next_n = lengths.dim() == 2 ? lengths.size(1) : 1;
  top_k_per_row_decode(view, next_n, lengths, output, num_rows, view.stride(0),
                       view.stride(1), TopK);
}

template <int TopK, typename InT>
void launch_persistent_topk(const torch::stable::Tensor& logits,
                            const torch::stable::Tensor& lengths,
                            torch::stable::Tensor& output,
                            torch::stable::Tensor& workspace,
                            int64_t max_seq_len) {
  namespace P = vllm::persistent;

  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());
  const int64_t num_rows = logits.size(0);
  const int64_t stride = logits.stride(0);
  const cudaStream_t stream = get_current_cuda_stream();
  const auto* input = reinterpret_cast<const InT*>(logits.const_data_ptr());

  static int num_sms = 0;
  static int max_smem_per_block = 0;
  if (num_sms == 0) {
    const cudaDeviceProp* device_prop = get_device_prop();
    num_sms = device_prop->multiProcessorCount;
    max_smem_per_block = device_prop->sharedMemPerBlockOptin;
  }

#ifdef USE_ROCM
  constexpr int kMinBf16Smem = 128 * 1024;
#else
  constexpr int kMinBf16Smem = 48 * 1024;
#endif
  STD_TORCH_CHECK(
      sizeof(InT) == sizeof(float) || max_smem_per_block >= kMinBf16Smem,
      "bfloat16 persistent_topk requires at least ", kMinBf16Smem / 1024,
      " KiB shared memory");

  if (num_rows == 0) return;

  // Non-unit column strides (permitted for FP32) cannot use unit-stride
  // sampled, FilteredTopK, bounded radix, or persistent kernels on any GPU
  // (including >=128 KiB SMEM devices like H100/B200); route directly to the
  // stride-aware generic decoder.
  if (logits.stride(1) != 1) {
    fallback_to_top_k_per_row_decode<TopK>(logits, lengths, output, num_rows,
                                           max_seq_len, stream);
    return;
  }

  // Allow static fallback storage in addition to the 128 KiB dynamic buffer.
#ifdef USE_ROCM
  // On gfx950 one workgroup per row beats the multi-CTA kernel at nearly
  // every batch size and length, and needs no workspace reset.
  const bool use_sampled = true;
#else
  const bool use_sampled =
      num_rows > 64 &&
      max_seq_len >= vllm::sampled_topk::kMinSampledLength<TopK>;
#endif
#ifndef USE_ROCM
  const uint32_t bounded_max_cols = static_cast<uint32_t>(
      std::min<int64_t>(std::max<int64_t>(max_seq_len, 0), logits.size(1)));
  // For tiny batches of long rows (>= 64K) that fit inside a single multi-CTA
  // wave of persistent_topk_kernel, splitting each row across multiple CTAs
  // keeps idle SMs busy and beats 1-CTA-per-row bounded radix at long sequence
  // lengths (e.g., rows <= 2 at 96K-139K on 48-SM GB10, or rows <= 8 at
  // 65K-139K on 188-SM RTX PRO 6000). Once rows exceed one wave, multi-CTA
  // serializes and 1-CTA-per-row bounded radix wins decisively (1.3x-7.2x).
  bool prefer_multi_cta = false;
  if (max_smem_per_block < 128 * 1024 && max_smem_per_block >= 48 * 1024 &&
      num_rows <= 8 && bounded_max_cols >= 65536 && stride >= 65536) {
    const int cap_smem =
        (num_rows <= 4)
            ? std::min(max_smem_per_block, static_cast<int>(P::kSmemMedium))
            : std::min(max_smem_per_block, 48 * 1024);
    const size_t avail = static_cast<size_t>(cap_smem) - P::kFixedSmemLarge;
    const uint32_t chunk_elems = std::max<uint32_t>(
        static_cast<uint32_t>(avail / sizeof(uint32_t)), P::kThreadsPerBlock);
    const uint32_t est_ctas_per_row =
        (static_cast<uint32_t>(stride) + chunk_elems - 1) / chunk_elems;
    prefer_multi_cta =
        (static_cast<int64_t>(num_rows) * est_ctas_per_row) < num_sms;
  }
#endif
  if (use_sampled && max_smem_per_block >= 144 * 1024) {
    auto kernel = vllm::sampled_topk::sampled_topk_kernel<TopK, InT>;
    constexpr size_t smem_size =
        vllm::filtered_topk::FILTERED_TOPK_SMEM_DYNAMIC;
    cudaError_t status = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    STD_TORCH_CHECK(status == cudaSuccess,
                    "sampled_topk smem failed: ", cudaGetErrorString(status));
    kernel<<<num_rows, vllm::sampled_topk::kThreads, smem_size, stream>>>(
        input, lengths.const_data_ptr<int32_t>(),
        output.mutable_data_ptr<int32_t>(), stride,
        static_cast<int>(std::min(max_seq_len, logits.size(1))));
  } else if (num_rows > 32 && max_smem_per_block >= 128 * 1024) {
    cudaError_t status = vllm::FilteredTopKRaggedTransform<InT, int32_t, TopK>(
        input, output.mutable_data_ptr<int32_t>(),
        lengths.const_data_ptr<int32_t>(), static_cast<uint32_t>(num_rows),
        static_cast<uint32_t>(TopK), static_cast<uint32_t>(stride), stream);
    STD_TORCH_CHECK(status == cudaSuccess,
                    "FilteredTopK failed: ", cudaGetErrorString(status));
#ifndef USE_ROCM
  } else if (max_smem_per_block < 128 * 1024 &&
             max_smem_per_block >= 48 * 1024 && !prefer_multi_cta) {
    vllm::bounded_radix_topk::launch_bounded_radix_topk<TopK, InT>(
        input, lengths.const_data_ptr<int32_t>(),
        output.mutable_data_ptr<int32_t>(), num_rows, stride, bounded_max_cols,
        stream);
#endif
  } else {
    STD_TORCH_CHECK(workspace.is_cuda(), "workspace must be CUDA tensor");
    STD_TORCH_CHECK(
        workspace.scalar_type() == torch::headeronly::ScalarType::Byte,
        "workspace must be uint8");

    int effective_max_smem;
    if (num_rows <= 4) {
      effective_max_smem =
          std::min(max_smem_per_block, static_cast<int>(P::kSmemMedium));
    } else if (num_rows <= 8) {
      constexpr int kSmemCapMedium = 48 * 1024;
      effective_max_smem = std::min(max_smem_per_block, kSmemCapMedium);
    } else {
      effective_max_smem = max_smem_per_block;
    }

    size_t available_for_ordered =
        static_cast<size_t>(effective_max_smem) - P::kFixedSmemLarge;
    uint32_t max_chunk_elements =
        static_cast<uint32_t>(available_for_ordered / sizeof(uint32_t));

    // Views like x[:, 1:] keep the stride but shift the base.
    const auto base = reinterpret_cast<uintptr_t>(input);
    uint32_t vec_size = 1;
    if (stride % 4 == 0 && base % 16 == 0)
      vec_size = 4;
    else if (stride % 2 == 0 && base % 8 == 0)
      vec_size = 2;

    max_chunk_elements = (max_chunk_elements / vec_size) * vec_size;
    uint32_t min_chunk = vec_size * P::kThreadsPerBlock;
    if (max_chunk_elements < min_chunk) max_chunk_elements = min_chunk;

    uint32_t ctas_per_group =
        (static_cast<uint32_t>(stride) + max_chunk_elements - 1) /
        max_chunk_elements;
    uint32_t chunk_size =
        (static_cast<uint32_t>(stride) + ctas_per_group - 1) / ctas_per_group;
    chunk_size = ((chunk_size + vec_size - 1) / vec_size) * vec_size;
    if (chunk_size > max_chunk_elements) chunk_size = max_chunk_elements;

    size_t smem_size = P::kFixedSmemLarge + chunk_size * sizeof(uint32_t);
    if (smem_size < P::kSmemMedium) smem_size = P::kSmemMedium;

    // Query occupancy for the instantiation that will actually launch;
    // overestimating it deadlocks the cooperative barrier.
    int occupancy = 1;
    cudaError_t occ_err = cudaSuccess;
    if (vec_size == 4) {
      occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &occupancy, P::persistent_topk_kernel<TopK, 4, InT>,
          P::kThreadsPerBlock, smem_size);
    } else if (vec_size == 2) {
      occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &occupancy, P::persistent_topk_kernel<TopK, 2, InT>,
          P::kThreadsPerBlock, smem_size);
    } else {
      occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &occupancy, P::persistent_topk_kernel<TopK, 1, InT>,
          P::kThreadsPerBlock, smem_size);
    }
    STD_TORCH_CHECK(occ_err == cudaSuccess,
                    "persistent_topk occupancy query failed: ",
                    cudaGetErrorString(occ_err));
    if (occupancy < 1) occupancy = 1;

    // The cooperative spin-wait barrier only runs when at least one row hits
    // the radix path (seq_len > RADIX_THRESHOLD). Below that, non-CTA-0 CTAs
    // early-exit, so oversubscription can't deadlock and headroom is wasted.
    const bool needs_cooperative =
        static_cast<uint32_t>(max_seq_len) > P::RADIX_THRESHOLD;

    const uint32_t hw_resident_cap =
        static_cast<uint32_t>(num_sms) * static_cast<uint32_t>(occupancy);
    uint32_t max_resident_ctas = hw_resident_cap;
    if (needs_cooperative) {
      // Reserve one CTA per SM when occupancy allows; fall back to a single
      // CTA when occupancy == 1 (the most deadlock-prone case — any straggler
      // kernel that takes the only slot on one SM hangs the barrier). Never
      // drop below one full group's worth.
      uint32_t headroom = (occupancy > 1) ? static_cast<uint32_t>(num_sms) : 1u;
      if (max_resident_ctas >= headroom + ctas_per_group) {
        max_resident_ctas -= headroom;
      }
    }
    uint32_t num_groups = std::min(max_resident_ctas / ctas_per_group,
                                   static_cast<uint32_t>(num_rows));
    if (num_groups == 0) num_groups = 1;
    uint32_t total_ctas = num_groups * ctas_per_group;

    // If the cooperative launch wouldn't fit, use the bounded radix kernel
    // (or generic decode kernel on <48 KiB SMEM devices) on low-smem devices,
    // or FilteredTopK where its 128 KiB requirement is met.
    if (needs_cooperative && total_ctas > hw_resident_cap) {
      if (max_smem_per_block < 128 * 1024) {
#ifndef USE_ROCM
        if (max_smem_per_block >= 48 * 1024) {
          vllm::bounded_radix_topk::launch_bounded_radix_topk<TopK, InT>(
              input, lengths.const_data_ptr<int32_t>(),
              output.mutable_data_ptr<int32_t>(), num_rows, stride,
              bounded_max_cols, stream);
          return;
        }
#endif
        fallback_to_top_k_per_row_decode<TopK>(logits, lengths, output,
                                               num_rows, max_seq_len, stream);
        return;
      }
      cudaError_t status =
          vllm::FilteredTopKRaggedTransform<InT, int32_t, TopK>(
              input, output.mutable_data_ptr<int32_t>(),
              lengths.const_data_ptr<int32_t>(),
              static_cast<uint32_t>(num_rows), static_cast<uint32_t>(TopK),
              static_cast<uint32_t>(stride), stream);
      STD_TORCH_CHECK(status == cudaSuccess, "FilteredTopK fallback failed: ",
                      cudaGetErrorString(status));
      return;
    }

    size_t state_bytes = num_groups * sizeof(P::RadixRowState);
    STD_TORCH_CHECK(workspace.size(0) >= static_cast<int64_t>(state_bytes),
                    "workspace too small, need ", state_bytes, " bytes");

    // Zero the per-group RadixRowState region before launch.
    //
    // Issued UNCONDITIONALLY so the memset is captured as its own node in
    // the cudagraph (a separate cudaMemsetAsync node, sequenced before the
    // persistent_topk_kernel launch on the same stream). The previous
    // host-side guard `if (needs_cooperative)` was evaluated at capture time;
    // when capture-time max_seq_len <= RADIX_THRESHOLD (always true under
    // FULL_DECODE_ONLY with max_model_len < 32 K) the memset would NOT be
    // captured, leaving the workspace state to accumulate across replays.
    // That's a latent correctness bug if the runtime data ever takes the
    // radix path, and removes one variable while debugging hangs in the
    // decode/medium paths.
    //
    // Cost is sub-microsecond: state_bytes = num_groups * sizeof(RadixRowState)
    // is ~3 KB per group, ~100 KB for the largest grids on this hardware.
    //
    // Why the memset is required (regardless of which path the kernel takes):
    //   1. arrival_counter accumulates within a launch and is never reset,
    //      so a prior call leaves it at a large positive value. Without this
    //      reset, the very first wait_ge in the next call sees counter >>
    //      target and returns instantly, breaking the barrier.
    //   2. The previous in-kernel init only ran in CTA-0 with intra-CTA
    //      __syncthreads(), so it had no happens-before edge to CTA-1+'s
    //      first red_release. cudaMemsetAsync is stream-ordered: the zero
    //      is globally visible before any CTA runs.
    {
      cudaError_t mz_err = cudaMemsetAsync(
          workspace.mutable_data_ptr<uint8_t>(), 0, state_bytes, stream);
      STD_TORCH_CHECK(mz_err == cudaSuccess,
                      "row_states memset failed: ", cudaGetErrorString(mz_err));
    }

    P::PersistentTopKParams<InT> params;
    params.input = input;
    params.output = output.mutable_data_ptr<int32_t>();
    params.lengths = lengths.const_data_ptr<int32_t>();
    params.num_rows = static_cast<uint32_t>(num_rows);
    params.stride = static_cast<uint32_t>(stride);
    params.top_k = static_cast<uint32_t>(TopK);
    params.chunk_size = chunk_size;
    params.row_states = reinterpret_cast<P::RadixRowState*>(
        workspace.mutable_data_ptr<uint8_t>());
    params.ctas_per_group = ctas_per_group;
    params.max_seq_len = static_cast<uint32_t>(max_seq_len);

#define LAUNCH_PERSISTENT(TOPK_VAL, VS)                                     \
  do {                                                                      \
    auto kernel = &P::persistent_topk_kernel<TOPK_VAL, VS, InT>;            \
    cudaError_t err = cudaFuncSetAttribute(                                 \
        reinterpret_cast<const void*>(kernel),                              \
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);            \
    STD_TORCH_CHECK(err == cudaSuccess,                                     \
                    "Failed to set smem: ", cudaGetErrorString(err));       \
    kernel<<<total_ctas, P::kThreadsPerBlock, smem_size, stream>>>(params); \
  } while (0)

    if (vec_size == 4) {
      LAUNCH_PERSISTENT(TopK, 4);
    } else if (vec_size == 2) {
      LAUNCH_PERSISTENT(TopK, 2);
    } else {
      LAUNCH_PERSISTENT(TopK, 1);
    }
#undef LAUNCH_PERSISTENT
  }

  cudaError_t err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess,
                  "persistent_topk failed: ", cudaGetErrorString(err));
}

template <int TopK>
void launch_persistent_topk_dtype(const torch::stable::Tensor& logits,
                                  const torch::stable::Tensor& lengths,
                                  torch::stable::Tensor& output,
                                  torch::stable::Tensor& workspace,
                                  int64_t max_seq_len) {
  if (logits.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    launch_persistent_topk<TopK, __nv_bfloat16>(logits, lengths, output,
                                                workspace, max_seq_len);
  } else {
    launch_persistent_topk<TopK, float>(logits, lengths, output, workspace,
                                        max_seq_len);
  }
}

}  // anonymous namespace

void persistent_topk(const torch::stable::Tensor& logits,
                     const torch::stable::Tensor& lengths,
                     torch::stable::Tensor& output,
                     torch::stable::Tensor& workspace, int64_t k,
                     int64_t max_seq_len) {
  STD_TORCH_CHECK(logits.is_cuda(), "logits must be CUDA tensor");
  STD_TORCH_CHECK(lengths.is_cuda(), "lengths must be CUDA tensor");
  STD_TORCH_CHECK(output.is_cuda(), "output must be CUDA tensor");
  STD_TORCH_CHECK(
      logits.scalar_type() == torch::headeronly::ScalarType::Float ||
          logits.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "logits must be float32 or bfloat16");
  STD_TORCH_CHECK(
      logits.scalar_type() != torch::headeronly::ScalarType::BFloat16 ||
          logits.stride(1) == 1,
      "bfloat16 logits columns must be contiguous");
  STD_TORCH_CHECK(lengths.scalar_type() == torch::headeronly::ScalarType::Int,
                  "lengths must be int32");
  STD_TORCH_CHECK(output.scalar_type() == torch::headeronly::ScalarType::Int,
                  "output must be int32");
  STD_TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
  STD_TORCH_CHECK(lengths.dim() == 1 || lengths.dim() == 2,
                  "lengths must be 1D or 2D");
  STD_TORCH_CHECK(lengths.is_contiguous(), "lengths must be contiguous");
  STD_TORCH_CHECK(output.dim() == 2, "output must be 2D");

  const int64_t num_rows = logits.size(0);

  STD_TORCH_CHECK(lengths.numel() == num_rows, "lengths size mismatch");
  STD_TORCH_CHECK(output.size(0) == num_rows && output.size(1) == k,
                  "output size mismatch");
  STD_TORCH_CHECK(
      k == 512 || k == 1024 || k == 2048,
      "persistent_topk supports k=512, k=1024, or k=2048, got k=", k);

  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());

  if (k == 512) {
    launch_persistent_topk_dtype<512>(logits, lengths, output, workspace,
                                      max_seq_len);
  } else if (k == 1024) {
    launch_persistent_topk_dtype<1024>(logits, lengths, output, workspace,
                                       max_seq_len);
  } else {
    launch_persistent_topk_dtype<2048>(logits, lengths, output, workspace,
                                       max_seq_len);
  }
}
