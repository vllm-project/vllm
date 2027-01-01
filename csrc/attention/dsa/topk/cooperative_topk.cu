// Cooperative cluster TopK for DeepSeek V3 sparse attention indexer.
// See cooperative_topk.cuh for kernel implementation.

#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>

#include "torch_utils.h"

#ifndef USE_ROCM
  #include "cooperative_topk.cuh"
namespace ct = vllm::cooperative;
namespace hist4096 = vllm::topk_histogram_4096;
#endif

#ifndef USE_ROCM
template <uint32_t TopK, uint32_t CS, typename InT>
void launch_cooperative_cluster(ct::CooperativeTopKParams<TopK, InT>& params,
                                size_t smem, cudaStream_t stream) {
  auto kernel = []() {
    if constexpr (CS == 2) {
      return &ct::cooperative_topk_cs2<TopK, InT>;
    } else if constexpr (CS == 16) {
      return &ct::cooperative_topk_cs16<TopK, InT>;
    } else if constexpr (CS == 8) {
      return &ct::cooperative_topk_cs8<TopK, InT>;
    } else {
      static_assert(CS == 4, "unsupported cooperative_topk cluster size");
      return &ct::cooperative_topk_cs4<TopK, InT>;
    }
  }();
  if constexpr (CS > 8) {
    cudaError_t cluster_err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    STD_TORCH_CHECK(cluster_err == cudaSuccess,
                    "cooperative_topk: failed to enable non-portable cluster size: ",
                    cudaGetErrorString(cluster_err));
  }
  cudaError_t smem_err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  STD_TORCH_CHECK(smem_err == cudaSuccess,
                  "cooperative_topk: failed to set dynamic shared memory (",
                  smem, " bytes): ", cudaGetErrorString(smem_err));

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(params.num_rows, CS);
  cfg.blockDim = dim3(hist4096::kBlockSize);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {1, CS, 1};
  cfg.numAttrs = 1;
  cfg.attrs = attrs;
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, params);
  STD_TORCH_CHECK(err == cudaSuccess,
                  "cooperative_topk launch failed: ", cudaGetErrorString(err));
}

namespace {
// Co-resident 8-CTA clusters per (device, TopK, dtype), cached as count + 1
// (0 = not queried).
constexpr int kMaxCs8Devices = 64;
std::atomic<int> cs8_max_clusters_cache[kMaxCs8Devices][3][2];

template <uint32_t TopK>
constexpr int topk_slot() {
  return TopK == 512 ? 0 : (TopK == 1024 ? 1 : 2);
}
}  // namespace

// True if num_rows 8-CTA clusters fit on the device at once, so the CS8
// kernel runs in a single wave.
template <uint32_t TopK, typename InT>
bool cs8_clusters_fit(int64_t num_rows) {
  int device = 0;
  // get_device_prop() has already validated the device; the bound is this
  // cache's.
  if (cudaGetDevice(&device) != cudaSuccess || device >= kMaxCs8Devices) {
    return false;
  }
  std::atomic<int>& slot =
      cs8_max_clusters_cache[device][topk_slot<TopK>()]
                            [std::is_same_v<InT, float> ? 1 : 0];
  int cached = slot.load(std::memory_order_relaxed);
  if (cached == 0) {
    auto kernel = &ct::cooperative_topk_cs8<TopK, InT>;
    constexpr size_t smem = ct::kSmemSize8<InT>;
    int max_clusters = 0;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1, 8);
    cfg.blockDim = dim3(hist4096::kBlockSize);
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {1, 8, 1};
    cfg.numAttrs = 1;
    cfg.attrs = attrs;
    if (cudaFuncSetAttribute(kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem) != cudaSuccess ||
        cudaOccupancyMaxActiveClusters(&max_clusters, kernel, &cfg) !=
            cudaSuccess) {
      // Clear the error and fall back to CS4 without caching, so a later
      // call queries again.
      (void)cudaGetLastError();
      return false;
    }
    cached = max_clusters + 1;
    slot.store(cached, std::memory_order_relaxed);
  }
  return num_rows <= cached - 1;
}

template <uint32_t TopK, typename InT>
void launch_cooperative_topk_impl(const torch::stable::Tensor& logits,
                                  const torch::stable::Tensor& lengths,
                                  torch::stable::Tensor& output,
                                  torch::stable::Tensor& workspace,
                                  int64_t max_seq_len) {
  (void)max_seq_len;  // Kept for signature parity with persistent_topk.
  const int64_t num_rows = logits.size(0);
  const cudaStream_t stream = get_current_cuda_stream();

  const uint32_t stride = static_cast<uint32_t>(logits.stride(0));
  STD_TORCH_CHECK(
      num_rows <= 64,
      "cooperative_topk supports <=64 rows; use persistent_topk for "
      "larger batches");

  STD_TORCH_CHECK(stride % ct::kTmaAlign<InT> == 0,
                  "cooperative_topk: stride must be multiple of ",
                  ct::kTmaAlign<InT>,
                  " for TMA alignment, got stride (max_model_len)=", stride);

  STD_TORCH_CHECK(workspace.is_cuda(), "workspace must be CUDA tensor");
  STD_TORCH_CHECK(
      workspace.scalar_type() == torch::headeronly::ScalarType::Byte,
      "workspace must be uint8");

  ct::CooperativeTopKParams<TopK, InT> params;
  params.input = reinterpret_cast<const InT*>(logits.const_data_ptr());
  params.output = output.mutable_data_ptr<int32_t>();
  params.lengths = lengths.const_data_ptr<int32_t>();
  params.num_rows = static_cast<uint32_t>(num_rows);
  params.stride = stride;
  params.tie_ws =
      reinterpret_cast<hist4096::Tie*>(workspace.mutable_data_ptr<uint8_t>());

  constexpr uint32_t kTieWsPerRow = ct::kCoarseTieCapacity;
  STD_TORCH_CHECK(
      workspace.size(0) >=
          static_cast<int64_t>(num_rows * kTieWsPerRow * sizeof(hist4096::Tie)),
      "workspace too small");

  // sm_110 (Thor) caps non-portable clusters below 16 CTAs; CS16 is SM100-only.
  const bool supports_cluster16 = get_device_prop()->major == 10;
  if (num_rows <= 4 && supports_cluster16) {
    launch_cooperative_cluster<TopK, 16>(params, ct::kSmemSize8<InT>, stream);
  } else if (num_rows <= 8 ||
             (num_rows <= 33 && cs8_clusters_fit<TopK, InT>(num_rows))) {
    // Use CS8 when all row clusters can reside on the device together.
    launch_cooperative_cluster<TopK, 8>(params, ct::kSmemSize8<InT>, stream);
  } else if (num_rows <= 33) {
    launch_cooperative_cluster<TopK, 4>(params, ct::kSmemSize4<InT>, stream);
  } else {
    launch_cooperative_cluster<TopK, 2>(params, ct::kSmemSize2<InT>, stream);
  }
}

template <uint32_t TopK>
void launch_cooperative_topk_dtype(const torch::stable::Tensor& logits,
                                   const torch::stable::Tensor& lengths,
                                   torch::stable::Tensor& output,
                                   torch::stable::Tensor& workspace,
                                   int64_t max_seq_len) {
  if (logits.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    launch_cooperative_topk_impl<TopK, __nv_bfloat16>(logits, lengths, output,
                                                      workspace, max_seq_len);
  } else {
    launch_cooperative_topk_impl<TopK, float>(logits, lengths, output,
                                              workspace, max_seq_len);
  }
}
#endif  // USE_ROCM

void cooperative_topk(const torch::stable::Tensor& logits,
                      const torch::stable::Tensor& lengths,
                      torch::stable::Tensor& output,
                      torch::stable::Tensor& workspace, int64_t k,
                      int64_t max_seq_len) {
#ifndef USE_ROCM
  STD_TORCH_CHECK(logits.is_cuda(), "logits must be CUDA tensor");
  STD_TORCH_CHECK(lengths.is_cuda(), "lengths must be CUDA tensor");
  STD_TORCH_CHECK(output.is_cuda(), "output must be CUDA tensor");

  // SM12x (consumer Blackwell) has ~99KB opt-in dynamic SMEM per block;
  // cooperative_topk cluster paths need more. Route callers to persistent_topk.

  const auto* props = get_device_prop();
  STD_TORCH_CHECK(
      props->major != 12,
      "cooperative_topk is not supported on SM12x (device ",
      props->name, ", CC ", props->major, ".", props->minor,
      ", sharedMemPerBlockOptin=", props->sharedMemPerBlockOptin,
      " bytes); use persistent_topk instead");

  STD_TORCH_CHECK(
      logits.scalar_type() == torch::headeronly::ScalarType::Float ||
          logits.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "logits must be float32 or bfloat16");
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
      "cooperative_topk supports k=512, k=1024, or k=2048, got k=", k);

  if (k == 512) {
    launch_cooperative_topk_dtype<512>(logits, lengths, output, workspace,
                                       max_seq_len);
  } else if (k == 1024) {
    launch_cooperative_topk_dtype<1024>(logits, lengths, output, workspace,
                                        max_seq_len);
  } else {
    launch_cooperative_topk_dtype<2048>(logits, lengths, output, workspace,
                                        max_seq_len);
  }
#else
  STD_TORCH_CHECK(false, "cooperative_topk is not supported on ROCm");
#endif
}
