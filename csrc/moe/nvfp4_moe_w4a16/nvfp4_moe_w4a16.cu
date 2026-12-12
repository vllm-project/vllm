// Small-batch NVFP4 MoE with BF16 activations for SM12x (kernels in
// nvfp4_moe_w4a16.cuh). Called by vllm/model_executor/layers/fused_moe/b12x.py
// for up to 16 tokens on the same weights the b12x kernels use.
#include <torch/csrc/stable/tensor.h>

#include "../../torch_utils.h"
#include "nvfp4_moe_w4a16.cuh"

namespace vllm::nvfp4_moe_w4a16 {
namespace {

struct Args {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t *w13, *w13_sf, *w2, *w2_sf;
  const float *w13_alpha, *w2_alpha;
  __nv_bfloat16 *act, *y, *out;
  int M, H, I;
};

// Launches `kernel` so that it may start while the previous kernel in the
// stream is still running; the kernels wait for it in wait_previous_kernel().
template <typename... KArgs, typename... Args>
cudaError_t launch(void (*kernel)(KArgs...), dim3 grid, int threads,
                   cudaStream_t stream, Args... args) {
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(threads);
  config.stream = stream;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, static_cast<KArgs>(args)...);
}

// gate_up: up to 8 tokens use 8-column CTAs and two 128-K chunks per warp
// (more CTAs, so more weight loads in flight); 9..16 tokens use 32 columns and
// four chunks per warp, so each loaded A fragment feeds more MMAs.
template <int NCH>
cudaError_t gate_up(const Args& a, cudaStream_t stream) {
  if (a.M <= 8) {
    constexpr int KS = NCH / 2, NT = 1;
    return launch(gate_up_kernel<KS, 2, NT, false>,
                  dim3(a.M * kTopK, a.I / (8 * NT)), 32 * KS, stream, a.x,
                  a.ids, a.w13, a.w13_sf, a.w13_alpha, a.act, a.M, a.I);
  }
  constexpr int KS = NCH / 4, NT = 4;
  return launch(gate_up_kernel<KS, 4, NT, true>,
                dim3(a.M * kTopK, a.I / (8 * NT)), 32 * KS, stream, a.x, a.ids,
                a.w13, a.w13_sf, a.w13_alpha, a.act, a.M, a.I);
}

// down: one 128-K chunk per warp up to 8 tokens, two above.
template <int NCH>
cudaError_t down(const Args& a, cudaStream_t stream) {
  if (a.M <= 8)
    return launch(down_kernel<NCH, 1, false>, dim3(a.M * kTopK, a.H / 32),
                  32 * NCH, stream, a.act, a.ids, a.w2, a.w2_sf, a.w2_alpha,
                  a.y, a.M, a.H);
  return launch(down_kernel<NCH / 2, 2, true>, dim3(a.M * kTopK, a.H / 32),
                32 * (NCH / 2), stream, a.act, a.ids, a.w2, a.w2_sf, a.w2_alpha,
                a.y, a.M, a.H);
}

cudaError_t run(const Args& a, cudaStream_t stream) {
  cudaError_t err;
  switch (a.H) {
    case 2048:
      err = gate_up<16>(a, stream);
      break;
    case 4096:
      err = gate_up<32>(a, stream);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  if (err != cudaSuccess) return err;
  switch (a.I) {
    case 256:
      err = down<2>(a, stream);
      break;
    case 512:
      err = down<4>(a, stream);
      break;
    case 768:
      err = down<6>(a, stream);
      break;
    case 1024:
      err = down<8>(a, stream);
      break;
    case 1536:
      err = down<12>(a, stream);
      break;
    case 2048:
      err = down<16>(a, stream);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  if (err != cudaSuccess) return err;
  return launch(combine_kernel, dim3((a.H / 2 + 127) / 128, a.M), 128, stream,
                a.y, a.ids, a.tw, a.out, a.H);
}

// Keep in sync with NVFP4_MOE_W4A16_SHAPES in vllm/_custom_ops.py.
bool supports(int64_t h, int64_t i, int64_t top_k) {
  return top_k == kTopK && (h == 2048 || h == 4096) &&
         (i == 256 || i == 512 || i == 768 || i == 1024 || i == 1536 ||
          i == 2048);
}

}  // namespace
}  // namespace vllm::nvfp4_moe_w4a16

void nvfp4_moe_w4a16(
    torch::stable::Tensor& out, torch::stable::Tensor const& hidden_states,
    torch::stable::Tensor const& topk_ids,
    torch::stable::Tensor const& topk_weights, torch::stable::Tensor const& w13,
    torch::stable::Tensor const& w13_scale,
    torch::stable::Tensor const& w13_alpha, torch::stable::Tensor const& w2,
    torch::stable::Tensor const& w2_scale,
    torch::stable::Tensor const& w2_alpha, torch::stable::Tensor& workspace) {
  using torch::headeronly::ScalarType;
  using namespace vllm::nvfp4_moe_w4a16;
  STD_TORCH_CHECK(hidden_states.dim() == 2 && hidden_states.is_contiguous() &&
                      hidden_states.scalar_type() == ScalarType::BFloat16,
                  "hidden_states must be a contiguous bfloat16 [M, H] tensor");
  const int M = hidden_states.size(0), H = hidden_states.size(1);
  STD_TORCH_CHECK(M >= 1 && M <= 16, "nvfp4_moe_w4a16 supports 1..16 tokens");
  STD_TORCH_CHECK(w13.dim() == 3 && w2.dim() == 3 && w13.is_contiguous() &&
                      w2.is_contiguous() &&
                      w13.scalar_type() == ScalarType::Byte &&
                      w2.scalar_type() == ScalarType::Byte,
                  "w13 and w2 must be contiguous uint8 [E, N, K / 2] tensors");
  const int E = w13.size(0), I = w2.size(2) * 2;
  STD_TORCH_CHECK(w13.size(1) == 2 * I && w13.size(2) == H / 2 &&
                      w2.size(0) == E && w2.size(1) == H,
                  "w13 must be [E, 2I, H / 2] and w2 [E, H, I / 2]");
  STD_TORCH_CHECK(topk_ids.dim() == 2 && supports(H, I, topk_ids.size(1)),
                  "unsupported nvfp4_moe_w4a16 shape");
  STD_TORCH_CHECK(topk_ids.scalar_type() == ScalarType::Int &&
                      topk_ids.is_contiguous() && topk_ids.size(0) == M &&
                      topk_weights.scalar_type() == ScalarType::Float &&
                      topk_weights.is_contiguous() &&
                      topk_weights.size(0) == M &&
                      topk_weights.size(1) == kTopK,
                  "topk_ids must be int32 and topk_weights float32 [M, top_k]");
  // Swizzled 128x4 scales: rows padded to 128, K / 16 groups padded to 4.
  STD_TORCH_CHECK(w13_scale.is_contiguous() && w2_scale.is_contiguous() &&
                      w13_scale.numel() == (int64_t)E * 2 * I * (H / 16) &&
                      w2_scale.numel() == (int64_t)E * H * (I / 16) &&
                      w13_scale.element_size() == 1 &&
                      w2_scale.element_size() == 1,
                  "w13_scale and w2_scale must be swizzled float8_e4m3fn "
                  "block scales");
  STD_TORCH_CHECK(w13_alpha.scalar_type() == ScalarType::Float &&
                      w2_alpha.scalar_type() == ScalarType::Float &&
                      w13_alpha.numel() == E && w2_alpha.numel() == E &&
                      w13_alpha.is_contiguous() && w2_alpha.is_contiguous(),
                  "w13_alpha and w2_alpha must be float32 [E] tensors");
  STD_TORCH_CHECK(out.is_contiguous() && out.size(0) == M && out.size(1) == H &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "out must be a contiguous bfloat16 [M, H] tensor");
  STD_TORCH_CHECK(workspace.is_contiguous() &&
                      workspace.scalar_type() == ScalarType::BFloat16 &&
                      workspace.numel() >= (int64_t)M * kTopK * (I + H),
                  "workspace must hold M * top_k * (I + H) bfloat16 values");

  auto* ws = reinterpret_cast<__nv_bfloat16*>(workspace.data_ptr());
  const Args a{reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
               reinterpret_cast<const int*>(topk_ids.data_ptr()),
               reinterpret_cast<const float*>(topk_weights.data_ptr()),
               reinterpret_cast<const uint8_t*>(w13.data_ptr()),
               reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
               reinterpret_cast<const uint8_t*>(w2.data_ptr()),
               reinterpret_cast<const uint8_t*>(w2_scale.data_ptr()),
               reinterpret_cast<const float*>(w13_alpha.data_ptr()),
               reinterpret_cast<const float*>(w2_alpha.data_ptr()),
               ws,
               ws + (size_t)M * kTopK * I,
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               M,
               H,
               I};
  const cudaError_t err =
      run(a, get_current_cuda_stream(hidden_states.get_device_index()));
  STD_TORCH_CHECK(err == cudaSuccess,
                  "nvfp4_moe_w4a16: ", cudaGetErrorString(err));
}
