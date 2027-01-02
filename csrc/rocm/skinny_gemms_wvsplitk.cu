// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the wvSplitK skinny GEMM; kernels in skinny_gemms.cuh.
#include <stdexcept>
#include <string>
#include <type_traits>

#include "skinny_gemms.cuh"

torch::stable::Tensor wvSplitK(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const std::optional<torch::stable::Tensor>& in_bias,
    const int64_t CuCount) {
  auto M_in = in_a.size(0);
  auto K_in = in_a.size(1);
  auto N_in = in_b.size(0);
  auto Kap_in = in_a.stride(0);
  auto Kbp_in = in_b.stride(0);
  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  STD_TORCH_CHECK(in_a.scalar_type() == in_b.scalar_type(),
                  "in_a and in_b must have the same dtype, got ",
                  in_a.scalar_type(), " and ", in_b.scalar_type());
  STD_TORCH_CHECK(K_in % 8 == 0, "k % 8 == 0");
  STD_TORCH_CHECK(
      in_a.scalar_type() == torch::headeronly::ScalarType::Half ||
          in_a.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "only float16 and bfloat16 are supported, got ", in_a.scalar_type());

  auto out_c = torch::stable::empty({N_in, M_in}, in_b.scalar_type(),
                                    std::nullopt, in_b.device());

  dim3 grid(CuCount);

  const torch::stable::accelerator::DeviceGuard device_guard(
      in_a.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(in_a.get_device_index());
  const int max_lds_len = get_lds_size() / 2;

// WVSPLITK_CFG_AC arguments are: (THRDS, WVPRGRP, YTILE, UNRL, N, A_CHUNK).
//   THRDS   = wavefront width (32 on GFX11/GFX12, 64 on GFX9)
//   WVPRGRP = waves per group
//   YTILE   = output rows per thread tile
//   UNRL    = K-loop unroll factor
//   N       = batch size (passed through from the switch in wvSplitK)
//   A_CHUNK = elements per thread per load; above 8 it needs K % A_CHUNK == 0
#define WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N, _AC)             \
  {                                                                           \
    dim3 block(_THRDS, _WVPRGRP);                                             \
    int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);                 \
    if ((Kbp_in * N_in <= max_lds_len) && (M_in % _YTILE == 0))               \
      wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>      \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else if (Kbp_in * N_in <= max_lds_len * 1.2)                              \
      wvSplitK_hf_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>          \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else                                                                      \
      wvSplitK_hf_big_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>      \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
  }

#define WVSPLITK_CFG(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N) \
  WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N, 8)

// bf16 at N=5 on wave64 spills at YTILE 3/4 on gfx90a/gfx942 (no packed bf16
// dot there), so it stays at YTILE 2. gfx950 has the packed dot and takes
// the generic rows. fp16 and wave32 do not spill.
//
// A YTILE 3/4 row routes to hf_ when M % YTILE != 0; sml_ at YTILE 2 beats
// the fragmented hf_ tile there (wave64, both dtypes).
#define WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N)            \
  {                                                                  \
    bool fit_lds = (Kbp_in * N_in <= max_lds_len);                   \
    if (_sYT <= 1)                                                   \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 1, 4, __N)                      \
    else if (__N == 5 && _THRDS == 64 &&                             \
             std::is_same_v<fptype, __hip_bfloat16> && !on_gfx950()) \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 2, __N)                      \
    else if ((__N == 1) || (!fit_lds) || (_sYT <= 4 * 2) ||          \
             (_THRDS == 64 && (M_in % 2) == 0 &&                     \
              (M_in % ((_sYT <= 4 * 3) ? 3 : 4)) != 0))              \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 2, __N)                      \
    else if (_sYT <= 4 * 3)                                          \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 3, 2, __N)                      \
    else if (__N == 4)                                               \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 1, __N)                      \
    else                                                             \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 2, __N)                      \
  }

// gfx1151 and the gfx1150 class take the tile that a sweep of every
// non-spilling (YTILE, UNRL, A_CHUNK, WVPRGRP) found within ~1% of the best
// one for nearly every (M, K, N) on that arch: 99.3-99.5% of the per-shape
// best on average (benchmarks/kernels/sweep_bf16_kernel.py). The other archs
// keep the generic rows.
#define WVSPLIT_TILE_CFG(_THRDS, _WVPRGRP, _sYT, __N)      \
  {                                                        \
    if constexpr (_THRDS == 32) {                          \
      if (on_gfx1151()) {                                  \
        if (K_in < 1024 || K_in % 16 != 0)                 \
          WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 4, __N)        \
        else                                               \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 1, 4, __N, 16) \
      } else if (on_gfx1150_class()) {                     \
        if (K_in % 16 != 0)                                \
          WVSPLITK_CFG(_THRDS, _WVPRGRP, 1, 4, __N)        \
        else if (_sYT <= 8)                                \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 1, 2, __N, 16) \
        else                                               \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 2, 1, __N, 16) \
      } else                                               \
        WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N)  \
    } else                                                 \
      WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N)    \
  }

#define WVSPLIT_TILE(_sYT, __N)                                 \
  {                                                             \
    if (on_gfx1x()) { /* gfx11/GFX12, wave32 */                 \
      WVSPLIT_TILE_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, _sYT, __N) \
    } else { /* GFX9, wave64 */                                 \
      WVSPLIT_TILE_CFG(/*THRDS=*/64, /*WVPRGRP=*/16, _sYT, __N) \
    }                                                           \
  }

  // gfx942 bf16 (M, K, N) where wvSplitK_hf_xl_ (same output bits) is faster
  // on MI300X (Hy4 Flash and gpt-oss at TP8). Any other call keeps the tiles
  // below.
#define WVSPLITK_XL(_M, _K, _N, _WVPRGRP)                                 \
  if (M_in == _M && K_in == _K && N_in == _N) {                           \
    wvSplitK_hf_xl_<_N, _WVPRGRP, _K>                                     \
        <<<dim3((M_in + _WVPRGRP - 1) / _WVPRGRP), dim3(64, _WVPRGRP), 0, \
           stream>>>(M_in, Bx_in, By_in, xl_b, xl_a, xl_bias, xl_c);      \
    return out_c;                                                         \
  }
  if (in_b.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
      on_gfx942() && Kap_in == K_in && Kbp_in == K_in) {
    const auto* xl_b =
        reinterpret_cast<const __hip_bfloat16*>(in_a.const_data_ptr());
    const auto* xl_a =
        reinterpret_cast<const __hip_bfloat16*>(in_b.const_data_ptr());
    const auto* xl_bias =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const __hip_bfloat16*>(in_bias->const_data_ptr())
            : nullptr;
    auto* xl_c = reinterpret_cast<__hip_bfloat16*>(out_c.mutable_data_ptr());
    WVSPLITK_XL(2048, 1024, 1, 8)
    WVSPLITK_XL(640, 2880, 1, 4)
    WVSPLITK_XL(2880, 512, 1, 12)
    WVSPLITK_XL(2880, 512, 2, 12)
    WVSPLITK_XL(2880, 512, 3, 12)
    WVSPLITK_XL(2880, 512, 4, 12)
    WVSPLITK_XL(2880, 512, 5, 12)
  }
#undef WVSPLITK_XL

  VLLM_STABLE_DISPATCH_HALF_TYPES(in_b.scalar_type(), "wvSplitK", [&] {
    using fptype = typename scalar<scalar_t>::type;
    const fptype* af4 = reinterpret_cast<const fptype*>(in_a.const_data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.const_data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->const_data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.mutable_data_ptr());

    // first shoot for biggest tile-size that keeps all simd busy,
    // then cut the active waves to balance their distribution...
    int sYT = (M_in + CuCount * 4 - 1) / (CuCount * 4);

    switch (N_in) {
      case 1:
        WVSPLIT_TILE(sYT, 1)
        break;
      case 2:
        WVSPLIT_TILE(sYT, 2)
        break;
      case 3:
        WVSPLIT_TILE(sYT, 3)
        break;
      case 4:
        WVSPLIT_TILE(sYT, 4)
        break;
      case 5:
        WVSPLIT_TILE(sYT, 5)
        break;
      default:
        throw std::runtime_error(
            "Unsupported N value: " + std::to_string(M_in) + "," +
            std::to_string(K_in) + "," + std::to_string(N_in));
    }
  });
  return out_c;
}
