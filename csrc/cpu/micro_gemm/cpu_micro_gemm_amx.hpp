#ifndef CPU_MICRO_GEMM_AMX_HPP
#define CPU_MICRO_GEMM_AMX_HPP
#include "cpu/micro_gemm/cpu_micro_gemm_impl.hpp"

extern bool cpu_has_amx_fp8();

namespace cpu_micro_gemm {
namespace amx {
// AMX specific
constexpr static int64_t AMX_TILE_ROW_BYTES = 64;
constexpr static int64_t AMX_TILE_ROW_NUM = 16;
constexpr static int64_t AMX_TILE_BYTES = AMX_TILE_ROW_BYTES * AMX_TILE_ROW_NUM;

template <typename T>
inline constexpr bool kIsSupported = std::is_same_v<T, c10::BFloat16>
#ifdef CPU_CAPABILITY_AMXFP8
                                     || std::is_same_v<T, c10::Float8_e4m3fn> ||
                                     std::is_same_v<T, c10::Float8_e5m2>
#endif
    ;

typedef struct __tile_config {
  uint8_t palette_id = 1;
  uint8_t start_row = 0;
  uint8_t reserved_0[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
} __tilecfg;

inline bool amx_fp8_ready() {
#ifdef CPU_CAPABILITY_AMXFP8
  static const bool ready = __builtin_cpu_supports("amx-tile") &&
                            cpu_has_amx_fp8() && at::cpu::init_amx();
  return ready;
#else
  return false;
#endif
}

#if defined(__AMX_TILE__) || defined(CPU_CAPABILITY_AMXBF16) || \
    defined(CPU_CAPABILITY_AMXFP8)
template <typename scalar_t, int dst, int src1, int src2>
FORCE_INLINE void tile_dp() {
  if constexpr (std::is_same_v<scalar_t, c10::BFloat16>) {
    _tile_dpbf16ps(dst, src1, src2);
  #ifdef CPU_CAPABILITY_AMXFP8
  } else if constexpr (std::is_same_v<scalar_t, c10::Float8_e4m3fn>) {
    _tile_dphf8ps(dst, src1, src2);
  } else if constexpr (std::is_same_v<scalar_t, c10::Float8_e5m2>) {
    _tile_dpbf8ps(dst, src1, src2);
  #endif
  } else {
    TORCH_CHECK(false, "Unsupported data type for AMX tile_dp");
  }
}

template <int tile, bool Stream>
FORCE_INLINE void tile_load_b(const uint8_t* ptr) {
  if constexpr (Stream) {
    _tile_stream_loadd(tile, const_cast<uint8_t*>(ptr), AMX_TILE_ROW_BYTES);
  } else {
    _tile_loadd(tile, const_cast<uint8_t*>(ptr), AMX_TILE_ROW_BYTES);
  }
}

// 2-2-4 pattern, for 16 < m <= 32
// TILE 0, 1: load A matrix, row num should be 16, m - 16
// TILE 2, 3: load B matrix, row num should be 16
// TILE 4, 5, 6, 7: store results C matrix, row num should be 16, 16, m - 16, m
// - 16
template <typename scalar_t>
class TileGemm224 {
 public:
  template <bool StreamB = true>
  FORCE_INLINE static void gemm(int64_t k_tiles,
                                const uint8_t* __restrict__ a_ptr,
                                int64_t a_k_step, int64_t a_row_stride,
                                const uint8_t* __restrict__ b_ptr,
                                int64_t b_n_group_stride,
                                float* __restrict__ c_ptr, int64_t ldc,
                                bool accum_c) {
    const uint8_t* __restrict__ a_tile_0 = a_ptr;
    const uint8_t* __restrict__ a_tile_1 =
        a_ptr + a_row_stride * AMX_TILE_ROW_NUM;

    // B is always packed as 16 output channels block
    const uint8_t* __restrict__ b_tile_2 = b_ptr;
    const uint8_t* __restrict__ b_tile_3 = b_ptr + b_n_group_stride;

    float* __restrict__ c_tile_4 = c_ptr;
    float* __restrict__ c_tile_5 =
        c_tile_4 + AMX_TILE_ROW_BYTES / sizeof(float);
    float* __restrict__ c_tile_6 = c_ptr + AMX_TILE_ROW_NUM * ldc;
    float* __restrict__ c_tile_7 =
        c_tile_6 + AMX_TILE_ROW_BYTES / sizeof(float);
    const int64_t c_tile_stride = ldc * sizeof(float);

    if (accum_c) {
      _tile_loadd(4, c_tile_4, c_tile_stride);
      _tile_loadd(5, c_tile_5, c_tile_stride);
      _tile_loadd(6, c_tile_6, c_tile_stride);
      _tile_loadd(7, c_tile_7, c_tile_stride);
    } else {
      _tile_zero(4);
      _tile_zero(5);
      _tile_zero(6);
      _tile_zero(7);
    }

    for (int64_t k = 0; k < k_tiles; ++k) {
      _tile_loadd(0, const_cast<uint8_t*>(a_tile_0), a_row_stride);
      tile_load_b<2, StreamB>(b_tile_2);
      tile_dp<scalar_t, 4, 0, 2>();
      tile_load_b<3, StreamB>(b_tile_3);
      tile_dp<scalar_t, 5, 0, 3>();
      _tile_loadd(1, const_cast<uint8_t*>(a_tile_1), a_row_stride);
      tile_dp<scalar_t, 6, 1, 2>();
      tile_dp<scalar_t, 7, 1, 3>();

      // update ptrs
      a_tile_0 += a_k_step;
      a_tile_1 += a_k_step;
      b_tile_2 += AMX_TILE_BYTES;
      b_tile_3 += AMX_TILE_BYTES;
    }

    _tile_stored(4, c_tile_4, c_tile_stride);
    _tile_stored(5, c_tile_5, c_tile_stride);
    _tile_stored(6, c_tile_6, c_tile_stride);
    _tile_stored(7, c_tile_7, c_tile_stride);
  }

  FORCE_INLINE static void init_tile_config(int32_t m, __tilecfg& config) {
    const int32_t m_0 = AMX_TILE_ROW_NUM;
    const int32_t m_1 = m - AMX_TILE_ROW_NUM;
    config.rows[0] = m_0;
    config.rows[1] = m_1;
    config.rows[2] = AMX_TILE_ROW_NUM;
    config.rows[3] = AMX_TILE_ROW_NUM;
    config.rows[4] = m_0;
    config.rows[5] = m_0;
    config.rows[6] = m_1;
    config.rows[7] = m_1;
    _tile_loadconfig(&config);
  }
};

// 1-2-2 pattern, for 0 < m <= 16
// TILE 0, (1): load A matrix, use extra 1 tile for prefetch, row num should be
// m, m
// TILE 2, 3, (4, 5): load B matrix, use extra 2 tiles for prefetch, row
// num should be 16
// TILE 6, 7, (6, 7): store results C matrix, row num should be
// m
template <typename scalar_t>
class TileGemm122 {
 public:
  template <bool StreamB = true>
  FORCE_INLINE static void gemm(int64_t k_tiles,
                                const uint8_t* __restrict__ a_ptr,
                                int64_t a_k_step, int64_t a_row_stride,
                                const uint8_t* __restrict__ b_ptr,
                                int64_t b_n_group_stride,
                                float* __restrict__ c_ptr, int64_t ldc,
                                bool accum_c) {
    const uint8_t* __restrict__ a_tile_0 = a_ptr;
    const uint8_t* __restrict__ a_tile_1 = a_ptr + a_k_step;

    const uint8_t* __restrict__ b_tile_2 = b_ptr;
    const uint8_t* __restrict__ b_tile_3 = b_ptr + b_n_group_stride;
    const uint8_t* __restrict__ b_tile_4 = b_tile_2 + AMX_TILE_BYTES;
    const uint8_t* __restrict__ b_tile_5 = b_tile_3 + AMX_TILE_BYTES;

    float* __restrict__ c_tile_6 = c_ptr;
    float* __restrict__ c_tile_7 = c_ptr + AMX_TILE_ROW_BYTES / sizeof(float);
    int64_t c_stride = ldc * sizeof(float);

    const int64_t k_group_times = k_tiles / 2;
    const bool has_tail = (k_tiles % 2 == 1);

    if (accum_c) {
      _tile_loadd(6, c_tile_6, c_stride);
      _tile_loadd(7, c_tile_7, c_stride);
    } else {
      _tile_zero(6);
      _tile_zero(7);
    }

    for (int64_t k = 0; k < k_group_times; ++k) {
      _tile_loadd(0, const_cast<uint8_t*>(a_tile_0), a_row_stride);
      tile_load_b<2, StreamB>(b_tile_2);
      tile_dp<scalar_t, 6, 0, 2>();
      tile_load_b<3, StreamB>(b_tile_3);
      tile_dp<scalar_t, 7, 0, 3>();
      _tile_loadd(1, const_cast<uint8_t*>(a_tile_1), a_row_stride);
      tile_load_b<4, StreamB>(b_tile_4);
      tile_dp<scalar_t, 6, 1, 4>();
      tile_load_b<5, StreamB>(b_tile_5);
      tile_dp<scalar_t, 7, 1, 5>();

      // update ptrs
      a_tile_0 += 2 * a_k_step;
      a_tile_1 += 2 * a_k_step;
      b_tile_2 += 2 * AMX_TILE_BYTES;
      b_tile_3 += 2 * AMX_TILE_BYTES;
      b_tile_4 += 2 * AMX_TILE_BYTES;
      b_tile_5 += 2 * AMX_TILE_BYTES;
    }

    if (has_tail) {
      _tile_loadd(0, const_cast<uint8_t*>(a_tile_0), a_row_stride);
      tile_load_b<2, StreamB>(b_tile_2);
      tile_dp<scalar_t, 6, 0, 2>();
      tile_load_b<3, StreamB>(b_tile_3);
      tile_dp<scalar_t, 7, 0, 3>();
    }

    _tile_stored(6, c_tile_6, c_stride);
    _tile_stored(7, c_tile_7, c_stride);
  }

  FORCE_INLINE static void init_tile_config(int32_t m, __tilecfg& config) {
    config.rows[0] = m;
    config.rows[1] = m;
    config.rows[2] = AMX_TILE_ROW_NUM;
    config.rows[3] = AMX_TILE_ROW_NUM;
    config.rows[4] = AMX_TILE_ROW_NUM;
    config.rows[5] = AMX_TILE_ROW_NUM;
    config.rows[6] = m;
    config.rows[7] = m;
    _tile_loadconfig(&config);
  }
};
#endif  // __AMX_TILE__ || CPU_CAPABILITY_AMXBF16 || CPU_CAPABILITY_AMXFP8
}  // namespace amx

// Gemm kernel uses AMX, requires B matrix to be packed
template <typename scalar_t>
class MicroGemm<cpu_utils::ISA::AMX, scalar_t> {
 public:
  static constexpr int32_t MaxMSize = 32;
  static constexpr int32_t NSize = 32;
  static constexpr int32_t WeightOCGroupSize = 16;
  static constexpr bool PackA = false;

 public:
  MicroGemm() : curr_m_(-1) {
    vec_op::unroll_loop<int, 8>([&](int i) { amx_tile_config_.colsb[i] = 64; });
  }

  ~MicroGemm() {
#if defined(__AMX_TILE__) || defined(CPU_CAPABILITY_AMXBF16) || \
    defined(CPU_CAPABILITY_AMXFP8)
    if (curr_m_ != -1) {
      _tile_release();
    }
#endif
  }

  MicroGemm(const MicroGemm&) = delete;
  MicroGemm& operator=(const MicroGemm&) = delete;

#if defined(__AMX_TILE__) || defined(CPU_CAPABILITY_AMXBF16) || \
    defined(CPU_CAPABILITY_AMXFP8)
  void gemm(DEFINE_CPU_MICRO_GEMM_PARAMS) {
    gemm_tiled<true>(
        m, 1,
        (static_cast<int64_t>(k) * sizeof(scalar_t)) / amx::AMX_TILE_ROW_BYTES,
        reinterpret_cast<const uint8_t*>(a_ptr), amx::AMX_TILE_ROW_BYTES,
        lda * static_cast<int64_t>(sizeof(scalar_t)),
        reinterpret_cast<const uint8_t*>(b_ptr),
        b_n_group_stride * static_cast<int64_t>(sizeof(scalar_t)), c_ptr, ldc,
        accum_c);
  }

  // Variable-N (n_tile_pairs * 32) byte-strided tiled GEMM for attention /
  // indexer kernels with L1-resident B tiles and arbitrary A K-step.
  template <bool StreamB = false>
  FORCE_INLINE void gemm_tiled(
      int32_t m_rows, int32_t n_tile_pairs, int64_t k_tiles,
      const uint8_t* __restrict__ a_ptr, int64_t a_k_step, int64_t a_row_stride,
      const uint8_t* __restrict__ b_ptr, int64_t b_n_group_stride,
      float* __restrict__ c_ptr, int64_t ldc, bool accum_c = false) {
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
        m_rows > 0 && m_rows <= MaxMSize,
        "AMX MicroGemm m_rows out of range: ", m_rows);
    TORCH_CHECK(n_tile_pairs > 0 && ldc >= n_tile_pairs * NSize,
                "AMX MicroGemm gemm_tiled requires n_tile_pairs > 0 and "
                "ldc >= n_tile_pairs * 32");
    if constexpr (!amx::kIsSupported<scalar_t>) {
      TORCH_CHECK(false, "Unsupported data type for AMX MicroGemm");
    } else if (m_rows > amx::AMX_TILE_ROW_NUM) {
      run_tiled<amx::TileGemm224<scalar_t>, StreamB>(
          m_rows, n_tile_pairs, k_tiles, a_ptr, a_k_step, a_row_stride, b_ptr,
          b_n_group_stride, c_ptr, ldc, accum_c);
    } else {
      run_tiled<amx::TileGemm122<scalar_t>, StreamB>(
          m_rows, n_tile_pairs, k_tiles, a_ptr, a_k_step, a_row_stride, b_ptr,
          b_n_group_stride, c_ptr, ldc, accum_c);
    }
  }

  // Load A once into tile 0 (requires active TileGemm122 config:
  // 1 <= curr_m_ <= 16), then reuse across multiple N-pairs via
  // accum_b_pair().
  FORCE_INLINE void load_a_tile(const uint8_t* __restrict__ a_ptr,
                                int64_t a_row_stride) {
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(curr_m_ > 0 &&
                                     curr_m_ <= amx::AMX_TILE_ROW_NUM);
    _tile_loadd(0, const_cast<uint8_t*>(a_ptr), a_row_stride);
  }

  FORCE_INLINE void accum_b_pair(const uint8_t* __restrict__ b0,
                                 const uint8_t* __restrict__ b1,
                                 float* __restrict__ c0, float* __restrict__ c1,
                                 int64_t ldc) {
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(curr_m_ > 0 &&
                                     curr_m_ <= amx::AMX_TILE_ROW_NUM);
    const int64_t c_stride = ldc * sizeof(float);
    _tile_loadd(6, c0, c_stride);
    _tile_loadd(2, const_cast<uint8_t*>(b0), amx::AMX_TILE_ROW_BYTES);
    amx::tile_dp<scalar_t, 6, 0, 2>();
    _tile_stored(6, c0, c_stride);

    _tile_loadd(7, c1, c_stride);
    _tile_loadd(3, const_cast<uint8_t*>(b1), amx::AMX_TILE_ROW_BYTES);
    amx::tile_dp<scalar_t, 7, 0, 3>();
    _tile_stored(7, c1, c_stride);
  }
#endif

  static void pack_weight(const scalar_t* __restrict__ weight,
                          scalar_t* __restrict__ packed_weight,
                          const int32_t output_size, const int32_t input_size) {
    constexpr int32_t elem_num_per_group = 4 / sizeof(scalar_t);
    TORCH_CHECK_EQ(output_size % 16, 0);
    TORCH_CHECK_EQ(input_size % (16 * elem_num_per_group), 0);

    const int32_t output_group_num = output_size / 16;
    const int32_t input_32b_num = input_size / elem_num_per_group;
    for (int32_t output_group_idx = 0; output_group_idx < output_group_num;
         ++output_group_idx) {
      const int32_t* __restrict__ weight_32b =
          reinterpret_cast<const int32_t*>(weight);
      int32_t* __restrict__ packed_weight_32b =
          reinterpret_cast<int32_t*>(packed_weight);
      for (int32_t output_idx = 0; output_idx < 16; ++output_idx) {
        for (int32_t weight_offset = 0, packed_offset = 0;
             weight_offset < input_32b_num;
             ++weight_offset, packed_offset += 16) {
          packed_weight_32b[packed_offset] = weight_32b[weight_offset];
        }

        // update
        weight_32b += input_32b_num;
        packed_weight_32b += 1;
      }

      // update
      weight += 16 * input_size;
      packed_weight += 16 * input_size;
    }
  }

 private:
#if defined(__AMX_TILE__) || defined(CPU_CAPABILITY_AMXBF16) || \
    defined(CPU_CAPABILITY_AMXFP8)
  template <typename TileKernel, bool StreamB>
  FORCE_INLINE void run_tiled(
      int32_t m_rows, int32_t n_tile_pairs, int64_t k_tiles,
      const uint8_t* __restrict__ a_ptr, int64_t a_k_step, int64_t a_row_stride,
      const uint8_t* __restrict__ b_ptr, int64_t b_n_group_stride,
      float* __restrict__ c_ptr, int64_t ldc, bool accum_c) {
    if (m_rows != curr_m_) {
      curr_m_ = m_rows;
      TileKernel::init_tile_config(m_rows, amx_tile_config_);
    }
    for (int32_t p = 0; p < n_tile_pairs; ++p) {
      TileKernel::template gemm<StreamB>(k_tiles, a_ptr, a_k_step, a_row_stride,
                                         b_ptr + 2 * p * b_n_group_stride,
                                         b_n_group_stride, c_ptr + p * NSize,
                                         ldc, accum_c);
    }
  }
#endif

  alignas(64) amx::__tilecfg amx_tile_config_;
  int32_t curr_m_;
};

}  // namespace cpu_micro_gemm

#endif
