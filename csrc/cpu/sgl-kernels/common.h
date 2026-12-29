// Adapted from
// https://github.com/sgl-project/sglang/tree/main/sgl-kernel/csrc/cpu
//
// Synced from
// https://github.com/sgl-project/sglang/tree/c4870d98cfefa80f5cbf83de2ff6a6745032f86c/python/sglang/kernels/aot/csrc/cpu
// Sync date: 2026-10-16
//
// Partial sync: only moe.cpp, moe.h, moe_fp8.cpp, vec.h and gemm.h were merged
// (3-way, on top of the prior sync at
// 7c248dde7fe1f3b5100966f8143f97a9932c22a4). decode.cpp, extend.cpp,
// gemm_fp8.cpp, topk.cpp and vec_pack.h still match the prior sync: upstream
// changed them for fp8 packed KV-cache attention (new signatures that need
// op-schema plumbing) and a topk.cpp rewrite that conflicts with the local
// DeepSeek-V4 biased-topk. Reconcile them together in a full sync.

// clang-format off

#pragma once

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

// Adapted from sglang: dispatch utilities for FP8 W8A8 kernels
#define AT_DISPATCH_OUT_TYPES(TYPE, NAME, ...)                                          \
  AT_DISPATCH_SWITCH(                                                                   \
      TYPE,                                                                             \
      NAME,                                                                             \
      AT_PRIVATE_CASE_TYPE_USING_HINT(at::ScalarType::Float, out_t, __VA_ARGS__)        \
          AT_PRIVATE_CASE_TYPE_USING_HINT(at::ScalarType::BFloat16, out_t, __VA_ARGS__) \
              AT_PRIVATE_CASE_TYPE_USING_HINT(at::ScalarType::Half, out_t, __VA_ARGS__))

#define AT_DISPATCH_CASE_ENUM_NO_RETURN(VALUE, TYPE, HINT, ...) \
  case VALUE: {                                                 \
    constexpr TYPE HINT = VALUE;                                \
    __VA_ARGS__;                                                \
    break;                                                      \
  }

#define AT_DISPATCH_BOOL_NO_RETURN(VALUE, NAME, HINT, ...)            \
  [&]() {                                                             \
    switch (VALUE) {                                                  \
      AT_DISPATCH_CASE_ENUM_NO_RETURN(true, bool, HINT, __VA_ARGS__)  \
      AT_DISPATCH_CASE_ENUM_NO_RETURN(false, bool, HINT, __VA_ARGS__) \
    }                                                                 \
  }()

#define AT_DISPATCH_QUANT_MODE_NO_RETURN(MODE, NAME, HINT, ...)           \
  [&]() {                                                                 \
    switch (MODE) {                                                       \
      AT_DISPATCH_CASE_ENUM_NO_RETURN(PER_TENSOR, int, HINT, __VA_ARGS__) \
      AT_DISPATCH_CASE_ENUM_NO_RETURN(PER_ROW, int, HINT, __VA_ARGS__)    \
      AT_DISPATCH_CASE_ENUM_NO_RETURN(PER_GROUP, int, HINT, __VA_ARGS__)  \
    }                                                                     \
  }()

namespace {

// dispatch bool
#define AT_DISPATCH_BOOL(BOOL_V, BOOL_NAME, ...) \
  [&] {                                          \
    if (BOOL_V) {                                \
      constexpr bool BOOL_NAME = true;           \
      return __VA_ARGS__();                      \
    } else {                                     \
      constexpr bool BOOL_NAME = false;          \
      return __VA_ARGS__();                      \
    }                                            \
  }()

#define AT_DISPATCH_BOOL2(BOOL_V1, BOOL_NAME1, BOOL_V2, BOOL_NAME2, ...) \
  [&] {                                                                  \
    if (BOOL_V1) {                                                       \
      constexpr bool BOOL_NAME1 = true;                                  \
      if (BOOL_V2) {                                                     \
        constexpr bool BOOL_NAME2 = true;                                \
        return __VA_ARGS__();                                            \
      } else {                                                           \
        constexpr bool BOOL_NAME2 = false;                               \
        return __VA_ARGS__();                                            \
      }                                                                  \
    } else {                                                             \
      constexpr bool BOOL_NAME1 = false;                                 \
      if (BOOL_V2) {                                                     \
        constexpr bool BOOL_NAME2 = true;                                \
        return __VA_ARGS__();                                            \
      } else {                                                           \
        constexpr bool BOOL_NAME2 = false;                               \
        return __VA_ARGS__();                                            \
      }                                                                  \
    }                                                                    \
  }()

// Half + BFloat16, plus one extra scalar type
#define AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES_AND(SCALARTYPE, ...) \
  AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES(__VA_ARGS__)               \
  AT_DISPATCH_CASE(SCALARTYPE, __VA_ARGS__)

#define AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(SCALARTYPE, TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME, AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES_AND(SCALARTYPE, __VA_ARGS__))

// dispatch: bfloat16, float16, int8_t, fp8_e4m3, uint8_t(mxfp4/int4)
#define CPU_DISPATCH_PACKED_TYPES(TYPE, ...)                     \
  [&] {                                                          \
    switch (TYPE) {                                              \
      case at::ScalarType::BFloat16: {                           \
        using packed_t = at::BFloat16;                           \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Half: {                               \
        using packed_t = at::Half;                               \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Char: {                               \
        using packed_t = int8_t;                                 \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Float8_e4m3fn: {                      \
        using packed_t = at::Float8_e4m3fn;                      \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Byte: {                               \
        using packed_t = uint8_t;                                \
        return __VA_ARGS__();                                    \
      }                                                          \
      default:                                                   \
        TORCH_CHECK(false, "Unsupported floating data type.\n"); \
    }                                                            \
  }()

// Helper MICRO for CPU_DISPATCH_FLOATING_TYPES_EXT:
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: defined as PARAM_T input
#define CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, PARAM_T, ...)   \
  switch (TYPE1) {                                           \
    case at::ScalarType::BFloat16: {                         \
      using scalar_t = at::BFloat16;                         \
      using param_t = PARAM_T;                               \
      return __VA_ARGS__();                                  \
    }                                                        \
    case at::ScalarType::Half: {                             \
      using scalar_t = at::Half;                             \
      using param_t = PARAM_T;                               \
      return __VA_ARGS__();                                  \
    }                                                        \
    case at::ScalarType::Float: {                            \
      using scalar_t = float;                                \
      using param_t = PARAM_T;                               \
      return __VA_ARGS__();                                  \
    }                                                        \
    default:                                                 \
      TORCH_CHECK(false, "Unsupported floating data type."); \
  }

// Helper MICRO for CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT:
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: defined as PARAM_T input
#define CPU_DISPATCH_TYPE1_WITH_PARAM_REDUCED(TYPE1, PARAM_T, ...) \
  switch (TYPE1) {                                                 \
    case at::ScalarType::BFloat16: {                               \
      using scalar_t = at::BFloat16;                               \
      using param_t = PARAM_T;                                     \
      return __VA_ARGS__();                                        \
    }                                                              \
    case at::ScalarType::Half: {                                   \
      using scalar_t = at::Half;                                   \
      using param_t = PARAM_T;                                     \
      return __VA_ARGS__();                                        \
    }                                                              \
    default:                                                       \
      TORCH_CHECK(false, "Unsupported floating data type.");       \
  }

// Helper MICRO for CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT:
//   TYPE1: the dtype both for scalar_t and param_t
#define CPU_DISPATCH_TYPE1_WITH_SAME_PARAM_REDUCED(TYPE1, ...)       \
  switch (TYPE1) {                                                   \
    case at::ScalarType::BFloat16: {                                 \
      using scalar_t = at::BFloat16;                                 \
      using param_t = at::BFloat16;                                  \
      return __VA_ARGS__();                                          \
    }                                                                \
    case at::ScalarType::Half: {                                     \
      using scalar_t = at::Half;                                     \
      using param_t = at::Half;                                      \
      return __VA_ARGS__();                                          \
    }                                                                \
    default:                                                         \
      TORCH_CHECK(false, "Unsupported reduced floating data type."); \
  }

// dispatch with mixed dtypes (TYPE1, TYPE2):
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: the secondary dtype (bias, etc.).
#define CPU_DISPATCH_FLOATING_TYPES_EXT(TYPE1, TYPE2, ...)            \
  [&] {                                                               \
    if (TYPE2 == at::kFloat) {                                        \
      CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, float, __VA_ARGS__)        \
    } else if (TYPE2 == at::ScalarType::BFloat16) {                   \
      CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, at::BFloat16, __VA_ARGS__) \
    } else if (TYPE2 == at::ScalarType::Half) {                       \
      CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, at::Half, __VA_ARGS__)     \
    } else {                                                          \
      TORCH_CHECK(false, "Unsupported floating data type.");          \
    }                                                                 \
  }()

// dispatch with mixed dtypes (reduced one, no float for TYPE1) (TYPE1, TYPE2):
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: the secondary dtype (bias, etc.).
#define CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(TYPE1, TYPE2, ...)     \
  [&] {                                                                \
    if (TYPE2 == at::kFloat) {                                         \
      CPU_DISPATCH_TYPE1_WITH_PARAM_REDUCED(TYPE1, float, __VA_ARGS__) \
    } else {                                                           \
      TORCH_CHECK(TYPE1 == TYPE2);                                     \
      CPU_DISPATCH_TYPE1_WITH_SAME_PARAM_REDUCED(TYPE1, __VA_ARGS__)   \
    }                                                                  \
  }()

#define UNUSED(x) (void)(x)

#define CHECK_CPU(x) TORCH_CHECK(x.device().type() == at::kCPU, #x " must be a CPU tensor")

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_LAST_DIM_CONTIGUOUS(x) \
  TORCH_CHECK(x.strides()[x.strides().size() - 1] == 1, #x "must be contiguous at last dimension")

#define CHECK_INPUT(x) \
  CHECK_CPU(x);        \
  CHECK_CONTIGUOUS(x)
#define CHECK_LAST_DIM_CONTIGUOUS_INPUT(x) \
  CHECK_CPU(x);                            \
  CHECK_LAST_DIM_CONTIGUOUS(x)

#define CHECK_DIM(d, x) TORCH_CHECK(x.dim() == d, #x " must be a " #d "D tensor")

#define CHECK_EQ(a, b) TORCH_CHECK((a) == (b), "CHECK_EQ(" #a ", " #b ") failed. ", a, " vs ", b)
#define CHECK_GT(a, b) TORCH_CHECK((a) > (b), "CHECK_GT(" #a ", " #b ") failed. ", a, " vs ", b)
#define CHECK_GE(a, b) TORCH_CHECK((a) >= (b), "CHECK_GE(" #a ", " #b ") failed. ", a, " vs ", b)

template <bool is_only_lastdim_contiguous>
static inline void CHECK_INPUT_SHAPE_DTYPE(const at::Tensor& tensor, const at::IntArrayRef sizes, at::ScalarType st) {
  TORCH_CHECK(tensor.sizes() == sizes, "Input tensor shape mismatch: expected ", sizes, ", got ", tensor.sizes());
  TORCH_CHECK(tensor.scalar_type() == st, "Input tensor dtype mismatch");
  if constexpr (is_only_lastdim_contiguous) {
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(tensor);
  } else {
    CHECK_INPUT(tensor);
  }
}

// [NB] Parallel Routines
//
//  * at::parallel_for - applies for most of generic use cases, this will be compiled
//                       against openmp in default torch release.
//
//  * parallel_for     - same function as above, can choose payload partition scheme in
//                       balance211.
//
//  * parallel_2d      - parallel for 2 dimensions, used in GEMM, etc.
//                       this one will do payload balance across 2 dimensions.
//

// grain size for each thread
constexpr int GRAIN_SIZE = 1024;

template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
inline T div_up(T x, T y) {
  return (x + y - 1) / y;
}

// you can only use at::get_thread_num() with at::parallel_for()
// as it is lazy initialized, otherwise it will always return 0.
inline int get_thread_num() {
#if defined(_OPENMP)
  return omp_get_thread_num();
#else
  return 0;
#endif
}

// balance payload across each thread
template <typename T>
inline void balance211(T n, T nth, T ith, T& n_start, T& n_end) {
  // pytorch aten partition pattern
  T n_my = div_up(n, nth);
  n_start = ith * n_my;
  n_end = std::min(n_start + n_my, n);
}

template <typename func_t>
inline void parallel_for(int n, const func_t& f) {
#if defined(_OPENMP)
#pragma omp parallel
  {
    int nth = omp_get_num_threads();
    int ith = omp_get_thread_num();
    int tbegin, tend;
    balance211(n, nth, ith, tbegin, tend);
    f(tbegin, tend);
  }
#else
  f(0, n);
#endif
}

// Adaptive 2D/1D partition over [0, m) x [0, n) using the active OpenMP team
// (never resizes the team via num_threads()). Minimizes per-thread tile work
// (mb_t * nb_t + m_scale * mb_t + n_scale * nb_t, breaking ties by aspect
// ratio), and falls back to a flat 1D split (<= 3 contiguous rectangles per
// thread) when 2D rounding inflates max per-thread tiles by >10% and
// n_scale <= m_scale. The 3-arg overload defaults to (1, 1) (area + perimeter)
// to avoid extreme needle grids while preserving the 1D fallback.
template <typename func_t>
inline void parallel_2d(int m, int n, int m_scale, int n_scale, const func_t& f) {
  if (m <= 0 || n <= 0) {
    return;
  }
#if defined(_OPENMP)
  auto split = [](auto len, auto parts, auto idx, auto& begin, auto& end) {
    auto q = len / parts;
    auto r = len % parts;
    begin = idx * q + std::min(idx, r);
    end = begin + q + (idx < r ? 1 : 0);
  };

#pragma omp parallel
  {
    const int ith = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    const int64_t total = static_cast<int64_t>(m) * n;
    const int64_t max_1d = div_up(total, static_cast<int64_t>(nth));

    bool use_flat_1d = (m == 1 || n == 1 || total <= nth);
    int nth_m = 1;
    int nth_n = std::min(n, nth);

    if (!use_flat_1d) {
      const int64_t nb_init = div_up(n, nth_n);
      int64_t best_max = static_cast<int64_t>(m) * nb_init;
      int64_t best_cost = best_max + static_cast<int64_t>(m_scale) * m +
                          static_cast<int64_t>(n_scale) * nb_init;
      float best_aspect = 1e30f;
      const int max_tm = std::min(m, nth);
      const int m_w = std::max(1, m_scale);
      const int n_w = std::max(1, n_scale);
      for (int tm = 1; tm <= max_tm; ++tm) {
        int tn = std::min(n, nth / tm);
        if (tn <= 0) {
          continue;
        }
        int64_t mb_t = div_up(m, tm);
        int64_t nb_t = div_up(n, tn);
        int64_t mx = mb_t * nb_t;
        int64_t cost = mx + static_cast<int64_t>(m_scale) * mb_t +
                       static_cast<int64_t>(n_scale) * nb_t;
        float tile_m = static_cast<float>(m * m_w) / tm;
        float tile_n = static_cast<float>(n * n_w) / tn;
        float aspect = tile_m > tile_n ? (tile_m / tile_n) : (tile_n / tile_m);
        if (cost < best_cost || (cost == best_cost && aspect < best_aspect)) {
          best_cost = cost;
          best_max = mx;
          nth_m = tm;
          nth_n = tn;
          best_aspect = aspect;
        }
      }
      if (n_scale <= m_scale && best_max * 10 > max_1d * 11) {
        use_flat_1d = true;
      }
    }

    struct Rect {
      int m0, m1, n0, n1;
    };
    Rect rects[3];
    int nrects = 0;

    if (use_flat_1d) {
      int64_t begin = 0, end = 0;
      split(total, static_cast<int64_t>(nth), static_cast<int64_t>(ith), begin, end);
      if (begin < end) {
        int mb_first = static_cast<int>(begin / n);
        int nb_first = static_cast<int>(begin % n);
        int mb_last = static_cast<int>((end - 1) / n);
        int nb_last = static_cast<int>((end - 1) % n) + 1;
        if (mb_first == mb_last) {
          rects[nrects++] = {mb_first, mb_first + 1, nb_first, nb_last};
        } else {
          if (nb_first > 0) {
            rects[nrects++] = {mb_first, mb_first + 1, nb_first, n};
            ++mb_first;
          }
          if (nb_last == n) {
            rects[nrects++] = {mb_first, mb_last + 1, 0, n};
          } else {
            if (mb_first < mb_last) {
              rects[nrects++] = {mb_first, mb_last, 0, n};
            }
            rects[nrects++] = {mb_last, mb_last + 1, 0, nb_last};
          }
        }
      }
    } else if (ith < nth_m * nth_n) {
      int ith_m = ith / nth_n;
      int ith_n = ith % nth_n;
      int begin_m, end_m, begin_n, end_n;
      split(m, nth_m, ith_m, begin_m, end_m);
      split(n, nth_n, ith_n, begin_n, end_n);
      rects[nrects++] = {begin_m, end_m, begin_n, end_n};
    }

    for (int r = 0; r < nrects; ++r) {
      f(rects[r].m0, rects[r].m1, rects[r].n0, rects[r].n1);
    }
  }
#else
  f(0, m, 0, n);
#endif
}

template <typename func_t>
inline void parallel_2d(int m, int n, const func_t& f) {
  parallel_2d(m, n, 1, 1, f);
}

// Like parallel_2d but with explicit nth_m x nth_n decomposition.
// Caller is responsible for choosing nth_m and nth_n.
//
// Cherry-picked from a newer sglang commit than this file's last full sync
// (needed by mhc.cpp's phase-1 tiling); not part of a full common.h resync.
template <typename func_t>
inline void parallel_2d_tiled(int m, int n, int nth_m, int nth_n, const func_t& f) {
  const int nth = nth_m * nth_n;
#if defined(_OPENMP)
#pragma omp parallel num_threads(nth)
  {
    int ith = omp_get_thread_num();
    int ith_m = ith / nth_n;
    int ith_n = ith % nth_n;

    int thread_block_m = div_up(m, nth_m);
    int thread_block_n = div_up(n, nth_n);

    int begin_m = std::min(ith_m * thread_block_m, m);
    int end_m = std::min(begin_m + thread_block_m, m);
    int begin_n = std::min(ith_n * thread_block_n, n);
    int end_n = std::min(begin_n + thread_block_n, n);

    f(begin_m, end_m, begin_n, end_n);
  }
#else
  f(0, m, 0, n);
#endif
}

// limit max cache blocks
// when we need to do pre-unpack for weights, e.g. fp8
#define MAX_CACHE_BLOCK_SIZE 4

template <typename T>
inline int get_cache_blocks(int chunk_size) {
  // L2 2MB and ratio of 50%
  const int L2_size = 2048 * 1024 >> 1;
  return std::max(1, int(L2_size / (chunk_size * sizeof(T))));
}

template <>
inline int get_cache_blocks<at::Float8_e4m3fn>(int chunk_size) {
  // fp8 uses bf16 as accumulate type
  int cache_block_size = get_cache_blocks<at::BFloat16>(chunk_size);
  return std::min(MAX_CACHE_BLOCK_SIZE, cache_block_size);
}

template <>
inline int get_cache_blocks<uint8_t>(int chunk_size) {
  // mxfp4 uses bf16 as accumulate type
  int cache_block_size = get_cache_blocks<at::BFloat16>(chunk_size);
  return std::min(MAX_CACHE_BLOCK_SIZE, cache_block_size);
}

// 2d sequential loop in range : [mb0, mb1), [nb0, nb1)
template <typename T, typename func_t>
inline void loop_2d(int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1, int64_t chunk_size, const func_t& f) {
  // get number of blocks for L2 in most inner loop
  int64_t cache_blocks_nb = get_cache_blocks<T>(chunk_size);

  // loop order: [NB / cache_blocks_nb, MB, cache_blocks_nb]
  // TODO: implement reverse order of [MB / cache_blocks_mb, NB, cache_blocks_mb]
  for (int64_t nbb = nb0; nbb < nb1; nbb += cache_blocks_nb) {
    for (int64_t mb = mb0; mb < mb1; ++mb) {
      for (int64_t nb = nbb; nb < std::min(nbb + cache_blocks_nb, nb1); ++nb) {
        f(mb, nb, nb - nbb);
      }
    }
  }
}

// data indexing for dimension collapse
template <typename T>
inline T data_index_init(T offset) {
  return offset;
}

template <typename T, typename... Args>
inline T data_index_init(T offset, T& x, const T& X, Args&&... args) {
  offset = data_index_init(offset, std::forward<Args>(args)...);
  x = offset % X;
  return offset / X;
}

inline bool data_index_step() {
  return true;
}

template <typename T, typename... Args>
inline bool data_index_step(T& x, const T& X, Args&&... args) {
  if (data_index_step(std::forward<Args>(args)...)) {
    x = ((x + 1) == X) ? 0 : (x + 1);
    return x == 0;
  }
  return false;
}

// forced unroll for perf critical path

#if __has_attribute(always_inline)
#define ALWAYS_INLINE __attribute__((__always_inline__)) inline
#else
#define ALWAYS_INLINE inline
#endif

template <int n>
struct Unroll {
  template <typename Func, typename... Args>
  ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
    Unroll<n - 1>{}(f, args...);
    f(std::integral_constant<int, n - 1>{}, args...);
  }
};

template <>
struct Unroll<1> {
  template <typename Func, typename... Args>
  ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
    f(std::integral_constant<int, 0>{}, args...);
  }
};

// conditional data ptr for optional tensor
template <typename T>
inline T* conditional_data_ptr(const std::optional<at::Tensor>& opt) {
  return opt.has_value() ? opt.value().data_ptr<T>() : nullptr;
}

// Adapted from sglang: M blocking utilities for FP8 W8A8 kernels
inline int64_t get_m_block(int64_t M) {
  if (M <= 48) {
    return M;
  } else if (M < 64) {
    return 32;
  } else if (M < 96) {
    return 64;
  } else {
    return 128;
  }
}

inline std::tuple<bool, int64_t, int64_t, int64_t> get_m_blocking(int64_t M) {
  bool parallel_on_M = M > 128;
  int64_t block_m = get_m_block(M);
  int64_t Mc = (M + block_m - 1) / block_m;
  int64_t Mc_parallel = parallel_on_M ? Mc : 1;
  return std::make_tuple(parallel_on_M, block_m, Mc, Mc_parallel);
}

#if defined(CPU_CAPABILITY_AVX512)
template <typename T>
void zero_buffer(T* data, int64_t size) {
  const int32_t vec_size = at::vec::Vectorized<T>::size();
  auto zero_vec = at::vec::Vectorized<T>(0);
  int64_t d = 0;
  for (; d < size - (size % vec_size); d += vec_size) {
    zero_vec.store(data + d);
  }
  if (d < size) {
    zero_vec.store(data + d, size - d);
  }
}
#else
template <typename T>
void zero_buffer(T* data, int64_t size) {
  memset(data, 0, sizeof(T) * size);
}
#endif

#if defined(__x86_64__)
// CPU_CAPABILITY_AVX10_2 is defined by cmake only when the compiler accepts
// -mavx10.2; without it the builtin below is not merely absent but a hard
// error, so the AVX512 paths have to stand in.
bool avx10_2_available() {
#ifdef CPU_CAPABILITY_AVX10_2
  // __builtin_cpu_supports returns the masked feature bit rather than 0/1.
  static const bool available = __builtin_cpu_supports("avx10.2");
  return available;
#else
  return false;
#endif
}
#endif

}  // anonymous namespace
