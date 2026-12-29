typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
#if defined(__CUDACC_RTC__) || defined(_MSC_VER)
typedef unsigned long long uint64_t;
#else
typedef unsigned long uint64_t;
#endif
static_assert(sizeof(uint64_t) == 8, "Cake requires an LP64 CUDA host ABI");
typedef signed int int32_t;
typedef short int int16_t;
struct __align__(64) CakeTensorMap64 {
  uint64_t opaque[16];
};
static_assert(sizeof(CakeTensorMap64) == 128, "64-aligned tensor-map ABI size");
static_assert(alignof(CakeTensorMap64) == 64,
              "64-aligned tensor-map ABI alignment");

#if defined(__CUDACC_RTC__)
typedef struct __align__(128) {
  uint64_t opaque[16];
} CUtensorMap;
#else
  #include <cuda.h>
#endif

static_assert(sizeof(CUtensorMap) == 128,
              "CUtensorMap CUDA ABI must be 128 bytes");
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ int make_warp_uniform(int x) {
  int result;
  asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
               : "=r"(result)
               : "r"(x));
  return result;
}

#include <math_constants.h>

__device__ __forceinline__ uint32_t elect_sync() {
  uint32_t pred = 0;
  asm volatile(
      "{\n\t"
      ".reg .pred %%px;\n\t"
      "elect.sync _|%%px, %1;\n\t"
      "@%%px mov.s32 %0, 1;\n\t"
      "}\n"
      : "+r"(pred)
      : "r"(0xFFFFFFFF));
  return pred;
}

__device__ __forceinline__ void mbarrier_init(int mbar_addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mbar_addr),
               "r"(count)
               : "memory");
}

// CTA-local pipelines have short, resident producer/consumer edges.  Omitting
// suspendTimeHint keeps a miss on the lightweight TRYWAIT retry path; the
// explicit loop still makes this helper blocking until acquire succeeds.
__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
      " P1, [%0], %1;\n\t"
      "@P1 bra.uni DONE;\n\t"
      "bra.uni LAB_WAIT;\n\t"
      "DONE:\n\t"
      "}\n" ::"r"(mbar_addr),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr,
                                                          uint32_t bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::
          "r"(mbar_addr),
      "r"(bytes)
      : "memory");
}

// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 fma_f32x2_rn_noftz(float2 a, float2 b,
                                                     float2 c) {
  float2 r;
  asm("fma.rn.f32x2 %0, %1, %2, %3;"
      : "=l"(*(unsigned long long*)&r)
      : "l"(*(const unsigned long long*)&a),
        "l"(*(const unsigned long long*)&b),
        "l"(*(const unsigned long long*)&c));
  return r;
}

__device__ __forceinline__ void cp_async_bulk_gmem2smem(unsigned smem_addr,
                                                        const void* gmem_ptr,
                                                        unsigned bytes,
                                                        int mbar_addr) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1], %2, [%3];" ::"r"(smem_addr),
      "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

extern "C" {

__global__ __launch_bounds__(64) void kernel_gdp_conv_l2norm_staged(
    __nv_bfloat16* __restrict__ xp, __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ cs, int* __restrict__ ci,
    uint8_t* __restrict__ his, int* __restrict__ qsl,
    __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ q, int T, int B, int steps, int L, int PF,
    int PFMIN, int NH, long long cs_stride_m3, long long cs_stride_m2,
    long long cs_stride_m1) {
  const int tid = threadIdx.x;
  const int warp = make_warp_uniform(tid / 32);
  const int lane = tid % 32;

  extern __shared__ __align__(1024) char smem_raw[];
  int smem;
#if __CUDA_ARCH__ == 1000
  asm volatile(
      "{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, "
      "smem_ptr; }"
      : "=r"(smem)
      : "l"(smem_raw));
  smem = make_warp_uniform(smem);
#else
  smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#endif

  const int mbar_base = smem;
#define stage_full_addr (mbar_base + 0)

  const int bid = blockIdx.x;
  const int num_bids = gridDim.x;

  const int cta_rank = 0;

  // Prologue
  uint8_t* stage_buf = reinterpret_cast<uint8_t*>(smem_raw + 1024);
  const int stage_buf_addr = smem + 1024;

  // Mbarrier init (2 barriers at smem_raw[0..16))

  if (warp == 0) {
    uint32_t leader = elect_sync();
    if (leader) {
      // stage_full: 2 barriers, init_count=1
      mbarrier_init(smem + 0, 1);
      mbarrier_init(smem + 8, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }

  __syncthreads();

  // === Task calls (declaration order) ===
  int tile = blockIdx.x;
  int lane_1 = tid & 31;
  int wid = tid >> 5;
  int sb = blockIdx.y;
  int t0 = sb * (2 * L);
  int t_end = ((t0 + 2 * L) < (T) ? (t0 + 2 * L) : (T));
  if (sb >= NH) {
    t0 = NH * L + sb * L;
    int _min_0 = ((t0 + L) < (T) ? (t0 + L) : (T));
    t_end = _min_0;
  }
  int n_rows = t_end - t0;
  int n_stages = (n_rows + 8 - 1) / 8;
  int col = tile * 2 + wid;
  int c0 = col * 256 + lane_1 * 8;
  long long tbase = (long long)(tile * 2 * 256);
  if (0 < n_stages) {
    int rows_k0_0 = ((n_rows) < (8) ? (n_rows) : (8));
    if (tid == 0) {
      mbarrier_arrive_expect_tx(stage_full_addr,
                                (unsigned int)(rows_k0_0 * 1024));
    }
    if (tid < rows_k0_0) {
      long long src0_0 = (long long)(t0 + tid) * 30880ll + tbase;
      int dst0_0 = (int)stage_buf_addr + tid * 1024;
      cp_async_bulk_gmem2smem(dst0_0,
                              reinterpret_cast<const uint8_t*>(xp + src0_0),
                              1024, stage_full_addr);
    }
  }
  if (1 < n_stages) {
    int rows_k0_1 = ((n_rows - 8) < (8) ? (n_rows - 8) : (8));
    if (tid == 0) {
      mbarrier_arrive_expect_tx(stage_full_addr + 8,
                                (unsigned int)(rows_k0_1 * 1024));
    }
    if (tid < rows_k0_1) {
      long long src0_1 = (long long)(t0 + 8 + tid) * 30880ll + tbase;
      int dst0_1 = (int)stage_buf_addr + (8 + tid) * 1024;
      cp_async_bulk_gmem2smem(dst0_1,
                              reinterpret_cast<const uint8_t*>(xp + src0_1),
                              1024, stage_full_addr + 8);
    }
  }
  if (PF > 0 && tid < L && t0 + PF * L >= PFMIN) {
    int tp = t0 + PF * L + tid;
    if (tp < T) {
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(
                       reinterpret_cast<const uint8_t*>(
                           xp + ((long long)tp * 30880ll + tbase))),
                   "r"((uint32_t)(1024))
                   : "memory");
    }
  }
  alignas(8) unsigned int hr[12];
  int ph_0 = ((t0 - 3) > (0) ? (t0 - 3) : (0));
  {
    uint4 _uv4_1 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(
            xp + ((long long)ph_0 * 30880ll + (long long)c0)) +
        0);
    hr[0 + 0] = _uv4_1.x;
    hr[0 + 1] = _uv4_1.y;
    hr[0 + 2] = _uv4_1.z;
    hr[0 + 3] = _uv4_1.w;
  }
  int ph_1 = ((t0 - 3 + 1) > (0) ? (t0 - 3 + 1) : (0));
  {
    uint4 _uv4_2 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(
            xp + ((long long)ph_1 * 30880ll + (long long)c0)) +
        0);
    hr[4 + 0] = _uv4_2.x;
    hr[4 + 1] = _uv4_2.y;
    hr[4 + 2] = _uv4_2.z;
    hr[4 + 3] = _uv4_2.w;
  }
  int ph_2 = ((t0 - 3 + 2) > (0) ? (t0 - 3 + 2) : (0));
  {
    uint4 _uv4_3 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(
            xp + ((long long)ph_2 * 30880ll + (long long)c0)) +
        0);
    hr[8 + 0] = _uv4_3.x;
    hr[8 + 1] = _uv4_3.y;
    hr[8 + 2] = _uv4_3.z;
    hr[8 + 3] = _uv4_3.w;
  }
  int qj = 0;
  int hj = 0;
  int cj = 0;
  if (B <= 31) {
    int _min_4 = ((lane_1) < (B) ? (lane_1) : (B));
    qj = qsl[_min_4];
    int _min_5 = ((lane_1) < (B - 1) ? (lane_1) : (B - 1));
    hj = (int)his[_min_5];
    int _min_6 = ((lane_1) < (B - 1) ? (lane_1) : (B - 1));
    cj = ci[_min_6];
  }
  alignas(8) float wf[32];
  alignas(8) unsigned int wr[16];
  {
    uint4 _uv4_7 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4)) + 0);
    wr[0 + 0] = _uv4_7.x;
    wr[0 + 1] = _uv4_7.y;
    wr[0 + 2] = _uv4_7.z;
    wr[0 + 3] = _uv4_7.w;
  }
  {
    uint4 _uv4_8 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4 + 8)) + 0);
    wr[4 + 0] = _uv4_8.x;
    wr[4 + 1] = _uv4_8.y;
    wr[4 + 2] = _uv4_8.z;
    wr[4 + 3] = _uv4_8.w;
  }
  {
    uint4 _uv4_9 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4 + 16)) +
        0);
    wr[8 + 0] = _uv4_9.x;
    wr[8 + 1] = _uv4_9.y;
    wr[8 + 2] = _uv4_9.z;
    wr[8 + 3] = _uv4_9.w;
  }
  {
    uint4 _uv4_10 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4 + 24)) +
        0);
    wr[12 + 0] = _uv4_10.x;
    wr[12 + 1] = _uv4_10.y;
    wr[12 + 2] = _uv4_10.z;
    wr[12 + 3] = _uv4_10.w;
  }
  float wraw_0 = __uint_as_float(wr[0] << 16);
  wf[0] = mul_f32_rn_noftz(wraw_0, 0.5f);
  float wraw_1 = __uint_as_float(wr[2] << 16);
  wf[1] = mul_f32_rn_noftz(wraw_1, 0.5f);
  float wraw_2 = __uint_as_float(wr[4] << 16);
  wf[2] = mul_f32_rn_noftz(wraw_2, 0.5f);
  float wraw_3 = __uint_as_float(wr[6] << 16);
  wf[3] = mul_f32_rn_noftz(wraw_3, 0.5f);
  float wraw_4 = __uint_as_float(wr[8] << 16);
  wf[4] = mul_f32_rn_noftz(wraw_4, 0.5f);
  float wraw_5 = __uint_as_float(wr[10] << 16);
  wf[5] = mul_f32_rn_noftz(wraw_5, 0.5f);
  float wraw_6 = __uint_as_float(wr[12] << 16);
  wf[6] = mul_f32_rn_noftz(wraw_6, 0.5f);
  float wraw_7 = __uint_as_float(wr[14] << 16);
  wf[7] = mul_f32_rn_noftz(wraw_7, 0.5f);
  float wraw_8 = __uint_as_float(wr[0] & 4294901760u);
  wf[8] = mul_f32_rn_noftz(wraw_8, 0.5f);
  float wraw_9 = __uint_as_float(wr[2] & 4294901760u);
  wf[9] = mul_f32_rn_noftz(wraw_9, 0.5f);
  float wraw_10 = __uint_as_float(wr[4] & 4294901760u);
  wf[10] = mul_f32_rn_noftz(wraw_10, 0.5f);
  float wraw_11 = __uint_as_float(wr[6] & 4294901760u);
  wf[11] = mul_f32_rn_noftz(wraw_11, 0.5f);
  float wraw_12 = __uint_as_float(wr[8] & 4294901760u);
  wf[12] = mul_f32_rn_noftz(wraw_12, 0.5f);
  float wraw_13 = __uint_as_float(wr[10] & 4294901760u);
  wf[13] = mul_f32_rn_noftz(wraw_13, 0.5f);
  float wraw_14 = __uint_as_float(wr[12] & 4294901760u);
  wf[14] = mul_f32_rn_noftz(wraw_14, 0.5f);
  float wraw_15 = __uint_as_float(wr[14] & 4294901760u);
  wf[15] = mul_f32_rn_noftz(wraw_15, 0.5f);
  float wraw_16 = __uint_as_float(wr[1] << 16);
  wf[16] = mul_f32_rn_noftz(wraw_16, 0.5f);
  float wraw_17 = __uint_as_float(wr[3] << 16);
  wf[17] = mul_f32_rn_noftz(wraw_17, 0.5f);
  float wraw_18 = __uint_as_float(wr[5] << 16);
  wf[18] = mul_f32_rn_noftz(wraw_18, 0.5f);
  float wraw_19 = __uint_as_float(wr[7] << 16);
  wf[19] = mul_f32_rn_noftz(wraw_19, 0.5f);
  float wraw_20 = __uint_as_float(wr[9] << 16);
  wf[20] = mul_f32_rn_noftz(wraw_20, 0.5f);
  float wraw_21 = __uint_as_float(wr[11] << 16);
  wf[21] = mul_f32_rn_noftz(wraw_21, 0.5f);
  float wraw_22 = __uint_as_float(wr[13] << 16);
  wf[22] = mul_f32_rn_noftz(wraw_22, 0.5f);
  float wraw_23 = __uint_as_float(wr[15] << 16);
  wf[23] = mul_f32_rn_noftz(wraw_23, 0.5f);
  float wraw_24 = __uint_as_float(wr[1] & 4294901760u);
  wf[24] = mul_f32_rn_noftz(wraw_24, 0.5f);
  float wraw_25 = __uint_as_float(wr[3] & 4294901760u);
  wf[25] = mul_f32_rn_noftz(wraw_25, 0.5f);
  float wraw_26 = __uint_as_float(wr[5] & 4294901760u);
  wf[26] = mul_f32_rn_noftz(wraw_26, 0.5f);
  float wraw_27 = __uint_as_float(wr[7] & 4294901760u);
  wf[27] = mul_f32_rn_noftz(wraw_27, 0.5f);
  float wraw_28 = __uint_as_float(wr[9] & 4294901760u);
  wf[28] = mul_f32_rn_noftz(wraw_28, 0.5f);
  float wraw_29 = __uint_as_float(wr[11] & 4294901760u);
  wf[29] = mul_f32_rn_noftz(wraw_29, 0.5f);
  float wraw_30 = __uint_as_float(wr[13] & 4294901760u);
  wf[30] = mul_f32_rn_noftz(wraw_30, 0.5f);
  float wraw_31 = __uint_as_float(wr[15] & 4294901760u);
  wf[31] = mul_f32_rn_noftz(wraw_31, 0.5f);
  alignas(8) float win[32] = {0};
  int cb = 0;
  int cs0 = 0;
  int ce = 0;
  int cinit = 0;
  int cslot = 0;
  if (B <= 31) {
    int pv = 0;
    if (lane_1 < B && qj <= t0) {
      pv = 1;
    }
    unsigned int m = __ballot_sync(0xFFFFFFFF, pv != 0);
    int _find_msb_11;
    asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_11) : "r"(m));
    cb = (int)_find_msb_11;
    int _shfl_sync_12 = __shfl_sync(0xFFFFFFFF, qj, cb);
    cs0 = _shfl_sync_12;
    int _shfl_sync_13 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
    ce = _shfl_sync_13;
    int _shfl_sync_14 = __shfl_sync(0xFFFFFFFF, hj, cb);
    cinit = _shfl_sync_14;
    int _shfl_sync_15 = __shfl_sync(0xFFFFFFFF, cj, cb);
    cslot = _shfl_sync_15;
  } else {
    int lo = 0;
    int hi = B - 1;
#pragma unroll 1
    for (int it = 0; it < steps; it++) {
      int mid = lo + hi + 1 >> 1;
      if (qsl[mid] <= t0) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    cb = lo;
    cs0 = qsl[lo];
    ce = qsl[lo + 1];
    cinit = (int)his[lo];
    cslot = ci[lo];
  }
  if (cslot < 0) {
    cinit = 0;
  }
  int d0 = t0 - cs0;
  if (d0 >= 3) {
    win[8] = __uint_as_float(hr[0] << 16);
    win[9] = __uint_as_float(hr[0] & 4294901760u);
    win[10] = __uint_as_float(hr[1] << 16);
    win[11] = __uint_as_float(hr[1] & 4294901760u);
    win[12] = __uint_as_float(hr[2] << 16);
    win[13] = __uint_as_float(hr[2] & 4294901760u);
    win[14] = __uint_as_float(hr[3] << 16);
    win[15] = __uint_as_float(hr[3] & 4294901760u);
    win[16] = __uint_as_float(hr[4] << 16);
    win[17] = __uint_as_float(hr[4] & 4294901760u);
    win[18] = __uint_as_float(hr[5] << 16);
    win[19] = __uint_as_float(hr[5] & 4294901760u);
    win[20] = __uint_as_float(hr[6] << 16);
    win[21] = __uint_as_float(hr[6] & 4294901760u);
    win[22] = __uint_as_float(hr[7] << 16);
    win[23] = __uint_as_float(hr[7] & 4294901760u);
    win[24] = __uint_as_float(hr[8] << 16);
    win[25] = __uint_as_float(hr[8] & 4294901760u);
    win[26] = __uint_as_float(hr[9] << 16);
    win[27] = __uint_as_float(hr[9] & 4294901760u);
    win[28] = __uint_as_float(hr[10] << 16);
    win[29] = __uint_as_float(hr[10] & 4294901760u);
    win[30] = __uint_as_float(hr[11] << 16);
    win[31] = __uint_as_float(hr[11] & 4294901760u);
  } else if (d0 == 0) {
    if (cinit != 0) {
      alignas(8) unsigned int sw[12];
      const uint16_t* s16 = reinterpret_cast<const uint16_t*>(cs);
      long long base =
          (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
      unsigned int lo_0 = (unsigned int)s16[base];
      unsigned int hi_0 = (unsigned int)s16[base + cs_stride_m1];
      sw[0] = lo_0 | hi_0 << 16;
      unsigned int lo_1 = (unsigned int)s16[base + cs_stride_m1 * 2ll];
      unsigned int hi_1 = (unsigned int)s16[base + cs_stride_m2];
      sw[1] = lo_1 | hi_1 << 16;
      unsigned int lo_2 = (unsigned int)s16[base + cs_stride_m2 + cs_stride_m1];
      unsigned int hi_2 =
          (unsigned int)s16[base + cs_stride_m2 + cs_stride_m1 * 2ll];
      sw[2] = lo_2 | hi_2 << 16;
      unsigned int lo_3 = (unsigned int)s16[base + cs_stride_m2 * 2ll];
      unsigned int hi_3 =
          (unsigned int)s16[base + cs_stride_m2 * 2ll + cs_stride_m1];
      sw[3] = lo_3 | hi_3 << 16;
      unsigned int lo_4 =
          (unsigned int)s16[base + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
      unsigned int hi_4 = (unsigned int)s16[base + cs_stride_m2 * 3ll];
      sw[4] = lo_4 | hi_4 << 16;
      unsigned int lo_5 =
          (unsigned int)s16[base + cs_stride_m2 * 3ll + cs_stride_m1];
      unsigned int hi_5 =
          (unsigned int)s16[base + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
      sw[5] = lo_5 | hi_5 << 16;
      unsigned int lo_6 = (unsigned int)s16[base + cs_stride_m2 * 4ll];
      unsigned int hi_6 =
          (unsigned int)s16[base + cs_stride_m2 * 4ll + cs_stride_m1];
      sw[6] = lo_6 | hi_6 << 16;
      unsigned int lo_7 =
          (unsigned int)s16[base + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
      unsigned int hi_7 = (unsigned int)s16[base + cs_stride_m2 * 5ll];
      sw[7] = lo_7 | hi_7 << 16;
      unsigned int lo_8 =
          (unsigned int)s16[base + cs_stride_m2 * 5ll + cs_stride_m1];
      unsigned int hi_8 =
          (unsigned int)s16[base + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
      sw[8] = lo_8 | hi_8 << 16;
      unsigned int lo_9 = (unsigned int)s16[base + cs_stride_m2 * 6ll];
      unsigned int hi_9 =
          (unsigned int)s16[base + cs_stride_m2 * 6ll + cs_stride_m1];
      sw[9] = lo_9 | hi_9 << 16;
      unsigned int lo_10 =
          (unsigned int)s16[base + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
      unsigned int hi_10 = (unsigned int)s16[base + cs_stride_m2 * 7ll];
      sw[10] = lo_10 | hi_10 << 16;
      unsigned int lo_11 =
          (unsigned int)s16[base + cs_stride_m2 * 7ll + cs_stride_m1];
      unsigned int hi_11 =
          (unsigned int)s16[base + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
      sw[11] = lo_11 | hi_11 << 16;
      win[8] = __uint_as_float(sw[0] << 16);
      win[9] = __uint_as_float(sw[1] & 4294901760u);
      win[10] = __uint_as_float(sw[3] << 16);
      win[11] = __uint_as_float(sw[4] & 4294901760u);
      win[12] = __uint_as_float(sw[6] << 16);
      win[13] = __uint_as_float(sw[7] & 4294901760u);
      win[14] = __uint_as_float(sw[9] << 16);
      win[15] = __uint_as_float(sw[10] & 4294901760u);
      win[16] = __uint_as_float(sw[0] & 4294901760u);
      win[17] = __uint_as_float(sw[2] << 16);
      win[18] = __uint_as_float(sw[3] & 4294901760u);
      win[19] = __uint_as_float(sw[5] << 16);
      win[20] = __uint_as_float(sw[6] & 4294901760u);
      win[21] = __uint_as_float(sw[8] << 16);
      win[22] = __uint_as_float(sw[9] & 4294901760u);
      win[23] = __uint_as_float(sw[11] << 16);
      win[24] = __uint_as_float(sw[1] << 16);
      win[25] = __uint_as_float(sw[2] & 4294901760u);
      win[26] = __uint_as_float(sw[4] << 16);
      win[27] = __uint_as_float(sw[5] & 4294901760u);
      win[28] = __uint_as_float(sw[7] << 16);
      win[29] = __uint_as_float(sw[8] & 4294901760u);
      win[30] = __uint_as_float(sw[10] << 16);
      win[31] = __uint_as_float(sw[11] & 4294901760u);
    }
  } else {
    if (d0 == 1) {
      if (cinit != 0) {
        alignas(8) unsigned int sw_1[12];
        const uint16_t* s16_1 = reinterpret_cast<const uint16_t*>(cs);
        long long base_1 =
            (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
        unsigned int lo_12 = (unsigned int)s16_1[base_1];
        unsigned int hi_12 = (unsigned int)s16_1[base_1 + cs_stride_m1];
        sw_1[0] = lo_12 | hi_12 << 16;
        unsigned int lo_13 = (unsigned int)s16_1[base_1 + cs_stride_m1 * 2ll];
        unsigned int hi_13 = (unsigned int)s16_1[base_1 + cs_stride_m2];
        sw_1[1] = lo_13 | hi_13 << 16;
        unsigned int lo_14 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 + cs_stride_m1];
        unsigned int hi_14 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 + cs_stride_m1 * 2ll];
        sw_1[2] = lo_14 | hi_14 << 16;
        unsigned int lo_15 = (unsigned int)s16_1[base_1 + cs_stride_m2 * 2ll];
        unsigned int hi_15 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 * 2ll + cs_stride_m1];
        sw_1[3] = lo_15 | hi_15 << 16;
        unsigned int lo_16 = (unsigned int)
            s16_1[base_1 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
        unsigned int hi_16 = (unsigned int)s16_1[base_1 + cs_stride_m2 * 3ll];
        sw_1[4] = lo_16 | hi_16 << 16;
        unsigned int lo_17 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 * 3ll + cs_stride_m1];
        unsigned int hi_17 = (unsigned int)
            s16_1[base_1 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
        sw_1[5] = lo_17 | hi_17 << 16;
        unsigned int lo_18 = (unsigned int)s16_1[base_1 + cs_stride_m2 * 4ll];
        unsigned int hi_18 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 * 4ll + cs_stride_m1];
        sw_1[6] = lo_18 | hi_18 << 16;
        unsigned int lo_19 = (unsigned int)
            s16_1[base_1 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
        unsigned int hi_19 = (unsigned int)s16_1[base_1 + cs_stride_m2 * 5ll];
        sw_1[7] = lo_19 | hi_19 << 16;
        unsigned int lo_20 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 * 5ll + cs_stride_m1];
        unsigned int hi_20 = (unsigned int)
            s16_1[base_1 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
        sw_1[8] = lo_20 | hi_20 << 16;
        unsigned int lo_21 = (unsigned int)s16_1[base_1 + cs_stride_m2 * 6ll];
        unsigned int hi_21 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 * 6ll + cs_stride_m1];
        sw_1[9] = lo_21 | hi_21 << 16;
        unsigned int lo_22 = (unsigned int)
            s16_1[base_1 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
        unsigned int hi_22 = (unsigned int)s16_1[base_1 + cs_stride_m2 * 7ll];
        sw_1[10] = lo_22 | hi_22 << 16;
        unsigned int lo_23 =
            (unsigned int)s16_1[base_1 + cs_stride_m2 * 7ll + cs_stride_m1];
        unsigned int hi_23 = (unsigned int)
            s16_1[base_1 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
        sw_1[11] = lo_23 | hi_23 << 16;
        win[0] = __uint_as_float(sw_1[0] << 16);
        win[1] = __uint_as_float(sw_1[1] & 4294901760u);
        win[2] = __uint_as_float(sw_1[3] << 16);
        win[3] = __uint_as_float(sw_1[4] & 4294901760u);
        win[4] = __uint_as_float(sw_1[6] << 16);
        win[5] = __uint_as_float(sw_1[7] & 4294901760u);
        win[6] = __uint_as_float(sw_1[9] << 16);
        win[7] = __uint_as_float(sw_1[10] & 4294901760u);
        win[8] = __uint_as_float(sw_1[0] & 4294901760u);
        win[9] = __uint_as_float(sw_1[2] << 16);
        win[10] = __uint_as_float(sw_1[3] & 4294901760u);
        win[11] = __uint_as_float(sw_1[5] << 16);
        win[12] = __uint_as_float(sw_1[6] & 4294901760u);
        win[13] = __uint_as_float(sw_1[8] << 16);
        win[14] = __uint_as_float(sw_1[9] & 4294901760u);
        win[15] = __uint_as_float(sw_1[11] << 16);
        win[16] = __uint_as_float(sw_1[1] << 16);
        win[17] = __uint_as_float(sw_1[2] & 4294901760u);
        win[18] = __uint_as_float(sw_1[4] << 16);
        win[19] = __uint_as_float(sw_1[5] & 4294901760u);
        win[20] = __uint_as_float(sw_1[7] << 16);
        win[21] = __uint_as_float(sw_1[8] & 4294901760u);
        win[22] = __uint_as_float(sw_1[10] << 16);
        win[23] = __uint_as_float(sw_1[11] & 4294901760u);
      }
      win[24] = __uint_as_float(hr[8] << 16);
      win[25] = __uint_as_float(hr[8] & 4294901760u);
      win[26] = __uint_as_float(hr[9] << 16);
      win[27] = __uint_as_float(hr[9] & 4294901760u);
      win[28] = __uint_as_float(hr[10] << 16);
      win[29] = __uint_as_float(hr[10] & 4294901760u);
      win[30] = __uint_as_float(hr[11] << 16);
      win[31] = __uint_as_float(hr[11] & 4294901760u);
    } else {
      if (cinit != 0) {
        alignas(8) unsigned int sw_2[12];
        const uint16_t* s16_2 = reinterpret_cast<const uint16_t*>(cs);
        long long base_2 =
            (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
        unsigned int lo_24 = (unsigned int)s16_2[base_2];
        unsigned int hi_24 = (unsigned int)s16_2[base_2 + cs_stride_m1];
        sw_2[0] = lo_24 | hi_24 << 16;
        unsigned int lo_25 = (unsigned int)s16_2[base_2 + cs_stride_m1 * 2ll];
        unsigned int hi_25 = (unsigned int)s16_2[base_2 + cs_stride_m2];
        sw_2[1] = lo_25 | hi_25 << 16;
        unsigned int lo_26 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 + cs_stride_m1];
        unsigned int hi_26 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 + cs_stride_m1 * 2ll];
        sw_2[2] = lo_26 | hi_26 << 16;
        unsigned int lo_27 = (unsigned int)s16_2[base_2 + cs_stride_m2 * 2ll];
        unsigned int hi_27 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 * 2ll + cs_stride_m1];
        sw_2[3] = lo_27 | hi_27 << 16;
        unsigned int lo_28 = (unsigned int)
            s16_2[base_2 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
        unsigned int hi_28 = (unsigned int)s16_2[base_2 + cs_stride_m2 * 3ll];
        sw_2[4] = lo_28 | hi_28 << 16;
        unsigned int lo_29 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 * 3ll + cs_stride_m1];
        unsigned int hi_29 = (unsigned int)
            s16_2[base_2 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
        sw_2[5] = lo_29 | hi_29 << 16;
        unsigned int lo_30 = (unsigned int)s16_2[base_2 + cs_stride_m2 * 4ll];
        unsigned int hi_30 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 * 4ll + cs_stride_m1];
        sw_2[6] = lo_30 | hi_30 << 16;
        unsigned int lo_31 = (unsigned int)
            s16_2[base_2 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
        unsigned int hi_31 = (unsigned int)s16_2[base_2 + cs_stride_m2 * 5ll];
        sw_2[7] = lo_31 | hi_31 << 16;
        unsigned int lo_32 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 * 5ll + cs_stride_m1];
        unsigned int hi_32 = (unsigned int)
            s16_2[base_2 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
        sw_2[8] = lo_32 | hi_32 << 16;
        unsigned int lo_33 = (unsigned int)s16_2[base_2 + cs_stride_m2 * 6ll];
        unsigned int hi_33 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 * 6ll + cs_stride_m1];
        sw_2[9] = lo_33 | hi_33 << 16;
        unsigned int lo_34 = (unsigned int)
            s16_2[base_2 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
        unsigned int hi_34 = (unsigned int)s16_2[base_2 + cs_stride_m2 * 7ll];
        sw_2[10] = lo_34 | hi_34 << 16;
        unsigned int lo_35 =
            (unsigned int)s16_2[base_2 + cs_stride_m2 * 7ll + cs_stride_m1];
        unsigned int hi_35 = (unsigned int)
            s16_2[base_2 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
        sw_2[11] = lo_35 | hi_35 << 16;
        win[0] = __uint_as_float(sw_2[0] << 16);
        win[1] = __uint_as_float(sw_2[1] & 4294901760u);
        win[2] = __uint_as_float(sw_2[3] << 16);
        win[3] = __uint_as_float(sw_2[4] & 4294901760u);
        win[4] = __uint_as_float(sw_2[6] << 16);
        win[5] = __uint_as_float(sw_2[7] & 4294901760u);
        win[6] = __uint_as_float(sw_2[9] << 16);
        win[7] = __uint_as_float(sw_2[10] & 4294901760u);
        win[0] = __uint_as_float(sw_2[0] & 4294901760u);
        win[1] = __uint_as_float(sw_2[2] << 16);
        win[2] = __uint_as_float(sw_2[3] & 4294901760u);
        win[3] = __uint_as_float(sw_2[5] << 16);
        win[4] = __uint_as_float(sw_2[6] & 4294901760u);
        win[5] = __uint_as_float(sw_2[8] << 16);
        win[6] = __uint_as_float(sw_2[9] & 4294901760u);
        win[7] = __uint_as_float(sw_2[11] << 16);
        win[8] = __uint_as_float(sw_2[1] << 16);
        win[9] = __uint_as_float(sw_2[2] & 4294901760u);
        win[10] = __uint_as_float(sw_2[4] << 16);
        win[11] = __uint_as_float(sw_2[5] & 4294901760u);
        win[12] = __uint_as_float(sw_2[7] << 16);
        win[13] = __uint_as_float(sw_2[8] & 4294901760u);
        win[14] = __uint_as_float(sw_2[10] << 16);
        win[15] = __uint_as_float(sw_2[11] & 4294901760u);
      }
      win[16] = __uint_as_float(hr[4] << 16);
      win[17] = __uint_as_float(hr[4] & 4294901760u);
      win[18] = __uint_as_float(hr[5] << 16);
      win[19] = __uint_as_float(hr[5] & 4294901760u);
      win[20] = __uint_as_float(hr[6] << 16);
      win[21] = __uint_as_float(hr[6] & 4294901760u);
      win[22] = __uint_as_float(hr[7] << 16);
      win[23] = __uint_as_float(hr[7] & 4294901760u);
      win[24] = __uint_as_float(hr[8] << 16);
      win[25] = __uint_as_float(hr[8] & 4294901760u);
      win[26] = __uint_as_float(hr[9] << 16);
      win[27] = __uint_as_float(hr[9] & 4294901760u);
      win[28] = __uint_as_float(hr[10] << 16);
      win[29] = __uint_as_float(hr[10] & 4294901760u);
      win[30] = __uint_as_float(hr[11] << 16);
      win[31] = __uint_as_float(hr[11] & 4294901760u);
    }
  }
  alignas(8) float yv[8];
  alignas(8) unsigned int pk[4];
#pragma unroll 1
  for (int kst = 0; kst < n_stages; kst++) {
    int sl = kst % 2;
    int _stage_stage_full = (int)((unsigned int)kst % 2);
    int _parity_stage_full = (int)((unsigned int)kst / 2 % 2);
    mbarrier_wait(stage_full_addr + (_stage_stage_full) * 8,
                  _parity_stage_full);
    int tb = t0 + kst * 8;
    int sbase = (int)stage_buf_addr + sl * 8192 + tid * 16;
    int fast = 0;
    if (tb + 8 <= t_end && (ce >= tb + 8 || ce < tb)) {
      fast = 1;
    }
    if (fast != 0) {
      if (col < 30) {
        alignas(8) unsigned int yb_0[16];
        alignas(8) float ssv_0[4];
        alignas(8) unsigned int pk2_0[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_16[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_16[0]), "=l"(_smem_raw_16[1])
            : "r"(sbase));
#else
        __int128_t _smem_raw_16;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_16)
                     : "r"(sbase));
#endif
        pk2_0[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_16)[0];
        pk2_0[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_16)[1];
        pk2_0[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_16)[2];
        pk2_0[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_16)[3];
        win[0] = __uint_as_float(pk2_0[0] << 16);
        win[1] = __uint_as_float(pk2_0[0] & 4294901760u);
        win[2] = __uint_as_float(pk2_0[1] << 16);
        win[3] = __uint_as_float(pk2_0[1] & 4294901760u);
        win[4] = __uint_as_float(pk2_0[2] << 16);
        win[5] = __uint_as_float(pk2_0[2] & 4294901760u);
        win[6] = __uint_as_float(pk2_0[3] << 16);
        win[7] = __uint_as_float(pk2_0[3] & 4294901760u);
        alignas(8) float yv2_0[8];
        alignas(8) float tap[32];
        tap[0] = win[8];
        tap[1] = win[9];
        tap[2] = win[10];
        tap[3] = win[11];
        tap[4] = win[12];
        tap[5] = win[13];
        tap[6] = win[14];
        tap[7] = win[15];
        tap[8] = win[16];
        tap[9] = win[17];
        tap[10] = win[18];
        tap[11] = win[19];
        tap[12] = win[20];
        tap[13] = win[21];
        tap[14] = win[22];
        tap[15] = win[23];
        tap[16] = win[24];
        tap[17] = win[25];
        tap[18] = win[26];
        tap[19] = win[27];
        tap[20] = win[28];
        tap[21] = win[29];
        tap[22] = win[30];
        tap[23] = win[31];
        tap[24] = win[0];
        tap[25] = win[1];
        tap[26] = win[2];
        tap[27] = win[3];
        tap[28] = win[4];
        tap[29] = win[5];
        tap[30] = win[6];
        tap[31] = win[7];
        float2 _f32x2_mul_a_17 = make_float2(tap[0], tap[1]);
        float2 _f32x2_mul_b_18 = make_float2(wf[0], wf[1]);
        float2 a2_0;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_0)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_17),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_18));
        a2_0 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                  make_float2(wf[8], wf[9]), a2_0);
        a2_0 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                  make_float2(wf[16], wf[17]), a2_0);
        a2_0 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                  make_float2(wf[24], wf[25]), a2_0);
        float _tanh_19;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_19) : "f"(a2_0.x));
        float _tanh_20;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_20) : "f"(a2_0.y));
        float2 o2_0 =
            fma_f32x2_rn_noftz(a2_0, make_float2(_tanh_19, _tanh_20), a2_0);
        yv2_0[0] = o2_0.x;
        yv2_0[1] = o2_0.y;
        float2 _f32x2_mul_a_21 = make_float2(tap[2], tap[3]);
        float2 _f32x2_mul_b_22 = make_float2(wf[2], wf[3]);
        float2 a2_1;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_1)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_21),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_22));
        a2_1 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                  make_float2(wf[10], wf[11]), a2_1);
        a2_1 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                  make_float2(wf[18], wf[19]), a2_1);
        a2_1 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                  make_float2(wf[26], wf[27]), a2_1);
        float _tanh_23;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_23) : "f"(a2_1.x));
        float _tanh_24;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_24) : "f"(a2_1.y));
        float2 o2_1 =
            fma_f32x2_rn_noftz(a2_1, make_float2(_tanh_23, _tanh_24), a2_1);
        yv2_0[2] = o2_1.x;
        yv2_0[3] = o2_1.y;
        float2 _f32x2_mul_a_25 = make_float2(tap[4], tap[5]);
        float2 _f32x2_mul_b_26 = make_float2(wf[4], wf[5]);
        float2 a2_2;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_2)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_25),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_26));
        a2_2 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                  make_float2(wf[12], wf[13]), a2_2);
        a2_2 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                  make_float2(wf[20], wf[21]), a2_2);
        a2_2 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                  make_float2(wf[28], wf[29]), a2_2);
        float _tanh_27;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_27) : "f"(a2_2.x));
        float _tanh_28;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_28) : "f"(a2_2.y));
        float2 o2_2 =
            fma_f32x2_rn_noftz(a2_2, make_float2(_tanh_27, _tanh_28), a2_2);
        yv2_0[4] = o2_2.x;
        yv2_0[5] = o2_2.y;
        float2 _f32x2_mul_a_29 = make_float2(tap[6], tap[7]);
        float2 _f32x2_mul_b_30 = make_float2(wf[6], wf[7]);
        float2 a2_3;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_3)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_29),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_30));
        a2_3 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                  make_float2(wf[14], wf[15]), a2_3);
        a2_3 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                  make_float2(wf[22], wf[23]), a2_3);
        a2_3 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                  make_float2(wf[30], wf[31]), a2_3);
        float _tanh_31;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_31) : "f"(a2_3.x));
        float _tanh_32;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_32) : "f"(a2_3.y));
        float2 o2_3 =
            fma_f32x2_rn_noftz(a2_3, make_float2(_tanh_31, _tanh_32), a2_3);
        yv2_0[6] = o2_3.x;
        yv2_0[7] = o2_3.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_0[_lp * 2 + 0], yv2_0[_lp * 2 + 1 + 0]));
          yb_0[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) unsigned int pk2_1[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_33[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_33[0]), "=l"(_smem_raw_33[1])
            : "r"(sbase + 1024));
#else
        __int128_t _smem_raw_33;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_33)
                     : "r"(sbase + 1024));
#endif
        pk2_1[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_33)[0];
        pk2_1[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_33)[1];
        pk2_1[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_33)[2];
        pk2_1[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_33)[3];
        win[8] = __uint_as_float(pk2_1[0] << 16);
        win[9] = __uint_as_float(pk2_1[0] & 4294901760u);
        win[10] = __uint_as_float(pk2_1[1] << 16);
        win[11] = __uint_as_float(pk2_1[1] & 4294901760u);
        win[12] = __uint_as_float(pk2_1[2] << 16);
        win[13] = __uint_as_float(pk2_1[2] & 4294901760u);
        win[14] = __uint_as_float(pk2_1[3] << 16);
        win[15] = __uint_as_float(pk2_1[3] & 4294901760u);
        alignas(8) float yv2_1[8];
        alignas(8) float tap_0[32];
        tap_0[0] = win[16];
        tap_0[1] = win[17];
        tap_0[2] = win[18];
        tap_0[3] = win[19];
        tap_0[4] = win[20];
        tap_0[5] = win[21];
        tap_0[6] = win[22];
        tap_0[7] = win[23];
        tap_0[8] = win[24];
        tap_0[9] = win[25];
        tap_0[10] = win[26];
        tap_0[11] = win[27];
        tap_0[12] = win[28];
        tap_0[13] = win[29];
        tap_0[14] = win[30];
        tap_0[15] = win[31];
        tap_0[16] = win[0];
        tap_0[17] = win[1];
        tap_0[18] = win[2];
        tap_0[19] = win[3];
        tap_0[20] = win[4];
        tap_0[21] = win[5];
        tap_0[22] = win[6];
        tap_0[23] = win[7];
        tap_0[24] = win[8];
        tap_0[25] = win[9];
        tap_0[26] = win[10];
        tap_0[27] = win[11];
        tap_0[28] = win[12];
        tap_0[29] = win[13];
        tap_0[30] = win[14];
        tap_0[31] = win[15];
        float2 _f32x2_mul_a_34 = make_float2(tap_0[0], tap_0[1]);
        float2 _f32x2_mul_b_35 = make_float2(wf[0], wf[1]);
        float2 a2_4;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_4)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_34),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_35));
        a2_4 = fma_f32x2_rn_noftz(make_float2(tap_0[8], tap_0[9]),
                                  make_float2(wf[8], wf[9]), a2_4);
        a2_4 = fma_f32x2_rn_noftz(make_float2(tap_0[16], tap_0[17]),
                                  make_float2(wf[16], wf[17]), a2_4);
        a2_4 = fma_f32x2_rn_noftz(make_float2(tap_0[24], tap_0[25]),
                                  make_float2(wf[24], wf[25]), a2_4);
        float _tanh_36;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_36) : "f"(a2_4.x));
        float _tanh_37;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_37) : "f"(a2_4.y));
        float2 o2_4 =
            fma_f32x2_rn_noftz(a2_4, make_float2(_tanh_36, _tanh_37), a2_4);
        yv2_1[0] = o2_4.x;
        yv2_1[1] = o2_4.y;
        float2 _f32x2_mul_a_38 = make_float2(tap_0[2], tap_0[3]);
        float2 _f32x2_mul_b_39 = make_float2(wf[2], wf[3]);
        float2 a2_5;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_5)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_38),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_39));
        a2_5 = fma_f32x2_rn_noftz(make_float2(tap_0[10], tap_0[11]),
                                  make_float2(wf[10], wf[11]), a2_5);
        a2_5 = fma_f32x2_rn_noftz(make_float2(tap_0[18], tap_0[19]),
                                  make_float2(wf[18], wf[19]), a2_5);
        a2_5 = fma_f32x2_rn_noftz(make_float2(tap_0[26], tap_0[27]),
                                  make_float2(wf[26], wf[27]), a2_5);
        float _tanh_40;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_40) : "f"(a2_5.x));
        float _tanh_41;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_41) : "f"(a2_5.y));
        float2 o2_5 =
            fma_f32x2_rn_noftz(a2_5, make_float2(_tanh_40, _tanh_41), a2_5);
        yv2_1[2] = o2_5.x;
        yv2_1[3] = o2_5.y;
        float2 _f32x2_mul_a_42 = make_float2(tap_0[4], tap_0[5]);
        float2 _f32x2_mul_b_43 = make_float2(wf[4], wf[5]);
        float2 a2_6;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_6)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_42),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_43));
        a2_6 = fma_f32x2_rn_noftz(make_float2(tap_0[12], tap_0[13]),
                                  make_float2(wf[12], wf[13]), a2_6);
        a2_6 = fma_f32x2_rn_noftz(make_float2(tap_0[20], tap_0[21]),
                                  make_float2(wf[20], wf[21]), a2_6);
        a2_6 = fma_f32x2_rn_noftz(make_float2(tap_0[28], tap_0[29]),
                                  make_float2(wf[28], wf[29]), a2_6);
        float _tanh_44;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_44) : "f"(a2_6.x));
        float _tanh_45;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_45) : "f"(a2_6.y));
        float2 o2_6 =
            fma_f32x2_rn_noftz(a2_6, make_float2(_tanh_44, _tanh_45), a2_6);
        yv2_1[4] = o2_6.x;
        yv2_1[5] = o2_6.y;
        float2 _f32x2_mul_a_46 = make_float2(tap_0[6], tap_0[7]);
        float2 _f32x2_mul_b_47 = make_float2(wf[6], wf[7]);
        float2 a2_7;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_7)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_46),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_47));
        a2_7 = fma_f32x2_rn_noftz(make_float2(tap_0[14], tap_0[15]),
                                  make_float2(wf[14], wf[15]), a2_7);
        a2_7 = fma_f32x2_rn_noftz(make_float2(tap_0[22], tap_0[23]),
                                  make_float2(wf[22], wf[23]), a2_7);
        a2_7 = fma_f32x2_rn_noftz(make_float2(tap_0[30], tap_0[31]),
                                  make_float2(wf[30], wf[31]), a2_7);
        float _tanh_48;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_48) : "f"(a2_7.x));
        float _tanh_49;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_49) : "f"(a2_7.y));
        float2 o2_7 =
            fma_f32x2_rn_noftz(a2_7, make_float2(_tanh_48, _tanh_49), a2_7);
        yv2_1[6] = o2_7.x;
        yv2_1[7] = o2_7.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_1[_lp * 2 + 0], yv2_1[_lp * 2 + 1 + 0]));
          yb_0[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) unsigned int pk2_2[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_50[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_50[0]), "=l"(_smem_raw_50[1])
            : "r"(sbase + 2048));
#else
        __int128_t _smem_raw_50;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_50)
                     : "r"(sbase + 2048));
#endif
        pk2_2[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_50)[0];
        pk2_2[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_50)[1];
        pk2_2[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_50)[2];
        pk2_2[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_50)[3];
        win[16] = __uint_as_float(pk2_2[0] << 16);
        win[17] = __uint_as_float(pk2_2[0] & 4294901760u);
        win[18] = __uint_as_float(pk2_2[1] << 16);
        win[19] = __uint_as_float(pk2_2[1] & 4294901760u);
        win[20] = __uint_as_float(pk2_2[2] << 16);
        win[21] = __uint_as_float(pk2_2[2] & 4294901760u);
        win[22] = __uint_as_float(pk2_2[3] << 16);
        win[23] = __uint_as_float(pk2_2[3] & 4294901760u);
        alignas(8) float yv2_2[8];
        alignas(8) float tap_1[32];
        tap_1[0] = win[24];
        tap_1[1] = win[25];
        tap_1[2] = win[26];
        tap_1[3] = win[27];
        tap_1[4] = win[28];
        tap_1[5] = win[29];
        tap_1[6] = win[30];
        tap_1[7] = win[31];
        tap_1[8] = win[0];
        tap_1[9] = win[1];
        tap_1[10] = win[2];
        tap_1[11] = win[3];
        tap_1[12] = win[4];
        tap_1[13] = win[5];
        tap_1[14] = win[6];
        tap_1[15] = win[7];
        tap_1[16] = win[8];
        tap_1[17] = win[9];
        tap_1[18] = win[10];
        tap_1[19] = win[11];
        tap_1[20] = win[12];
        tap_1[21] = win[13];
        tap_1[22] = win[14];
        tap_1[23] = win[15];
        tap_1[24] = win[16];
        tap_1[25] = win[17];
        tap_1[26] = win[18];
        tap_1[27] = win[19];
        tap_1[28] = win[20];
        tap_1[29] = win[21];
        tap_1[30] = win[22];
        tap_1[31] = win[23];
        float2 _f32x2_mul_a_51 = make_float2(tap_1[0], tap_1[1]);
        float2 _f32x2_mul_b_52 = make_float2(wf[0], wf[1]);
        float2 a2_8;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_8)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_51),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_52));
        a2_8 = fma_f32x2_rn_noftz(make_float2(tap_1[8], tap_1[9]),
                                  make_float2(wf[8], wf[9]), a2_8);
        a2_8 = fma_f32x2_rn_noftz(make_float2(tap_1[16], tap_1[17]),
                                  make_float2(wf[16], wf[17]), a2_8);
        a2_8 = fma_f32x2_rn_noftz(make_float2(tap_1[24], tap_1[25]),
                                  make_float2(wf[24], wf[25]), a2_8);
        float _tanh_53;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_53) : "f"(a2_8.x));
        float _tanh_54;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_54) : "f"(a2_8.y));
        float2 o2_8 =
            fma_f32x2_rn_noftz(a2_8, make_float2(_tanh_53, _tanh_54), a2_8);
        yv2_2[0] = o2_8.x;
        yv2_2[1] = o2_8.y;
        float2 _f32x2_mul_a_55 = make_float2(tap_1[2], tap_1[3]);
        float2 _f32x2_mul_b_56 = make_float2(wf[2], wf[3]);
        float2 a2_9;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_9)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_55),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_56));
        a2_9 = fma_f32x2_rn_noftz(make_float2(tap_1[10], tap_1[11]),
                                  make_float2(wf[10], wf[11]), a2_9);
        a2_9 = fma_f32x2_rn_noftz(make_float2(tap_1[18], tap_1[19]),
                                  make_float2(wf[18], wf[19]), a2_9);
        a2_9 = fma_f32x2_rn_noftz(make_float2(tap_1[26], tap_1[27]),
                                  make_float2(wf[26], wf[27]), a2_9);
        float _tanh_57;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_57) : "f"(a2_9.x));
        float _tanh_58;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_58) : "f"(a2_9.y));
        float2 o2_9 =
            fma_f32x2_rn_noftz(a2_9, make_float2(_tanh_57, _tanh_58), a2_9);
        yv2_2[2] = o2_9.x;
        yv2_2[3] = o2_9.y;
        float2 _f32x2_mul_a_59 = make_float2(tap_1[4], tap_1[5]);
        float2 _f32x2_mul_b_60 = make_float2(wf[4], wf[5]);
        float2 a2_10;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_10)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_59),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_60));
        a2_10 = fma_f32x2_rn_noftz(make_float2(tap_1[12], tap_1[13]),
                                   make_float2(wf[12], wf[13]), a2_10);
        a2_10 = fma_f32x2_rn_noftz(make_float2(tap_1[20], tap_1[21]),
                                   make_float2(wf[20], wf[21]), a2_10);
        a2_10 = fma_f32x2_rn_noftz(make_float2(tap_1[28], tap_1[29]),
                                   make_float2(wf[28], wf[29]), a2_10);
        float _tanh_61;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_61) : "f"(a2_10.x));
        float _tanh_62;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_62) : "f"(a2_10.y));
        float2 o2_10 =
            fma_f32x2_rn_noftz(a2_10, make_float2(_tanh_61, _tanh_62), a2_10);
        yv2_2[4] = o2_10.x;
        yv2_2[5] = o2_10.y;
        float2 _f32x2_mul_a_63 = make_float2(tap_1[6], tap_1[7]);
        float2 _f32x2_mul_b_64 = make_float2(wf[6], wf[7]);
        float2 a2_11;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_11)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_63),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_64));
        a2_11 = fma_f32x2_rn_noftz(make_float2(tap_1[14], tap_1[15]),
                                   make_float2(wf[14], wf[15]), a2_11);
        a2_11 = fma_f32x2_rn_noftz(make_float2(tap_1[22], tap_1[23]),
                                   make_float2(wf[22], wf[23]), a2_11);
        a2_11 = fma_f32x2_rn_noftz(make_float2(tap_1[30], tap_1[31]),
                                   make_float2(wf[30], wf[31]), a2_11);
        float _tanh_65;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_65) : "f"(a2_11.x));
        float _tanh_66;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_66) : "f"(a2_11.y));
        float2 o2_11 =
            fma_f32x2_rn_noftz(a2_11, make_float2(_tanh_65, _tanh_66), a2_11);
        yv2_2[6] = o2_11.x;
        yv2_2[7] = o2_11.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_2[_lp * 2 + 0], yv2_2[_lp * 2 + 1 + 0]));
          yb_0[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) unsigned int pk2_3[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_67[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_67[0]), "=l"(_smem_raw_67[1])
            : "r"(sbase + 3072));
#else
        __int128_t _smem_raw_67;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_67)
                     : "r"(sbase + 3072));
#endif
        pk2_3[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_67)[0];
        pk2_3[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_67)[1];
        pk2_3[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_67)[2];
        pk2_3[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_67)[3];
        win[24] = __uint_as_float(pk2_3[0] << 16);
        win[25] = __uint_as_float(pk2_3[0] & 4294901760u);
        win[26] = __uint_as_float(pk2_3[1] << 16);
        win[27] = __uint_as_float(pk2_3[1] & 4294901760u);
        win[28] = __uint_as_float(pk2_3[2] << 16);
        win[29] = __uint_as_float(pk2_3[2] & 4294901760u);
        win[30] = __uint_as_float(pk2_3[3] << 16);
        win[31] = __uint_as_float(pk2_3[3] & 4294901760u);
        alignas(8) float yv2_3[8];
        alignas(8) float tap_2[32];
        tap_2[0] = win[0];
        tap_2[1] = win[1];
        tap_2[2] = win[2];
        tap_2[3] = win[3];
        tap_2[4] = win[4];
        tap_2[5] = win[5];
        tap_2[6] = win[6];
        tap_2[7] = win[7];
        tap_2[8] = win[8];
        tap_2[9] = win[9];
        tap_2[10] = win[10];
        tap_2[11] = win[11];
        tap_2[12] = win[12];
        tap_2[13] = win[13];
        tap_2[14] = win[14];
        tap_2[15] = win[15];
        tap_2[16] = win[16];
        tap_2[17] = win[17];
        tap_2[18] = win[18];
        tap_2[19] = win[19];
        tap_2[20] = win[20];
        tap_2[21] = win[21];
        tap_2[22] = win[22];
        tap_2[23] = win[23];
        tap_2[24] = win[24];
        tap_2[25] = win[25];
        tap_2[26] = win[26];
        tap_2[27] = win[27];
        tap_2[28] = win[28];
        tap_2[29] = win[29];
        tap_2[30] = win[30];
        tap_2[31] = win[31];
        float2 _f32x2_mul_a_68 = make_float2(tap_2[0], tap_2[1]);
        float2 _f32x2_mul_b_69 = make_float2(wf[0], wf[1]);
        float2 a2_12;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_12)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_68),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_69));
        a2_12 = fma_f32x2_rn_noftz(make_float2(tap_2[8], tap_2[9]),
                                   make_float2(wf[8], wf[9]), a2_12);
        a2_12 = fma_f32x2_rn_noftz(make_float2(tap_2[16], tap_2[17]),
                                   make_float2(wf[16], wf[17]), a2_12);
        a2_12 = fma_f32x2_rn_noftz(make_float2(tap_2[24], tap_2[25]),
                                   make_float2(wf[24], wf[25]), a2_12);
        float _tanh_70;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_70) : "f"(a2_12.x));
        float _tanh_71;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_71) : "f"(a2_12.y));
        float2 o2_12 =
            fma_f32x2_rn_noftz(a2_12, make_float2(_tanh_70, _tanh_71), a2_12);
        yv2_3[0] = o2_12.x;
        yv2_3[1] = o2_12.y;
        float2 _f32x2_mul_a_72 = make_float2(tap_2[2], tap_2[3]);
        float2 _f32x2_mul_b_73 = make_float2(wf[2], wf[3]);
        float2 a2_13;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_13)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_72),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_73));
        a2_13 = fma_f32x2_rn_noftz(make_float2(tap_2[10], tap_2[11]),
                                   make_float2(wf[10], wf[11]), a2_13);
        a2_13 = fma_f32x2_rn_noftz(make_float2(tap_2[18], tap_2[19]),
                                   make_float2(wf[18], wf[19]), a2_13);
        a2_13 = fma_f32x2_rn_noftz(make_float2(tap_2[26], tap_2[27]),
                                   make_float2(wf[26], wf[27]), a2_13);
        float _tanh_74;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_74) : "f"(a2_13.x));
        float _tanh_75;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_75) : "f"(a2_13.y));
        float2 o2_13 =
            fma_f32x2_rn_noftz(a2_13, make_float2(_tanh_74, _tanh_75), a2_13);
        yv2_3[2] = o2_13.x;
        yv2_3[3] = o2_13.y;
        float2 _f32x2_mul_a_76 = make_float2(tap_2[4], tap_2[5]);
        float2 _f32x2_mul_b_77 = make_float2(wf[4], wf[5]);
        float2 a2_14;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_14)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_76),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_77));
        a2_14 = fma_f32x2_rn_noftz(make_float2(tap_2[12], tap_2[13]),
                                   make_float2(wf[12], wf[13]), a2_14);
        a2_14 = fma_f32x2_rn_noftz(make_float2(tap_2[20], tap_2[21]),
                                   make_float2(wf[20], wf[21]), a2_14);
        a2_14 = fma_f32x2_rn_noftz(make_float2(tap_2[28], tap_2[29]),
                                   make_float2(wf[28], wf[29]), a2_14);
        float _tanh_78;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_78) : "f"(a2_14.x));
        float _tanh_79;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_79) : "f"(a2_14.y));
        float2 o2_14 =
            fma_f32x2_rn_noftz(a2_14, make_float2(_tanh_78, _tanh_79), a2_14);
        yv2_3[4] = o2_14.x;
        yv2_3[5] = o2_14.y;
        float2 _f32x2_mul_a_80 = make_float2(tap_2[6], tap_2[7]);
        float2 _f32x2_mul_b_81 = make_float2(wf[6], wf[7]);
        float2 a2_15;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_15)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_80),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_81));
        a2_15 = fma_f32x2_rn_noftz(make_float2(tap_2[14], tap_2[15]),
                                   make_float2(wf[14], wf[15]), a2_15);
        a2_15 = fma_f32x2_rn_noftz(make_float2(tap_2[22], tap_2[23]),
                                   make_float2(wf[22], wf[23]), a2_15);
        a2_15 = fma_f32x2_rn_noftz(make_float2(tap_2[30], tap_2[31]),
                                   make_float2(wf[30], wf[31]), a2_15);
        float _tanh_82;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_82) : "f"(a2_15.x));
        float _tanh_83;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_83) : "f"(a2_15.y));
        float2 o2_15 =
            fma_f32x2_rn_noftz(a2_15, make_float2(_tanh_82, _tanh_83), a2_15);
        yv2_3[6] = o2_15.x;
        yv2_3[7] = o2_15.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_3[_lp * 2 + 0], yv2_3[_lp * 2 + 1 + 0]));
          yb_0[_lp + 12] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(v +
                                ((long long)tb * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0)[0];
        reinterpret_cast<int4*>(
            v + ((long long)(tb + 1) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0 + (4))[0];
        reinterpret_cast<int4*>(
            v + ((long long)(tb + 2) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0 + (8))[0];
        reinterpret_cast<int4*>(
            v + ((long long)(tb + 3) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0 + (12))[0];
        alignas(8) unsigned int yb_1[16];
        alignas(8) float ssv_1[4];
        alignas(8) unsigned int pk2_4[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_84[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_84[0]), "=l"(_smem_raw_84[1])
            : "r"(sbase + 4096));
#else
        __int128_t _smem_raw_84;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_84)
                     : "r"(sbase + 4096));
#endif
        pk2_4[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_84)[0];
        pk2_4[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_84)[1];
        pk2_4[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_84)[2];
        pk2_4[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_84)[3];
        win[0] = __uint_as_float(pk2_4[0] << 16);
        win[1] = __uint_as_float(pk2_4[0] & 4294901760u);
        win[2] = __uint_as_float(pk2_4[1] << 16);
        win[3] = __uint_as_float(pk2_4[1] & 4294901760u);
        win[4] = __uint_as_float(pk2_4[2] << 16);
        win[5] = __uint_as_float(pk2_4[2] & 4294901760u);
        win[6] = __uint_as_float(pk2_4[3] << 16);
        win[7] = __uint_as_float(pk2_4[3] & 4294901760u);
        alignas(8) float yv2_4[8];
        alignas(8) float tap_3[32];
        tap_3[0] = win[8];
        tap_3[1] = win[9];
        tap_3[2] = win[10];
        tap_3[3] = win[11];
        tap_3[4] = win[12];
        tap_3[5] = win[13];
        tap_3[6] = win[14];
        tap_3[7] = win[15];
        tap_3[8] = win[16];
        tap_3[9] = win[17];
        tap_3[10] = win[18];
        tap_3[11] = win[19];
        tap_3[12] = win[20];
        tap_3[13] = win[21];
        tap_3[14] = win[22];
        tap_3[15] = win[23];
        tap_3[16] = win[24];
        tap_3[17] = win[25];
        tap_3[18] = win[26];
        tap_3[19] = win[27];
        tap_3[20] = win[28];
        tap_3[21] = win[29];
        tap_3[22] = win[30];
        tap_3[23] = win[31];
        tap_3[24] = win[0];
        tap_3[25] = win[1];
        tap_3[26] = win[2];
        tap_3[27] = win[3];
        tap_3[28] = win[4];
        tap_3[29] = win[5];
        tap_3[30] = win[6];
        tap_3[31] = win[7];
        float2 _f32x2_mul_a_85 = make_float2(tap_3[0], tap_3[1]);
        float2 _f32x2_mul_b_86 = make_float2(wf[0], wf[1]);
        float2 a2_16;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_16)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_85),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_86));
        a2_16 = fma_f32x2_rn_noftz(make_float2(tap_3[8], tap_3[9]),
                                   make_float2(wf[8], wf[9]), a2_16);
        a2_16 = fma_f32x2_rn_noftz(make_float2(tap_3[16], tap_3[17]),
                                   make_float2(wf[16], wf[17]), a2_16);
        a2_16 = fma_f32x2_rn_noftz(make_float2(tap_3[24], tap_3[25]),
                                   make_float2(wf[24], wf[25]), a2_16);
        float _tanh_87;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_87) : "f"(a2_16.x));
        float _tanh_88;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_88) : "f"(a2_16.y));
        float2 o2_16 =
            fma_f32x2_rn_noftz(a2_16, make_float2(_tanh_87, _tanh_88), a2_16);
        yv2_4[0] = o2_16.x;
        yv2_4[1] = o2_16.y;
        float2 _f32x2_mul_a_89 = make_float2(tap_3[2], tap_3[3]);
        float2 _f32x2_mul_b_90 = make_float2(wf[2], wf[3]);
        float2 a2_17;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_17)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_89),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_90));
        a2_17 = fma_f32x2_rn_noftz(make_float2(tap_3[10], tap_3[11]),
                                   make_float2(wf[10], wf[11]), a2_17);
        a2_17 = fma_f32x2_rn_noftz(make_float2(tap_3[18], tap_3[19]),
                                   make_float2(wf[18], wf[19]), a2_17);
        a2_17 = fma_f32x2_rn_noftz(make_float2(tap_3[26], tap_3[27]),
                                   make_float2(wf[26], wf[27]), a2_17);
        float _tanh_91;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_91) : "f"(a2_17.x));
        float _tanh_92;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_92) : "f"(a2_17.y));
        float2 o2_17 =
            fma_f32x2_rn_noftz(a2_17, make_float2(_tanh_91, _tanh_92), a2_17);
        yv2_4[2] = o2_17.x;
        yv2_4[3] = o2_17.y;
        float2 _f32x2_mul_a_93 = make_float2(tap_3[4], tap_3[5]);
        float2 _f32x2_mul_b_94 = make_float2(wf[4], wf[5]);
        float2 a2_18;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_18)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_93),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_94));
        a2_18 = fma_f32x2_rn_noftz(make_float2(tap_3[12], tap_3[13]),
                                   make_float2(wf[12], wf[13]), a2_18);
        a2_18 = fma_f32x2_rn_noftz(make_float2(tap_3[20], tap_3[21]),
                                   make_float2(wf[20], wf[21]), a2_18);
        a2_18 = fma_f32x2_rn_noftz(make_float2(tap_3[28], tap_3[29]),
                                   make_float2(wf[28], wf[29]), a2_18);
        float _tanh_95;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_95) : "f"(a2_18.x));
        float _tanh_96;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_96) : "f"(a2_18.y));
        float2 o2_18 =
            fma_f32x2_rn_noftz(a2_18, make_float2(_tanh_95, _tanh_96), a2_18);
        yv2_4[4] = o2_18.x;
        yv2_4[5] = o2_18.y;
        float2 _f32x2_mul_a_97 = make_float2(tap_3[6], tap_3[7]);
        float2 _f32x2_mul_b_98 = make_float2(wf[6], wf[7]);
        float2 a2_19;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_19)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_97),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_98));
        a2_19 = fma_f32x2_rn_noftz(make_float2(tap_3[14], tap_3[15]),
                                   make_float2(wf[14], wf[15]), a2_19);
        a2_19 = fma_f32x2_rn_noftz(make_float2(tap_3[22], tap_3[23]),
                                   make_float2(wf[22], wf[23]), a2_19);
        a2_19 = fma_f32x2_rn_noftz(make_float2(tap_3[30], tap_3[31]),
                                   make_float2(wf[30], wf[31]), a2_19);
        float _tanh_99;
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_99) : "f"(a2_19.x));
        float _tanh_100;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_100)
                     : "f"(a2_19.y));
        float2 o2_19 =
            fma_f32x2_rn_noftz(a2_19, make_float2(_tanh_99, _tanh_100), a2_19);
        yv2_4[6] = o2_19.x;
        yv2_4[7] = o2_19.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_4[_lp * 2 + 0], yv2_4[_lp * 2 + 1 + 0]));
          yb_1[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) unsigned int pk2_5[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_101[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_101[0]), "=l"(_smem_raw_101[1])
            : "r"(sbase + 5120));
#else
        __int128_t _smem_raw_101;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_101)
                     : "r"(sbase + 5120));
#endif
        pk2_5[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_101)[0];
        pk2_5[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_101)[1];
        pk2_5[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_101)[2];
        pk2_5[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_101)[3];
        win[8] = __uint_as_float(pk2_5[0] << 16);
        win[9] = __uint_as_float(pk2_5[0] & 4294901760u);
        win[10] = __uint_as_float(pk2_5[1] << 16);
        win[11] = __uint_as_float(pk2_5[1] & 4294901760u);
        win[12] = __uint_as_float(pk2_5[2] << 16);
        win[13] = __uint_as_float(pk2_5[2] & 4294901760u);
        win[14] = __uint_as_float(pk2_5[3] << 16);
        win[15] = __uint_as_float(pk2_5[3] & 4294901760u);
        alignas(8) float yv2_5[8];
        alignas(8) float tap_4[32];
        tap_4[0] = win[16];
        tap_4[1] = win[17];
        tap_4[2] = win[18];
        tap_4[3] = win[19];
        tap_4[4] = win[20];
        tap_4[5] = win[21];
        tap_4[6] = win[22];
        tap_4[7] = win[23];
        tap_4[8] = win[24];
        tap_4[9] = win[25];
        tap_4[10] = win[26];
        tap_4[11] = win[27];
        tap_4[12] = win[28];
        tap_4[13] = win[29];
        tap_4[14] = win[30];
        tap_4[15] = win[31];
        tap_4[16] = win[0];
        tap_4[17] = win[1];
        tap_4[18] = win[2];
        tap_4[19] = win[3];
        tap_4[20] = win[4];
        tap_4[21] = win[5];
        tap_4[22] = win[6];
        tap_4[23] = win[7];
        tap_4[24] = win[8];
        tap_4[25] = win[9];
        tap_4[26] = win[10];
        tap_4[27] = win[11];
        tap_4[28] = win[12];
        tap_4[29] = win[13];
        tap_4[30] = win[14];
        tap_4[31] = win[15];
        float2 _f32x2_mul_a_102 = make_float2(tap_4[0], tap_4[1]);
        float2 _f32x2_mul_b_103 = make_float2(wf[0], wf[1]);
        float2 a2_20;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_20)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_102),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_103));
        a2_20 = fma_f32x2_rn_noftz(make_float2(tap_4[8], tap_4[9]),
                                   make_float2(wf[8], wf[9]), a2_20);
        a2_20 = fma_f32x2_rn_noftz(make_float2(tap_4[16], tap_4[17]),
                                   make_float2(wf[16], wf[17]), a2_20);
        a2_20 = fma_f32x2_rn_noftz(make_float2(tap_4[24], tap_4[25]),
                                   make_float2(wf[24], wf[25]), a2_20);
        float _tanh_104;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_104)
                     : "f"(a2_20.x));
        float _tanh_105;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_105)
                     : "f"(a2_20.y));
        float2 o2_20 =
            fma_f32x2_rn_noftz(a2_20, make_float2(_tanh_104, _tanh_105), a2_20);
        yv2_5[0] = o2_20.x;
        yv2_5[1] = o2_20.y;
        float2 _f32x2_mul_a_106 = make_float2(tap_4[2], tap_4[3]);
        float2 _f32x2_mul_b_107 = make_float2(wf[2], wf[3]);
        float2 a2_21;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_21)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_106),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_107));
        a2_21 = fma_f32x2_rn_noftz(make_float2(tap_4[10], tap_4[11]),
                                   make_float2(wf[10], wf[11]), a2_21);
        a2_21 = fma_f32x2_rn_noftz(make_float2(tap_4[18], tap_4[19]),
                                   make_float2(wf[18], wf[19]), a2_21);
        a2_21 = fma_f32x2_rn_noftz(make_float2(tap_4[26], tap_4[27]),
                                   make_float2(wf[26], wf[27]), a2_21);
        float _tanh_108;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_108)
                     : "f"(a2_21.x));
        float _tanh_109;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_109)
                     : "f"(a2_21.y));
        float2 o2_21 =
            fma_f32x2_rn_noftz(a2_21, make_float2(_tanh_108, _tanh_109), a2_21);
        yv2_5[2] = o2_21.x;
        yv2_5[3] = o2_21.y;
        float2 _f32x2_mul_a_110 = make_float2(tap_4[4], tap_4[5]);
        float2 _f32x2_mul_b_111 = make_float2(wf[4], wf[5]);
        float2 a2_22;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_22)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_110),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_111));
        a2_22 = fma_f32x2_rn_noftz(make_float2(tap_4[12], tap_4[13]),
                                   make_float2(wf[12], wf[13]), a2_22);
        a2_22 = fma_f32x2_rn_noftz(make_float2(tap_4[20], tap_4[21]),
                                   make_float2(wf[20], wf[21]), a2_22);
        a2_22 = fma_f32x2_rn_noftz(make_float2(tap_4[28], tap_4[29]),
                                   make_float2(wf[28], wf[29]), a2_22);
        float _tanh_112;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_112)
                     : "f"(a2_22.x));
        float _tanh_113;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_113)
                     : "f"(a2_22.y));
        float2 o2_22 =
            fma_f32x2_rn_noftz(a2_22, make_float2(_tanh_112, _tanh_113), a2_22);
        yv2_5[4] = o2_22.x;
        yv2_5[5] = o2_22.y;
        float2 _f32x2_mul_a_114 = make_float2(tap_4[6], tap_4[7]);
        float2 _f32x2_mul_b_115 = make_float2(wf[6], wf[7]);
        float2 a2_23;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_23)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_114),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_115));
        a2_23 = fma_f32x2_rn_noftz(make_float2(tap_4[14], tap_4[15]),
                                   make_float2(wf[14], wf[15]), a2_23);
        a2_23 = fma_f32x2_rn_noftz(make_float2(tap_4[22], tap_4[23]),
                                   make_float2(wf[22], wf[23]), a2_23);
        a2_23 = fma_f32x2_rn_noftz(make_float2(tap_4[30], tap_4[31]),
                                   make_float2(wf[30], wf[31]), a2_23);
        float _tanh_116;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_116)
                     : "f"(a2_23.x));
        float _tanh_117;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_117)
                     : "f"(a2_23.y));
        float2 o2_23 =
            fma_f32x2_rn_noftz(a2_23, make_float2(_tanh_116, _tanh_117), a2_23);
        yv2_5[6] = o2_23.x;
        yv2_5[7] = o2_23.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_5[_lp * 2 + 0], yv2_5[_lp * 2 + 1 + 0]));
          yb_1[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) unsigned int pk2_6[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_118[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_118[0]), "=l"(_smem_raw_118[1])
            : "r"(sbase + 6144));
#else
        __int128_t _smem_raw_118;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_118)
                     : "r"(sbase + 6144));
#endif
        pk2_6[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_118)[0];
        pk2_6[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_118)[1];
        pk2_6[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_118)[2];
        pk2_6[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_118)[3];
        win[16] = __uint_as_float(pk2_6[0] << 16);
        win[17] = __uint_as_float(pk2_6[0] & 4294901760u);
        win[18] = __uint_as_float(pk2_6[1] << 16);
        win[19] = __uint_as_float(pk2_6[1] & 4294901760u);
        win[20] = __uint_as_float(pk2_6[2] << 16);
        win[21] = __uint_as_float(pk2_6[2] & 4294901760u);
        win[22] = __uint_as_float(pk2_6[3] << 16);
        win[23] = __uint_as_float(pk2_6[3] & 4294901760u);
        alignas(8) float yv2_6[8];
        alignas(8) float tap_5[32];
        tap_5[0] = win[24];
        tap_5[1] = win[25];
        tap_5[2] = win[26];
        tap_5[3] = win[27];
        tap_5[4] = win[28];
        tap_5[5] = win[29];
        tap_5[6] = win[30];
        tap_5[7] = win[31];
        tap_5[8] = win[0];
        tap_5[9] = win[1];
        tap_5[10] = win[2];
        tap_5[11] = win[3];
        tap_5[12] = win[4];
        tap_5[13] = win[5];
        tap_5[14] = win[6];
        tap_5[15] = win[7];
        tap_5[16] = win[8];
        tap_5[17] = win[9];
        tap_5[18] = win[10];
        tap_5[19] = win[11];
        tap_5[20] = win[12];
        tap_5[21] = win[13];
        tap_5[22] = win[14];
        tap_5[23] = win[15];
        tap_5[24] = win[16];
        tap_5[25] = win[17];
        tap_5[26] = win[18];
        tap_5[27] = win[19];
        tap_5[28] = win[20];
        tap_5[29] = win[21];
        tap_5[30] = win[22];
        tap_5[31] = win[23];
        float2 _f32x2_mul_a_119 = make_float2(tap_5[0], tap_5[1]);
        float2 _f32x2_mul_b_120 = make_float2(wf[0], wf[1]);
        float2 a2_24;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_24)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_119),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_120));
        a2_24 = fma_f32x2_rn_noftz(make_float2(tap_5[8], tap_5[9]),
                                   make_float2(wf[8], wf[9]), a2_24);
        a2_24 = fma_f32x2_rn_noftz(make_float2(tap_5[16], tap_5[17]),
                                   make_float2(wf[16], wf[17]), a2_24);
        a2_24 = fma_f32x2_rn_noftz(make_float2(tap_5[24], tap_5[25]),
                                   make_float2(wf[24], wf[25]), a2_24);
        float _tanh_121;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_121)
                     : "f"(a2_24.x));
        float _tanh_122;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_122)
                     : "f"(a2_24.y));
        float2 o2_24 =
            fma_f32x2_rn_noftz(a2_24, make_float2(_tanh_121, _tanh_122), a2_24);
        yv2_6[0] = o2_24.x;
        yv2_6[1] = o2_24.y;
        float2 _f32x2_mul_a_123 = make_float2(tap_5[2], tap_5[3]);
        float2 _f32x2_mul_b_124 = make_float2(wf[2], wf[3]);
        float2 a2_25;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_25)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_123),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_124));
        a2_25 = fma_f32x2_rn_noftz(make_float2(tap_5[10], tap_5[11]),
                                   make_float2(wf[10], wf[11]), a2_25);
        a2_25 = fma_f32x2_rn_noftz(make_float2(tap_5[18], tap_5[19]),
                                   make_float2(wf[18], wf[19]), a2_25);
        a2_25 = fma_f32x2_rn_noftz(make_float2(tap_5[26], tap_5[27]),
                                   make_float2(wf[26], wf[27]), a2_25);
        float _tanh_125;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_125)
                     : "f"(a2_25.x));
        float _tanh_126;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_126)
                     : "f"(a2_25.y));
        float2 o2_25 =
            fma_f32x2_rn_noftz(a2_25, make_float2(_tanh_125, _tanh_126), a2_25);
        yv2_6[2] = o2_25.x;
        yv2_6[3] = o2_25.y;
        float2 _f32x2_mul_a_127 = make_float2(tap_5[4], tap_5[5]);
        float2 _f32x2_mul_b_128 = make_float2(wf[4], wf[5]);
        float2 a2_26;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_26)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_127),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_128));
        a2_26 = fma_f32x2_rn_noftz(make_float2(tap_5[12], tap_5[13]),
                                   make_float2(wf[12], wf[13]), a2_26);
        a2_26 = fma_f32x2_rn_noftz(make_float2(tap_5[20], tap_5[21]),
                                   make_float2(wf[20], wf[21]), a2_26);
        a2_26 = fma_f32x2_rn_noftz(make_float2(tap_5[28], tap_5[29]),
                                   make_float2(wf[28], wf[29]), a2_26);
        float _tanh_129;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_129)
                     : "f"(a2_26.x));
        float _tanh_130;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_130)
                     : "f"(a2_26.y));
        float2 o2_26 =
            fma_f32x2_rn_noftz(a2_26, make_float2(_tanh_129, _tanh_130), a2_26);
        yv2_6[4] = o2_26.x;
        yv2_6[5] = o2_26.y;
        float2 _f32x2_mul_a_131 = make_float2(tap_5[6], tap_5[7]);
        float2 _f32x2_mul_b_132 = make_float2(wf[6], wf[7]);
        float2 a2_27;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_27)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_131),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_132));
        a2_27 = fma_f32x2_rn_noftz(make_float2(tap_5[14], tap_5[15]),
                                   make_float2(wf[14], wf[15]), a2_27);
        a2_27 = fma_f32x2_rn_noftz(make_float2(tap_5[22], tap_5[23]),
                                   make_float2(wf[22], wf[23]), a2_27);
        a2_27 = fma_f32x2_rn_noftz(make_float2(tap_5[30], tap_5[31]),
                                   make_float2(wf[30], wf[31]), a2_27);
        float _tanh_133;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_133)
                     : "f"(a2_27.x));
        float _tanh_134;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_134)
                     : "f"(a2_27.y));
        float2 o2_27 =
            fma_f32x2_rn_noftz(a2_27, make_float2(_tanh_133, _tanh_134), a2_27);
        yv2_6[6] = o2_27.x;
        yv2_6[7] = o2_27.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_6[_lp * 2 + 0], yv2_6[_lp * 2 + 1 + 0]));
          yb_1[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) unsigned int pk2_7[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_135[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_135[0]), "=l"(_smem_raw_135[1])
            : "r"(sbase + 7168));
#else
        __int128_t _smem_raw_135;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_135)
                     : "r"(sbase + 7168));
#endif
        pk2_7[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_135)[0];
        pk2_7[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_135)[1];
        pk2_7[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_135)[2];
        pk2_7[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_135)[3];
        win[24] = __uint_as_float(pk2_7[0] << 16);
        win[25] = __uint_as_float(pk2_7[0] & 4294901760u);
        win[26] = __uint_as_float(pk2_7[1] << 16);
        win[27] = __uint_as_float(pk2_7[1] & 4294901760u);
        win[28] = __uint_as_float(pk2_7[2] << 16);
        win[29] = __uint_as_float(pk2_7[2] & 4294901760u);
        win[30] = __uint_as_float(pk2_7[3] << 16);
        win[31] = __uint_as_float(pk2_7[3] & 4294901760u);
        alignas(8) float yv2_7[8];
        alignas(8) float tap_6[32];
        tap_6[0] = win[0];
        tap_6[1] = win[1];
        tap_6[2] = win[2];
        tap_6[3] = win[3];
        tap_6[4] = win[4];
        tap_6[5] = win[5];
        tap_6[6] = win[6];
        tap_6[7] = win[7];
        tap_6[8] = win[8];
        tap_6[9] = win[9];
        tap_6[10] = win[10];
        tap_6[11] = win[11];
        tap_6[12] = win[12];
        tap_6[13] = win[13];
        tap_6[14] = win[14];
        tap_6[15] = win[15];
        tap_6[16] = win[16];
        tap_6[17] = win[17];
        tap_6[18] = win[18];
        tap_6[19] = win[19];
        tap_6[20] = win[20];
        tap_6[21] = win[21];
        tap_6[22] = win[22];
        tap_6[23] = win[23];
        tap_6[24] = win[24];
        tap_6[25] = win[25];
        tap_6[26] = win[26];
        tap_6[27] = win[27];
        tap_6[28] = win[28];
        tap_6[29] = win[29];
        tap_6[30] = win[30];
        tap_6[31] = win[31];
        float2 _f32x2_mul_a_136 = make_float2(tap_6[0], tap_6[1]);
        float2 _f32x2_mul_b_137 = make_float2(wf[0], wf[1]);
        float2 a2_28;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_28)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_136),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_137));
        a2_28 = fma_f32x2_rn_noftz(make_float2(tap_6[8], tap_6[9]),
                                   make_float2(wf[8], wf[9]), a2_28);
        a2_28 = fma_f32x2_rn_noftz(make_float2(tap_6[16], tap_6[17]),
                                   make_float2(wf[16], wf[17]), a2_28);
        a2_28 = fma_f32x2_rn_noftz(make_float2(tap_6[24], tap_6[25]),
                                   make_float2(wf[24], wf[25]), a2_28);
        float _tanh_138;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_138)
                     : "f"(a2_28.x));
        float _tanh_139;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_139)
                     : "f"(a2_28.y));
        float2 o2_28 =
            fma_f32x2_rn_noftz(a2_28, make_float2(_tanh_138, _tanh_139), a2_28);
        yv2_7[0] = o2_28.x;
        yv2_7[1] = o2_28.y;
        float2 _f32x2_mul_a_140 = make_float2(tap_6[2], tap_6[3]);
        float2 _f32x2_mul_b_141 = make_float2(wf[2], wf[3]);
        float2 a2_29;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_29)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_140),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_141));
        a2_29 = fma_f32x2_rn_noftz(make_float2(tap_6[10], tap_6[11]),
                                   make_float2(wf[10], wf[11]), a2_29);
        a2_29 = fma_f32x2_rn_noftz(make_float2(tap_6[18], tap_6[19]),
                                   make_float2(wf[18], wf[19]), a2_29);
        a2_29 = fma_f32x2_rn_noftz(make_float2(tap_6[26], tap_6[27]),
                                   make_float2(wf[26], wf[27]), a2_29);
        float _tanh_142;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_142)
                     : "f"(a2_29.x));
        float _tanh_143;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_143)
                     : "f"(a2_29.y));
        float2 o2_29 =
            fma_f32x2_rn_noftz(a2_29, make_float2(_tanh_142, _tanh_143), a2_29);
        yv2_7[2] = o2_29.x;
        yv2_7[3] = o2_29.y;
        float2 _f32x2_mul_a_144 = make_float2(tap_6[4], tap_6[5]);
        float2 _f32x2_mul_b_145 = make_float2(wf[4], wf[5]);
        float2 a2_30;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_30)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_144),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_145));
        a2_30 = fma_f32x2_rn_noftz(make_float2(tap_6[12], tap_6[13]),
                                   make_float2(wf[12], wf[13]), a2_30);
        a2_30 = fma_f32x2_rn_noftz(make_float2(tap_6[20], tap_6[21]),
                                   make_float2(wf[20], wf[21]), a2_30);
        a2_30 = fma_f32x2_rn_noftz(make_float2(tap_6[28], tap_6[29]),
                                   make_float2(wf[28], wf[29]), a2_30);
        float _tanh_146;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_146)
                     : "f"(a2_30.x));
        float _tanh_147;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_147)
                     : "f"(a2_30.y));
        float2 o2_30 =
            fma_f32x2_rn_noftz(a2_30, make_float2(_tanh_146, _tanh_147), a2_30);
        yv2_7[4] = o2_30.x;
        yv2_7[5] = o2_30.y;
        float2 _f32x2_mul_a_148 = make_float2(tap_6[6], tap_6[7]);
        float2 _f32x2_mul_b_149 = make_float2(wf[6], wf[7]);
        float2 a2_31;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_31)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_148),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_149));
        a2_31 = fma_f32x2_rn_noftz(make_float2(tap_6[14], tap_6[15]),
                                   make_float2(wf[14], wf[15]), a2_31);
        a2_31 = fma_f32x2_rn_noftz(make_float2(tap_6[22], tap_6[23]),
                                   make_float2(wf[22], wf[23]), a2_31);
        a2_31 = fma_f32x2_rn_noftz(make_float2(tap_6[30], tap_6[31]),
                                   make_float2(wf[30], wf[31]), a2_31);
        float _tanh_150;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_150)
                     : "f"(a2_31.x));
        float _tanh_151;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_151)
                     : "f"(a2_31.y));
        float2 o2_31 =
            fma_f32x2_rn_noftz(a2_31, make_float2(_tanh_150, _tanh_151), a2_31);
        yv2_7[6] = o2_31.x;
        yv2_7[7] = o2_31.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_7[_lp * 2 + 0], yv2_7[_lp * 2 + 1 + 0]));
          yb_1[_lp + 12] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(
            v + ((long long)(tb + 4) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_1)[0];
        reinterpret_cast<int4*>(
            v + ((long long)(tb + 4 + 1) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_1 + (4))[0];
        reinterpret_cast<int4*>(
            v + ((long long)(tb + 4 + 2) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_1 + (8))[0];
        reinterpret_cast<int4*>(
            v + ((long long)(tb + 4 + 3) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_1 + (12))[0];
      } else if (col < 90) {
        alignas(8) unsigned int yb_2[16];
        alignas(8) float ssv_2[4];
        alignas(8) unsigned int pk2_8[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_152[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_152[0]), "=l"(_smem_raw_152[1])
            : "r"(sbase));
#else
        __int128_t _smem_raw_152;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_152)
                     : "r"(sbase));
#endif
        pk2_8[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_152)[0];
        pk2_8[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_152)[1];
        pk2_8[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_152)[2];
        pk2_8[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_152)[3];
        win[0] = __uint_as_float(pk2_8[0] << 16);
        win[1] = __uint_as_float(pk2_8[0] & 4294901760u);
        win[2] = __uint_as_float(pk2_8[1] << 16);
        win[3] = __uint_as_float(pk2_8[1] & 4294901760u);
        win[4] = __uint_as_float(pk2_8[2] << 16);
        win[5] = __uint_as_float(pk2_8[2] & 4294901760u);
        win[6] = __uint_as_float(pk2_8[3] << 16);
        win[7] = __uint_as_float(pk2_8[3] & 4294901760u);
        alignas(8) float yv2_8[8];
        alignas(8) float tap_7[32];
        tap_7[0] = win[8];
        tap_7[1] = win[9];
        tap_7[2] = win[10];
        tap_7[3] = win[11];
        tap_7[4] = win[12];
        tap_7[5] = win[13];
        tap_7[6] = win[14];
        tap_7[7] = win[15];
        tap_7[8] = win[16];
        tap_7[9] = win[17];
        tap_7[10] = win[18];
        tap_7[11] = win[19];
        tap_7[12] = win[20];
        tap_7[13] = win[21];
        tap_7[14] = win[22];
        tap_7[15] = win[23];
        tap_7[16] = win[24];
        tap_7[17] = win[25];
        tap_7[18] = win[26];
        tap_7[19] = win[27];
        tap_7[20] = win[28];
        tap_7[21] = win[29];
        tap_7[22] = win[30];
        tap_7[23] = win[31];
        tap_7[24] = win[0];
        tap_7[25] = win[1];
        tap_7[26] = win[2];
        tap_7[27] = win[3];
        tap_7[28] = win[4];
        tap_7[29] = win[5];
        tap_7[30] = win[6];
        tap_7[31] = win[7];
        float2 _f32x2_mul_a_153 = make_float2(tap_7[0], tap_7[1]);
        float2 _f32x2_mul_b_154 = make_float2(wf[0], wf[1]);
        float2 a2_32;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_32)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_153),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_154));
        a2_32 = fma_f32x2_rn_noftz(make_float2(tap_7[8], tap_7[9]),
                                   make_float2(wf[8], wf[9]), a2_32);
        a2_32 = fma_f32x2_rn_noftz(make_float2(tap_7[16], tap_7[17]),
                                   make_float2(wf[16], wf[17]), a2_32);
        a2_32 = fma_f32x2_rn_noftz(make_float2(tap_7[24], tap_7[25]),
                                   make_float2(wf[24], wf[25]), a2_32);
        float _tanh_155;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_155)
                     : "f"(a2_32.x));
        float _tanh_156;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_156)
                     : "f"(a2_32.y));
        float2 o2_32 =
            fma_f32x2_rn_noftz(a2_32, make_float2(_tanh_155, _tanh_156), a2_32);
        yv2_8[0] = o2_32.x;
        yv2_8[1] = o2_32.y;
        float2 _f32x2_mul_a_157 = make_float2(tap_7[2], tap_7[3]);
        float2 _f32x2_mul_b_158 = make_float2(wf[2], wf[3]);
        float2 a2_33;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_33)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_157),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_158));
        a2_33 = fma_f32x2_rn_noftz(make_float2(tap_7[10], tap_7[11]),
                                   make_float2(wf[10], wf[11]), a2_33);
        a2_33 = fma_f32x2_rn_noftz(make_float2(tap_7[18], tap_7[19]),
                                   make_float2(wf[18], wf[19]), a2_33);
        a2_33 = fma_f32x2_rn_noftz(make_float2(tap_7[26], tap_7[27]),
                                   make_float2(wf[26], wf[27]), a2_33);
        float _tanh_159;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_159)
                     : "f"(a2_33.x));
        float _tanh_160;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_160)
                     : "f"(a2_33.y));
        float2 o2_33 =
            fma_f32x2_rn_noftz(a2_33, make_float2(_tanh_159, _tanh_160), a2_33);
        yv2_8[2] = o2_33.x;
        yv2_8[3] = o2_33.y;
        float2 _f32x2_mul_a_161 = make_float2(tap_7[4], tap_7[5]);
        float2 _f32x2_mul_b_162 = make_float2(wf[4], wf[5]);
        float2 a2_34;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_34)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_161),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_162));
        a2_34 = fma_f32x2_rn_noftz(make_float2(tap_7[12], tap_7[13]),
                                   make_float2(wf[12], wf[13]), a2_34);
        a2_34 = fma_f32x2_rn_noftz(make_float2(tap_7[20], tap_7[21]),
                                   make_float2(wf[20], wf[21]), a2_34);
        a2_34 = fma_f32x2_rn_noftz(make_float2(tap_7[28], tap_7[29]),
                                   make_float2(wf[28], wf[29]), a2_34);
        float _tanh_163;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_163)
                     : "f"(a2_34.x));
        float _tanh_164;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_164)
                     : "f"(a2_34.y));
        float2 o2_34 =
            fma_f32x2_rn_noftz(a2_34, make_float2(_tanh_163, _tanh_164), a2_34);
        yv2_8[4] = o2_34.x;
        yv2_8[5] = o2_34.y;
        float2 _f32x2_mul_a_165 = make_float2(tap_7[6], tap_7[7]);
        float2 _f32x2_mul_b_166 = make_float2(wf[6], wf[7]);
        float2 a2_35;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_35)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_165),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_166));
        a2_35 = fma_f32x2_rn_noftz(make_float2(tap_7[14], tap_7[15]),
                                   make_float2(wf[14], wf[15]), a2_35);
        a2_35 = fma_f32x2_rn_noftz(make_float2(tap_7[22], tap_7[23]),
                                   make_float2(wf[22], wf[23]), a2_35);
        a2_35 = fma_f32x2_rn_noftz(make_float2(tap_7[30], tap_7[31]),
                                   make_float2(wf[30], wf[31]), a2_35);
        float _tanh_167;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_167)
                     : "f"(a2_35.x));
        float _tanh_168;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_168)
                     : "f"(a2_35.y));
        float2 o2_35 =
            fma_f32x2_rn_noftz(a2_35, make_float2(_tanh_167, _tanh_168), a2_35);
        yv2_8[6] = o2_35.x;
        yv2_8[7] = o2_35.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_8[_lp * 2 + 0], yv2_8[_lp * 2 + 1 + 0]));
          yb_2[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr[8];
        yr[0] = __uint_as_float(yb_2[0] << 16);
        yr[1] = __uint_as_float(yb_2[0] & 4294901760u);
        yr[2] = __uint_as_float(yb_2[1] << 16);
        yr[3] = __uint_as_float(yb_2[1] & 4294901760u);
        yr[4] = __uint_as_float(yb_2[2] << 16);
        yr[5] = __uint_as_float(yb_2[2] & 4294901760u);
        yr[6] = __uint_as_float(yb_2[3] << 16);
        yr[7] = __uint_as_float(yb_2[3] & 4294901760u);
        float2 _f32x2_mul_a_169 = make_float2(yr[0], yr[1]);
        float2 _f32x2_mul_b_170 = make_float2(yr[0], yr[1]);
        float2 s2;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_169),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_170));
        s2 = fma_f32x2_rn_noftz(make_float2(yr[2], yr[3]),
                                make_float2(yr[2], yr[3]), s2);
        s2 = fma_f32x2_rn_noftz(make_float2(yr[4], yr[5]),
                                make_float2(yr[4], yr[5]), s2);
        s2 = fma_f32x2_rn_noftz(make_float2(yr[6], yr[7]),
                                make_float2(yr[6], yr[7]), s2);
        float _add_171;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_171) : "f"(s2.x), "f"(s2.y));
        ssv_2[0] = _add_171;
        alignas(8) unsigned int pk2_9[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_172[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_172[0]), "=l"(_smem_raw_172[1])
            : "r"(sbase + 1024));
#else
        __int128_t _smem_raw_172;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_172)
                     : "r"(sbase + 1024));
#endif
        pk2_9[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_172)[0];
        pk2_9[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_172)[1];
        pk2_9[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_172)[2];
        pk2_9[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_172)[3];
        win[8] = __uint_as_float(pk2_9[0] << 16);
        win[9] = __uint_as_float(pk2_9[0] & 4294901760u);
        win[10] = __uint_as_float(pk2_9[1] << 16);
        win[11] = __uint_as_float(pk2_9[1] & 4294901760u);
        win[12] = __uint_as_float(pk2_9[2] << 16);
        win[13] = __uint_as_float(pk2_9[2] & 4294901760u);
        win[14] = __uint_as_float(pk2_9[3] << 16);
        win[15] = __uint_as_float(pk2_9[3] & 4294901760u);
        alignas(8) float yv2_9[8];
        alignas(8) float tap_7_1[32];
        tap_7_1[0] = win[16];
        tap_7_1[1] = win[17];
        tap_7_1[2] = win[18];
        tap_7_1[3] = win[19];
        tap_7_1[4] = win[20];
        tap_7_1[5] = win[21];
        tap_7_1[6] = win[22];
        tap_7_1[7] = win[23];
        tap_7_1[8] = win[24];
        tap_7_1[9] = win[25];
        tap_7_1[10] = win[26];
        tap_7_1[11] = win[27];
        tap_7_1[12] = win[28];
        tap_7_1[13] = win[29];
        tap_7_1[14] = win[30];
        tap_7_1[15] = win[31];
        tap_7_1[16] = win[0];
        tap_7_1[17] = win[1];
        tap_7_1[18] = win[2];
        tap_7_1[19] = win[3];
        tap_7_1[20] = win[4];
        tap_7_1[21] = win[5];
        tap_7_1[22] = win[6];
        tap_7_1[23] = win[7];
        tap_7_1[24] = win[8];
        tap_7_1[25] = win[9];
        tap_7_1[26] = win[10];
        tap_7_1[27] = win[11];
        tap_7_1[28] = win[12];
        tap_7_1[29] = win[13];
        tap_7_1[30] = win[14];
        tap_7_1[31] = win[15];
        float2 _f32x2_mul_a_173 = make_float2(tap_7_1[0], tap_7_1[1]);
        float2 _f32x2_mul_b_174 = make_float2(wf[0], wf[1]);
        float2 a2_36;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_36)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_173),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_174));
        a2_36 = fma_f32x2_rn_noftz(make_float2(tap_7_1[8], tap_7_1[9]),
                                   make_float2(wf[8], wf[9]), a2_36);
        a2_36 = fma_f32x2_rn_noftz(make_float2(tap_7_1[16], tap_7_1[17]),
                                   make_float2(wf[16], wf[17]), a2_36);
        a2_36 = fma_f32x2_rn_noftz(make_float2(tap_7_1[24], tap_7_1[25]),
                                   make_float2(wf[24], wf[25]), a2_36);
        float _tanh_175;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_175)
                     : "f"(a2_36.x));
        float _tanh_176;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_176)
                     : "f"(a2_36.y));
        float2 o2_36 =
            fma_f32x2_rn_noftz(a2_36, make_float2(_tanh_175, _tanh_176), a2_36);
        yv2_9[0] = o2_36.x;
        yv2_9[1] = o2_36.y;
        float2 _f32x2_mul_a_177 = make_float2(tap_7_1[2], tap_7_1[3]);
        float2 _f32x2_mul_b_178 = make_float2(wf[2], wf[3]);
        float2 a2_37;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_37)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_177),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_178));
        a2_37 = fma_f32x2_rn_noftz(make_float2(tap_7_1[10], tap_7_1[11]),
                                   make_float2(wf[10], wf[11]), a2_37);
        a2_37 = fma_f32x2_rn_noftz(make_float2(tap_7_1[18], tap_7_1[19]),
                                   make_float2(wf[18], wf[19]), a2_37);
        a2_37 = fma_f32x2_rn_noftz(make_float2(tap_7_1[26], tap_7_1[27]),
                                   make_float2(wf[26], wf[27]), a2_37);
        float _tanh_179;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_179)
                     : "f"(a2_37.x));
        float _tanh_180;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_180)
                     : "f"(a2_37.y));
        float2 o2_37 =
            fma_f32x2_rn_noftz(a2_37, make_float2(_tanh_179, _tanh_180), a2_37);
        yv2_9[2] = o2_37.x;
        yv2_9[3] = o2_37.y;
        float2 _f32x2_mul_a_181 = make_float2(tap_7_1[4], tap_7_1[5]);
        float2 _f32x2_mul_b_182 = make_float2(wf[4], wf[5]);
        float2 a2_38;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_38)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_181),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_182));
        a2_38 = fma_f32x2_rn_noftz(make_float2(tap_7_1[12], tap_7_1[13]),
                                   make_float2(wf[12], wf[13]), a2_38);
        a2_38 = fma_f32x2_rn_noftz(make_float2(tap_7_1[20], tap_7_1[21]),
                                   make_float2(wf[20], wf[21]), a2_38);
        a2_38 = fma_f32x2_rn_noftz(make_float2(tap_7_1[28], tap_7_1[29]),
                                   make_float2(wf[28], wf[29]), a2_38);
        float _tanh_183;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_183)
                     : "f"(a2_38.x));
        float _tanh_184;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_184)
                     : "f"(a2_38.y));
        float2 o2_38 =
            fma_f32x2_rn_noftz(a2_38, make_float2(_tanh_183, _tanh_184), a2_38);
        yv2_9[4] = o2_38.x;
        yv2_9[5] = o2_38.y;
        float2 _f32x2_mul_a_185 = make_float2(tap_7_1[6], tap_7_1[7]);
        float2 _f32x2_mul_b_186 = make_float2(wf[6], wf[7]);
        float2 a2_39;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_39)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_185),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_186));
        a2_39 = fma_f32x2_rn_noftz(make_float2(tap_7_1[14], tap_7_1[15]),
                                   make_float2(wf[14], wf[15]), a2_39);
        a2_39 = fma_f32x2_rn_noftz(make_float2(tap_7_1[22], tap_7_1[23]),
                                   make_float2(wf[22], wf[23]), a2_39);
        a2_39 = fma_f32x2_rn_noftz(make_float2(tap_7_1[30], tap_7_1[31]),
                                   make_float2(wf[30], wf[31]), a2_39);
        float _tanh_187;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_187)
                     : "f"(a2_39.x));
        float _tanh_188;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_188)
                     : "f"(a2_39.y));
        float2 o2_39 =
            fma_f32x2_rn_noftz(a2_39, make_float2(_tanh_187, _tanh_188), a2_39);
        yv2_9[6] = o2_39.x;
        yv2_9[7] = o2_39.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_9[_lp * 2 + 0], yv2_9[_lp * 2 + 1 + 0]));
          yb_2[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_0[8];
        yr_0[0] = __uint_as_float(yb_2[4] << 16);
        yr_0[1] = __uint_as_float(yb_2[4] & 4294901760u);
        yr_0[2] = __uint_as_float(yb_2[5] << 16);
        yr_0[3] = __uint_as_float(yb_2[5] & 4294901760u);
        yr_0[4] = __uint_as_float(yb_2[6] << 16);
        yr_0[5] = __uint_as_float(yb_2[6] & 4294901760u);
        yr_0[6] = __uint_as_float(yb_2[7] << 16);
        yr_0[7] = __uint_as_float(yb_2[7] & 4294901760u);
        float2 _f32x2_mul_a_189 = make_float2(yr_0[0], yr_0[1]);
        float2 _f32x2_mul_b_190 = make_float2(yr_0[0], yr_0[1]);
        float2 s2_0;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_0)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_189),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_190));
        s2_0 = fma_f32x2_rn_noftz(make_float2(yr_0[2], yr_0[3]),
                                  make_float2(yr_0[2], yr_0[3]), s2_0);
        s2_0 = fma_f32x2_rn_noftz(make_float2(yr_0[4], yr_0[5]),
                                  make_float2(yr_0[4], yr_0[5]), s2_0);
        s2_0 = fma_f32x2_rn_noftz(make_float2(yr_0[6], yr_0[7]),
                                  make_float2(yr_0[6], yr_0[7]), s2_0);
        float _add_191;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_191)
            : "f"(s2_0.x), "f"(s2_0.y));
        ssv_2[1] = _add_191;
        alignas(8) unsigned int pk2_10[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_192[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_192[0]), "=l"(_smem_raw_192[1])
            : "r"(sbase + 2048));
#else
        __int128_t _smem_raw_192;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_192)
                     : "r"(sbase + 2048));
#endif
        pk2_10[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_192)[0];
        pk2_10[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_192)[1];
        pk2_10[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_192)[2];
        pk2_10[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_192)[3];
        win[16] = __uint_as_float(pk2_10[0] << 16);
        win[17] = __uint_as_float(pk2_10[0] & 4294901760u);
        win[18] = __uint_as_float(pk2_10[1] << 16);
        win[19] = __uint_as_float(pk2_10[1] & 4294901760u);
        win[20] = __uint_as_float(pk2_10[2] << 16);
        win[21] = __uint_as_float(pk2_10[2] & 4294901760u);
        win[22] = __uint_as_float(pk2_10[3] << 16);
        win[23] = __uint_as_float(pk2_10[3] & 4294901760u);
        alignas(8) float yv2_10[8];
        alignas(8) float tap_8[32];
        tap_8[0] = win[24];
        tap_8[1] = win[25];
        tap_8[2] = win[26];
        tap_8[3] = win[27];
        tap_8[4] = win[28];
        tap_8[5] = win[29];
        tap_8[6] = win[30];
        tap_8[7] = win[31];
        tap_8[8] = win[0];
        tap_8[9] = win[1];
        tap_8[10] = win[2];
        tap_8[11] = win[3];
        tap_8[12] = win[4];
        tap_8[13] = win[5];
        tap_8[14] = win[6];
        tap_8[15] = win[7];
        tap_8[16] = win[8];
        tap_8[17] = win[9];
        tap_8[18] = win[10];
        tap_8[19] = win[11];
        tap_8[20] = win[12];
        tap_8[21] = win[13];
        tap_8[22] = win[14];
        tap_8[23] = win[15];
        tap_8[24] = win[16];
        tap_8[25] = win[17];
        tap_8[26] = win[18];
        tap_8[27] = win[19];
        tap_8[28] = win[20];
        tap_8[29] = win[21];
        tap_8[30] = win[22];
        tap_8[31] = win[23];
        float2 _f32x2_mul_a_193 = make_float2(tap_8[0], tap_8[1]);
        float2 _f32x2_mul_b_194 = make_float2(wf[0], wf[1]);
        float2 a2_40;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_40)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_193),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_194));
        a2_40 = fma_f32x2_rn_noftz(make_float2(tap_8[8], tap_8[9]),
                                   make_float2(wf[8], wf[9]), a2_40);
        a2_40 = fma_f32x2_rn_noftz(make_float2(tap_8[16], tap_8[17]),
                                   make_float2(wf[16], wf[17]), a2_40);
        a2_40 = fma_f32x2_rn_noftz(make_float2(tap_8[24], tap_8[25]),
                                   make_float2(wf[24], wf[25]), a2_40);
        float _tanh_195;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_195)
                     : "f"(a2_40.x));
        float _tanh_196;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_196)
                     : "f"(a2_40.y));
        float2 o2_40 =
            fma_f32x2_rn_noftz(a2_40, make_float2(_tanh_195, _tanh_196), a2_40);
        yv2_10[0] = o2_40.x;
        yv2_10[1] = o2_40.y;
        float2 _f32x2_mul_a_197 = make_float2(tap_8[2], tap_8[3]);
        float2 _f32x2_mul_b_198 = make_float2(wf[2], wf[3]);
        float2 a2_41;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_41)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_197),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_198));
        a2_41 = fma_f32x2_rn_noftz(make_float2(tap_8[10], tap_8[11]),
                                   make_float2(wf[10], wf[11]), a2_41);
        a2_41 = fma_f32x2_rn_noftz(make_float2(tap_8[18], tap_8[19]),
                                   make_float2(wf[18], wf[19]), a2_41);
        a2_41 = fma_f32x2_rn_noftz(make_float2(tap_8[26], tap_8[27]),
                                   make_float2(wf[26], wf[27]), a2_41);
        float _tanh_199;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_199)
                     : "f"(a2_41.x));
        float _tanh_200;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_200)
                     : "f"(a2_41.y));
        float2 o2_41 =
            fma_f32x2_rn_noftz(a2_41, make_float2(_tanh_199, _tanh_200), a2_41);
        yv2_10[2] = o2_41.x;
        yv2_10[3] = o2_41.y;
        float2 _f32x2_mul_a_201 = make_float2(tap_8[4], tap_8[5]);
        float2 _f32x2_mul_b_202 = make_float2(wf[4], wf[5]);
        float2 a2_42;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_42)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_201),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_202));
        a2_42 = fma_f32x2_rn_noftz(make_float2(tap_8[12], tap_8[13]),
                                   make_float2(wf[12], wf[13]), a2_42);
        a2_42 = fma_f32x2_rn_noftz(make_float2(tap_8[20], tap_8[21]),
                                   make_float2(wf[20], wf[21]), a2_42);
        a2_42 = fma_f32x2_rn_noftz(make_float2(tap_8[28], tap_8[29]),
                                   make_float2(wf[28], wf[29]), a2_42);
        float _tanh_203;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_203)
                     : "f"(a2_42.x));
        float _tanh_204;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_204)
                     : "f"(a2_42.y));
        float2 o2_42 =
            fma_f32x2_rn_noftz(a2_42, make_float2(_tanh_203, _tanh_204), a2_42);
        yv2_10[4] = o2_42.x;
        yv2_10[5] = o2_42.y;
        float2 _f32x2_mul_a_205 = make_float2(tap_8[6], tap_8[7]);
        float2 _f32x2_mul_b_206 = make_float2(wf[6], wf[7]);
        float2 a2_43;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_43)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_205),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_206));
        a2_43 = fma_f32x2_rn_noftz(make_float2(tap_8[14], tap_8[15]),
                                   make_float2(wf[14], wf[15]), a2_43);
        a2_43 = fma_f32x2_rn_noftz(make_float2(tap_8[22], tap_8[23]),
                                   make_float2(wf[22], wf[23]), a2_43);
        a2_43 = fma_f32x2_rn_noftz(make_float2(tap_8[30], tap_8[31]),
                                   make_float2(wf[30], wf[31]), a2_43);
        float _tanh_207;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_207)
                     : "f"(a2_43.x));
        float _tanh_208;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_208)
                     : "f"(a2_43.y));
        float2 o2_43 =
            fma_f32x2_rn_noftz(a2_43, make_float2(_tanh_207, _tanh_208), a2_43);
        yv2_10[6] = o2_43.x;
        yv2_10[7] = o2_43.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_10[_lp * 2 + 0], yv2_10[_lp * 2 + 1 + 0]));
          yb_2[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_1[8];
        yr_1[0] = __uint_as_float(yb_2[8] << 16);
        yr_1[1] = __uint_as_float(yb_2[8] & 4294901760u);
        yr_1[2] = __uint_as_float(yb_2[9] << 16);
        yr_1[3] = __uint_as_float(yb_2[9] & 4294901760u);
        yr_1[4] = __uint_as_float(yb_2[10] << 16);
        yr_1[5] = __uint_as_float(yb_2[10] & 4294901760u);
        yr_1[6] = __uint_as_float(yb_2[11] << 16);
        yr_1[7] = __uint_as_float(yb_2[11] & 4294901760u);
        float2 _f32x2_mul_a_209 = make_float2(yr_1[0], yr_1[1]);
        float2 _f32x2_mul_b_210 = make_float2(yr_1[0], yr_1[1]);
        float2 s2_1;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_1)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_209),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_210));
        s2_1 = fma_f32x2_rn_noftz(make_float2(yr_1[2], yr_1[3]),
                                  make_float2(yr_1[2], yr_1[3]), s2_1);
        s2_1 = fma_f32x2_rn_noftz(make_float2(yr_1[4], yr_1[5]),
                                  make_float2(yr_1[4], yr_1[5]), s2_1);
        s2_1 = fma_f32x2_rn_noftz(make_float2(yr_1[6], yr_1[7]),
                                  make_float2(yr_1[6], yr_1[7]), s2_1);
        float _add_211;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_211)
            : "f"(s2_1.x), "f"(s2_1.y));
        ssv_2[2] = _add_211;
        alignas(8) unsigned int pk2_11[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_212[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_212[0]), "=l"(_smem_raw_212[1])
            : "r"(sbase + 3072));
#else
        __int128_t _smem_raw_212;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_212)
                     : "r"(sbase + 3072));
#endif
        pk2_11[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_212)[0];
        pk2_11[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_212)[1];
        pk2_11[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_212)[2];
        pk2_11[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_212)[3];
        win[24] = __uint_as_float(pk2_11[0] << 16);
        win[25] = __uint_as_float(pk2_11[0] & 4294901760u);
        win[26] = __uint_as_float(pk2_11[1] << 16);
        win[27] = __uint_as_float(pk2_11[1] & 4294901760u);
        win[28] = __uint_as_float(pk2_11[2] << 16);
        win[29] = __uint_as_float(pk2_11[2] & 4294901760u);
        win[30] = __uint_as_float(pk2_11[3] << 16);
        win[31] = __uint_as_float(pk2_11[3] & 4294901760u);
        alignas(8) float yv2_11[8];
        alignas(8) float tap_9[32];
        tap_9[0] = win[0];
        tap_9[1] = win[1];
        tap_9[2] = win[2];
        tap_9[3] = win[3];
        tap_9[4] = win[4];
        tap_9[5] = win[5];
        tap_9[6] = win[6];
        tap_9[7] = win[7];
        tap_9[8] = win[8];
        tap_9[9] = win[9];
        tap_9[10] = win[10];
        tap_9[11] = win[11];
        tap_9[12] = win[12];
        tap_9[13] = win[13];
        tap_9[14] = win[14];
        tap_9[15] = win[15];
        tap_9[16] = win[16];
        tap_9[17] = win[17];
        tap_9[18] = win[18];
        tap_9[19] = win[19];
        tap_9[20] = win[20];
        tap_9[21] = win[21];
        tap_9[22] = win[22];
        tap_9[23] = win[23];
        tap_9[24] = win[24];
        tap_9[25] = win[25];
        tap_9[26] = win[26];
        tap_9[27] = win[27];
        tap_9[28] = win[28];
        tap_9[29] = win[29];
        tap_9[30] = win[30];
        tap_9[31] = win[31];
        float2 _f32x2_mul_a_213 = make_float2(tap_9[0], tap_9[1]);
        float2 _f32x2_mul_b_214 = make_float2(wf[0], wf[1]);
        float2 a2_44;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_44)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_213),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_214));
        a2_44 = fma_f32x2_rn_noftz(make_float2(tap_9[8], tap_9[9]),
                                   make_float2(wf[8], wf[9]), a2_44);
        a2_44 = fma_f32x2_rn_noftz(make_float2(tap_9[16], tap_9[17]),
                                   make_float2(wf[16], wf[17]), a2_44);
        a2_44 = fma_f32x2_rn_noftz(make_float2(tap_9[24], tap_9[25]),
                                   make_float2(wf[24], wf[25]), a2_44);
        float _tanh_215;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_215)
                     : "f"(a2_44.x));
        float _tanh_216;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_216)
                     : "f"(a2_44.y));
        float2 o2_44 =
            fma_f32x2_rn_noftz(a2_44, make_float2(_tanh_215, _tanh_216), a2_44);
        yv2_11[0] = o2_44.x;
        yv2_11[1] = o2_44.y;
        float2 _f32x2_mul_a_217 = make_float2(tap_9[2], tap_9[3]);
        float2 _f32x2_mul_b_218 = make_float2(wf[2], wf[3]);
        float2 a2_45;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_45)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_217),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_218));
        a2_45 = fma_f32x2_rn_noftz(make_float2(tap_9[10], tap_9[11]),
                                   make_float2(wf[10], wf[11]), a2_45);
        a2_45 = fma_f32x2_rn_noftz(make_float2(tap_9[18], tap_9[19]),
                                   make_float2(wf[18], wf[19]), a2_45);
        a2_45 = fma_f32x2_rn_noftz(make_float2(tap_9[26], tap_9[27]),
                                   make_float2(wf[26], wf[27]), a2_45);
        float _tanh_219;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_219)
                     : "f"(a2_45.x));
        float _tanh_220;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_220)
                     : "f"(a2_45.y));
        float2 o2_45 =
            fma_f32x2_rn_noftz(a2_45, make_float2(_tanh_219, _tanh_220), a2_45);
        yv2_11[2] = o2_45.x;
        yv2_11[3] = o2_45.y;
        float2 _f32x2_mul_a_221 = make_float2(tap_9[4], tap_9[5]);
        float2 _f32x2_mul_b_222 = make_float2(wf[4], wf[5]);
        float2 a2_46;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_46)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_221),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_222));
        a2_46 = fma_f32x2_rn_noftz(make_float2(tap_9[12], tap_9[13]),
                                   make_float2(wf[12], wf[13]), a2_46);
        a2_46 = fma_f32x2_rn_noftz(make_float2(tap_9[20], tap_9[21]),
                                   make_float2(wf[20], wf[21]), a2_46);
        a2_46 = fma_f32x2_rn_noftz(make_float2(tap_9[28], tap_9[29]),
                                   make_float2(wf[28], wf[29]), a2_46);
        float _tanh_223;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_223)
                     : "f"(a2_46.x));
        float _tanh_224;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_224)
                     : "f"(a2_46.y));
        float2 o2_46 =
            fma_f32x2_rn_noftz(a2_46, make_float2(_tanh_223, _tanh_224), a2_46);
        yv2_11[4] = o2_46.x;
        yv2_11[5] = o2_46.y;
        float2 _f32x2_mul_a_225 = make_float2(tap_9[6], tap_9[7]);
        float2 _f32x2_mul_b_226 = make_float2(wf[6], wf[7]);
        float2 a2_47;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_47)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_225),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_226));
        a2_47 = fma_f32x2_rn_noftz(make_float2(tap_9[14], tap_9[15]),
                                   make_float2(wf[14], wf[15]), a2_47);
        a2_47 = fma_f32x2_rn_noftz(make_float2(tap_9[22], tap_9[23]),
                                   make_float2(wf[22], wf[23]), a2_47);
        a2_47 = fma_f32x2_rn_noftz(make_float2(tap_9[30], tap_9[31]),
                                   make_float2(wf[30], wf[31]), a2_47);
        float _tanh_227;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_227)
                     : "f"(a2_47.x));
        float _tanh_228;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_228)
                     : "f"(a2_47.y));
        float2 o2_47 =
            fma_f32x2_rn_noftz(a2_47, make_float2(_tanh_227, _tanh_228), a2_47);
        yv2_11[6] = o2_47.x;
        yv2_11[7] = o2_47.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_11[_lp * 2 + 0], yv2_11[_lp * 2 + 1 + 0]));
          yb_2[_lp + 12] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_2[8];
        yr_2[0] = __uint_as_float(yb_2[12] << 16);
        yr_2[1] = __uint_as_float(yb_2[12] & 4294901760u);
        yr_2[2] = __uint_as_float(yb_2[13] << 16);
        yr_2[3] = __uint_as_float(yb_2[13] & 4294901760u);
        yr_2[4] = __uint_as_float(yb_2[14] << 16);
        yr_2[5] = __uint_as_float(yb_2[14] & 4294901760u);
        yr_2[6] = __uint_as_float(yb_2[15] << 16);
        yr_2[7] = __uint_as_float(yb_2[15] & 4294901760u);
        float2 _f32x2_mul_a_229 = make_float2(yr_2[0], yr_2[1]);
        float2 _f32x2_mul_b_230 = make_float2(yr_2[0], yr_2[1]);
        float2 s2_2;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_2)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_229),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_230));
        s2_2 = fma_f32x2_rn_noftz(make_float2(yr_2[2], yr_2[3]),
                                  make_float2(yr_2[2], yr_2[3]), s2_2);
        s2_2 = fma_f32x2_rn_noftz(make_float2(yr_2[4], yr_2[5]),
                                  make_float2(yr_2[4], yr_2[5]), s2_2);
        s2_2 = fma_f32x2_rn_noftz(make_float2(yr_2[6], yr_2[7]),
                                  make_float2(yr_2[6], yr_2[7]), s2_2);
        float _add_231;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_231)
            : "f"(s2_2.x), "f"(s2_2.y));
        ssv_2[3] = _add_231;
        alignas(8) float rsv[4];
        alignas(8) float vals[4];
        vals[0] = ssv_2[0];
        vals[1] = ssv_2[1];
        vals[2] = ssv_2[2];
        vals[3] = ssv_2[3];
        int hi_36 = lane_1 & 8;
        float send_0 = ((hi_36 != 0) ? vals[0] : vals[2]);
        float keep_0 = ((hi_36 != 0) ? vals[2] : vals[0]);
        float _shfl_xor_sync_233 = __shfl_xor_sync(0xFFFFFFFF, send_0, 8);
        float _add_232;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_232)
            : "f"(keep_0), "f"(_shfl_xor_sync_233));
        vals[0] = _add_232;
        float send_1 = ((hi_36 != 0) ? vals[1] : vals[3]);
        float keep_1 = ((hi_36 != 0) ? vals[3] : vals[1]);
        float _shfl_xor_sync_235 = __shfl_xor_sync(0xFFFFFFFF, send_1, 8);
        float _add_234;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_234)
            : "f"(keep_1), "f"(_shfl_xor_sync_235));
        vals[1] = _add_234;
        int hi_37 = lane_1 & 4;
        float send_2 = ((hi_37 != 0) ? vals[0] : vals[1]);
        float keep_2 = ((hi_37 != 0) ? vals[1] : vals[0]);
        float _shfl_xor_sync_237 = __shfl_xor_sync(0xFFFFFFFF, send_2, 4);
        float _add_236;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_236)
            : "f"(keep_2), "f"(_shfl_xor_sync_237));
        vals[0] = _add_236;
        float _shfl_xor_sync_239 = __shfl_xor_sync(0xFFFFFFFF, vals[0], 2);
        float _add_238;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_238)
            : "f"(vals[0]), "f"(_shfl_xor_sync_239));
        vals[0] = _add_238;
        float _shfl_xor_sync_241 = __shfl_xor_sync(0xFFFFFFFF, vals[0], 1);
        float _add_240;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_240)
            : "f"(vals[0]), "f"(_shfl_xor_sync_241));
        vals[0] = _add_240;
        float _add_242;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_242)
            : "f"(vals[0]), "f"(1e-06f));
        float rs;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs) : "f"(_add_242));
        float _shfl_sync_243 = __shfl_sync(0xFFFFFFFF, rs, lane_1 & 16);
        rsv[0] = _shfl_sync_243;
        float _shfl_sync_244 = __shfl_sync(0xFFFFFFFF, rs, (lane_1 & 16) + 4);
        rsv[1] = _shfl_sync_244;
        float _shfl_sync_245 = __shfl_sync(0xFFFFFFFF, rs, (lane_1 & 16) + 8);
        rsv[2] = _shfl_sync_245;
        float _shfl_sync_246 = __shfl_sync(0xFFFFFFFF, rs, (lane_1 & 16) + 12);
        rsv[3] = _shfl_sync_246;
        alignas(8) unsigned int ob[16];
        alignas(8) float on_0[8];
        float2 _f32x2_mul_a_247 =
            make_float2(__uint_as_float(yb_2[0] << 16),
                        __uint_as_float(yb_2[0] & 4294901760u));
        float2 _f32x2_mul_b_248 = make_float2(rsv[0], rsv[0]);
        float2 n2_0;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_0)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_247),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_248));
        on_0[0] = n2_0.x;
        on_0[1] = n2_0.y;
        float2 _f32x2_mul_a_249 =
            make_float2(__uint_as_float(yb_2[1] << 16),
                        __uint_as_float(yb_2[1] & 4294901760u));
        float2 _f32x2_mul_b_250 = make_float2(rsv[0], rsv[0]);
        float2 n2_1;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_1)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_249),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_250));
        on_0[2] = n2_1.x;
        on_0[3] = n2_1.y;
        float2 _f32x2_mul_a_251 =
            make_float2(__uint_as_float(yb_2[2] << 16),
                        __uint_as_float(yb_2[2] & 4294901760u));
        float2 _f32x2_mul_b_252 = make_float2(rsv[0], rsv[0]);
        float2 n2_2;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_2)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_251),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_252));
        on_0[4] = n2_2.x;
        on_0[5] = n2_2.y;
        float2 _f32x2_mul_a_253 =
            make_float2(__uint_as_float(yb_2[3] << 16),
                        __uint_as_float(yb_2[3] & 4294901760u));
        float2 _f32x2_mul_b_254 = make_float2(rsv[0], rsv[0]);
        float2 n2_3;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_3)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_253),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_254));
        on_0[6] = n2_3.x;
        on_0[7] = n2_3.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_0[_lp * 2 + 0], on_0[_lp * 2 + 1 + 0]));
          ob[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_1[8];
        float2 _f32x2_mul_a_255 =
            make_float2(__uint_as_float(yb_2[4] << 16),
                        __uint_as_float(yb_2[4] & 4294901760u));
        float2 _f32x2_mul_b_256 = make_float2(rsv[1], rsv[1]);
        float2 n2_4;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_4)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_255),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_256));
        on_1[0] = n2_4.x;
        on_1[1] = n2_4.y;
        float2 _f32x2_mul_a_257 =
            make_float2(__uint_as_float(yb_2[5] << 16),
                        __uint_as_float(yb_2[5] & 4294901760u));
        float2 _f32x2_mul_b_258 = make_float2(rsv[1], rsv[1]);
        float2 n2_5;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_5)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_257),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_258));
        on_1[2] = n2_5.x;
        on_1[3] = n2_5.y;
        float2 _f32x2_mul_a_259 =
            make_float2(__uint_as_float(yb_2[6] << 16),
                        __uint_as_float(yb_2[6] & 4294901760u));
        float2 _f32x2_mul_b_260 = make_float2(rsv[1], rsv[1]);
        float2 n2_6;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_6)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_259),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_260));
        on_1[4] = n2_6.x;
        on_1[5] = n2_6.y;
        float2 _f32x2_mul_a_261 =
            make_float2(__uint_as_float(yb_2[7] << 16),
                        __uint_as_float(yb_2[7] & 4294901760u));
        float2 _f32x2_mul_b_262 = make_float2(rsv[1], rsv[1]);
        float2 n2_7;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_7)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_261),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_262));
        on_1[6] = n2_7.x;
        on_1[7] = n2_7.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_1[_lp * 2 + 0], on_1[_lp * 2 + 1 + 0]));
          ob[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_2[8];
        float2 _f32x2_mul_a_263 =
            make_float2(__uint_as_float(yb_2[8] << 16),
                        __uint_as_float(yb_2[8] & 4294901760u));
        float2 _f32x2_mul_b_264 = make_float2(rsv[2], rsv[2]);
        float2 n2_8;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_8)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_263),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_264));
        on_2[0] = n2_8.x;
        on_2[1] = n2_8.y;
        float2 _f32x2_mul_a_265 =
            make_float2(__uint_as_float(yb_2[9] << 16),
                        __uint_as_float(yb_2[9] & 4294901760u));
        float2 _f32x2_mul_b_266 = make_float2(rsv[2], rsv[2]);
        float2 n2_9;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_9)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_265),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_266));
        on_2[2] = n2_9.x;
        on_2[3] = n2_9.y;
        float2 _f32x2_mul_a_267 =
            make_float2(__uint_as_float(yb_2[10] << 16),
                        __uint_as_float(yb_2[10] & 4294901760u));
        float2 _f32x2_mul_b_268 = make_float2(rsv[2], rsv[2]);
        float2 n2_10;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_10)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_267),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_268));
        on_2[4] = n2_10.x;
        on_2[5] = n2_10.y;
        float2 _f32x2_mul_a_269 =
            make_float2(__uint_as_float(yb_2[11] << 16),
                        __uint_as_float(yb_2[11] & 4294901760u));
        float2 _f32x2_mul_b_270 = make_float2(rsv[2], rsv[2]);
        float2 n2_11;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_11)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_269),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_270));
        on_2[6] = n2_11.x;
        on_2[7] = n2_11.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_2[_lp * 2 + 0], on_2[_lp * 2 + 1 + 0]));
          ob[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_3[8];
        float2 _f32x2_mul_a_271 =
            make_float2(__uint_as_float(yb_2[12] << 16),
                        __uint_as_float(yb_2[12] & 4294901760u));
        float2 _f32x2_mul_b_272 = make_float2(rsv[3], rsv[3]);
        float2 n2_12;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_12)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_271),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_272));
        on_3[0] = n2_12.x;
        on_3[1] = n2_12.y;
        float2 _f32x2_mul_a_273 =
            make_float2(__uint_as_float(yb_2[13] << 16),
                        __uint_as_float(yb_2[13] & 4294901760u));
        float2 _f32x2_mul_b_274 = make_float2(rsv[3], rsv[3]);
        float2 n2_13;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_13)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_273),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_274));
        on_3[2] = n2_13.x;
        on_3[3] = n2_13.y;
        float2 _f32x2_mul_a_275 =
            make_float2(__uint_as_float(yb_2[14] << 16),
                        __uint_as_float(yb_2[14] & 4294901760u));
        float2 _f32x2_mul_b_276 = make_float2(rsv[3], rsv[3]);
        float2 n2_14;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_14)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_275),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_276));
        on_3[4] = n2_14.x;
        on_3[5] = n2_14.y;
        float2 _f32x2_mul_a_277 =
            make_float2(__uint_as_float(yb_2[15] << 16),
                        __uint_as_float(yb_2[15] & 4294901760u));
        float2 _f32x2_mul_b_278 = make_float2(rsv[3], rsv[3]);
        float2 n2_15;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_15)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_277),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_278));
        on_3[6] = n2_15.x;
        on_3[7] = n2_15.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_3[_lp * 2 + 0], on_3[_lp * 2 + 1 + 0]));
          ob[_lp + 12] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(
            k + ((long long)tb * 15360ll + (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob)[0];
        reinterpret_cast<int4*>(
            k + ((long long)(tb + 1) * 15360ll + (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob + (4))[0];
        reinterpret_cast<int4*>(
            k + ((long long)(tb + 2) * 15360ll + (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob + (8))[0];
        reinterpret_cast<int4*>(
            k + ((long long)(tb + 3) * 15360ll + (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob + (12))[0];
        alignas(8) unsigned int yb_3[16];
        alignas(8) float ssv_3[4];
        alignas(8) unsigned int pk2_12[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_279[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_279[0]), "=l"(_smem_raw_279[1])
            : "r"(sbase + 4096));
#else
        __int128_t _smem_raw_279;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_279)
                     : "r"(sbase + 4096));
#endif
        pk2_12[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_279)[0];
        pk2_12[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_279)[1];
        pk2_12[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_279)[2];
        pk2_12[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_279)[3];
        win[0] = __uint_as_float(pk2_12[0] << 16);
        win[1] = __uint_as_float(pk2_12[0] & 4294901760u);
        win[2] = __uint_as_float(pk2_12[1] << 16);
        win[3] = __uint_as_float(pk2_12[1] & 4294901760u);
        win[4] = __uint_as_float(pk2_12[2] << 16);
        win[5] = __uint_as_float(pk2_12[2] & 4294901760u);
        win[6] = __uint_as_float(pk2_12[3] << 16);
        win[7] = __uint_as_float(pk2_12[3] & 4294901760u);
        alignas(8) float yv2_12[8];
        alignas(8) float tap_10[32];
        tap_10[0] = win[8];
        tap_10[1] = win[9];
        tap_10[2] = win[10];
        tap_10[3] = win[11];
        tap_10[4] = win[12];
        tap_10[5] = win[13];
        tap_10[6] = win[14];
        tap_10[7] = win[15];
        tap_10[8] = win[16];
        tap_10[9] = win[17];
        tap_10[10] = win[18];
        tap_10[11] = win[19];
        tap_10[12] = win[20];
        tap_10[13] = win[21];
        tap_10[14] = win[22];
        tap_10[15] = win[23];
        tap_10[16] = win[24];
        tap_10[17] = win[25];
        tap_10[18] = win[26];
        tap_10[19] = win[27];
        tap_10[20] = win[28];
        tap_10[21] = win[29];
        tap_10[22] = win[30];
        tap_10[23] = win[31];
        tap_10[24] = win[0];
        tap_10[25] = win[1];
        tap_10[26] = win[2];
        tap_10[27] = win[3];
        tap_10[28] = win[4];
        tap_10[29] = win[5];
        tap_10[30] = win[6];
        tap_10[31] = win[7];
        float2 _f32x2_mul_a_280 = make_float2(tap_10[0], tap_10[1]);
        float2 _f32x2_mul_b_281 = make_float2(wf[0], wf[1]);
        float2 a2_48;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_48)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_280),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_281));
        a2_48 = fma_f32x2_rn_noftz(make_float2(tap_10[8], tap_10[9]),
                                   make_float2(wf[8], wf[9]), a2_48);
        a2_48 = fma_f32x2_rn_noftz(make_float2(tap_10[16], tap_10[17]),
                                   make_float2(wf[16], wf[17]), a2_48);
        a2_48 = fma_f32x2_rn_noftz(make_float2(tap_10[24], tap_10[25]),
                                   make_float2(wf[24], wf[25]), a2_48);
        float _tanh_282;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_282)
                     : "f"(a2_48.x));
        float _tanh_283;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_283)
                     : "f"(a2_48.y));
        float2 o2_48 =
            fma_f32x2_rn_noftz(a2_48, make_float2(_tanh_282, _tanh_283), a2_48);
        yv2_12[0] = o2_48.x;
        yv2_12[1] = o2_48.y;
        float2 _f32x2_mul_a_284 = make_float2(tap_10[2], tap_10[3]);
        float2 _f32x2_mul_b_285 = make_float2(wf[2], wf[3]);
        float2 a2_49;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_49)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_284),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_285));
        a2_49 = fma_f32x2_rn_noftz(make_float2(tap_10[10], tap_10[11]),
                                   make_float2(wf[10], wf[11]), a2_49);
        a2_49 = fma_f32x2_rn_noftz(make_float2(tap_10[18], tap_10[19]),
                                   make_float2(wf[18], wf[19]), a2_49);
        a2_49 = fma_f32x2_rn_noftz(make_float2(tap_10[26], tap_10[27]),
                                   make_float2(wf[26], wf[27]), a2_49);
        float _tanh_286;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_286)
                     : "f"(a2_49.x));
        float _tanh_287;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_287)
                     : "f"(a2_49.y));
        float2 o2_49 =
            fma_f32x2_rn_noftz(a2_49, make_float2(_tanh_286, _tanh_287), a2_49);
        yv2_12[2] = o2_49.x;
        yv2_12[3] = o2_49.y;
        float2 _f32x2_mul_a_288 = make_float2(tap_10[4], tap_10[5]);
        float2 _f32x2_mul_b_289 = make_float2(wf[4], wf[5]);
        float2 a2_50;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_50)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_288),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_289));
        a2_50 = fma_f32x2_rn_noftz(make_float2(tap_10[12], tap_10[13]),
                                   make_float2(wf[12], wf[13]), a2_50);
        a2_50 = fma_f32x2_rn_noftz(make_float2(tap_10[20], tap_10[21]),
                                   make_float2(wf[20], wf[21]), a2_50);
        a2_50 = fma_f32x2_rn_noftz(make_float2(tap_10[28], tap_10[29]),
                                   make_float2(wf[28], wf[29]), a2_50);
        float _tanh_290;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_290)
                     : "f"(a2_50.x));
        float _tanh_291;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_291)
                     : "f"(a2_50.y));
        float2 o2_50 =
            fma_f32x2_rn_noftz(a2_50, make_float2(_tanh_290, _tanh_291), a2_50);
        yv2_12[4] = o2_50.x;
        yv2_12[5] = o2_50.y;
        float2 _f32x2_mul_a_292 = make_float2(tap_10[6], tap_10[7]);
        float2 _f32x2_mul_b_293 = make_float2(wf[6], wf[7]);
        float2 a2_51;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_51)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_292),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_293));
        a2_51 = fma_f32x2_rn_noftz(make_float2(tap_10[14], tap_10[15]),
                                   make_float2(wf[14], wf[15]), a2_51);
        a2_51 = fma_f32x2_rn_noftz(make_float2(tap_10[22], tap_10[23]),
                                   make_float2(wf[22], wf[23]), a2_51);
        a2_51 = fma_f32x2_rn_noftz(make_float2(tap_10[30], tap_10[31]),
                                   make_float2(wf[30], wf[31]), a2_51);
        float _tanh_294;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_294)
                     : "f"(a2_51.x));
        float _tanh_295;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_295)
                     : "f"(a2_51.y));
        float2 o2_51 =
            fma_f32x2_rn_noftz(a2_51, make_float2(_tanh_294, _tanh_295), a2_51);
        yv2_12[6] = o2_51.x;
        yv2_12[7] = o2_51.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_12[_lp * 2 + 0], yv2_12[_lp * 2 + 1 + 0]));
          yb_3[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_3[8];
        yr_3[0] = __uint_as_float(yb_3[0] << 16);
        yr_3[1] = __uint_as_float(yb_3[0] & 4294901760u);
        yr_3[2] = __uint_as_float(yb_3[1] << 16);
        yr_3[3] = __uint_as_float(yb_3[1] & 4294901760u);
        yr_3[4] = __uint_as_float(yb_3[2] << 16);
        yr_3[5] = __uint_as_float(yb_3[2] & 4294901760u);
        yr_3[6] = __uint_as_float(yb_3[3] << 16);
        yr_3[7] = __uint_as_float(yb_3[3] & 4294901760u);
        float2 _f32x2_mul_a_296 = make_float2(yr_3[0], yr_3[1]);
        float2 _f32x2_mul_b_297 = make_float2(yr_3[0], yr_3[1]);
        float2 s2_3;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_3)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_296),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_297));
        s2_3 = fma_f32x2_rn_noftz(make_float2(yr_3[2], yr_3[3]),
                                  make_float2(yr_3[2], yr_3[3]), s2_3);
        s2_3 = fma_f32x2_rn_noftz(make_float2(yr_3[4], yr_3[5]),
                                  make_float2(yr_3[4], yr_3[5]), s2_3);
        s2_3 = fma_f32x2_rn_noftz(make_float2(yr_3[6], yr_3[7]),
                                  make_float2(yr_3[6], yr_3[7]), s2_3);
        float _add_298;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_298)
            : "f"(s2_3.x), "f"(s2_3.y));
        ssv_3[0] = _add_298;
        alignas(8) unsigned int pk2_13[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_299[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_299[0]), "=l"(_smem_raw_299[1])
            : "r"(sbase + 5120));
#else
        __int128_t _smem_raw_299;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_299)
                     : "r"(sbase + 5120));
#endif
        pk2_13[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_299)[0];
        pk2_13[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_299)[1];
        pk2_13[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_299)[2];
        pk2_13[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_299)[3];
        win[8] = __uint_as_float(pk2_13[0] << 16);
        win[9] = __uint_as_float(pk2_13[0] & 4294901760u);
        win[10] = __uint_as_float(pk2_13[1] << 16);
        win[11] = __uint_as_float(pk2_13[1] & 4294901760u);
        win[12] = __uint_as_float(pk2_13[2] << 16);
        win[13] = __uint_as_float(pk2_13[2] & 4294901760u);
        win[14] = __uint_as_float(pk2_13[3] << 16);
        win[15] = __uint_as_float(pk2_13[3] & 4294901760u);
        alignas(8) float yv2_13[8];
        alignas(8) float tap_11[32];
        tap_11[0] = win[16];
        tap_11[1] = win[17];
        tap_11[2] = win[18];
        tap_11[3] = win[19];
        tap_11[4] = win[20];
        tap_11[5] = win[21];
        tap_11[6] = win[22];
        tap_11[7] = win[23];
        tap_11[8] = win[24];
        tap_11[9] = win[25];
        tap_11[10] = win[26];
        tap_11[11] = win[27];
        tap_11[12] = win[28];
        tap_11[13] = win[29];
        tap_11[14] = win[30];
        tap_11[15] = win[31];
        tap_11[16] = win[0];
        tap_11[17] = win[1];
        tap_11[18] = win[2];
        tap_11[19] = win[3];
        tap_11[20] = win[4];
        tap_11[21] = win[5];
        tap_11[22] = win[6];
        tap_11[23] = win[7];
        tap_11[24] = win[8];
        tap_11[25] = win[9];
        tap_11[26] = win[10];
        tap_11[27] = win[11];
        tap_11[28] = win[12];
        tap_11[29] = win[13];
        tap_11[30] = win[14];
        tap_11[31] = win[15];
        float2 _f32x2_mul_a_300 = make_float2(tap_11[0], tap_11[1]);
        float2 _f32x2_mul_b_301 = make_float2(wf[0], wf[1]);
        float2 a2_52;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_52)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_300),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_301));
        a2_52 = fma_f32x2_rn_noftz(make_float2(tap_11[8], tap_11[9]),
                                   make_float2(wf[8], wf[9]), a2_52);
        a2_52 = fma_f32x2_rn_noftz(make_float2(tap_11[16], tap_11[17]),
                                   make_float2(wf[16], wf[17]), a2_52);
        a2_52 = fma_f32x2_rn_noftz(make_float2(tap_11[24], tap_11[25]),
                                   make_float2(wf[24], wf[25]), a2_52);
        float _tanh_302;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_302)
                     : "f"(a2_52.x));
        float _tanh_303;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_303)
                     : "f"(a2_52.y));
        float2 o2_52 =
            fma_f32x2_rn_noftz(a2_52, make_float2(_tanh_302, _tanh_303), a2_52);
        yv2_13[0] = o2_52.x;
        yv2_13[1] = o2_52.y;
        float2 _f32x2_mul_a_304 = make_float2(tap_11[2], tap_11[3]);
        float2 _f32x2_mul_b_305 = make_float2(wf[2], wf[3]);
        float2 a2_53;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_53)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_304),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_305));
        a2_53 = fma_f32x2_rn_noftz(make_float2(tap_11[10], tap_11[11]),
                                   make_float2(wf[10], wf[11]), a2_53);
        a2_53 = fma_f32x2_rn_noftz(make_float2(tap_11[18], tap_11[19]),
                                   make_float2(wf[18], wf[19]), a2_53);
        a2_53 = fma_f32x2_rn_noftz(make_float2(tap_11[26], tap_11[27]),
                                   make_float2(wf[26], wf[27]), a2_53);
        float _tanh_306;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_306)
                     : "f"(a2_53.x));
        float _tanh_307;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_307)
                     : "f"(a2_53.y));
        float2 o2_53 =
            fma_f32x2_rn_noftz(a2_53, make_float2(_tanh_306, _tanh_307), a2_53);
        yv2_13[2] = o2_53.x;
        yv2_13[3] = o2_53.y;
        float2 _f32x2_mul_a_308 = make_float2(tap_11[4], tap_11[5]);
        float2 _f32x2_mul_b_309 = make_float2(wf[4], wf[5]);
        float2 a2_54;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_54)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_308),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_309));
        a2_54 = fma_f32x2_rn_noftz(make_float2(tap_11[12], tap_11[13]),
                                   make_float2(wf[12], wf[13]), a2_54);
        a2_54 = fma_f32x2_rn_noftz(make_float2(tap_11[20], tap_11[21]),
                                   make_float2(wf[20], wf[21]), a2_54);
        a2_54 = fma_f32x2_rn_noftz(make_float2(tap_11[28], tap_11[29]),
                                   make_float2(wf[28], wf[29]), a2_54);
        float _tanh_310;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_310)
                     : "f"(a2_54.x));
        float _tanh_311;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_311)
                     : "f"(a2_54.y));
        float2 o2_54 =
            fma_f32x2_rn_noftz(a2_54, make_float2(_tanh_310, _tanh_311), a2_54);
        yv2_13[4] = o2_54.x;
        yv2_13[5] = o2_54.y;
        float2 _f32x2_mul_a_312 = make_float2(tap_11[6], tap_11[7]);
        float2 _f32x2_mul_b_313 = make_float2(wf[6], wf[7]);
        float2 a2_55;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_55)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_312),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_313));
        a2_55 = fma_f32x2_rn_noftz(make_float2(tap_11[14], tap_11[15]),
                                   make_float2(wf[14], wf[15]), a2_55);
        a2_55 = fma_f32x2_rn_noftz(make_float2(tap_11[22], tap_11[23]),
                                   make_float2(wf[22], wf[23]), a2_55);
        a2_55 = fma_f32x2_rn_noftz(make_float2(tap_11[30], tap_11[31]),
                                   make_float2(wf[30], wf[31]), a2_55);
        float _tanh_314;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_314)
                     : "f"(a2_55.x));
        float _tanh_315;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_315)
                     : "f"(a2_55.y));
        float2 o2_55 =
            fma_f32x2_rn_noftz(a2_55, make_float2(_tanh_314, _tanh_315), a2_55);
        yv2_13[6] = o2_55.x;
        yv2_13[7] = o2_55.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_13[_lp * 2 + 0], yv2_13[_lp * 2 + 1 + 0]));
          yb_3[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_4[8];
        yr_4[0] = __uint_as_float(yb_3[4] << 16);
        yr_4[1] = __uint_as_float(yb_3[4] & 4294901760u);
        yr_4[2] = __uint_as_float(yb_3[5] << 16);
        yr_4[3] = __uint_as_float(yb_3[5] & 4294901760u);
        yr_4[4] = __uint_as_float(yb_3[6] << 16);
        yr_4[5] = __uint_as_float(yb_3[6] & 4294901760u);
        yr_4[6] = __uint_as_float(yb_3[7] << 16);
        yr_4[7] = __uint_as_float(yb_3[7] & 4294901760u);
        float2 _f32x2_mul_a_316 = make_float2(yr_4[0], yr_4[1]);
        float2 _f32x2_mul_b_317 = make_float2(yr_4[0], yr_4[1]);
        float2 s2_4;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_4)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_316),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_317));
        s2_4 = fma_f32x2_rn_noftz(make_float2(yr_4[2], yr_4[3]),
                                  make_float2(yr_4[2], yr_4[3]), s2_4);
        s2_4 = fma_f32x2_rn_noftz(make_float2(yr_4[4], yr_4[5]),
                                  make_float2(yr_4[4], yr_4[5]), s2_4);
        s2_4 = fma_f32x2_rn_noftz(make_float2(yr_4[6], yr_4[7]),
                                  make_float2(yr_4[6], yr_4[7]), s2_4);
        float _add_318;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_318)
            : "f"(s2_4.x), "f"(s2_4.y));
        ssv_3[1] = _add_318;
        alignas(8) unsigned int pk2_14[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_319[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_319[0]), "=l"(_smem_raw_319[1])
            : "r"(sbase + 6144));
#else
        __int128_t _smem_raw_319;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_319)
                     : "r"(sbase + 6144));
#endif
        pk2_14[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_319)[0];
        pk2_14[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_319)[1];
        pk2_14[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_319)[2];
        pk2_14[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_319)[3];
        win[16] = __uint_as_float(pk2_14[0] << 16);
        win[17] = __uint_as_float(pk2_14[0] & 4294901760u);
        win[18] = __uint_as_float(pk2_14[1] << 16);
        win[19] = __uint_as_float(pk2_14[1] & 4294901760u);
        win[20] = __uint_as_float(pk2_14[2] << 16);
        win[21] = __uint_as_float(pk2_14[2] & 4294901760u);
        win[22] = __uint_as_float(pk2_14[3] << 16);
        win[23] = __uint_as_float(pk2_14[3] & 4294901760u);
        alignas(8) float yv2_14[8];
        alignas(8) float tap_12[32];
        tap_12[0] = win[24];
        tap_12[1] = win[25];
        tap_12[2] = win[26];
        tap_12[3] = win[27];
        tap_12[4] = win[28];
        tap_12[5] = win[29];
        tap_12[6] = win[30];
        tap_12[7] = win[31];
        tap_12[8] = win[0];
        tap_12[9] = win[1];
        tap_12[10] = win[2];
        tap_12[11] = win[3];
        tap_12[12] = win[4];
        tap_12[13] = win[5];
        tap_12[14] = win[6];
        tap_12[15] = win[7];
        tap_12[16] = win[8];
        tap_12[17] = win[9];
        tap_12[18] = win[10];
        tap_12[19] = win[11];
        tap_12[20] = win[12];
        tap_12[21] = win[13];
        tap_12[22] = win[14];
        tap_12[23] = win[15];
        tap_12[24] = win[16];
        tap_12[25] = win[17];
        tap_12[26] = win[18];
        tap_12[27] = win[19];
        tap_12[28] = win[20];
        tap_12[29] = win[21];
        tap_12[30] = win[22];
        tap_12[31] = win[23];
        float2 _f32x2_mul_a_320 = make_float2(tap_12[0], tap_12[1]);
        float2 _f32x2_mul_b_321 = make_float2(wf[0], wf[1]);
        float2 a2_56;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_56)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_320),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_321));
        a2_56 = fma_f32x2_rn_noftz(make_float2(tap_12[8], tap_12[9]),
                                   make_float2(wf[8], wf[9]), a2_56);
        a2_56 = fma_f32x2_rn_noftz(make_float2(tap_12[16], tap_12[17]),
                                   make_float2(wf[16], wf[17]), a2_56);
        a2_56 = fma_f32x2_rn_noftz(make_float2(tap_12[24], tap_12[25]),
                                   make_float2(wf[24], wf[25]), a2_56);
        float _tanh_322;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_322)
                     : "f"(a2_56.x));
        float _tanh_323;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_323)
                     : "f"(a2_56.y));
        float2 o2_56 =
            fma_f32x2_rn_noftz(a2_56, make_float2(_tanh_322, _tanh_323), a2_56);
        yv2_14[0] = o2_56.x;
        yv2_14[1] = o2_56.y;
        float2 _f32x2_mul_a_324 = make_float2(tap_12[2], tap_12[3]);
        float2 _f32x2_mul_b_325 = make_float2(wf[2], wf[3]);
        float2 a2_57;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_57)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_324),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_325));
        a2_57 = fma_f32x2_rn_noftz(make_float2(tap_12[10], tap_12[11]),
                                   make_float2(wf[10], wf[11]), a2_57);
        a2_57 = fma_f32x2_rn_noftz(make_float2(tap_12[18], tap_12[19]),
                                   make_float2(wf[18], wf[19]), a2_57);
        a2_57 = fma_f32x2_rn_noftz(make_float2(tap_12[26], tap_12[27]),
                                   make_float2(wf[26], wf[27]), a2_57);
        float _tanh_326;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_326)
                     : "f"(a2_57.x));
        float _tanh_327;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_327)
                     : "f"(a2_57.y));
        float2 o2_57 =
            fma_f32x2_rn_noftz(a2_57, make_float2(_tanh_326, _tanh_327), a2_57);
        yv2_14[2] = o2_57.x;
        yv2_14[3] = o2_57.y;
        float2 _f32x2_mul_a_328 = make_float2(tap_12[4], tap_12[5]);
        float2 _f32x2_mul_b_329 = make_float2(wf[4], wf[5]);
        float2 a2_58;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_58)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_328),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_329));
        a2_58 = fma_f32x2_rn_noftz(make_float2(tap_12[12], tap_12[13]),
                                   make_float2(wf[12], wf[13]), a2_58);
        a2_58 = fma_f32x2_rn_noftz(make_float2(tap_12[20], tap_12[21]),
                                   make_float2(wf[20], wf[21]), a2_58);
        a2_58 = fma_f32x2_rn_noftz(make_float2(tap_12[28], tap_12[29]),
                                   make_float2(wf[28], wf[29]), a2_58);
        float _tanh_330;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_330)
                     : "f"(a2_58.x));
        float _tanh_331;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_331)
                     : "f"(a2_58.y));
        float2 o2_58 =
            fma_f32x2_rn_noftz(a2_58, make_float2(_tanh_330, _tanh_331), a2_58);
        yv2_14[4] = o2_58.x;
        yv2_14[5] = o2_58.y;
        float2 _f32x2_mul_a_332 = make_float2(tap_12[6], tap_12[7]);
        float2 _f32x2_mul_b_333 = make_float2(wf[6], wf[7]);
        float2 a2_59;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_59)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_332),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_333));
        a2_59 = fma_f32x2_rn_noftz(make_float2(tap_12[14], tap_12[15]),
                                   make_float2(wf[14], wf[15]), a2_59);
        a2_59 = fma_f32x2_rn_noftz(make_float2(tap_12[22], tap_12[23]),
                                   make_float2(wf[22], wf[23]), a2_59);
        a2_59 = fma_f32x2_rn_noftz(make_float2(tap_12[30], tap_12[31]),
                                   make_float2(wf[30], wf[31]), a2_59);
        float _tanh_334;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_334)
                     : "f"(a2_59.x));
        float _tanh_335;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_335)
                     : "f"(a2_59.y));
        float2 o2_59 =
            fma_f32x2_rn_noftz(a2_59, make_float2(_tanh_334, _tanh_335), a2_59);
        yv2_14[6] = o2_59.x;
        yv2_14[7] = o2_59.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_14[_lp * 2 + 0], yv2_14[_lp * 2 + 1 + 0]));
          yb_3[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_5[8];
        yr_5[0] = __uint_as_float(yb_3[8] << 16);
        yr_5[1] = __uint_as_float(yb_3[8] & 4294901760u);
        yr_5[2] = __uint_as_float(yb_3[9] << 16);
        yr_5[3] = __uint_as_float(yb_3[9] & 4294901760u);
        yr_5[4] = __uint_as_float(yb_3[10] << 16);
        yr_5[5] = __uint_as_float(yb_3[10] & 4294901760u);
        yr_5[6] = __uint_as_float(yb_3[11] << 16);
        yr_5[7] = __uint_as_float(yb_3[11] & 4294901760u);
        float2 _f32x2_mul_a_336 = make_float2(yr_5[0], yr_5[1]);
        float2 _f32x2_mul_b_337 = make_float2(yr_5[0], yr_5[1]);
        float2 s2_5;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_5)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_336),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_337));
        s2_5 = fma_f32x2_rn_noftz(make_float2(yr_5[2], yr_5[3]),
                                  make_float2(yr_5[2], yr_5[3]), s2_5);
        s2_5 = fma_f32x2_rn_noftz(make_float2(yr_5[4], yr_5[5]),
                                  make_float2(yr_5[4], yr_5[5]), s2_5);
        s2_5 = fma_f32x2_rn_noftz(make_float2(yr_5[6], yr_5[7]),
                                  make_float2(yr_5[6], yr_5[7]), s2_5);
        float _add_338;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_338)
            : "f"(s2_5.x), "f"(s2_5.y));
        ssv_3[2] = _add_338;
        alignas(8) unsigned int pk2_15[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_339[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_339[0]), "=l"(_smem_raw_339[1])
            : "r"(sbase + 7168));
#else
        __int128_t _smem_raw_339;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_339)
                     : "r"(sbase + 7168));
#endif
        pk2_15[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_339)[0];
        pk2_15[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_339)[1];
        pk2_15[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_339)[2];
        pk2_15[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_339)[3];
        win[24] = __uint_as_float(pk2_15[0] << 16);
        win[25] = __uint_as_float(pk2_15[0] & 4294901760u);
        win[26] = __uint_as_float(pk2_15[1] << 16);
        win[27] = __uint_as_float(pk2_15[1] & 4294901760u);
        win[28] = __uint_as_float(pk2_15[2] << 16);
        win[29] = __uint_as_float(pk2_15[2] & 4294901760u);
        win[30] = __uint_as_float(pk2_15[3] << 16);
        win[31] = __uint_as_float(pk2_15[3] & 4294901760u);
        alignas(8) float yv2_15[8];
        alignas(8) float tap_13[32];
        tap_13[0] = win[0];
        tap_13[1] = win[1];
        tap_13[2] = win[2];
        tap_13[3] = win[3];
        tap_13[4] = win[4];
        tap_13[5] = win[5];
        tap_13[6] = win[6];
        tap_13[7] = win[7];
        tap_13[8] = win[8];
        tap_13[9] = win[9];
        tap_13[10] = win[10];
        tap_13[11] = win[11];
        tap_13[12] = win[12];
        tap_13[13] = win[13];
        tap_13[14] = win[14];
        tap_13[15] = win[15];
        tap_13[16] = win[16];
        tap_13[17] = win[17];
        tap_13[18] = win[18];
        tap_13[19] = win[19];
        tap_13[20] = win[20];
        tap_13[21] = win[21];
        tap_13[22] = win[22];
        tap_13[23] = win[23];
        tap_13[24] = win[24];
        tap_13[25] = win[25];
        tap_13[26] = win[26];
        tap_13[27] = win[27];
        tap_13[28] = win[28];
        tap_13[29] = win[29];
        tap_13[30] = win[30];
        tap_13[31] = win[31];
        float2 _f32x2_mul_a_340 = make_float2(tap_13[0], tap_13[1]);
        float2 _f32x2_mul_b_341 = make_float2(wf[0], wf[1]);
        float2 a2_60;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_60)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_340),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_341));
        a2_60 = fma_f32x2_rn_noftz(make_float2(tap_13[8], tap_13[9]),
                                   make_float2(wf[8], wf[9]), a2_60);
        a2_60 = fma_f32x2_rn_noftz(make_float2(tap_13[16], tap_13[17]),
                                   make_float2(wf[16], wf[17]), a2_60);
        a2_60 = fma_f32x2_rn_noftz(make_float2(tap_13[24], tap_13[25]),
                                   make_float2(wf[24], wf[25]), a2_60);
        float _tanh_342;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_342)
                     : "f"(a2_60.x));
        float _tanh_343;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_343)
                     : "f"(a2_60.y));
        float2 o2_60 =
            fma_f32x2_rn_noftz(a2_60, make_float2(_tanh_342, _tanh_343), a2_60);
        yv2_15[0] = o2_60.x;
        yv2_15[1] = o2_60.y;
        float2 _f32x2_mul_a_344 = make_float2(tap_13[2], tap_13[3]);
        float2 _f32x2_mul_b_345 = make_float2(wf[2], wf[3]);
        float2 a2_61;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_61)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_344),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_345));
        a2_61 = fma_f32x2_rn_noftz(make_float2(tap_13[10], tap_13[11]),
                                   make_float2(wf[10], wf[11]), a2_61);
        a2_61 = fma_f32x2_rn_noftz(make_float2(tap_13[18], tap_13[19]),
                                   make_float2(wf[18], wf[19]), a2_61);
        a2_61 = fma_f32x2_rn_noftz(make_float2(tap_13[26], tap_13[27]),
                                   make_float2(wf[26], wf[27]), a2_61);
        float _tanh_346;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_346)
                     : "f"(a2_61.x));
        float _tanh_347;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_347)
                     : "f"(a2_61.y));
        float2 o2_61 =
            fma_f32x2_rn_noftz(a2_61, make_float2(_tanh_346, _tanh_347), a2_61);
        yv2_15[2] = o2_61.x;
        yv2_15[3] = o2_61.y;
        float2 _f32x2_mul_a_348 = make_float2(tap_13[4], tap_13[5]);
        float2 _f32x2_mul_b_349 = make_float2(wf[4], wf[5]);
        float2 a2_62;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_62)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_348),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_349));
        a2_62 = fma_f32x2_rn_noftz(make_float2(tap_13[12], tap_13[13]),
                                   make_float2(wf[12], wf[13]), a2_62);
        a2_62 = fma_f32x2_rn_noftz(make_float2(tap_13[20], tap_13[21]),
                                   make_float2(wf[20], wf[21]), a2_62);
        a2_62 = fma_f32x2_rn_noftz(make_float2(tap_13[28], tap_13[29]),
                                   make_float2(wf[28], wf[29]), a2_62);
        float _tanh_350;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_350)
                     : "f"(a2_62.x));
        float _tanh_351;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_351)
                     : "f"(a2_62.y));
        float2 o2_62 =
            fma_f32x2_rn_noftz(a2_62, make_float2(_tanh_350, _tanh_351), a2_62);
        yv2_15[4] = o2_62.x;
        yv2_15[5] = o2_62.y;
        float2 _f32x2_mul_a_352 = make_float2(tap_13[6], tap_13[7]);
        float2 _f32x2_mul_b_353 = make_float2(wf[6], wf[7]);
        float2 a2_63;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_63)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_352),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_353));
        a2_63 = fma_f32x2_rn_noftz(make_float2(tap_13[14], tap_13[15]),
                                   make_float2(wf[14], wf[15]), a2_63);
        a2_63 = fma_f32x2_rn_noftz(make_float2(tap_13[22], tap_13[23]),
                                   make_float2(wf[22], wf[23]), a2_63);
        a2_63 = fma_f32x2_rn_noftz(make_float2(tap_13[30], tap_13[31]),
                                   make_float2(wf[30], wf[31]), a2_63);
        float _tanh_354;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_354)
                     : "f"(a2_63.x));
        float _tanh_355;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_355)
                     : "f"(a2_63.y));
        float2 o2_63 =
            fma_f32x2_rn_noftz(a2_63, make_float2(_tanh_354, _tanh_355), a2_63);
        yv2_15[6] = o2_63.x;
        yv2_15[7] = o2_63.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_15[_lp * 2 + 0], yv2_15[_lp * 2 + 1 + 0]));
          yb_3[_lp + 12] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_6[8];
        yr_6[0] = __uint_as_float(yb_3[12] << 16);
        yr_6[1] = __uint_as_float(yb_3[12] & 4294901760u);
        yr_6[2] = __uint_as_float(yb_3[13] << 16);
        yr_6[3] = __uint_as_float(yb_3[13] & 4294901760u);
        yr_6[4] = __uint_as_float(yb_3[14] << 16);
        yr_6[5] = __uint_as_float(yb_3[14] & 4294901760u);
        yr_6[6] = __uint_as_float(yb_3[15] << 16);
        yr_6[7] = __uint_as_float(yb_3[15] & 4294901760u);
        float2 _f32x2_mul_a_356 = make_float2(yr_6[0], yr_6[1]);
        float2 _f32x2_mul_b_357 = make_float2(yr_6[0], yr_6[1]);
        float2 s2_6;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_6)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_356),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_357));
        s2_6 = fma_f32x2_rn_noftz(make_float2(yr_6[2], yr_6[3]),
                                  make_float2(yr_6[2], yr_6[3]), s2_6);
        s2_6 = fma_f32x2_rn_noftz(make_float2(yr_6[4], yr_6[5]),
                                  make_float2(yr_6[4], yr_6[5]), s2_6);
        s2_6 = fma_f32x2_rn_noftz(make_float2(yr_6[6], yr_6[7]),
                                  make_float2(yr_6[6], yr_6[7]), s2_6);
        float _add_358;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_358)
            : "f"(s2_6.x), "f"(s2_6.y));
        ssv_3[3] = _add_358;
        alignas(8) float rsv_0[4];
        alignas(8) float vals_0[4];
        vals_0[0] = ssv_3[0];
        vals_0[1] = ssv_3[1];
        vals_0[2] = ssv_3[2];
        vals_0[3] = ssv_3[3];
        int hi_38 = lane_1 & 8;
        float send_3 = ((hi_38 != 0) ? vals_0[0] : vals_0[2]);
        float keep_3 = ((hi_38 != 0) ? vals_0[2] : vals_0[0]);
        float _shfl_xor_sync_360 = __shfl_xor_sync(0xFFFFFFFF, send_3, 8);
        float _add_359;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_359)
            : "f"(keep_3), "f"(_shfl_xor_sync_360));
        vals_0[0] = _add_359;
        float send_4 = ((hi_38 != 0) ? vals_0[1] : vals_0[3]);
        float keep_4 = ((hi_38 != 0) ? vals_0[3] : vals_0[1]);
        float _shfl_xor_sync_362 = __shfl_xor_sync(0xFFFFFFFF, send_4, 8);
        float _add_361;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_361)
            : "f"(keep_4), "f"(_shfl_xor_sync_362));
        vals_0[1] = _add_361;
        int hi_39 = lane_1 & 4;
        float send_5 = ((hi_39 != 0) ? vals_0[0] : vals_0[1]);
        float keep_5 = ((hi_39 != 0) ? vals_0[1] : vals_0[0]);
        float _shfl_xor_sync_364 = __shfl_xor_sync(0xFFFFFFFF, send_5, 4);
        float _add_363;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_363)
            : "f"(keep_5), "f"(_shfl_xor_sync_364));
        vals_0[0] = _add_363;
        float _shfl_xor_sync_366 = __shfl_xor_sync(0xFFFFFFFF, vals_0[0], 2);
        float _add_365;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_365)
            : "f"(vals_0[0]), "f"(_shfl_xor_sync_366));
        vals_0[0] = _add_365;
        float _shfl_xor_sync_368 = __shfl_xor_sync(0xFFFFFFFF, vals_0[0], 1);
        float _add_367;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_367)
            : "f"(vals_0[0]), "f"(_shfl_xor_sync_368));
        vals_0[0] = _add_367;
        float _add_369;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_369)
            : "f"(vals_0[0]), "f"(1e-06f));
        float rs_0;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_0) : "f"(_add_369));
        float _shfl_sync_370 = __shfl_sync(0xFFFFFFFF, rs_0, lane_1 & 16);
        rsv_0[0] = _shfl_sync_370;
        float _shfl_sync_371 = __shfl_sync(0xFFFFFFFF, rs_0, (lane_1 & 16) + 4);
        rsv_0[1] = _shfl_sync_371;
        float _shfl_sync_372 = __shfl_sync(0xFFFFFFFF, rs_0, (lane_1 & 16) + 8);
        rsv_0[2] = _shfl_sync_372;
        float _shfl_sync_373 =
            __shfl_sync(0xFFFFFFFF, rs_0, (lane_1 & 16) + 12);
        rsv_0[3] = _shfl_sync_373;
        alignas(8) unsigned int ob_0[16];
        alignas(8) float on_4[8];
        float2 _f32x2_mul_a_374 =
            make_float2(__uint_as_float(yb_3[0] << 16),
                        __uint_as_float(yb_3[0] & 4294901760u));
        float2 _f32x2_mul_b_375 = make_float2(rsv_0[0], rsv_0[0]);
        float2 n2_16;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_16)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_374),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_375));
        on_4[0] = n2_16.x;
        on_4[1] = n2_16.y;
        float2 _f32x2_mul_a_376 =
            make_float2(__uint_as_float(yb_3[1] << 16),
                        __uint_as_float(yb_3[1] & 4294901760u));
        float2 _f32x2_mul_b_377 = make_float2(rsv_0[0], rsv_0[0]);
        float2 n2_17;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_17)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_376),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_377));
        on_4[2] = n2_17.x;
        on_4[3] = n2_17.y;
        float2 _f32x2_mul_a_378 =
            make_float2(__uint_as_float(yb_3[2] << 16),
                        __uint_as_float(yb_3[2] & 4294901760u));
        float2 _f32x2_mul_b_379 = make_float2(rsv_0[0], rsv_0[0]);
        float2 n2_18;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_18)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_378),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_379));
        on_4[4] = n2_18.x;
        on_4[5] = n2_18.y;
        float2 _f32x2_mul_a_380 =
            make_float2(__uint_as_float(yb_3[3] << 16),
                        __uint_as_float(yb_3[3] & 4294901760u));
        float2 _f32x2_mul_b_381 = make_float2(rsv_0[0], rsv_0[0]);
        float2 n2_19;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_19)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_380),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_381));
        on_4[6] = n2_19.x;
        on_4[7] = n2_19.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_4[_lp * 2 + 0], on_4[_lp * 2 + 1 + 0]));
          ob_0[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_5[8];
        float2 _f32x2_mul_a_382 =
            make_float2(__uint_as_float(yb_3[4] << 16),
                        __uint_as_float(yb_3[4] & 4294901760u));
        float2 _f32x2_mul_b_383 = make_float2(rsv_0[1], rsv_0[1]);
        float2 n2_20;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_20)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_382),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_383));
        on_5[0] = n2_20.x;
        on_5[1] = n2_20.y;
        float2 _f32x2_mul_a_384 =
            make_float2(__uint_as_float(yb_3[5] << 16),
                        __uint_as_float(yb_3[5] & 4294901760u));
        float2 _f32x2_mul_b_385 = make_float2(rsv_0[1], rsv_0[1]);
        float2 n2_21;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_21)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_384),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_385));
        on_5[2] = n2_21.x;
        on_5[3] = n2_21.y;
        float2 _f32x2_mul_a_386 =
            make_float2(__uint_as_float(yb_3[6] << 16),
                        __uint_as_float(yb_3[6] & 4294901760u));
        float2 _f32x2_mul_b_387 = make_float2(rsv_0[1], rsv_0[1]);
        float2 n2_22;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_22)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_386),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_387));
        on_5[4] = n2_22.x;
        on_5[5] = n2_22.y;
        float2 _f32x2_mul_a_388 =
            make_float2(__uint_as_float(yb_3[7] << 16),
                        __uint_as_float(yb_3[7] & 4294901760u));
        float2 _f32x2_mul_b_389 = make_float2(rsv_0[1], rsv_0[1]);
        float2 n2_23;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_23)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_388),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_389));
        on_5[6] = n2_23.x;
        on_5[7] = n2_23.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_5[_lp * 2 + 0], on_5[_lp * 2 + 1 + 0]));
          ob_0[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_6[8];
        float2 _f32x2_mul_a_390 =
            make_float2(__uint_as_float(yb_3[8] << 16),
                        __uint_as_float(yb_3[8] & 4294901760u));
        float2 _f32x2_mul_b_391 = make_float2(rsv_0[2], rsv_0[2]);
        float2 n2_24;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_24)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_390),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_391));
        on_6[0] = n2_24.x;
        on_6[1] = n2_24.y;
        float2 _f32x2_mul_a_392 =
            make_float2(__uint_as_float(yb_3[9] << 16),
                        __uint_as_float(yb_3[9] & 4294901760u));
        float2 _f32x2_mul_b_393 = make_float2(rsv_0[2], rsv_0[2]);
        float2 n2_25;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_25)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_392),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_393));
        on_6[2] = n2_25.x;
        on_6[3] = n2_25.y;
        float2 _f32x2_mul_a_394 =
            make_float2(__uint_as_float(yb_3[10] << 16),
                        __uint_as_float(yb_3[10] & 4294901760u));
        float2 _f32x2_mul_b_395 = make_float2(rsv_0[2], rsv_0[2]);
        float2 n2_26;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_26)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_394),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_395));
        on_6[4] = n2_26.x;
        on_6[5] = n2_26.y;
        float2 _f32x2_mul_a_396 =
            make_float2(__uint_as_float(yb_3[11] << 16),
                        __uint_as_float(yb_3[11] & 4294901760u));
        float2 _f32x2_mul_b_397 = make_float2(rsv_0[2], rsv_0[2]);
        float2 n2_27;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_27)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_396),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_397));
        on_6[6] = n2_27.x;
        on_6[7] = n2_27.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_6[_lp * 2 + 0], on_6[_lp * 2 + 1 + 0]));
          ob_0[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_7[8];
        float2 _f32x2_mul_a_398 =
            make_float2(__uint_as_float(yb_3[12] << 16),
                        __uint_as_float(yb_3[12] & 4294901760u));
        float2 _f32x2_mul_b_399 = make_float2(rsv_0[3], rsv_0[3]);
        float2 n2_28;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_28)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_398),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_399));
        on_7[0] = n2_28.x;
        on_7[1] = n2_28.y;
        float2 _f32x2_mul_a_400 =
            make_float2(__uint_as_float(yb_3[13] << 16),
                        __uint_as_float(yb_3[13] & 4294901760u));
        float2 _f32x2_mul_b_401 = make_float2(rsv_0[3], rsv_0[3]);
        float2 n2_29;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_29)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_400),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_401));
        on_7[2] = n2_29.x;
        on_7[3] = n2_29.y;
        float2 _f32x2_mul_a_402 =
            make_float2(__uint_as_float(yb_3[14] << 16),
                        __uint_as_float(yb_3[14] & 4294901760u));
        float2 _f32x2_mul_b_403 = make_float2(rsv_0[3], rsv_0[3]);
        float2 n2_30;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_30)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_402),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_403));
        on_7[4] = n2_30.x;
        on_7[5] = n2_30.y;
        float2 _f32x2_mul_a_404 =
            make_float2(__uint_as_float(yb_3[15] << 16),
                        __uint_as_float(yb_3[15] & 4294901760u));
        float2 _f32x2_mul_b_405 = make_float2(rsv_0[3], rsv_0[3]);
        float2 n2_31;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_31)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_404),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_405));
        on_7[6] = n2_31.x;
        on_7[7] = n2_31.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_7[_lp * 2 + 0], on_7[_lp * 2 + 1 + 0]));
          ob_0[_lp + 12] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(
            k + ((long long)(tb + 4) * 15360ll + (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob_0)[0];
        reinterpret_cast<int4*>(k + ((long long)(tb + 4 + 1) * 15360ll +
                                     (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob_0 + (4))[0];
        reinterpret_cast<int4*>(k + ((long long)(tb + 4 + 2) * 15360ll +
                                     (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob_0 + (8))[0];
        reinterpret_cast<int4*>(k + ((long long)(tb + 4 + 3) * 15360ll +
                                     (long long)(c0 - 7680)))[0] =
            reinterpret_cast<int4*>(ob_0 + (12))[0];
      } else {
        alignas(8) unsigned int yb_4[16];
        alignas(8) float ssv_4[4];
        alignas(8) unsigned int pk2_16[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_406[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_406[0]), "=l"(_smem_raw_406[1])
            : "r"(sbase));
#else
        __int128_t _smem_raw_406;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_406)
                     : "r"(sbase));
#endif
        pk2_16[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_406)[0];
        pk2_16[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_406)[1];
        pk2_16[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_406)[2];
        pk2_16[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_406)[3];
        win[0] = __uint_as_float(pk2_16[0] << 16);
        win[1] = __uint_as_float(pk2_16[0] & 4294901760u);
        win[2] = __uint_as_float(pk2_16[1] << 16);
        win[3] = __uint_as_float(pk2_16[1] & 4294901760u);
        win[4] = __uint_as_float(pk2_16[2] << 16);
        win[5] = __uint_as_float(pk2_16[2] & 4294901760u);
        win[6] = __uint_as_float(pk2_16[3] << 16);
        win[7] = __uint_as_float(pk2_16[3] & 4294901760u);
        alignas(8) float yv2_16[8];
        alignas(8) float tap_14[32];
        tap_14[0] = win[8];
        tap_14[1] = win[9];
        tap_14[2] = win[10];
        tap_14[3] = win[11];
        tap_14[4] = win[12];
        tap_14[5] = win[13];
        tap_14[6] = win[14];
        tap_14[7] = win[15];
        tap_14[8] = win[16];
        tap_14[9] = win[17];
        tap_14[10] = win[18];
        tap_14[11] = win[19];
        tap_14[12] = win[20];
        tap_14[13] = win[21];
        tap_14[14] = win[22];
        tap_14[15] = win[23];
        tap_14[16] = win[24];
        tap_14[17] = win[25];
        tap_14[18] = win[26];
        tap_14[19] = win[27];
        tap_14[20] = win[28];
        tap_14[21] = win[29];
        tap_14[22] = win[30];
        tap_14[23] = win[31];
        tap_14[24] = win[0];
        tap_14[25] = win[1];
        tap_14[26] = win[2];
        tap_14[27] = win[3];
        tap_14[28] = win[4];
        tap_14[29] = win[5];
        tap_14[30] = win[6];
        tap_14[31] = win[7];
        float2 _f32x2_mul_a_407 = make_float2(tap_14[0], tap_14[1]);
        float2 _f32x2_mul_b_408 = make_float2(wf[0], wf[1]);
        float2 a2_64;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_64)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_407),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_408));
        a2_64 = fma_f32x2_rn_noftz(make_float2(tap_14[8], tap_14[9]),
                                   make_float2(wf[8], wf[9]), a2_64);
        a2_64 = fma_f32x2_rn_noftz(make_float2(tap_14[16], tap_14[17]),
                                   make_float2(wf[16], wf[17]), a2_64);
        a2_64 = fma_f32x2_rn_noftz(make_float2(tap_14[24], tap_14[25]),
                                   make_float2(wf[24], wf[25]), a2_64);
        float _tanh_409;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_409)
                     : "f"(a2_64.x));
        float _tanh_410;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_410)
                     : "f"(a2_64.y));
        float2 o2_64 =
            fma_f32x2_rn_noftz(a2_64, make_float2(_tanh_409, _tanh_410), a2_64);
        yv2_16[0] = o2_64.x;
        yv2_16[1] = o2_64.y;
        float2 _f32x2_mul_a_411 = make_float2(tap_14[2], tap_14[3]);
        float2 _f32x2_mul_b_412 = make_float2(wf[2], wf[3]);
        float2 a2_65;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_65)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_411),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_412));
        a2_65 = fma_f32x2_rn_noftz(make_float2(tap_14[10], tap_14[11]),
                                   make_float2(wf[10], wf[11]), a2_65);
        a2_65 = fma_f32x2_rn_noftz(make_float2(tap_14[18], tap_14[19]),
                                   make_float2(wf[18], wf[19]), a2_65);
        a2_65 = fma_f32x2_rn_noftz(make_float2(tap_14[26], tap_14[27]),
                                   make_float2(wf[26], wf[27]), a2_65);
        float _tanh_413;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_413)
                     : "f"(a2_65.x));
        float _tanh_414;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_414)
                     : "f"(a2_65.y));
        float2 o2_65 =
            fma_f32x2_rn_noftz(a2_65, make_float2(_tanh_413, _tanh_414), a2_65);
        yv2_16[2] = o2_65.x;
        yv2_16[3] = o2_65.y;
        float2 _f32x2_mul_a_415 = make_float2(tap_14[4], tap_14[5]);
        float2 _f32x2_mul_b_416 = make_float2(wf[4], wf[5]);
        float2 a2_66;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_66)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_415),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_416));
        a2_66 = fma_f32x2_rn_noftz(make_float2(tap_14[12], tap_14[13]),
                                   make_float2(wf[12], wf[13]), a2_66);
        a2_66 = fma_f32x2_rn_noftz(make_float2(tap_14[20], tap_14[21]),
                                   make_float2(wf[20], wf[21]), a2_66);
        a2_66 = fma_f32x2_rn_noftz(make_float2(tap_14[28], tap_14[29]),
                                   make_float2(wf[28], wf[29]), a2_66);
        float _tanh_417;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_417)
                     : "f"(a2_66.x));
        float _tanh_418;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_418)
                     : "f"(a2_66.y));
        float2 o2_66 =
            fma_f32x2_rn_noftz(a2_66, make_float2(_tanh_417, _tanh_418), a2_66);
        yv2_16[4] = o2_66.x;
        yv2_16[5] = o2_66.y;
        float2 _f32x2_mul_a_419 = make_float2(tap_14[6], tap_14[7]);
        float2 _f32x2_mul_b_420 = make_float2(wf[6], wf[7]);
        float2 a2_67;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_67)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_419),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_420));
        a2_67 = fma_f32x2_rn_noftz(make_float2(tap_14[14], tap_14[15]),
                                   make_float2(wf[14], wf[15]), a2_67);
        a2_67 = fma_f32x2_rn_noftz(make_float2(tap_14[22], tap_14[23]),
                                   make_float2(wf[22], wf[23]), a2_67);
        a2_67 = fma_f32x2_rn_noftz(make_float2(tap_14[30], tap_14[31]),
                                   make_float2(wf[30], wf[31]), a2_67);
        float _tanh_421;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_421)
                     : "f"(a2_67.x));
        float _tanh_422;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_422)
                     : "f"(a2_67.y));
        float2 o2_67 =
            fma_f32x2_rn_noftz(a2_67, make_float2(_tanh_421, _tanh_422), a2_67);
        yv2_16[6] = o2_67.x;
        yv2_16[7] = o2_67.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_16[_lp * 2 + 0], yv2_16[_lp * 2 + 1 + 0]));
          yb_4[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_7[8];
        yr_7[0] = __uint_as_float(yb_4[0] << 16);
        yr_7[1] = __uint_as_float(yb_4[0] & 4294901760u);
        yr_7[2] = __uint_as_float(yb_4[1] << 16);
        yr_7[3] = __uint_as_float(yb_4[1] & 4294901760u);
        yr_7[4] = __uint_as_float(yb_4[2] << 16);
        yr_7[5] = __uint_as_float(yb_4[2] & 4294901760u);
        yr_7[6] = __uint_as_float(yb_4[3] << 16);
        yr_7[7] = __uint_as_float(yb_4[3] & 4294901760u);
        float2 _f32x2_mul_a_423 = make_float2(yr_7[0], yr_7[1]);
        float2 _f32x2_mul_b_424 = make_float2(yr_7[0], yr_7[1]);
        float2 s2_7;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_7)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_423),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_424));
        s2_7 = fma_f32x2_rn_noftz(make_float2(yr_7[2], yr_7[3]),
                                  make_float2(yr_7[2], yr_7[3]), s2_7);
        s2_7 = fma_f32x2_rn_noftz(make_float2(yr_7[4], yr_7[5]),
                                  make_float2(yr_7[4], yr_7[5]), s2_7);
        s2_7 = fma_f32x2_rn_noftz(make_float2(yr_7[6], yr_7[7]),
                                  make_float2(yr_7[6], yr_7[7]), s2_7);
        float _add_425;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_425)
            : "f"(s2_7.x), "f"(s2_7.y));
        ssv_4[0] = _add_425;
        alignas(8) unsigned int pk2_17[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_426[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_426[0]), "=l"(_smem_raw_426[1])
            : "r"(sbase + 1024));
#else
        __int128_t _smem_raw_426;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_426)
                     : "r"(sbase + 1024));
#endif
        pk2_17[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_426)[0];
        pk2_17[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_426)[1];
        pk2_17[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_426)[2];
        pk2_17[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_426)[3];
        win[8] = __uint_as_float(pk2_17[0] << 16);
        win[9] = __uint_as_float(pk2_17[0] & 4294901760u);
        win[10] = __uint_as_float(pk2_17[1] << 16);
        win[11] = __uint_as_float(pk2_17[1] & 4294901760u);
        win[12] = __uint_as_float(pk2_17[2] << 16);
        win[13] = __uint_as_float(pk2_17[2] & 4294901760u);
        win[14] = __uint_as_float(pk2_17[3] << 16);
        win[15] = __uint_as_float(pk2_17[3] & 4294901760u);
        alignas(8) float yv2_17[8];
        alignas(8) float tap_14_1[32];
        tap_14_1[0] = win[16];
        tap_14_1[1] = win[17];
        tap_14_1[2] = win[18];
        tap_14_1[3] = win[19];
        tap_14_1[4] = win[20];
        tap_14_1[5] = win[21];
        tap_14_1[6] = win[22];
        tap_14_1[7] = win[23];
        tap_14_1[8] = win[24];
        tap_14_1[9] = win[25];
        tap_14_1[10] = win[26];
        tap_14_1[11] = win[27];
        tap_14_1[12] = win[28];
        tap_14_1[13] = win[29];
        tap_14_1[14] = win[30];
        tap_14_1[15] = win[31];
        tap_14_1[16] = win[0];
        tap_14_1[17] = win[1];
        tap_14_1[18] = win[2];
        tap_14_1[19] = win[3];
        tap_14_1[20] = win[4];
        tap_14_1[21] = win[5];
        tap_14_1[22] = win[6];
        tap_14_1[23] = win[7];
        tap_14_1[24] = win[8];
        tap_14_1[25] = win[9];
        tap_14_1[26] = win[10];
        tap_14_1[27] = win[11];
        tap_14_1[28] = win[12];
        tap_14_1[29] = win[13];
        tap_14_1[30] = win[14];
        tap_14_1[31] = win[15];
        float2 _f32x2_mul_a_427 = make_float2(tap_14_1[0], tap_14_1[1]);
        float2 _f32x2_mul_b_428 = make_float2(wf[0], wf[1]);
        float2 a2_68;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_68)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_427),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_428));
        a2_68 = fma_f32x2_rn_noftz(make_float2(tap_14_1[8], tap_14_1[9]),
                                   make_float2(wf[8], wf[9]), a2_68);
        a2_68 = fma_f32x2_rn_noftz(make_float2(tap_14_1[16], tap_14_1[17]),
                                   make_float2(wf[16], wf[17]), a2_68);
        a2_68 = fma_f32x2_rn_noftz(make_float2(tap_14_1[24], tap_14_1[25]),
                                   make_float2(wf[24], wf[25]), a2_68);
        float _tanh_429;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_429)
                     : "f"(a2_68.x));
        float _tanh_430;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_430)
                     : "f"(a2_68.y));
        float2 o2_68 =
            fma_f32x2_rn_noftz(a2_68, make_float2(_tanh_429, _tanh_430), a2_68);
        yv2_17[0] = o2_68.x;
        yv2_17[1] = o2_68.y;
        float2 _f32x2_mul_a_431 = make_float2(tap_14_1[2], tap_14_1[3]);
        float2 _f32x2_mul_b_432 = make_float2(wf[2], wf[3]);
        float2 a2_69;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_69)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_431),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_432));
        a2_69 = fma_f32x2_rn_noftz(make_float2(tap_14_1[10], tap_14_1[11]),
                                   make_float2(wf[10], wf[11]), a2_69);
        a2_69 = fma_f32x2_rn_noftz(make_float2(tap_14_1[18], tap_14_1[19]),
                                   make_float2(wf[18], wf[19]), a2_69);
        a2_69 = fma_f32x2_rn_noftz(make_float2(tap_14_1[26], tap_14_1[27]),
                                   make_float2(wf[26], wf[27]), a2_69);
        float _tanh_433;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_433)
                     : "f"(a2_69.x));
        float _tanh_434;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_434)
                     : "f"(a2_69.y));
        float2 o2_69 =
            fma_f32x2_rn_noftz(a2_69, make_float2(_tanh_433, _tanh_434), a2_69);
        yv2_17[2] = o2_69.x;
        yv2_17[3] = o2_69.y;
        float2 _f32x2_mul_a_435 = make_float2(tap_14_1[4], tap_14_1[5]);
        float2 _f32x2_mul_b_436 = make_float2(wf[4], wf[5]);
        float2 a2_70;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_70)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_435),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_436));
        a2_70 = fma_f32x2_rn_noftz(make_float2(tap_14_1[12], tap_14_1[13]),
                                   make_float2(wf[12], wf[13]), a2_70);
        a2_70 = fma_f32x2_rn_noftz(make_float2(tap_14_1[20], tap_14_1[21]),
                                   make_float2(wf[20], wf[21]), a2_70);
        a2_70 = fma_f32x2_rn_noftz(make_float2(tap_14_1[28], tap_14_1[29]),
                                   make_float2(wf[28], wf[29]), a2_70);
        float _tanh_437;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_437)
                     : "f"(a2_70.x));
        float _tanh_438;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_438)
                     : "f"(a2_70.y));
        float2 o2_70 =
            fma_f32x2_rn_noftz(a2_70, make_float2(_tanh_437, _tanh_438), a2_70);
        yv2_17[4] = o2_70.x;
        yv2_17[5] = o2_70.y;
        float2 _f32x2_mul_a_439 = make_float2(tap_14_1[6], tap_14_1[7]);
        float2 _f32x2_mul_b_440 = make_float2(wf[6], wf[7]);
        float2 a2_71;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_71)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_439),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_440));
        a2_71 = fma_f32x2_rn_noftz(make_float2(tap_14_1[14], tap_14_1[15]),
                                   make_float2(wf[14], wf[15]), a2_71);
        a2_71 = fma_f32x2_rn_noftz(make_float2(tap_14_1[22], tap_14_1[23]),
                                   make_float2(wf[22], wf[23]), a2_71);
        a2_71 = fma_f32x2_rn_noftz(make_float2(tap_14_1[30], tap_14_1[31]),
                                   make_float2(wf[30], wf[31]), a2_71);
        float _tanh_441;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_441)
                     : "f"(a2_71.x));
        float _tanh_442;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_442)
                     : "f"(a2_71.y));
        float2 o2_71 =
            fma_f32x2_rn_noftz(a2_71, make_float2(_tanh_441, _tanh_442), a2_71);
        yv2_17[6] = o2_71.x;
        yv2_17[7] = o2_71.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_17[_lp * 2 + 0], yv2_17[_lp * 2 + 1 + 0]));
          yb_4[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_7_1[8];
        yr_7_1[0] = __uint_as_float(yb_4[4] << 16);
        yr_7_1[1] = __uint_as_float(yb_4[4] & 4294901760u);
        yr_7_1[2] = __uint_as_float(yb_4[5] << 16);
        yr_7_1[3] = __uint_as_float(yb_4[5] & 4294901760u);
        yr_7_1[4] = __uint_as_float(yb_4[6] << 16);
        yr_7_1[5] = __uint_as_float(yb_4[6] & 4294901760u);
        yr_7_1[6] = __uint_as_float(yb_4[7] << 16);
        yr_7_1[7] = __uint_as_float(yb_4[7] & 4294901760u);
        float2 _f32x2_mul_a_443 = make_float2(yr_7_1[0], yr_7_1[1]);
        float2 _f32x2_mul_b_444 = make_float2(yr_7_1[0], yr_7_1[1]);
        float2 s2_7_1;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_7_1)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_443),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_444));
        s2_7_1 = fma_f32x2_rn_noftz(make_float2(yr_7_1[2], yr_7_1[3]),
                                    make_float2(yr_7_1[2], yr_7_1[3]), s2_7_1);
        s2_7_1 = fma_f32x2_rn_noftz(make_float2(yr_7_1[4], yr_7_1[5]),
                                    make_float2(yr_7_1[4], yr_7_1[5]), s2_7_1);
        s2_7_1 = fma_f32x2_rn_noftz(make_float2(yr_7_1[6], yr_7_1[7]),
                                    make_float2(yr_7_1[6], yr_7_1[7]), s2_7_1);
        float _add_445;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_445)
            : "f"(s2_7_1.x), "f"(s2_7_1.y));
        ssv_4[1] = _add_445;
        alignas(8) unsigned int pk2_18[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_446[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_446[0]), "=l"(_smem_raw_446[1])
            : "r"(sbase + 2048));
#else
        __int128_t _smem_raw_446;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_446)
                     : "r"(sbase + 2048));
#endif
        pk2_18[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_446)[0];
        pk2_18[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_446)[1];
        pk2_18[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_446)[2];
        pk2_18[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_446)[3];
        win[16] = __uint_as_float(pk2_18[0] << 16);
        win[17] = __uint_as_float(pk2_18[0] & 4294901760u);
        win[18] = __uint_as_float(pk2_18[1] << 16);
        win[19] = __uint_as_float(pk2_18[1] & 4294901760u);
        win[20] = __uint_as_float(pk2_18[2] << 16);
        win[21] = __uint_as_float(pk2_18[2] & 4294901760u);
        win[22] = __uint_as_float(pk2_18[3] << 16);
        win[23] = __uint_as_float(pk2_18[3] & 4294901760u);
        alignas(8) float yv2_18[8];
        alignas(8) float tap_15[32];
        tap_15[0] = win[24];
        tap_15[1] = win[25];
        tap_15[2] = win[26];
        tap_15[3] = win[27];
        tap_15[4] = win[28];
        tap_15[5] = win[29];
        tap_15[6] = win[30];
        tap_15[7] = win[31];
        tap_15[8] = win[0];
        tap_15[9] = win[1];
        tap_15[10] = win[2];
        tap_15[11] = win[3];
        tap_15[12] = win[4];
        tap_15[13] = win[5];
        tap_15[14] = win[6];
        tap_15[15] = win[7];
        tap_15[16] = win[8];
        tap_15[17] = win[9];
        tap_15[18] = win[10];
        tap_15[19] = win[11];
        tap_15[20] = win[12];
        tap_15[21] = win[13];
        tap_15[22] = win[14];
        tap_15[23] = win[15];
        tap_15[24] = win[16];
        tap_15[25] = win[17];
        tap_15[26] = win[18];
        tap_15[27] = win[19];
        tap_15[28] = win[20];
        tap_15[29] = win[21];
        tap_15[30] = win[22];
        tap_15[31] = win[23];
        float2 _f32x2_mul_a_447 = make_float2(tap_15[0], tap_15[1]);
        float2 _f32x2_mul_b_448 = make_float2(wf[0], wf[1]);
        float2 a2_72;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_72)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_447),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_448));
        a2_72 = fma_f32x2_rn_noftz(make_float2(tap_15[8], tap_15[9]),
                                   make_float2(wf[8], wf[9]), a2_72);
        a2_72 = fma_f32x2_rn_noftz(make_float2(tap_15[16], tap_15[17]),
                                   make_float2(wf[16], wf[17]), a2_72);
        a2_72 = fma_f32x2_rn_noftz(make_float2(tap_15[24], tap_15[25]),
                                   make_float2(wf[24], wf[25]), a2_72);
        float _tanh_449;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_449)
                     : "f"(a2_72.x));
        float _tanh_450;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_450)
                     : "f"(a2_72.y));
        float2 o2_72 =
            fma_f32x2_rn_noftz(a2_72, make_float2(_tanh_449, _tanh_450), a2_72);
        yv2_18[0] = o2_72.x;
        yv2_18[1] = o2_72.y;
        float2 _f32x2_mul_a_451 = make_float2(tap_15[2], tap_15[3]);
        float2 _f32x2_mul_b_452 = make_float2(wf[2], wf[3]);
        float2 a2_73;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_73)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_451),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_452));
        a2_73 = fma_f32x2_rn_noftz(make_float2(tap_15[10], tap_15[11]),
                                   make_float2(wf[10], wf[11]), a2_73);
        a2_73 = fma_f32x2_rn_noftz(make_float2(tap_15[18], tap_15[19]),
                                   make_float2(wf[18], wf[19]), a2_73);
        a2_73 = fma_f32x2_rn_noftz(make_float2(tap_15[26], tap_15[27]),
                                   make_float2(wf[26], wf[27]), a2_73);
        float _tanh_453;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_453)
                     : "f"(a2_73.x));
        float _tanh_454;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_454)
                     : "f"(a2_73.y));
        float2 o2_73 =
            fma_f32x2_rn_noftz(a2_73, make_float2(_tanh_453, _tanh_454), a2_73);
        yv2_18[2] = o2_73.x;
        yv2_18[3] = o2_73.y;
        float2 _f32x2_mul_a_455 = make_float2(tap_15[4], tap_15[5]);
        float2 _f32x2_mul_b_456 = make_float2(wf[4], wf[5]);
        float2 a2_74;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_74)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_455),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_456));
        a2_74 = fma_f32x2_rn_noftz(make_float2(tap_15[12], tap_15[13]),
                                   make_float2(wf[12], wf[13]), a2_74);
        a2_74 = fma_f32x2_rn_noftz(make_float2(tap_15[20], tap_15[21]),
                                   make_float2(wf[20], wf[21]), a2_74);
        a2_74 = fma_f32x2_rn_noftz(make_float2(tap_15[28], tap_15[29]),
                                   make_float2(wf[28], wf[29]), a2_74);
        float _tanh_457;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_457)
                     : "f"(a2_74.x));
        float _tanh_458;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_458)
                     : "f"(a2_74.y));
        float2 o2_74 =
            fma_f32x2_rn_noftz(a2_74, make_float2(_tanh_457, _tanh_458), a2_74);
        yv2_18[4] = o2_74.x;
        yv2_18[5] = o2_74.y;
        float2 _f32x2_mul_a_459 = make_float2(tap_15[6], tap_15[7]);
        float2 _f32x2_mul_b_460 = make_float2(wf[6], wf[7]);
        float2 a2_75;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_75)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_459),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_460));
        a2_75 = fma_f32x2_rn_noftz(make_float2(tap_15[14], tap_15[15]),
                                   make_float2(wf[14], wf[15]), a2_75);
        a2_75 = fma_f32x2_rn_noftz(make_float2(tap_15[22], tap_15[23]),
                                   make_float2(wf[22], wf[23]), a2_75);
        a2_75 = fma_f32x2_rn_noftz(make_float2(tap_15[30], tap_15[31]),
                                   make_float2(wf[30], wf[31]), a2_75);
        float _tanh_461;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_461)
                     : "f"(a2_75.x));
        float _tanh_462;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_462)
                     : "f"(a2_75.y));
        float2 o2_75 =
            fma_f32x2_rn_noftz(a2_75, make_float2(_tanh_461, _tanh_462), a2_75);
        yv2_18[6] = o2_75.x;
        yv2_18[7] = o2_75.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_18[_lp * 2 + 0], yv2_18[_lp * 2 + 1 + 0]));
          yb_4[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_8[8];
        yr_8[0] = __uint_as_float(yb_4[8] << 16);
        yr_8[1] = __uint_as_float(yb_4[8] & 4294901760u);
        yr_8[2] = __uint_as_float(yb_4[9] << 16);
        yr_8[3] = __uint_as_float(yb_4[9] & 4294901760u);
        yr_8[4] = __uint_as_float(yb_4[10] << 16);
        yr_8[5] = __uint_as_float(yb_4[10] & 4294901760u);
        yr_8[6] = __uint_as_float(yb_4[11] << 16);
        yr_8[7] = __uint_as_float(yb_4[11] & 4294901760u);
        float2 _f32x2_mul_a_463 = make_float2(yr_8[0], yr_8[1]);
        float2 _f32x2_mul_b_464 = make_float2(yr_8[0], yr_8[1]);
        float2 s2_8;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_8)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_463),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_464));
        s2_8 = fma_f32x2_rn_noftz(make_float2(yr_8[2], yr_8[3]),
                                  make_float2(yr_8[2], yr_8[3]), s2_8);
        s2_8 = fma_f32x2_rn_noftz(make_float2(yr_8[4], yr_8[5]),
                                  make_float2(yr_8[4], yr_8[5]), s2_8);
        s2_8 = fma_f32x2_rn_noftz(make_float2(yr_8[6], yr_8[7]),
                                  make_float2(yr_8[6], yr_8[7]), s2_8);
        float _add_465;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_465)
            : "f"(s2_8.x), "f"(s2_8.y));
        ssv_4[2] = _add_465;
        alignas(8) unsigned int pk2_19[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_466[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_466[0]), "=l"(_smem_raw_466[1])
            : "r"(sbase + 3072));
#else
        __int128_t _smem_raw_466;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_466)
                     : "r"(sbase + 3072));
#endif
        pk2_19[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_466)[0];
        pk2_19[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_466)[1];
        pk2_19[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_466)[2];
        pk2_19[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_466)[3];
        win[24] = __uint_as_float(pk2_19[0] << 16);
        win[25] = __uint_as_float(pk2_19[0] & 4294901760u);
        win[26] = __uint_as_float(pk2_19[1] << 16);
        win[27] = __uint_as_float(pk2_19[1] & 4294901760u);
        win[28] = __uint_as_float(pk2_19[2] << 16);
        win[29] = __uint_as_float(pk2_19[2] & 4294901760u);
        win[30] = __uint_as_float(pk2_19[3] << 16);
        win[31] = __uint_as_float(pk2_19[3] & 4294901760u);
        alignas(8) float yv2_19[8];
        alignas(8) float tap_16[32];
        tap_16[0] = win[0];
        tap_16[1] = win[1];
        tap_16[2] = win[2];
        tap_16[3] = win[3];
        tap_16[4] = win[4];
        tap_16[5] = win[5];
        tap_16[6] = win[6];
        tap_16[7] = win[7];
        tap_16[8] = win[8];
        tap_16[9] = win[9];
        tap_16[10] = win[10];
        tap_16[11] = win[11];
        tap_16[12] = win[12];
        tap_16[13] = win[13];
        tap_16[14] = win[14];
        tap_16[15] = win[15];
        tap_16[16] = win[16];
        tap_16[17] = win[17];
        tap_16[18] = win[18];
        tap_16[19] = win[19];
        tap_16[20] = win[20];
        tap_16[21] = win[21];
        tap_16[22] = win[22];
        tap_16[23] = win[23];
        tap_16[24] = win[24];
        tap_16[25] = win[25];
        tap_16[26] = win[26];
        tap_16[27] = win[27];
        tap_16[28] = win[28];
        tap_16[29] = win[29];
        tap_16[30] = win[30];
        tap_16[31] = win[31];
        float2 _f32x2_mul_a_467 = make_float2(tap_16[0], tap_16[1]);
        float2 _f32x2_mul_b_468 = make_float2(wf[0], wf[1]);
        float2 a2_76;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_76)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_467),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_468));
        a2_76 = fma_f32x2_rn_noftz(make_float2(tap_16[8], tap_16[9]),
                                   make_float2(wf[8], wf[9]), a2_76);
        a2_76 = fma_f32x2_rn_noftz(make_float2(tap_16[16], tap_16[17]),
                                   make_float2(wf[16], wf[17]), a2_76);
        a2_76 = fma_f32x2_rn_noftz(make_float2(tap_16[24], tap_16[25]),
                                   make_float2(wf[24], wf[25]), a2_76);
        float _tanh_469;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_469)
                     : "f"(a2_76.x));
        float _tanh_470;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_470)
                     : "f"(a2_76.y));
        float2 o2_76 =
            fma_f32x2_rn_noftz(a2_76, make_float2(_tanh_469, _tanh_470), a2_76);
        yv2_19[0] = o2_76.x;
        yv2_19[1] = o2_76.y;
        float2 _f32x2_mul_a_471 = make_float2(tap_16[2], tap_16[3]);
        float2 _f32x2_mul_b_472 = make_float2(wf[2], wf[3]);
        float2 a2_77;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_77)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_471),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_472));
        a2_77 = fma_f32x2_rn_noftz(make_float2(tap_16[10], tap_16[11]),
                                   make_float2(wf[10], wf[11]), a2_77);
        a2_77 = fma_f32x2_rn_noftz(make_float2(tap_16[18], tap_16[19]),
                                   make_float2(wf[18], wf[19]), a2_77);
        a2_77 = fma_f32x2_rn_noftz(make_float2(tap_16[26], tap_16[27]),
                                   make_float2(wf[26], wf[27]), a2_77);
        float _tanh_473;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_473)
                     : "f"(a2_77.x));
        float _tanh_474;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_474)
                     : "f"(a2_77.y));
        float2 o2_77 =
            fma_f32x2_rn_noftz(a2_77, make_float2(_tanh_473, _tanh_474), a2_77);
        yv2_19[2] = o2_77.x;
        yv2_19[3] = o2_77.y;
        float2 _f32x2_mul_a_475 = make_float2(tap_16[4], tap_16[5]);
        float2 _f32x2_mul_b_476 = make_float2(wf[4], wf[5]);
        float2 a2_78;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_78)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_475),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_476));
        a2_78 = fma_f32x2_rn_noftz(make_float2(tap_16[12], tap_16[13]),
                                   make_float2(wf[12], wf[13]), a2_78);
        a2_78 = fma_f32x2_rn_noftz(make_float2(tap_16[20], tap_16[21]),
                                   make_float2(wf[20], wf[21]), a2_78);
        a2_78 = fma_f32x2_rn_noftz(make_float2(tap_16[28], tap_16[29]),
                                   make_float2(wf[28], wf[29]), a2_78);
        float _tanh_477;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_477)
                     : "f"(a2_78.x));
        float _tanh_478;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_478)
                     : "f"(a2_78.y));
        float2 o2_78 =
            fma_f32x2_rn_noftz(a2_78, make_float2(_tanh_477, _tanh_478), a2_78);
        yv2_19[4] = o2_78.x;
        yv2_19[5] = o2_78.y;
        float2 _f32x2_mul_a_479 = make_float2(tap_16[6], tap_16[7]);
        float2 _f32x2_mul_b_480 = make_float2(wf[6], wf[7]);
        float2 a2_79;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_79)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_479),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_480));
        a2_79 = fma_f32x2_rn_noftz(make_float2(tap_16[14], tap_16[15]),
                                   make_float2(wf[14], wf[15]), a2_79);
        a2_79 = fma_f32x2_rn_noftz(make_float2(tap_16[22], tap_16[23]),
                                   make_float2(wf[22], wf[23]), a2_79);
        a2_79 = fma_f32x2_rn_noftz(make_float2(tap_16[30], tap_16[31]),
                                   make_float2(wf[30], wf[31]), a2_79);
        float _tanh_481;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_481)
                     : "f"(a2_79.x));
        float _tanh_482;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_482)
                     : "f"(a2_79.y));
        float2 o2_79 =
            fma_f32x2_rn_noftz(a2_79, make_float2(_tanh_481, _tanh_482), a2_79);
        yv2_19[6] = o2_79.x;
        yv2_19[7] = o2_79.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_19[_lp * 2 + 0], yv2_19[_lp * 2 + 1 + 0]));
          yb_4[_lp + 12] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_9[8];
        yr_9[0] = __uint_as_float(yb_4[12] << 16);
        yr_9[1] = __uint_as_float(yb_4[12] & 4294901760u);
        yr_9[2] = __uint_as_float(yb_4[13] << 16);
        yr_9[3] = __uint_as_float(yb_4[13] & 4294901760u);
        yr_9[4] = __uint_as_float(yb_4[14] << 16);
        yr_9[5] = __uint_as_float(yb_4[14] & 4294901760u);
        yr_9[6] = __uint_as_float(yb_4[15] << 16);
        yr_9[7] = __uint_as_float(yb_4[15] & 4294901760u);
        float2 _f32x2_mul_a_483 = make_float2(yr_9[0], yr_9[1]);
        float2 _f32x2_mul_b_484 = make_float2(yr_9[0], yr_9[1]);
        float2 s2_9;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_9)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_483),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_484));
        s2_9 = fma_f32x2_rn_noftz(make_float2(yr_9[2], yr_9[3]),
                                  make_float2(yr_9[2], yr_9[3]), s2_9);
        s2_9 = fma_f32x2_rn_noftz(make_float2(yr_9[4], yr_9[5]),
                                  make_float2(yr_9[4], yr_9[5]), s2_9);
        s2_9 = fma_f32x2_rn_noftz(make_float2(yr_9[6], yr_9[7]),
                                  make_float2(yr_9[6], yr_9[7]), s2_9);
        float _add_485;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_485)
            : "f"(s2_9.x), "f"(s2_9.y));
        ssv_4[3] = _add_485;
        alignas(8) float rsv_1[4];
        alignas(8) float vals_1[4];
        vals_1[0] = ssv_4[0];
        vals_1[1] = ssv_4[1];
        vals_1[2] = ssv_4[2];
        vals_1[3] = ssv_4[3];
        int hi_40 = lane_1 & 8;
        float send_6 = ((hi_40 != 0) ? vals_1[0] : vals_1[2]);
        float keep_6 = ((hi_40 != 0) ? vals_1[2] : vals_1[0]);
        float _shfl_xor_sync_487 = __shfl_xor_sync(0xFFFFFFFF, send_6, 8);
        float _add_486;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_486)
            : "f"(keep_6), "f"(_shfl_xor_sync_487));
        vals_1[0] = _add_486;
        float send_7 = ((hi_40 != 0) ? vals_1[1] : vals_1[3]);
        float keep_7 = ((hi_40 != 0) ? vals_1[3] : vals_1[1]);
        float _shfl_xor_sync_489 = __shfl_xor_sync(0xFFFFFFFF, send_7, 8);
        float _add_488;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_488)
            : "f"(keep_7), "f"(_shfl_xor_sync_489));
        vals_1[1] = _add_488;
        int hi_41 = lane_1 & 4;
        float send_8 = ((hi_41 != 0) ? vals_1[0] : vals_1[1]);
        float keep_8 = ((hi_41 != 0) ? vals_1[1] : vals_1[0]);
        float _shfl_xor_sync_491 = __shfl_xor_sync(0xFFFFFFFF, send_8, 4);
        float _add_490;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_490)
            : "f"(keep_8), "f"(_shfl_xor_sync_491));
        vals_1[0] = _add_490;
        float _shfl_xor_sync_493 = __shfl_xor_sync(0xFFFFFFFF, vals_1[0], 2);
        float _add_492;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_492)
            : "f"(vals_1[0]), "f"(_shfl_xor_sync_493));
        vals_1[0] = _add_492;
        float _shfl_xor_sync_495 = __shfl_xor_sync(0xFFFFFFFF, vals_1[0], 1);
        float _add_494;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_494)
            : "f"(vals_1[0]), "f"(_shfl_xor_sync_495));
        vals_1[0] = _add_494;
        float _add_496;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_496)
            : "f"(vals_1[0]), "f"(1e-06f));
        float rs_1;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_1) : "f"(_add_496));
        float _shfl_sync_497 = __shfl_sync(0xFFFFFFFF, rs_1, lane_1 & 16);
        rsv_1[0] = _shfl_sync_497;
        float _shfl_sync_498 = __shfl_sync(0xFFFFFFFF, rs_1, (lane_1 & 16) + 4);
        rsv_1[1] = _shfl_sync_498;
        float _shfl_sync_499 = __shfl_sync(0xFFFFFFFF, rs_1, (lane_1 & 16) + 8);
        rsv_1[2] = _shfl_sync_499;
        float _shfl_sync_500 =
            __shfl_sync(0xFFFFFFFF, rs_1, (lane_1 & 16) + 12);
        rsv_1[3] = _shfl_sync_500;
        alignas(8) unsigned int ob_1[16];
        alignas(8) float on_8[8];
        float2 _f32x2_mul_a_501 =
            make_float2(__uint_as_float(yb_4[0] << 16),
                        __uint_as_float(yb_4[0] & 4294901760u));
        float2 _f32x2_mul_b_502 = make_float2(rsv_1[0], rsv_1[0]);
        float2 n2_32;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_32)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_501),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_502));
        on_8[0] = n2_32.x;
        on_8[1] = n2_32.y;
        float2 _f32x2_mul_a_503 =
            make_float2(__uint_as_float(yb_4[1] << 16),
                        __uint_as_float(yb_4[1] & 4294901760u));
        float2 _f32x2_mul_b_504 = make_float2(rsv_1[0], rsv_1[0]);
        float2 n2_33;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_33)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_503),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_504));
        on_8[2] = n2_33.x;
        on_8[3] = n2_33.y;
        float2 _f32x2_mul_a_505 =
            make_float2(__uint_as_float(yb_4[2] << 16),
                        __uint_as_float(yb_4[2] & 4294901760u));
        float2 _f32x2_mul_b_506 = make_float2(rsv_1[0], rsv_1[0]);
        float2 n2_34;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_34)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_505),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_506));
        on_8[4] = n2_34.x;
        on_8[5] = n2_34.y;
        float2 _f32x2_mul_a_507 =
            make_float2(__uint_as_float(yb_4[3] << 16),
                        __uint_as_float(yb_4[3] & 4294901760u));
        float2 _f32x2_mul_b_508 = make_float2(rsv_1[0], rsv_1[0]);
        float2 n2_35;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_35)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_507),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_508));
        on_8[6] = n2_35.x;
        on_8[7] = n2_35.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_8[_lp * 2 + 0], on_8[_lp * 2 + 1 + 0]));
          ob_1[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_9[8];
        float2 _f32x2_mul_a_509 =
            make_float2(__uint_as_float(yb_4[4] << 16),
                        __uint_as_float(yb_4[4] & 4294901760u));
        float2 _f32x2_mul_b_510 = make_float2(rsv_1[1], rsv_1[1]);
        float2 n2_36;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_36)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_509),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_510));
        on_9[0] = n2_36.x;
        on_9[1] = n2_36.y;
        float2 _f32x2_mul_a_511 =
            make_float2(__uint_as_float(yb_4[5] << 16),
                        __uint_as_float(yb_4[5] & 4294901760u));
        float2 _f32x2_mul_b_512 = make_float2(rsv_1[1], rsv_1[1]);
        float2 n2_37;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_37)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_511),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_512));
        on_9[2] = n2_37.x;
        on_9[3] = n2_37.y;
        float2 _f32x2_mul_a_513 =
            make_float2(__uint_as_float(yb_4[6] << 16),
                        __uint_as_float(yb_4[6] & 4294901760u));
        float2 _f32x2_mul_b_514 = make_float2(rsv_1[1], rsv_1[1]);
        float2 n2_38;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_38)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_513),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_514));
        on_9[4] = n2_38.x;
        on_9[5] = n2_38.y;
        float2 _f32x2_mul_a_515 =
            make_float2(__uint_as_float(yb_4[7] << 16),
                        __uint_as_float(yb_4[7] & 4294901760u));
        float2 _f32x2_mul_b_516 = make_float2(rsv_1[1], rsv_1[1]);
        float2 n2_39;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_39)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_515),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_516));
        on_9[6] = n2_39.x;
        on_9[7] = n2_39.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_9[_lp * 2 + 0], on_9[_lp * 2 + 1 + 0]));
          ob_1[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_10[8];
        float2 _f32x2_mul_a_517 =
            make_float2(__uint_as_float(yb_4[8] << 16),
                        __uint_as_float(yb_4[8] & 4294901760u));
        float2 _f32x2_mul_b_518 = make_float2(rsv_1[2], rsv_1[2]);
        float2 n2_40;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_40)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_517),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_518));
        on_10[0] = n2_40.x;
        on_10[1] = n2_40.y;
        float2 _f32x2_mul_a_519 =
            make_float2(__uint_as_float(yb_4[9] << 16),
                        __uint_as_float(yb_4[9] & 4294901760u));
        float2 _f32x2_mul_b_520 = make_float2(rsv_1[2], rsv_1[2]);
        float2 n2_41;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_41)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_519),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_520));
        on_10[2] = n2_41.x;
        on_10[3] = n2_41.y;
        float2 _f32x2_mul_a_521 =
            make_float2(__uint_as_float(yb_4[10] << 16),
                        __uint_as_float(yb_4[10] & 4294901760u));
        float2 _f32x2_mul_b_522 = make_float2(rsv_1[2], rsv_1[2]);
        float2 n2_42;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_42)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_521),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_522));
        on_10[4] = n2_42.x;
        on_10[5] = n2_42.y;
        float2 _f32x2_mul_a_523 =
            make_float2(__uint_as_float(yb_4[11] << 16),
                        __uint_as_float(yb_4[11] & 4294901760u));
        float2 _f32x2_mul_b_524 = make_float2(rsv_1[2], rsv_1[2]);
        float2 n2_43;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_43)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_523),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_524));
        on_10[6] = n2_43.x;
        on_10[7] = n2_43.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_10[_lp * 2 + 0], on_10[_lp * 2 + 1 + 0]));
          ob_1[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_11[8];
        float2 _f32x2_mul_a_525 =
            make_float2(__uint_as_float(yb_4[12] << 16),
                        __uint_as_float(yb_4[12] & 4294901760u));
        float2 _f32x2_mul_b_526 = make_float2(rsv_1[3], rsv_1[3]);
        float2 n2_44;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_44)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_525),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_526));
        on_11[0] = n2_44.x;
        on_11[1] = n2_44.y;
        float2 _f32x2_mul_a_527 =
            make_float2(__uint_as_float(yb_4[13] << 16),
                        __uint_as_float(yb_4[13] & 4294901760u));
        float2 _f32x2_mul_b_528 = make_float2(rsv_1[3], rsv_1[3]);
        float2 n2_45;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_45)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_527),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_528));
        on_11[2] = n2_45.x;
        on_11[3] = n2_45.y;
        float2 _f32x2_mul_a_529 =
            make_float2(__uint_as_float(yb_4[14] << 16),
                        __uint_as_float(yb_4[14] & 4294901760u));
        float2 _f32x2_mul_b_530 = make_float2(rsv_1[3], rsv_1[3]);
        float2 n2_46;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_46)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_529),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_530));
        on_11[4] = n2_46.x;
        on_11[5] = n2_46.y;
        float2 _f32x2_mul_a_531 =
            make_float2(__uint_as_float(yb_4[15] << 16),
                        __uint_as_float(yb_4[15] & 4294901760u));
        float2 _f32x2_mul_b_532 = make_float2(rsv_1[3], rsv_1[3]);
        float2 n2_47;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_47)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_531),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_532));
        on_11[6] = n2_47.x;
        on_11[7] = n2_47.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_11[_lp * 2 + 0], on_11[_lp * 2 + 1 + 0]));
          ob_1[_lp + 12] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(
            q + ((long long)tb * 5120ll + (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1)[0];
        reinterpret_cast<int4*>(
            q + ((long long)(tb + 1) * 5120ll + (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1 + (4))[0];
        reinterpret_cast<int4*>(
            q + ((long long)(tb + 2) * 5120ll + (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1 + (8))[0];
        reinterpret_cast<int4*>(
            q + ((long long)(tb + 3) * 5120ll + (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1 + (12))[0];
        alignas(8) unsigned int yb_5[16];
        alignas(8) float ssv_5[4];
        alignas(8) unsigned int pk2_20[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_533[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_533[0]), "=l"(_smem_raw_533[1])
            : "r"(sbase + 4096));
#else
        __int128_t _smem_raw_533;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_533)
                     : "r"(sbase + 4096));
#endif
        pk2_20[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_533)[0];
        pk2_20[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_533)[1];
        pk2_20[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_533)[2];
        pk2_20[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_533)[3];
        win[0] = __uint_as_float(pk2_20[0] << 16);
        win[1] = __uint_as_float(pk2_20[0] & 4294901760u);
        win[2] = __uint_as_float(pk2_20[1] << 16);
        win[3] = __uint_as_float(pk2_20[1] & 4294901760u);
        win[4] = __uint_as_float(pk2_20[2] << 16);
        win[5] = __uint_as_float(pk2_20[2] & 4294901760u);
        win[6] = __uint_as_float(pk2_20[3] << 16);
        win[7] = __uint_as_float(pk2_20[3] & 4294901760u);
        alignas(8) float yv2_20[8];
        alignas(8) float tap_17[32];
        tap_17[0] = win[8];
        tap_17[1] = win[9];
        tap_17[2] = win[10];
        tap_17[3] = win[11];
        tap_17[4] = win[12];
        tap_17[5] = win[13];
        tap_17[6] = win[14];
        tap_17[7] = win[15];
        tap_17[8] = win[16];
        tap_17[9] = win[17];
        tap_17[10] = win[18];
        tap_17[11] = win[19];
        tap_17[12] = win[20];
        tap_17[13] = win[21];
        tap_17[14] = win[22];
        tap_17[15] = win[23];
        tap_17[16] = win[24];
        tap_17[17] = win[25];
        tap_17[18] = win[26];
        tap_17[19] = win[27];
        tap_17[20] = win[28];
        tap_17[21] = win[29];
        tap_17[22] = win[30];
        tap_17[23] = win[31];
        tap_17[24] = win[0];
        tap_17[25] = win[1];
        tap_17[26] = win[2];
        tap_17[27] = win[3];
        tap_17[28] = win[4];
        tap_17[29] = win[5];
        tap_17[30] = win[6];
        tap_17[31] = win[7];
        float2 _f32x2_mul_a_534 = make_float2(tap_17[0], tap_17[1]);
        float2 _f32x2_mul_b_535 = make_float2(wf[0], wf[1]);
        float2 a2_80;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_80)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_534),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_535));
        a2_80 = fma_f32x2_rn_noftz(make_float2(tap_17[8], tap_17[9]),
                                   make_float2(wf[8], wf[9]), a2_80);
        a2_80 = fma_f32x2_rn_noftz(make_float2(tap_17[16], tap_17[17]),
                                   make_float2(wf[16], wf[17]), a2_80);
        a2_80 = fma_f32x2_rn_noftz(make_float2(tap_17[24], tap_17[25]),
                                   make_float2(wf[24], wf[25]), a2_80);
        float _tanh_536;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_536)
                     : "f"(a2_80.x));
        float _tanh_537;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_537)
                     : "f"(a2_80.y));
        float2 o2_80 =
            fma_f32x2_rn_noftz(a2_80, make_float2(_tanh_536, _tanh_537), a2_80);
        yv2_20[0] = o2_80.x;
        yv2_20[1] = o2_80.y;
        float2 _f32x2_mul_a_538 = make_float2(tap_17[2], tap_17[3]);
        float2 _f32x2_mul_b_539 = make_float2(wf[2], wf[3]);
        float2 a2_81;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_81)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_538),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_539));
        a2_81 = fma_f32x2_rn_noftz(make_float2(tap_17[10], tap_17[11]),
                                   make_float2(wf[10], wf[11]), a2_81);
        a2_81 = fma_f32x2_rn_noftz(make_float2(tap_17[18], tap_17[19]),
                                   make_float2(wf[18], wf[19]), a2_81);
        a2_81 = fma_f32x2_rn_noftz(make_float2(tap_17[26], tap_17[27]),
                                   make_float2(wf[26], wf[27]), a2_81);
        float _tanh_540;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_540)
                     : "f"(a2_81.x));
        float _tanh_541;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_541)
                     : "f"(a2_81.y));
        float2 o2_81 =
            fma_f32x2_rn_noftz(a2_81, make_float2(_tanh_540, _tanh_541), a2_81);
        yv2_20[2] = o2_81.x;
        yv2_20[3] = o2_81.y;
        float2 _f32x2_mul_a_542 = make_float2(tap_17[4], tap_17[5]);
        float2 _f32x2_mul_b_543 = make_float2(wf[4], wf[5]);
        float2 a2_82;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_82)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_542),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_543));
        a2_82 = fma_f32x2_rn_noftz(make_float2(tap_17[12], tap_17[13]),
                                   make_float2(wf[12], wf[13]), a2_82);
        a2_82 = fma_f32x2_rn_noftz(make_float2(tap_17[20], tap_17[21]),
                                   make_float2(wf[20], wf[21]), a2_82);
        a2_82 = fma_f32x2_rn_noftz(make_float2(tap_17[28], tap_17[29]),
                                   make_float2(wf[28], wf[29]), a2_82);
        float _tanh_544;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_544)
                     : "f"(a2_82.x));
        float _tanh_545;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_545)
                     : "f"(a2_82.y));
        float2 o2_82 =
            fma_f32x2_rn_noftz(a2_82, make_float2(_tanh_544, _tanh_545), a2_82);
        yv2_20[4] = o2_82.x;
        yv2_20[5] = o2_82.y;
        float2 _f32x2_mul_a_546 = make_float2(tap_17[6], tap_17[7]);
        float2 _f32x2_mul_b_547 = make_float2(wf[6], wf[7]);
        float2 a2_83;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_83)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_546),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_547));
        a2_83 = fma_f32x2_rn_noftz(make_float2(tap_17[14], tap_17[15]),
                                   make_float2(wf[14], wf[15]), a2_83);
        a2_83 = fma_f32x2_rn_noftz(make_float2(tap_17[22], tap_17[23]),
                                   make_float2(wf[22], wf[23]), a2_83);
        a2_83 = fma_f32x2_rn_noftz(make_float2(tap_17[30], tap_17[31]),
                                   make_float2(wf[30], wf[31]), a2_83);
        float _tanh_548;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_548)
                     : "f"(a2_83.x));
        float _tanh_549;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_549)
                     : "f"(a2_83.y));
        float2 o2_83 =
            fma_f32x2_rn_noftz(a2_83, make_float2(_tanh_548, _tanh_549), a2_83);
        yv2_20[6] = o2_83.x;
        yv2_20[7] = o2_83.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_20[_lp * 2 + 0], yv2_20[_lp * 2 + 1 + 0]));
          yb_5[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_10[8];
        yr_10[0] = __uint_as_float(yb_5[0] << 16);
        yr_10[1] = __uint_as_float(yb_5[0] & 4294901760u);
        yr_10[2] = __uint_as_float(yb_5[1] << 16);
        yr_10[3] = __uint_as_float(yb_5[1] & 4294901760u);
        yr_10[4] = __uint_as_float(yb_5[2] << 16);
        yr_10[5] = __uint_as_float(yb_5[2] & 4294901760u);
        yr_10[6] = __uint_as_float(yb_5[3] << 16);
        yr_10[7] = __uint_as_float(yb_5[3] & 4294901760u);
        float2 _f32x2_mul_a_550 = make_float2(yr_10[0], yr_10[1]);
        float2 _f32x2_mul_b_551 = make_float2(yr_10[0], yr_10[1]);
        float2 s2_10;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_10)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_550),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_551));
        s2_10 = fma_f32x2_rn_noftz(make_float2(yr_10[2], yr_10[3]),
                                   make_float2(yr_10[2], yr_10[3]), s2_10);
        s2_10 = fma_f32x2_rn_noftz(make_float2(yr_10[4], yr_10[5]),
                                   make_float2(yr_10[4], yr_10[5]), s2_10);
        s2_10 = fma_f32x2_rn_noftz(make_float2(yr_10[6], yr_10[7]),
                                   make_float2(yr_10[6], yr_10[7]), s2_10);
        float _add_552;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_552)
            : "f"(s2_10.x), "f"(s2_10.y));
        ssv_5[0] = _add_552;
        alignas(8) unsigned int pk2_21[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_553[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_553[0]), "=l"(_smem_raw_553[1])
            : "r"(sbase + 5120));
#else
        __int128_t _smem_raw_553;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_553)
                     : "r"(sbase + 5120));
#endif
        pk2_21[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_553)[0];
        pk2_21[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_553)[1];
        pk2_21[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_553)[2];
        pk2_21[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_553)[3];
        win[8] = __uint_as_float(pk2_21[0] << 16);
        win[9] = __uint_as_float(pk2_21[0] & 4294901760u);
        win[10] = __uint_as_float(pk2_21[1] << 16);
        win[11] = __uint_as_float(pk2_21[1] & 4294901760u);
        win[12] = __uint_as_float(pk2_21[2] << 16);
        win[13] = __uint_as_float(pk2_21[2] & 4294901760u);
        win[14] = __uint_as_float(pk2_21[3] << 16);
        win[15] = __uint_as_float(pk2_21[3] & 4294901760u);
        alignas(8) float yv2_21[8];
        alignas(8) float tap_18[32];
        tap_18[0] = win[16];
        tap_18[1] = win[17];
        tap_18[2] = win[18];
        tap_18[3] = win[19];
        tap_18[4] = win[20];
        tap_18[5] = win[21];
        tap_18[6] = win[22];
        tap_18[7] = win[23];
        tap_18[8] = win[24];
        tap_18[9] = win[25];
        tap_18[10] = win[26];
        tap_18[11] = win[27];
        tap_18[12] = win[28];
        tap_18[13] = win[29];
        tap_18[14] = win[30];
        tap_18[15] = win[31];
        tap_18[16] = win[0];
        tap_18[17] = win[1];
        tap_18[18] = win[2];
        tap_18[19] = win[3];
        tap_18[20] = win[4];
        tap_18[21] = win[5];
        tap_18[22] = win[6];
        tap_18[23] = win[7];
        tap_18[24] = win[8];
        tap_18[25] = win[9];
        tap_18[26] = win[10];
        tap_18[27] = win[11];
        tap_18[28] = win[12];
        tap_18[29] = win[13];
        tap_18[30] = win[14];
        tap_18[31] = win[15];
        float2 _f32x2_mul_a_554 = make_float2(tap_18[0], tap_18[1]);
        float2 _f32x2_mul_b_555 = make_float2(wf[0], wf[1]);
        float2 a2_84;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_84)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_554),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_555));
        a2_84 = fma_f32x2_rn_noftz(make_float2(tap_18[8], tap_18[9]),
                                   make_float2(wf[8], wf[9]), a2_84);
        a2_84 = fma_f32x2_rn_noftz(make_float2(tap_18[16], tap_18[17]),
                                   make_float2(wf[16], wf[17]), a2_84);
        a2_84 = fma_f32x2_rn_noftz(make_float2(tap_18[24], tap_18[25]),
                                   make_float2(wf[24], wf[25]), a2_84);
        float _tanh_556;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_556)
                     : "f"(a2_84.x));
        float _tanh_557;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_557)
                     : "f"(a2_84.y));
        float2 o2_84 =
            fma_f32x2_rn_noftz(a2_84, make_float2(_tanh_556, _tanh_557), a2_84);
        yv2_21[0] = o2_84.x;
        yv2_21[1] = o2_84.y;
        float2 _f32x2_mul_a_558 = make_float2(tap_18[2], tap_18[3]);
        float2 _f32x2_mul_b_559 = make_float2(wf[2], wf[3]);
        float2 a2_85;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_85)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_558),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_559));
        a2_85 = fma_f32x2_rn_noftz(make_float2(tap_18[10], tap_18[11]),
                                   make_float2(wf[10], wf[11]), a2_85);
        a2_85 = fma_f32x2_rn_noftz(make_float2(tap_18[18], tap_18[19]),
                                   make_float2(wf[18], wf[19]), a2_85);
        a2_85 = fma_f32x2_rn_noftz(make_float2(tap_18[26], tap_18[27]),
                                   make_float2(wf[26], wf[27]), a2_85);
        float _tanh_560;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_560)
                     : "f"(a2_85.x));
        float _tanh_561;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_561)
                     : "f"(a2_85.y));
        float2 o2_85 =
            fma_f32x2_rn_noftz(a2_85, make_float2(_tanh_560, _tanh_561), a2_85);
        yv2_21[2] = o2_85.x;
        yv2_21[3] = o2_85.y;
        float2 _f32x2_mul_a_562 = make_float2(tap_18[4], tap_18[5]);
        float2 _f32x2_mul_b_563 = make_float2(wf[4], wf[5]);
        float2 a2_86;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_86)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_562),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_563));
        a2_86 = fma_f32x2_rn_noftz(make_float2(tap_18[12], tap_18[13]),
                                   make_float2(wf[12], wf[13]), a2_86);
        a2_86 = fma_f32x2_rn_noftz(make_float2(tap_18[20], tap_18[21]),
                                   make_float2(wf[20], wf[21]), a2_86);
        a2_86 = fma_f32x2_rn_noftz(make_float2(tap_18[28], tap_18[29]),
                                   make_float2(wf[28], wf[29]), a2_86);
        float _tanh_564;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_564)
                     : "f"(a2_86.x));
        float _tanh_565;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_565)
                     : "f"(a2_86.y));
        float2 o2_86 =
            fma_f32x2_rn_noftz(a2_86, make_float2(_tanh_564, _tanh_565), a2_86);
        yv2_21[4] = o2_86.x;
        yv2_21[5] = o2_86.y;
        float2 _f32x2_mul_a_566 = make_float2(tap_18[6], tap_18[7]);
        float2 _f32x2_mul_b_567 = make_float2(wf[6], wf[7]);
        float2 a2_87;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_87)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_566),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_567));
        a2_87 = fma_f32x2_rn_noftz(make_float2(tap_18[14], tap_18[15]),
                                   make_float2(wf[14], wf[15]), a2_87);
        a2_87 = fma_f32x2_rn_noftz(make_float2(tap_18[22], tap_18[23]),
                                   make_float2(wf[22], wf[23]), a2_87);
        a2_87 = fma_f32x2_rn_noftz(make_float2(tap_18[30], tap_18[31]),
                                   make_float2(wf[30], wf[31]), a2_87);
        float _tanh_568;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_568)
                     : "f"(a2_87.x));
        float _tanh_569;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_569)
                     : "f"(a2_87.y));
        float2 o2_87 =
            fma_f32x2_rn_noftz(a2_87, make_float2(_tanh_568, _tanh_569), a2_87);
        yv2_21[6] = o2_87.x;
        yv2_21[7] = o2_87.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_21[_lp * 2 + 0], yv2_21[_lp * 2 + 1 + 0]));
          yb_5[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_11[8];
        yr_11[0] = __uint_as_float(yb_5[4] << 16);
        yr_11[1] = __uint_as_float(yb_5[4] & 4294901760u);
        yr_11[2] = __uint_as_float(yb_5[5] << 16);
        yr_11[3] = __uint_as_float(yb_5[5] & 4294901760u);
        yr_11[4] = __uint_as_float(yb_5[6] << 16);
        yr_11[5] = __uint_as_float(yb_5[6] & 4294901760u);
        yr_11[6] = __uint_as_float(yb_5[7] << 16);
        yr_11[7] = __uint_as_float(yb_5[7] & 4294901760u);
        float2 _f32x2_mul_a_570 = make_float2(yr_11[0], yr_11[1]);
        float2 _f32x2_mul_b_571 = make_float2(yr_11[0], yr_11[1]);
        float2 s2_11;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_11)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_570),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_571));
        s2_11 = fma_f32x2_rn_noftz(make_float2(yr_11[2], yr_11[3]),
                                   make_float2(yr_11[2], yr_11[3]), s2_11);
        s2_11 = fma_f32x2_rn_noftz(make_float2(yr_11[4], yr_11[5]),
                                   make_float2(yr_11[4], yr_11[5]), s2_11);
        s2_11 = fma_f32x2_rn_noftz(make_float2(yr_11[6], yr_11[7]),
                                   make_float2(yr_11[6], yr_11[7]), s2_11);
        float _add_572;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_572)
            : "f"(s2_11.x), "f"(s2_11.y));
        ssv_5[1] = _add_572;
        alignas(8) unsigned int pk2_22[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_573[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_573[0]), "=l"(_smem_raw_573[1])
            : "r"(sbase + 6144));
#else
        __int128_t _smem_raw_573;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_573)
                     : "r"(sbase + 6144));
#endif
        pk2_22[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_573)[0];
        pk2_22[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_573)[1];
        pk2_22[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_573)[2];
        pk2_22[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_573)[3];
        win[16] = __uint_as_float(pk2_22[0] << 16);
        win[17] = __uint_as_float(pk2_22[0] & 4294901760u);
        win[18] = __uint_as_float(pk2_22[1] << 16);
        win[19] = __uint_as_float(pk2_22[1] & 4294901760u);
        win[20] = __uint_as_float(pk2_22[2] << 16);
        win[21] = __uint_as_float(pk2_22[2] & 4294901760u);
        win[22] = __uint_as_float(pk2_22[3] << 16);
        win[23] = __uint_as_float(pk2_22[3] & 4294901760u);
        alignas(8) float yv2_22[8];
        alignas(8) float tap_19[32];
        tap_19[0] = win[24];
        tap_19[1] = win[25];
        tap_19[2] = win[26];
        tap_19[3] = win[27];
        tap_19[4] = win[28];
        tap_19[5] = win[29];
        tap_19[6] = win[30];
        tap_19[7] = win[31];
        tap_19[8] = win[0];
        tap_19[9] = win[1];
        tap_19[10] = win[2];
        tap_19[11] = win[3];
        tap_19[12] = win[4];
        tap_19[13] = win[5];
        tap_19[14] = win[6];
        tap_19[15] = win[7];
        tap_19[16] = win[8];
        tap_19[17] = win[9];
        tap_19[18] = win[10];
        tap_19[19] = win[11];
        tap_19[20] = win[12];
        tap_19[21] = win[13];
        tap_19[22] = win[14];
        tap_19[23] = win[15];
        tap_19[24] = win[16];
        tap_19[25] = win[17];
        tap_19[26] = win[18];
        tap_19[27] = win[19];
        tap_19[28] = win[20];
        tap_19[29] = win[21];
        tap_19[30] = win[22];
        tap_19[31] = win[23];
        float2 _f32x2_mul_a_574 = make_float2(tap_19[0], tap_19[1]);
        float2 _f32x2_mul_b_575 = make_float2(wf[0], wf[1]);
        float2 a2_88;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_88)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_574),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_575));
        a2_88 = fma_f32x2_rn_noftz(make_float2(tap_19[8], tap_19[9]),
                                   make_float2(wf[8], wf[9]), a2_88);
        a2_88 = fma_f32x2_rn_noftz(make_float2(tap_19[16], tap_19[17]),
                                   make_float2(wf[16], wf[17]), a2_88);
        a2_88 = fma_f32x2_rn_noftz(make_float2(tap_19[24], tap_19[25]),
                                   make_float2(wf[24], wf[25]), a2_88);
        float _tanh_576;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_576)
                     : "f"(a2_88.x));
        float _tanh_577;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_577)
                     : "f"(a2_88.y));
        float2 o2_88 =
            fma_f32x2_rn_noftz(a2_88, make_float2(_tanh_576, _tanh_577), a2_88);
        yv2_22[0] = o2_88.x;
        yv2_22[1] = o2_88.y;
        float2 _f32x2_mul_a_578 = make_float2(tap_19[2], tap_19[3]);
        float2 _f32x2_mul_b_579 = make_float2(wf[2], wf[3]);
        float2 a2_89;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_89)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_578),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_579));
        a2_89 = fma_f32x2_rn_noftz(make_float2(tap_19[10], tap_19[11]),
                                   make_float2(wf[10], wf[11]), a2_89);
        a2_89 = fma_f32x2_rn_noftz(make_float2(tap_19[18], tap_19[19]),
                                   make_float2(wf[18], wf[19]), a2_89);
        a2_89 = fma_f32x2_rn_noftz(make_float2(tap_19[26], tap_19[27]),
                                   make_float2(wf[26], wf[27]), a2_89);
        float _tanh_580;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_580)
                     : "f"(a2_89.x));
        float _tanh_581;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_581)
                     : "f"(a2_89.y));
        float2 o2_89 =
            fma_f32x2_rn_noftz(a2_89, make_float2(_tanh_580, _tanh_581), a2_89);
        yv2_22[2] = o2_89.x;
        yv2_22[3] = o2_89.y;
        float2 _f32x2_mul_a_582 = make_float2(tap_19[4], tap_19[5]);
        float2 _f32x2_mul_b_583 = make_float2(wf[4], wf[5]);
        float2 a2_90;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_90)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_582),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_583));
        a2_90 = fma_f32x2_rn_noftz(make_float2(tap_19[12], tap_19[13]),
                                   make_float2(wf[12], wf[13]), a2_90);
        a2_90 = fma_f32x2_rn_noftz(make_float2(tap_19[20], tap_19[21]),
                                   make_float2(wf[20], wf[21]), a2_90);
        a2_90 = fma_f32x2_rn_noftz(make_float2(tap_19[28], tap_19[29]),
                                   make_float2(wf[28], wf[29]), a2_90);
        float _tanh_584;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_584)
                     : "f"(a2_90.x));
        float _tanh_585;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_585)
                     : "f"(a2_90.y));
        float2 o2_90 =
            fma_f32x2_rn_noftz(a2_90, make_float2(_tanh_584, _tanh_585), a2_90);
        yv2_22[4] = o2_90.x;
        yv2_22[5] = o2_90.y;
        float2 _f32x2_mul_a_586 = make_float2(tap_19[6], tap_19[7]);
        float2 _f32x2_mul_b_587 = make_float2(wf[6], wf[7]);
        float2 a2_91;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_91)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_586),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_587));
        a2_91 = fma_f32x2_rn_noftz(make_float2(tap_19[14], tap_19[15]),
                                   make_float2(wf[14], wf[15]), a2_91);
        a2_91 = fma_f32x2_rn_noftz(make_float2(tap_19[22], tap_19[23]),
                                   make_float2(wf[22], wf[23]), a2_91);
        a2_91 = fma_f32x2_rn_noftz(make_float2(tap_19[30], tap_19[31]),
                                   make_float2(wf[30], wf[31]), a2_91);
        float _tanh_588;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_588)
                     : "f"(a2_91.x));
        float _tanh_589;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_589)
                     : "f"(a2_91.y));
        float2 o2_91 =
            fma_f32x2_rn_noftz(a2_91, make_float2(_tanh_588, _tanh_589), a2_91);
        yv2_22[6] = o2_91.x;
        yv2_22[7] = o2_91.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_22[_lp * 2 + 0], yv2_22[_lp * 2 + 1 + 0]));
          yb_5[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_12[8];
        yr_12[0] = __uint_as_float(yb_5[8] << 16);
        yr_12[1] = __uint_as_float(yb_5[8] & 4294901760u);
        yr_12[2] = __uint_as_float(yb_5[9] << 16);
        yr_12[3] = __uint_as_float(yb_5[9] & 4294901760u);
        yr_12[4] = __uint_as_float(yb_5[10] << 16);
        yr_12[5] = __uint_as_float(yb_5[10] & 4294901760u);
        yr_12[6] = __uint_as_float(yb_5[11] << 16);
        yr_12[7] = __uint_as_float(yb_5[11] & 4294901760u);
        float2 _f32x2_mul_a_590 = make_float2(yr_12[0], yr_12[1]);
        float2 _f32x2_mul_b_591 = make_float2(yr_12[0], yr_12[1]);
        float2 s2_12;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_12)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_590),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_591));
        s2_12 = fma_f32x2_rn_noftz(make_float2(yr_12[2], yr_12[3]),
                                   make_float2(yr_12[2], yr_12[3]), s2_12);
        s2_12 = fma_f32x2_rn_noftz(make_float2(yr_12[4], yr_12[5]),
                                   make_float2(yr_12[4], yr_12[5]), s2_12);
        s2_12 = fma_f32x2_rn_noftz(make_float2(yr_12[6], yr_12[7]),
                                   make_float2(yr_12[6], yr_12[7]), s2_12);
        float _add_592;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_592)
            : "f"(s2_12.x), "f"(s2_12.y));
        ssv_5[2] = _add_592;
        alignas(8) unsigned int pk2_23[4];
#if defined(_MSC_VER)
        uint64_t _smem_raw_593[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_593[0]), "=l"(_smem_raw_593[1])
            : "r"(sbase + 7168));
#else
        __int128_t _smem_raw_593;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_593)
                     : "r"(sbase + 7168));
#endif
        pk2_23[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_593)[0];
        pk2_23[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_593)[1];
        pk2_23[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_593)[2];
        pk2_23[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_593)[3];
        win[24] = __uint_as_float(pk2_23[0] << 16);
        win[25] = __uint_as_float(pk2_23[0] & 4294901760u);
        win[26] = __uint_as_float(pk2_23[1] << 16);
        win[27] = __uint_as_float(pk2_23[1] & 4294901760u);
        win[28] = __uint_as_float(pk2_23[2] << 16);
        win[29] = __uint_as_float(pk2_23[2] & 4294901760u);
        win[30] = __uint_as_float(pk2_23[3] << 16);
        win[31] = __uint_as_float(pk2_23[3] & 4294901760u);
        alignas(8) float yv2_23[8];
        alignas(8) float tap_20[32];
        tap_20[0] = win[0];
        tap_20[1] = win[1];
        tap_20[2] = win[2];
        tap_20[3] = win[3];
        tap_20[4] = win[4];
        tap_20[5] = win[5];
        tap_20[6] = win[6];
        tap_20[7] = win[7];
        tap_20[8] = win[8];
        tap_20[9] = win[9];
        tap_20[10] = win[10];
        tap_20[11] = win[11];
        tap_20[12] = win[12];
        tap_20[13] = win[13];
        tap_20[14] = win[14];
        tap_20[15] = win[15];
        tap_20[16] = win[16];
        tap_20[17] = win[17];
        tap_20[18] = win[18];
        tap_20[19] = win[19];
        tap_20[20] = win[20];
        tap_20[21] = win[21];
        tap_20[22] = win[22];
        tap_20[23] = win[23];
        tap_20[24] = win[24];
        tap_20[25] = win[25];
        tap_20[26] = win[26];
        tap_20[27] = win[27];
        tap_20[28] = win[28];
        tap_20[29] = win[29];
        tap_20[30] = win[30];
        tap_20[31] = win[31];
        float2 _f32x2_mul_a_594 = make_float2(tap_20[0], tap_20[1]);
        float2 _f32x2_mul_b_595 = make_float2(wf[0], wf[1]);
        float2 a2_92;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_92)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_594),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_595));
        a2_92 = fma_f32x2_rn_noftz(make_float2(tap_20[8], tap_20[9]),
                                   make_float2(wf[8], wf[9]), a2_92);
        a2_92 = fma_f32x2_rn_noftz(make_float2(tap_20[16], tap_20[17]),
                                   make_float2(wf[16], wf[17]), a2_92);
        a2_92 = fma_f32x2_rn_noftz(make_float2(tap_20[24], tap_20[25]),
                                   make_float2(wf[24], wf[25]), a2_92);
        float _tanh_596;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_596)
                     : "f"(a2_92.x));
        float _tanh_597;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_597)
                     : "f"(a2_92.y));
        float2 o2_92 =
            fma_f32x2_rn_noftz(a2_92, make_float2(_tanh_596, _tanh_597), a2_92);
        yv2_23[0] = o2_92.x;
        yv2_23[1] = o2_92.y;
        float2 _f32x2_mul_a_598 = make_float2(tap_20[2], tap_20[3]);
        float2 _f32x2_mul_b_599 = make_float2(wf[2], wf[3]);
        float2 a2_93;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_93)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_598),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_599));
        a2_93 = fma_f32x2_rn_noftz(make_float2(tap_20[10], tap_20[11]),
                                   make_float2(wf[10], wf[11]), a2_93);
        a2_93 = fma_f32x2_rn_noftz(make_float2(tap_20[18], tap_20[19]),
                                   make_float2(wf[18], wf[19]), a2_93);
        a2_93 = fma_f32x2_rn_noftz(make_float2(tap_20[26], tap_20[27]),
                                   make_float2(wf[26], wf[27]), a2_93);
        float _tanh_600;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_600)
                     : "f"(a2_93.x));
        float _tanh_601;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_601)
                     : "f"(a2_93.y));
        float2 o2_93 =
            fma_f32x2_rn_noftz(a2_93, make_float2(_tanh_600, _tanh_601), a2_93);
        yv2_23[2] = o2_93.x;
        yv2_23[3] = o2_93.y;
        float2 _f32x2_mul_a_602 = make_float2(tap_20[4], tap_20[5]);
        float2 _f32x2_mul_b_603 = make_float2(wf[4], wf[5]);
        float2 a2_94;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_94)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_602),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_603));
        a2_94 = fma_f32x2_rn_noftz(make_float2(tap_20[12], tap_20[13]),
                                   make_float2(wf[12], wf[13]), a2_94);
        a2_94 = fma_f32x2_rn_noftz(make_float2(tap_20[20], tap_20[21]),
                                   make_float2(wf[20], wf[21]), a2_94);
        a2_94 = fma_f32x2_rn_noftz(make_float2(tap_20[28], tap_20[29]),
                                   make_float2(wf[28], wf[29]), a2_94);
        float _tanh_604;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_604)
                     : "f"(a2_94.x));
        float _tanh_605;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_605)
                     : "f"(a2_94.y));
        float2 o2_94 =
            fma_f32x2_rn_noftz(a2_94, make_float2(_tanh_604, _tanh_605), a2_94);
        yv2_23[4] = o2_94.x;
        yv2_23[5] = o2_94.y;
        float2 _f32x2_mul_a_606 = make_float2(tap_20[6], tap_20[7]);
        float2 _f32x2_mul_b_607 = make_float2(wf[6], wf[7]);
        float2 a2_95;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_95)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_606),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_607));
        a2_95 = fma_f32x2_rn_noftz(make_float2(tap_20[14], tap_20[15]),
                                   make_float2(wf[14], wf[15]), a2_95);
        a2_95 = fma_f32x2_rn_noftz(make_float2(tap_20[22], tap_20[23]),
                                   make_float2(wf[22], wf[23]), a2_95);
        a2_95 = fma_f32x2_rn_noftz(make_float2(tap_20[30], tap_20[31]),
                                   make_float2(wf[30], wf[31]), a2_95);
        float _tanh_608;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_608)
                     : "f"(a2_95.x));
        float _tanh_609;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_609)
                     : "f"(a2_95.y));
        float2 o2_95 =
            fma_f32x2_rn_noftz(a2_95, make_float2(_tanh_608, _tanh_609), a2_95);
        yv2_23[6] = o2_95.x;
        yv2_23[7] = o2_95.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv2_23[_lp * 2 + 0], yv2_23[_lp * 2 + 1 + 0]));
          yb_5[_lp + 12] = *(uint32_t*)&_bf2;
        }
        alignas(8) float yr_13[8];
        yr_13[0] = __uint_as_float(yb_5[12] << 16);
        yr_13[1] = __uint_as_float(yb_5[12] & 4294901760u);
        yr_13[2] = __uint_as_float(yb_5[13] << 16);
        yr_13[3] = __uint_as_float(yb_5[13] & 4294901760u);
        yr_13[4] = __uint_as_float(yb_5[14] << 16);
        yr_13[5] = __uint_as_float(yb_5[14] & 4294901760u);
        yr_13[6] = __uint_as_float(yb_5[15] << 16);
        yr_13[7] = __uint_as_float(yb_5[15] & 4294901760u);
        float2 _f32x2_mul_a_610 = make_float2(yr_13[0], yr_13[1]);
        float2 _f32x2_mul_b_611 = make_float2(yr_13[0], yr_13[1]);
        float2 s2_13;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&s2_13)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_610),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_611));
        s2_13 = fma_f32x2_rn_noftz(make_float2(yr_13[2], yr_13[3]),
                                   make_float2(yr_13[2], yr_13[3]), s2_13);
        s2_13 = fma_f32x2_rn_noftz(make_float2(yr_13[4], yr_13[5]),
                                   make_float2(yr_13[4], yr_13[5]), s2_13);
        s2_13 = fma_f32x2_rn_noftz(make_float2(yr_13[6], yr_13[7]),
                                   make_float2(yr_13[6], yr_13[7]), s2_13);
        float _add_612;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_612)
            : "f"(s2_13.x), "f"(s2_13.y));
        ssv_5[3] = _add_612;
        alignas(8) float rsv_1_1[4];
        alignas(8) float vals_1_1[4];
        vals_1_1[0] = ssv_5[0];
        vals_1_1[1] = ssv_5[1];
        vals_1_1[2] = ssv_5[2];
        vals_1_1[3] = ssv_5[3];
        int hi_42 = lane_1 & 8;
        float send_9 = ((hi_42 != 0) ? vals_1_1[0] : vals_1_1[2]);
        float keep_9 = ((hi_42 != 0) ? vals_1_1[2] : vals_1_1[0]);
        float _shfl_xor_sync_614 = __shfl_xor_sync(0xFFFFFFFF, send_9, 8);
        float _add_613;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_613)
            : "f"(keep_9), "f"(_shfl_xor_sync_614));
        vals_1_1[0] = _add_613;
        float send_10 = ((hi_42 != 0) ? vals_1_1[1] : vals_1_1[3]);
        float keep_10 = ((hi_42 != 0) ? vals_1_1[3] : vals_1_1[1]);
        float _shfl_xor_sync_616 = __shfl_xor_sync(0xFFFFFFFF, send_10, 8);
        float _add_615;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_615)
            : "f"(keep_10), "f"(_shfl_xor_sync_616));
        vals_1_1[1] = _add_615;
        int hi_43 = lane_1 & 4;
        float send_11 = ((hi_43 != 0) ? vals_1_1[0] : vals_1_1[1]);
        float keep_11 = ((hi_43 != 0) ? vals_1_1[1] : vals_1_1[0]);
        float _shfl_xor_sync_618 = __shfl_xor_sync(0xFFFFFFFF, send_11, 4);
        float _add_617;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_617)
            : "f"(keep_11), "f"(_shfl_xor_sync_618));
        vals_1_1[0] = _add_617;
        float _shfl_xor_sync_620 = __shfl_xor_sync(0xFFFFFFFF, vals_1_1[0], 2);
        float _add_619;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_619)
            : "f"(vals_1_1[0]), "f"(_shfl_xor_sync_620));
        vals_1_1[0] = _add_619;
        float _shfl_xor_sync_622 = __shfl_xor_sync(0xFFFFFFFF, vals_1_1[0], 1);
        float _add_621;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_621)
            : "f"(vals_1_1[0]), "f"(_shfl_xor_sync_622));
        vals_1_1[0] = _add_621;
        float _add_623;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_623)
            : "f"(vals_1_1[0]), "f"(1e-06f));
        float rs_1_1;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_1_1) : "f"(_add_623));
        float _shfl_sync_624 = __shfl_sync(0xFFFFFFFF, rs_1_1, lane_1 & 16);
        rsv_1_1[0] = _shfl_sync_624;
        float _shfl_sync_625 =
            __shfl_sync(0xFFFFFFFF, rs_1_1, (lane_1 & 16) + 4);
        rsv_1_1[1] = _shfl_sync_625;
        float _shfl_sync_626 =
            __shfl_sync(0xFFFFFFFF, rs_1_1, (lane_1 & 16) + 8);
        rsv_1_1[2] = _shfl_sync_626;
        float _shfl_sync_627 =
            __shfl_sync(0xFFFFFFFF, rs_1_1, (lane_1 & 16) + 12);
        rsv_1_1[3] = _shfl_sync_627;
        alignas(8) unsigned int ob_1_1[16];
        alignas(8) float on_12[8];
        float2 _f32x2_mul_a_628 =
            make_float2(__uint_as_float(yb_5[0] << 16),
                        __uint_as_float(yb_5[0] & 4294901760u));
        float2 _f32x2_mul_b_629 = make_float2(rsv_1_1[0], rsv_1_1[0]);
        float2 n2_48;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_48)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_628),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_629));
        on_12[0] = n2_48.x;
        on_12[1] = n2_48.y;
        float2 _f32x2_mul_a_630 =
            make_float2(__uint_as_float(yb_5[1] << 16),
                        __uint_as_float(yb_5[1] & 4294901760u));
        float2 _f32x2_mul_b_631 = make_float2(rsv_1_1[0], rsv_1_1[0]);
        float2 n2_49;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_49)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_630),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_631));
        on_12[2] = n2_49.x;
        on_12[3] = n2_49.y;
        float2 _f32x2_mul_a_632 =
            make_float2(__uint_as_float(yb_5[2] << 16),
                        __uint_as_float(yb_5[2] & 4294901760u));
        float2 _f32x2_mul_b_633 = make_float2(rsv_1_1[0], rsv_1_1[0]);
        float2 n2_50;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_50)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_632),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_633));
        on_12[4] = n2_50.x;
        on_12[5] = n2_50.y;
        float2 _f32x2_mul_a_634 =
            make_float2(__uint_as_float(yb_5[3] << 16),
                        __uint_as_float(yb_5[3] & 4294901760u));
        float2 _f32x2_mul_b_635 = make_float2(rsv_1_1[0], rsv_1_1[0]);
        float2 n2_51;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_51)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_634),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_635));
        on_12[6] = n2_51.x;
        on_12[7] = n2_51.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_12[_lp * 2 + 0], on_12[_lp * 2 + 1 + 0]));
          ob_1_1[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_13[8];
        float2 _f32x2_mul_a_636 =
            make_float2(__uint_as_float(yb_5[4] << 16),
                        __uint_as_float(yb_5[4] & 4294901760u));
        float2 _f32x2_mul_b_637 = make_float2(rsv_1_1[1], rsv_1_1[1]);
        float2 n2_52;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_52)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_636),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_637));
        on_13[0] = n2_52.x;
        on_13[1] = n2_52.y;
        float2 _f32x2_mul_a_638 =
            make_float2(__uint_as_float(yb_5[5] << 16),
                        __uint_as_float(yb_5[5] & 4294901760u));
        float2 _f32x2_mul_b_639 = make_float2(rsv_1_1[1], rsv_1_1[1]);
        float2 n2_53;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_53)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_638),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_639));
        on_13[2] = n2_53.x;
        on_13[3] = n2_53.y;
        float2 _f32x2_mul_a_640 =
            make_float2(__uint_as_float(yb_5[6] << 16),
                        __uint_as_float(yb_5[6] & 4294901760u));
        float2 _f32x2_mul_b_641 = make_float2(rsv_1_1[1], rsv_1_1[1]);
        float2 n2_54;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_54)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_640),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_641));
        on_13[4] = n2_54.x;
        on_13[5] = n2_54.y;
        float2 _f32x2_mul_a_642 =
            make_float2(__uint_as_float(yb_5[7] << 16),
                        __uint_as_float(yb_5[7] & 4294901760u));
        float2 _f32x2_mul_b_643 = make_float2(rsv_1_1[1], rsv_1_1[1]);
        float2 n2_55;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_55)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_642),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_643));
        on_13[6] = n2_55.x;
        on_13[7] = n2_55.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_13[_lp * 2 + 0], on_13[_lp * 2 + 1 + 0]));
          ob_1_1[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_14[8];
        float2 _f32x2_mul_a_644 =
            make_float2(__uint_as_float(yb_5[8] << 16),
                        __uint_as_float(yb_5[8] & 4294901760u));
        float2 _f32x2_mul_b_645 = make_float2(rsv_1_1[2], rsv_1_1[2]);
        float2 n2_56;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_56)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_644),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_645));
        on_14[0] = n2_56.x;
        on_14[1] = n2_56.y;
        float2 _f32x2_mul_a_646 =
            make_float2(__uint_as_float(yb_5[9] << 16),
                        __uint_as_float(yb_5[9] & 4294901760u));
        float2 _f32x2_mul_b_647 = make_float2(rsv_1_1[2], rsv_1_1[2]);
        float2 n2_57;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_57)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_646),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_647));
        on_14[2] = n2_57.x;
        on_14[3] = n2_57.y;
        float2 _f32x2_mul_a_648 =
            make_float2(__uint_as_float(yb_5[10] << 16),
                        __uint_as_float(yb_5[10] & 4294901760u));
        float2 _f32x2_mul_b_649 = make_float2(rsv_1_1[2], rsv_1_1[2]);
        float2 n2_58;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_58)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_648),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_649));
        on_14[4] = n2_58.x;
        on_14[5] = n2_58.y;
        float2 _f32x2_mul_a_650 =
            make_float2(__uint_as_float(yb_5[11] << 16),
                        __uint_as_float(yb_5[11] & 4294901760u));
        float2 _f32x2_mul_b_651 = make_float2(rsv_1_1[2], rsv_1_1[2]);
        float2 n2_59;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_59)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_650),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_651));
        on_14[6] = n2_59.x;
        on_14[7] = n2_59.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_14[_lp * 2 + 0], on_14[_lp * 2 + 1 + 0]));
          ob_1_1[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_15[8];
        float2 _f32x2_mul_a_652 =
            make_float2(__uint_as_float(yb_5[12] << 16),
                        __uint_as_float(yb_5[12] & 4294901760u));
        float2 _f32x2_mul_b_653 = make_float2(rsv_1_1[3], rsv_1_1[3]);
        float2 n2_60;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_60)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_652),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_653));
        on_15[0] = n2_60.x;
        on_15[1] = n2_60.y;
        float2 _f32x2_mul_a_654 =
            make_float2(__uint_as_float(yb_5[13] << 16),
                        __uint_as_float(yb_5[13] & 4294901760u));
        float2 _f32x2_mul_b_655 = make_float2(rsv_1_1[3], rsv_1_1[3]);
        float2 n2_61;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_61)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_654),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_655));
        on_15[2] = n2_61.x;
        on_15[3] = n2_61.y;
        float2 _f32x2_mul_a_656 =
            make_float2(__uint_as_float(yb_5[14] << 16),
                        __uint_as_float(yb_5[14] & 4294901760u));
        float2 _f32x2_mul_b_657 = make_float2(rsv_1_1[3], rsv_1_1[3]);
        float2 n2_62;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_62)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_656),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_657));
        on_15[4] = n2_62.x;
        on_15[5] = n2_62.y;
        float2 _f32x2_mul_a_658 =
            make_float2(__uint_as_float(yb_5[15] << 16),
                        __uint_as_float(yb_5[15] & 4294901760u));
        float2 _f32x2_mul_b_659 = make_float2(rsv_1_1[3], rsv_1_1[3]);
        float2 n2_63;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_63)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_658),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_659));
        on_15[6] = n2_63.x;
        on_15[7] = n2_63.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_15[_lp * 2 + 0], on_15[_lp * 2 + 1 + 0]));
          ob_1_1[_lp + 12] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(
            q + ((long long)(tb + 4) * 5120ll + (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1_1)[0];
        reinterpret_cast<int4*>(q + ((long long)(tb + 4 + 1) * 5120ll +
                                     (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1_1 + (4))[0];
        reinterpret_cast<int4*>(q + ((long long)(tb + 4 + 2) * 5120ll +
                                     (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1_1 + (8))[0];
        reinterpret_cast<int4*>(q + ((long long)(tb + 4 + 3) * 5120ll +
                                     (long long)(c0 - 23040)))[0] =
            reinterpret_cast<int4*>(ob_1_1 + (12))[0];
      }
    } else {
      int t_0 = tb;
      if (t_0 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_660[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_660[0]), "=l"(_smem_raw_660[1])
            : "r"(sbase));
#else
        __int128_t _smem_raw_660;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_660)
                     : "r"(sbase));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_660)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_660)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_660)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_660)[3];
        win[0] = __uint_as_float(pk[0] << 16);
        win[1] = __uint_as_float(pk[0] & 4294901760u);
        win[2] = __uint_as_float(pk[1] << 16);
        win[3] = __uint_as_float(pk[1] & 4294901760u);
        win[4] = __uint_as_float(pk[2] << 16);
        win[5] = __uint_as_float(pk[2] & 4294901760u);
        win[6] = __uint_as_float(pk[3] << 16);
        win[7] = __uint_as_float(pk[3] & 4294901760u);
        if (t_0 == ce) {
          if (B <= 31) {
            int pv_1 = 0;
            if (lane_1 < B && qj <= t_0) {
              pv_1 = 1;
            }
            unsigned int m_1 = __ballot_sync(0xFFFFFFFF, pv_1 != 0);
            int _find_msb_661;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_661) : "r"(m_1));
            cb = (int)_find_msb_661;
            int _shfl_sync_662 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_662;
            int _shfl_sync_663 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_663;
            int _shfl_sync_664 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_664;
            int _shfl_sync_665 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_665;
          } else {
            int lo_36 = 0;
            int hi_44 = B - 1;
#pragma unroll 1
            for (int it_1 = 0; it_1 < steps; it_1++) {
              int mid_1 = lo_36 + hi_44 + 1 >> 1;
              if (qsl[mid_1] <= t_0) {
                lo_36 = mid_1;
              } else {
                hi_44 = mid_1 - 1;
              }
            }
            cb = lo_36;
            cs0 = qsl[lo_36];
            ce = qsl[lo_36 + 1];
            cinit = (int)his[lo_36];
            cslot = ci[lo_36];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_3[12];
            const uint16_t* s16_3 = reinterpret_cast<const uint16_t*>(cs);
            long long base_3 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_36_1 = (unsigned int)s16_3[base_3];
            unsigned int hi_44_1 = (unsigned int)s16_3[base_3 + cs_stride_m1];
            sw_3[0] = lo_36_1 | hi_44_1 << 16;
            unsigned int lo_37 =
                (unsigned int)s16_3[base_3 + cs_stride_m1 * 2ll];
            unsigned int hi_45 = (unsigned int)s16_3[base_3 + cs_stride_m2];
            sw_3[1] = lo_37 | hi_45 << 16;
            unsigned int lo_38 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_46 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_3[2] = lo_38 | hi_46 << 16;
            unsigned int lo_39 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 2ll];
            unsigned int hi_47 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_3[3] = lo_39 | hi_47 << 16;
            unsigned int lo_40 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_48 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 3ll];
            sw_3[4] = lo_40 | hi_48 << 16;
            unsigned int lo_41 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_49 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_3[5] = lo_41 | hi_49 << 16;
            unsigned int lo_42 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 4ll];
            unsigned int hi_50 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_3[6] = lo_42 | hi_50 << 16;
            unsigned int lo_43 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_51 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 5ll];
            sw_3[7] = lo_43 | hi_51 << 16;
            unsigned int lo_44 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_52 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_3[8] = lo_44 | hi_52 << 16;
            unsigned int lo_45 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 6ll];
            unsigned int hi_53 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_3[9] = lo_45 | hi_53 << 16;
            unsigned int lo_46 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_54 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 7ll];
            sw_3[10] = lo_46 | hi_54 << 16;
            unsigned int lo_47 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_55 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_3[11] = lo_47 | hi_55 << 16;
            win[8] = __uint_as_float(sw_3[0] << 16);
            win[9] = __uint_as_float(sw_3[1] & 4294901760u);
            win[10] = __uint_as_float(sw_3[3] << 16);
            win[11] = __uint_as_float(sw_3[4] & 4294901760u);
            win[12] = __uint_as_float(sw_3[6] << 16);
            win[13] = __uint_as_float(sw_3[7] & 4294901760u);
            win[14] = __uint_as_float(sw_3[9] << 16);
            win[15] = __uint_as_float(sw_3[10] & 4294901760u);
            win[16] = __uint_as_float(sw_3[0] & 4294901760u);
            win[17] = __uint_as_float(sw_3[2] << 16);
            win[18] = __uint_as_float(sw_3[3] & 4294901760u);
            win[19] = __uint_as_float(sw_3[5] << 16);
            win[20] = __uint_as_float(sw_3[6] & 4294901760u);
            win[21] = __uint_as_float(sw_3[8] << 16);
            win[22] = __uint_as_float(sw_3[9] & 4294901760u);
            win[23] = __uint_as_float(sw_3[11] << 16);
            win[24] = __uint_as_float(sw_3[1] << 16);
            win[25] = __uint_as_float(sw_3[2] & 4294901760u);
            win[26] = __uint_as_float(sw_3[4] << 16);
            win[27] = __uint_as_float(sw_3[5] & 4294901760u);
            win[28] = __uint_as_float(sw_3[7] << 16);
            win[29] = __uint_as_float(sw_3[8] & 4294901760u);
            win[30] = __uint_as_float(sw_3[10] << 16);
            win[31] = __uint_as_float(sw_3[11] & 4294901760u);
          } else {
            win[8] = 0.0f;
            win[9] = 0.0f;
            win[10] = 0.0f;
            win[11] = 0.0f;
            win[12] = 0.0f;
            win[13] = 0.0f;
            win[14] = 0.0f;
            win[15] = 0.0f;
            win[16] = 0.0f;
            win[17] = 0.0f;
            win[18] = 0.0f;
            win[19] = 0.0f;
            win[20] = 0.0f;
            win[21] = 0.0f;
            win[22] = 0.0f;
            win[23] = 0.0f;
            win[24] = 0.0f;
            win[25] = 0.0f;
            win[26] = 0.0f;
            win[27] = 0.0f;
            win[28] = 0.0f;
            win[29] = 0.0f;
            win[30] = 0.0f;
            win[31] = 0.0f;
          }
        }
        alignas(8) float tap_21[32];
        tap_21[0] = win[8];
        tap_21[1] = win[9];
        tap_21[2] = win[10];
        tap_21[3] = win[11];
        tap_21[4] = win[12];
        tap_21[5] = win[13];
        tap_21[6] = win[14];
        tap_21[7] = win[15];
        tap_21[8] = win[16];
        tap_21[9] = win[17];
        tap_21[10] = win[18];
        tap_21[11] = win[19];
        tap_21[12] = win[20];
        tap_21[13] = win[21];
        tap_21[14] = win[22];
        tap_21[15] = win[23];
        tap_21[16] = win[24];
        tap_21[17] = win[25];
        tap_21[18] = win[26];
        tap_21[19] = win[27];
        tap_21[20] = win[28];
        tap_21[21] = win[29];
        tap_21[22] = win[30];
        tap_21[23] = win[31];
        tap_21[24] = win[0];
        tap_21[25] = win[1];
        tap_21[26] = win[2];
        tap_21[27] = win[3];
        tap_21[28] = win[4];
        tap_21[29] = win[5];
        tap_21[30] = win[6];
        tap_21[31] = win[7];
        float2 _f32x2_mul_a_666 = make_float2(tap_21[0], tap_21[1]);
        float2 _f32x2_mul_b_667 = make_float2(wf[0], wf[1]);
        float2 a2_96;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_96)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_666),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_667));
        a2_96 = fma_f32x2_rn_noftz(make_float2(tap_21[8], tap_21[9]),
                                   make_float2(wf[8], wf[9]), a2_96);
        a2_96 = fma_f32x2_rn_noftz(make_float2(tap_21[16], tap_21[17]),
                                   make_float2(wf[16], wf[17]), a2_96);
        a2_96 = fma_f32x2_rn_noftz(make_float2(tap_21[24], tap_21[25]),
                                   make_float2(wf[24], wf[25]), a2_96);
        float _tanh_668;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_668)
                     : "f"(a2_96.x));
        float _tanh_669;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_669)
                     : "f"(a2_96.y));
        float2 o2_96 =
            fma_f32x2_rn_noftz(a2_96, make_float2(_tanh_668, _tanh_669), a2_96);
        yv[0] = o2_96.x;
        yv[1] = o2_96.y;
        float2 _f32x2_mul_a_670 = make_float2(tap_21[2], tap_21[3]);
        float2 _f32x2_mul_b_671 = make_float2(wf[2], wf[3]);
        float2 a2_97;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_97)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_670),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_671));
        a2_97 = fma_f32x2_rn_noftz(make_float2(tap_21[10], tap_21[11]),
                                   make_float2(wf[10], wf[11]), a2_97);
        a2_97 = fma_f32x2_rn_noftz(make_float2(tap_21[18], tap_21[19]),
                                   make_float2(wf[18], wf[19]), a2_97);
        a2_97 = fma_f32x2_rn_noftz(make_float2(tap_21[26], tap_21[27]),
                                   make_float2(wf[26], wf[27]), a2_97);
        float _tanh_672;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_672)
                     : "f"(a2_97.x));
        float _tanh_673;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_673)
                     : "f"(a2_97.y));
        float2 o2_97 =
            fma_f32x2_rn_noftz(a2_97, make_float2(_tanh_672, _tanh_673), a2_97);
        yv[2] = o2_97.x;
        yv[3] = o2_97.y;
        float2 _f32x2_mul_a_674 = make_float2(tap_21[4], tap_21[5]);
        float2 _f32x2_mul_b_675 = make_float2(wf[4], wf[5]);
        float2 a2_98;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_98)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_674),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_675));
        a2_98 = fma_f32x2_rn_noftz(make_float2(tap_21[12], tap_21[13]),
                                   make_float2(wf[12], wf[13]), a2_98);
        a2_98 = fma_f32x2_rn_noftz(make_float2(tap_21[20], tap_21[21]),
                                   make_float2(wf[20], wf[21]), a2_98);
        a2_98 = fma_f32x2_rn_noftz(make_float2(tap_21[28], tap_21[29]),
                                   make_float2(wf[28], wf[29]), a2_98);
        float _tanh_676;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_676)
                     : "f"(a2_98.x));
        float _tanh_677;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_677)
                     : "f"(a2_98.y));
        float2 o2_98 =
            fma_f32x2_rn_noftz(a2_98, make_float2(_tanh_676, _tanh_677), a2_98);
        yv[4] = o2_98.x;
        yv[5] = o2_98.y;
        float2 _f32x2_mul_a_678 = make_float2(tap_21[6], tap_21[7]);
        float2 _f32x2_mul_b_679 = make_float2(wf[6], wf[7]);
        float2 a2_99;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_99)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_678),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_679));
        a2_99 = fma_f32x2_rn_noftz(make_float2(tap_21[14], tap_21[15]),
                                   make_float2(wf[14], wf[15]), a2_99);
        a2_99 = fma_f32x2_rn_noftz(make_float2(tap_21[22], tap_21[23]),
                                   make_float2(wf[22], wf[23]), a2_99);
        a2_99 = fma_f32x2_rn_noftz(make_float2(tap_21[30], tap_21[31]),
                                   make_float2(wf[30], wf[31]), a2_99);
        float _tanh_680;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_680)
                     : "f"(a2_99.x));
        float _tanh_681;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_681)
                     : "f"(a2_99.y));
        float2 o2_99 =
            fma_f32x2_rn_noftz(a2_99, make_float2(_tanh_680, _tanh_681), a2_99);
        yv[6] = o2_99.x;
        yv[7] = o2_99.y;
        alignas(8) unsigned int yb[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_0 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb)[0];
        } else {
          alignas(8) float yr_14[8];
          yr_14[0] = __uint_as_float(yb[0] << 16);
          yr_14[1] = __uint_as_float(yb[0] & 4294901760u);
          yr_14[2] = __uint_as_float(yb[1] << 16);
          yr_14[3] = __uint_as_float(yb[1] & 4294901760u);
          yr_14[4] = __uint_as_float(yb[2] << 16);
          yr_14[5] = __uint_as_float(yb[2] & 4294901760u);
          yr_14[6] = __uint_as_float(yb[3] << 16);
          yr_14[7] = __uint_as_float(yb[3] & 4294901760u);
          float2 _f32x2_mul_a_682 = make_float2(yr_14[0], yr_14[1]);
          float2 _f32x2_mul_b_683 = make_float2(yr_14[0], yr_14[1]);
          float2 s2_14;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_14)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_682),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_683));
          s2_14 = fma_f32x2_rn_noftz(make_float2(yr_14[2], yr_14[3]),
                                     make_float2(yr_14[2], yr_14[3]), s2_14);
          s2_14 = fma_f32x2_rn_noftz(make_float2(yr_14[4], yr_14[5]),
                                     make_float2(yr_14[4], yr_14[5]), s2_14);
          s2_14 = fma_f32x2_rn_noftz(make_float2(yr_14[6], yr_14[7]),
                                     make_float2(yr_14[6], yr_14[7]), s2_14);
          float ss;
          asm("add.rn.f32 %0, %1, %2;" : "=f"(ss) : "f"(s2_14.x), "f"(s2_14.y));
          float _shfl_xor_sync_685 = __shfl_xor_sync(0xFFFFFFFF, ss, 8);
          float _add_684;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_684)
              : "f"(ss), "f"(_shfl_xor_sync_685));
          ss = _add_684;
          float _shfl_xor_sync_687 = __shfl_xor_sync(0xFFFFFFFF, ss, 4);
          float _add_686;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_686)
              : "f"(ss), "f"(_shfl_xor_sync_687));
          ss = _add_686;
          float _shfl_xor_sync_689 = __shfl_xor_sync(0xFFFFFFFF, ss, 2);
          float _add_688;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_688)
              : "f"(ss), "f"(_shfl_xor_sync_689));
          ss = _add_688;
          float _shfl_xor_sync_691 = __shfl_xor_sync(0xFFFFFFFF, ss, 1);
          float _add_690;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_690)
              : "f"(ss), "f"(_shfl_xor_sync_691));
          ss = _add_690;
          float _add_692;
          asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_692) : "f"(ss), "f"(1e-06f));
          float rs_2;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_2) : "f"(_add_692));
          alignas(8) float on[8];
          float2 _f32x2_mul_a_693 = make_float2(yr_14[0], yr_14[1]);
          float2 _f32x2_mul_b_694 = make_float2(rs_2, rs_2);
          float2 n2_64;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_64)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_693),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_694));
          on[0] = n2_64.x;
          on[1] = n2_64.y;
          float2 _f32x2_mul_a_695 = make_float2(yr_14[2], yr_14[3]);
          float2 _f32x2_mul_b_696 = make_float2(rs_2, rs_2);
          float2 n2_65;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_65)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_695),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_696));
          on[2] = n2_65.x;
          on[3] = n2_65.y;
          float2 _f32x2_mul_a_697 = make_float2(yr_14[4], yr_14[5]);
          float2 _f32x2_mul_b_698 = make_float2(rs_2, rs_2);
          float2 n2_66;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_66)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_697),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_698));
          on[4] = n2_66.x;
          on[5] = n2_66.y;
          float2 _f32x2_mul_a_699 = make_float2(yr_14[6], yr_14[7]);
          float2 _f32x2_mul_b_700 = make_float2(rs_2, rs_2);
          float2 n2_67;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_67)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_699),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_700));
          on[6] = n2_67.x;
          on[7] = n2_67.y;
          alignas(8) unsigned int ob_2[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on[_lp * 2 + 0], on[_lp * 2 + 1 + 0]));
            ob_2[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_0 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_2)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_0 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_2)[0];
          }
        }
      }
      int t_1 = tb + 1;
      if (t_1 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_701[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_701[0]), "=l"(_smem_raw_701[1])
            : "r"(sbase + 1024));
#else
        __int128_t _smem_raw_701;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_701)
                     : "r"(sbase + 1024));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_701)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_701)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_701)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_701)[3];
        win[8] = __uint_as_float(pk[0] << 16);
        win[9] = __uint_as_float(pk[0] & 4294901760u);
        win[10] = __uint_as_float(pk[1] << 16);
        win[11] = __uint_as_float(pk[1] & 4294901760u);
        win[12] = __uint_as_float(pk[2] << 16);
        win[13] = __uint_as_float(pk[2] & 4294901760u);
        win[14] = __uint_as_float(pk[3] << 16);
        win[15] = __uint_as_float(pk[3] & 4294901760u);
        if (t_1 == ce) {
          if (B <= 31) {
            int pv_2 = 0;
            if (lane_1 < B && qj <= t_1) {
              pv_2 = 1;
            }
            unsigned int m_2 = __ballot_sync(0xFFFFFFFF, pv_2 != 0);
            int _find_msb_702;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_702) : "r"(m_2));
            cb = (int)_find_msb_702;
            int _shfl_sync_703 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_703;
            int _shfl_sync_704 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_704;
            int _shfl_sync_705 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_705;
            int _shfl_sync_706 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_706;
          } else {
            int lo_48 = 0;
            int hi_56 = B - 1;
#pragma unroll 1
            for (int it_2 = 0; it_2 < steps; it_2++) {
              int mid_2 = lo_48 + hi_56 + 1 >> 1;
              if (qsl[mid_2] <= t_1) {
                lo_48 = mid_2;
              } else {
                hi_56 = mid_2 - 1;
              }
            }
            cb = lo_48;
            cs0 = qsl[lo_48];
            ce = qsl[lo_48 + 1];
            cinit = (int)his[lo_48];
            cslot = ci[lo_48];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_4[12];
            const uint16_t* s16_4 = reinterpret_cast<const uint16_t*>(cs);
            long long base_4 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_48_1 = (unsigned int)s16_4[base_4];
            unsigned int hi_56_1 = (unsigned int)s16_4[base_4 + cs_stride_m1];
            sw_4[0] = lo_48_1 | hi_56_1 << 16;
            unsigned int lo_49 =
                (unsigned int)s16_4[base_4 + cs_stride_m1 * 2ll];
            unsigned int hi_57 = (unsigned int)s16_4[base_4 + cs_stride_m2];
            sw_4[1] = lo_49 | hi_57 << 16;
            unsigned int lo_50 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_58 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_4[2] = lo_50 | hi_58 << 16;
            unsigned int lo_51 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 2ll];
            unsigned int hi_59 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_4[3] = lo_51 | hi_59 << 16;
            unsigned int lo_52 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_60 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 3ll];
            sw_4[4] = lo_52 | hi_60 << 16;
            unsigned int lo_53 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_61 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_4[5] = lo_53 | hi_61 << 16;
            unsigned int lo_54 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 4ll];
            unsigned int hi_62 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_4[6] = lo_54 | hi_62 << 16;
            unsigned int lo_55 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_63 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 5ll];
            sw_4[7] = lo_55 | hi_63 << 16;
            unsigned int lo_56 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_64 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_4[8] = lo_56 | hi_64 << 16;
            unsigned int lo_57 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 6ll];
            unsigned int hi_65 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_4[9] = lo_57 | hi_65 << 16;
            unsigned int lo_58 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_66 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 7ll];
            sw_4[10] = lo_58 | hi_66 << 16;
            unsigned int lo_59 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_67 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_4[11] = lo_59 | hi_67 << 16;
            win[16] = __uint_as_float(sw_4[0] << 16);
            win[17] = __uint_as_float(sw_4[1] & 4294901760u);
            win[18] = __uint_as_float(sw_4[3] << 16);
            win[19] = __uint_as_float(sw_4[4] & 4294901760u);
            win[20] = __uint_as_float(sw_4[6] << 16);
            win[21] = __uint_as_float(sw_4[7] & 4294901760u);
            win[22] = __uint_as_float(sw_4[9] << 16);
            win[23] = __uint_as_float(sw_4[10] & 4294901760u);
            win[24] = __uint_as_float(sw_4[0] & 4294901760u);
            win[25] = __uint_as_float(sw_4[2] << 16);
            win[26] = __uint_as_float(sw_4[3] & 4294901760u);
            win[27] = __uint_as_float(sw_4[5] << 16);
            win[28] = __uint_as_float(sw_4[6] & 4294901760u);
            win[29] = __uint_as_float(sw_4[8] << 16);
            win[30] = __uint_as_float(sw_4[9] & 4294901760u);
            win[31] = __uint_as_float(sw_4[11] << 16);
            win[0] = __uint_as_float(sw_4[1] << 16);
            win[1] = __uint_as_float(sw_4[2] & 4294901760u);
            win[2] = __uint_as_float(sw_4[4] << 16);
            win[3] = __uint_as_float(sw_4[5] & 4294901760u);
            win[4] = __uint_as_float(sw_4[7] << 16);
            win[5] = __uint_as_float(sw_4[8] & 4294901760u);
            win[6] = __uint_as_float(sw_4[10] << 16);
            win[7] = __uint_as_float(sw_4[11] & 4294901760u);
          } else {
            win[16] = 0.0f;
            win[17] = 0.0f;
            win[18] = 0.0f;
            win[19] = 0.0f;
            win[20] = 0.0f;
            win[21] = 0.0f;
            win[22] = 0.0f;
            win[23] = 0.0f;
            win[24] = 0.0f;
            win[25] = 0.0f;
            win[26] = 0.0f;
            win[27] = 0.0f;
            win[28] = 0.0f;
            win[29] = 0.0f;
            win[30] = 0.0f;
            win[31] = 0.0f;
            win[0] = 0.0f;
            win[1] = 0.0f;
            win[2] = 0.0f;
            win[3] = 0.0f;
            win[4] = 0.0f;
            win[5] = 0.0f;
            win[6] = 0.0f;
            win[7] = 0.0f;
          }
        }
        alignas(8) float tap_22[32];
        tap_22[0] = win[16];
        tap_22[1] = win[17];
        tap_22[2] = win[18];
        tap_22[3] = win[19];
        tap_22[4] = win[20];
        tap_22[5] = win[21];
        tap_22[6] = win[22];
        tap_22[7] = win[23];
        tap_22[8] = win[24];
        tap_22[9] = win[25];
        tap_22[10] = win[26];
        tap_22[11] = win[27];
        tap_22[12] = win[28];
        tap_22[13] = win[29];
        tap_22[14] = win[30];
        tap_22[15] = win[31];
        tap_22[16] = win[0];
        tap_22[17] = win[1];
        tap_22[18] = win[2];
        tap_22[19] = win[3];
        tap_22[20] = win[4];
        tap_22[21] = win[5];
        tap_22[22] = win[6];
        tap_22[23] = win[7];
        tap_22[24] = win[8];
        tap_22[25] = win[9];
        tap_22[26] = win[10];
        tap_22[27] = win[11];
        tap_22[28] = win[12];
        tap_22[29] = win[13];
        tap_22[30] = win[14];
        tap_22[31] = win[15];
        float2 _f32x2_mul_a_707 = make_float2(tap_22[0], tap_22[1]);
        float2 _f32x2_mul_b_708 = make_float2(wf[0], wf[1]);
        float2 a2_100;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_100)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_707),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_708));
        a2_100 = fma_f32x2_rn_noftz(make_float2(tap_22[8], tap_22[9]),
                                    make_float2(wf[8], wf[9]), a2_100);
        a2_100 = fma_f32x2_rn_noftz(make_float2(tap_22[16], tap_22[17]),
                                    make_float2(wf[16], wf[17]), a2_100);
        a2_100 = fma_f32x2_rn_noftz(make_float2(tap_22[24], tap_22[25]),
                                    make_float2(wf[24], wf[25]), a2_100);
        float _tanh_709;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_709)
                     : "f"(a2_100.x));
        float _tanh_710;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_710)
                     : "f"(a2_100.y));
        float2 o2_100 = fma_f32x2_rn_noftz(
            a2_100, make_float2(_tanh_709, _tanh_710), a2_100);
        yv[0] = o2_100.x;
        yv[1] = o2_100.y;
        float2 _f32x2_mul_a_711 = make_float2(tap_22[2], tap_22[3]);
        float2 _f32x2_mul_b_712 = make_float2(wf[2], wf[3]);
        float2 a2_101;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_101)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_711),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_712));
        a2_101 = fma_f32x2_rn_noftz(make_float2(tap_22[10], tap_22[11]),
                                    make_float2(wf[10], wf[11]), a2_101);
        a2_101 = fma_f32x2_rn_noftz(make_float2(tap_22[18], tap_22[19]),
                                    make_float2(wf[18], wf[19]), a2_101);
        a2_101 = fma_f32x2_rn_noftz(make_float2(tap_22[26], tap_22[27]),
                                    make_float2(wf[26], wf[27]), a2_101);
        float _tanh_713;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_713)
                     : "f"(a2_101.x));
        float _tanh_714;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_714)
                     : "f"(a2_101.y));
        float2 o2_101 = fma_f32x2_rn_noftz(
            a2_101, make_float2(_tanh_713, _tanh_714), a2_101);
        yv[2] = o2_101.x;
        yv[3] = o2_101.y;
        float2 _f32x2_mul_a_715 = make_float2(tap_22[4], tap_22[5]);
        float2 _f32x2_mul_b_716 = make_float2(wf[4], wf[5]);
        float2 a2_102;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_102)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_715),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_716));
        a2_102 = fma_f32x2_rn_noftz(make_float2(tap_22[12], tap_22[13]),
                                    make_float2(wf[12], wf[13]), a2_102);
        a2_102 = fma_f32x2_rn_noftz(make_float2(tap_22[20], tap_22[21]),
                                    make_float2(wf[20], wf[21]), a2_102);
        a2_102 = fma_f32x2_rn_noftz(make_float2(tap_22[28], tap_22[29]),
                                    make_float2(wf[28], wf[29]), a2_102);
        float _tanh_717;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_717)
                     : "f"(a2_102.x));
        float _tanh_718;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_718)
                     : "f"(a2_102.y));
        float2 o2_102 = fma_f32x2_rn_noftz(
            a2_102, make_float2(_tanh_717, _tanh_718), a2_102);
        yv[4] = o2_102.x;
        yv[5] = o2_102.y;
        float2 _f32x2_mul_a_719 = make_float2(tap_22[6], tap_22[7]);
        float2 _f32x2_mul_b_720 = make_float2(wf[6], wf[7]);
        float2 a2_103;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_103)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_719),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_720));
        a2_103 = fma_f32x2_rn_noftz(make_float2(tap_22[14], tap_22[15]),
                                    make_float2(wf[14], wf[15]), a2_103);
        a2_103 = fma_f32x2_rn_noftz(make_float2(tap_22[22], tap_22[23]),
                                    make_float2(wf[22], wf[23]), a2_103);
        a2_103 = fma_f32x2_rn_noftz(make_float2(tap_22[30], tap_22[31]),
                                    make_float2(wf[30], wf[31]), a2_103);
        float _tanh_721;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_721)
                     : "f"(a2_103.x));
        float _tanh_722;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_722)
                     : "f"(a2_103.y));
        float2 o2_103 = fma_f32x2_rn_noftz(
            a2_103, make_float2(_tanh_721, _tanh_722), a2_103);
        yv[6] = o2_103.x;
        yv[7] = o2_103.y;
        alignas(8) unsigned int yb_6[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_6[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_1 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_6)[0];
        } else {
          alignas(8) float yr_15[8];
          yr_15[0] = __uint_as_float(yb_6[0] << 16);
          yr_15[1] = __uint_as_float(yb_6[0] & 4294901760u);
          yr_15[2] = __uint_as_float(yb_6[1] << 16);
          yr_15[3] = __uint_as_float(yb_6[1] & 4294901760u);
          yr_15[4] = __uint_as_float(yb_6[2] << 16);
          yr_15[5] = __uint_as_float(yb_6[2] & 4294901760u);
          yr_15[6] = __uint_as_float(yb_6[3] << 16);
          yr_15[7] = __uint_as_float(yb_6[3] & 4294901760u);
          float2 _f32x2_mul_a_723 = make_float2(yr_15[0], yr_15[1]);
          float2 _f32x2_mul_b_724 = make_float2(yr_15[0], yr_15[1]);
          float2 s2_15;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_15)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_723),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_724));
          s2_15 = fma_f32x2_rn_noftz(make_float2(yr_15[2], yr_15[3]),
                                     make_float2(yr_15[2], yr_15[3]), s2_15);
          s2_15 = fma_f32x2_rn_noftz(make_float2(yr_15[4], yr_15[5]),
                                     make_float2(yr_15[4], yr_15[5]), s2_15);
          s2_15 = fma_f32x2_rn_noftz(make_float2(yr_15[6], yr_15[7]),
                                     make_float2(yr_15[6], yr_15[7]), s2_15);
          float ss_1;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(ss_1)
              : "f"(s2_15.x), "f"(s2_15.y));
          float _shfl_xor_sync_726 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 8);
          float _add_725;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_725)
              : "f"(ss_1), "f"(_shfl_xor_sync_726));
          ss_1 = _add_725;
          float _shfl_xor_sync_728 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 4);
          float _add_727;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_727)
              : "f"(ss_1), "f"(_shfl_xor_sync_728));
          ss_1 = _add_727;
          float _shfl_xor_sync_730 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 2);
          float _add_729;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_729)
              : "f"(ss_1), "f"(_shfl_xor_sync_730));
          ss_1 = _add_729;
          float _shfl_xor_sync_732 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 1);
          float _add_731;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_731)
              : "f"(ss_1), "f"(_shfl_xor_sync_732));
          ss_1 = _add_731;
          float _add_733;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_733)
              : "f"(ss_1), "f"(1e-06f));
          float rs_3;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_3) : "f"(_add_733));
          alignas(8) float on_16[8];
          float2 _f32x2_mul_a_734 = make_float2(yr_15[0], yr_15[1]);
          float2 _f32x2_mul_b_735 = make_float2(rs_3, rs_3);
          float2 n2_68;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_68)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_734),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_735));
          on_16[0] = n2_68.x;
          on_16[1] = n2_68.y;
          float2 _f32x2_mul_a_736 = make_float2(yr_15[2], yr_15[3]);
          float2 _f32x2_mul_b_737 = make_float2(rs_3, rs_3);
          float2 n2_69;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_69)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_736),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_737));
          on_16[2] = n2_69.x;
          on_16[3] = n2_69.y;
          float2 _f32x2_mul_a_738 = make_float2(yr_15[4], yr_15[5]);
          float2 _f32x2_mul_b_739 = make_float2(rs_3, rs_3);
          float2 n2_70;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_70)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_738),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_739));
          on_16[4] = n2_70.x;
          on_16[5] = n2_70.y;
          float2 _f32x2_mul_a_740 = make_float2(yr_15[6], yr_15[7]);
          float2 _f32x2_mul_b_741 = make_float2(rs_3, rs_3);
          float2 n2_71;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_71)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_740),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_741));
          on_16[6] = n2_71.x;
          on_16[7] = n2_71.y;
          alignas(8) unsigned int ob_3[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_16[_lp * 2 + 0], on_16[_lp * 2 + 1 + 0]));
            ob_3[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_1 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_3)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_1 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_3)[0];
          }
        }
      }
      int t_2 = tb + 2;
      if (t_2 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_742[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_742[0]), "=l"(_smem_raw_742[1])
            : "r"(sbase + 2048));
#else
        __int128_t _smem_raw_742;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_742)
                     : "r"(sbase + 2048));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_742)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_742)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_742)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_742)[3];
        win[16] = __uint_as_float(pk[0] << 16);
        win[17] = __uint_as_float(pk[0] & 4294901760u);
        win[18] = __uint_as_float(pk[1] << 16);
        win[19] = __uint_as_float(pk[1] & 4294901760u);
        win[20] = __uint_as_float(pk[2] << 16);
        win[21] = __uint_as_float(pk[2] & 4294901760u);
        win[22] = __uint_as_float(pk[3] << 16);
        win[23] = __uint_as_float(pk[3] & 4294901760u);
        if (t_2 == ce) {
          if (B <= 31) {
            int pv_3 = 0;
            if (lane_1 < B && qj <= t_2) {
              pv_3 = 1;
            }
            unsigned int m_3 = __ballot_sync(0xFFFFFFFF, pv_3 != 0);
            int _find_msb_743;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_743) : "r"(m_3));
            cb = (int)_find_msb_743;
            int _shfl_sync_744 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_744;
            int _shfl_sync_745 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_745;
            int _shfl_sync_746 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_746;
            int _shfl_sync_747 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_747;
          } else {
            int lo_60 = 0;
            int hi_68 = B - 1;
#pragma unroll 1
            for (int it_3 = 0; it_3 < steps; it_3++) {
              int mid_3 = lo_60 + hi_68 + 1 >> 1;
              if (qsl[mid_3] <= t_2) {
                lo_60 = mid_3;
              } else {
                hi_68 = mid_3 - 1;
              }
            }
            cb = lo_60;
            cs0 = qsl[lo_60];
            ce = qsl[lo_60 + 1];
            cinit = (int)his[lo_60];
            cslot = ci[lo_60];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_5[12];
            const uint16_t* s16_5 = reinterpret_cast<const uint16_t*>(cs);
            long long base_5 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_60_1 = (unsigned int)s16_5[base_5];
            unsigned int hi_68_1 = (unsigned int)s16_5[base_5 + cs_stride_m1];
            sw_5[0] = lo_60_1 | hi_68_1 << 16;
            unsigned int lo_61 =
                (unsigned int)s16_5[base_5 + cs_stride_m1 * 2ll];
            unsigned int hi_69 = (unsigned int)s16_5[base_5 + cs_stride_m2];
            sw_5[1] = lo_61 | hi_69 << 16;
            unsigned int lo_62 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_70 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_5[2] = lo_62 | hi_70 << 16;
            unsigned int lo_63 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 2ll];
            unsigned int hi_71 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_5[3] = lo_63 | hi_71 << 16;
            unsigned int lo_64 = (unsigned int)
                s16_5[base_5 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_72 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 3ll];
            sw_5[4] = lo_64 | hi_72 << 16;
            unsigned int lo_65 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_73 = (unsigned int)
                s16_5[base_5 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_5[5] = lo_65 | hi_73 << 16;
            unsigned int lo_66 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 4ll];
            unsigned int hi_74 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_5[6] = lo_66 | hi_74 << 16;
            unsigned int lo_67 = (unsigned int)
                s16_5[base_5 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_75 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 5ll];
            sw_5[7] = lo_67 | hi_75 << 16;
            unsigned int lo_68 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_76 = (unsigned int)
                s16_5[base_5 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_5[8] = lo_68 | hi_76 << 16;
            unsigned int lo_69 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 6ll];
            unsigned int hi_77 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_5[9] = lo_69 | hi_77 << 16;
            unsigned int lo_70 = (unsigned int)
                s16_5[base_5 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_78 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 7ll];
            sw_5[10] = lo_70 | hi_78 << 16;
            unsigned int lo_71 =
                (unsigned int)s16_5[base_5 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_79 = (unsigned int)
                s16_5[base_5 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_5[11] = lo_71 | hi_79 << 16;
            win[24] = __uint_as_float(sw_5[0] << 16);
            win[25] = __uint_as_float(sw_5[1] & 4294901760u);
            win[26] = __uint_as_float(sw_5[3] << 16);
            win[27] = __uint_as_float(sw_5[4] & 4294901760u);
            win[28] = __uint_as_float(sw_5[6] << 16);
            win[29] = __uint_as_float(sw_5[7] & 4294901760u);
            win[30] = __uint_as_float(sw_5[9] << 16);
            win[31] = __uint_as_float(sw_5[10] & 4294901760u);
            win[0] = __uint_as_float(sw_5[0] & 4294901760u);
            win[1] = __uint_as_float(sw_5[2] << 16);
            win[2] = __uint_as_float(sw_5[3] & 4294901760u);
            win[3] = __uint_as_float(sw_5[5] << 16);
            win[4] = __uint_as_float(sw_5[6] & 4294901760u);
            win[5] = __uint_as_float(sw_5[8] << 16);
            win[6] = __uint_as_float(sw_5[9] & 4294901760u);
            win[7] = __uint_as_float(sw_5[11] << 16);
            win[8] = __uint_as_float(sw_5[1] << 16);
            win[9] = __uint_as_float(sw_5[2] & 4294901760u);
            win[10] = __uint_as_float(sw_5[4] << 16);
            win[11] = __uint_as_float(sw_5[5] & 4294901760u);
            win[12] = __uint_as_float(sw_5[7] << 16);
            win[13] = __uint_as_float(sw_5[8] & 4294901760u);
            win[14] = __uint_as_float(sw_5[10] << 16);
            win[15] = __uint_as_float(sw_5[11] & 4294901760u);
          } else {
            win[24] = 0.0f;
            win[25] = 0.0f;
            win[26] = 0.0f;
            win[27] = 0.0f;
            win[28] = 0.0f;
            win[29] = 0.0f;
            win[30] = 0.0f;
            win[31] = 0.0f;
            win[0] = 0.0f;
            win[1] = 0.0f;
            win[2] = 0.0f;
            win[3] = 0.0f;
            win[4] = 0.0f;
            win[5] = 0.0f;
            win[6] = 0.0f;
            win[7] = 0.0f;
            win[8] = 0.0f;
            win[9] = 0.0f;
            win[10] = 0.0f;
            win[11] = 0.0f;
            win[12] = 0.0f;
            win[13] = 0.0f;
            win[14] = 0.0f;
            win[15] = 0.0f;
          }
        }
        alignas(8) float tap_23[32];
        tap_23[0] = win[24];
        tap_23[1] = win[25];
        tap_23[2] = win[26];
        tap_23[3] = win[27];
        tap_23[4] = win[28];
        tap_23[5] = win[29];
        tap_23[6] = win[30];
        tap_23[7] = win[31];
        tap_23[8] = win[0];
        tap_23[9] = win[1];
        tap_23[10] = win[2];
        tap_23[11] = win[3];
        tap_23[12] = win[4];
        tap_23[13] = win[5];
        tap_23[14] = win[6];
        tap_23[15] = win[7];
        tap_23[16] = win[8];
        tap_23[17] = win[9];
        tap_23[18] = win[10];
        tap_23[19] = win[11];
        tap_23[20] = win[12];
        tap_23[21] = win[13];
        tap_23[22] = win[14];
        tap_23[23] = win[15];
        tap_23[24] = win[16];
        tap_23[25] = win[17];
        tap_23[26] = win[18];
        tap_23[27] = win[19];
        tap_23[28] = win[20];
        tap_23[29] = win[21];
        tap_23[30] = win[22];
        tap_23[31] = win[23];
        float2 _f32x2_mul_a_748 = make_float2(tap_23[0], tap_23[1]);
        float2 _f32x2_mul_b_749 = make_float2(wf[0], wf[1]);
        float2 a2_104;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_104)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_748),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_749));
        a2_104 = fma_f32x2_rn_noftz(make_float2(tap_23[8], tap_23[9]),
                                    make_float2(wf[8], wf[9]), a2_104);
        a2_104 = fma_f32x2_rn_noftz(make_float2(tap_23[16], tap_23[17]),
                                    make_float2(wf[16], wf[17]), a2_104);
        a2_104 = fma_f32x2_rn_noftz(make_float2(tap_23[24], tap_23[25]),
                                    make_float2(wf[24], wf[25]), a2_104);
        float _tanh_750;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_750)
                     : "f"(a2_104.x));
        float _tanh_751;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_751)
                     : "f"(a2_104.y));
        float2 o2_104 = fma_f32x2_rn_noftz(
            a2_104, make_float2(_tanh_750, _tanh_751), a2_104);
        yv[0] = o2_104.x;
        yv[1] = o2_104.y;
        float2 _f32x2_mul_a_752 = make_float2(tap_23[2], tap_23[3]);
        float2 _f32x2_mul_b_753 = make_float2(wf[2], wf[3]);
        float2 a2_105;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_105)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_752),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_753));
        a2_105 = fma_f32x2_rn_noftz(make_float2(tap_23[10], tap_23[11]),
                                    make_float2(wf[10], wf[11]), a2_105);
        a2_105 = fma_f32x2_rn_noftz(make_float2(tap_23[18], tap_23[19]),
                                    make_float2(wf[18], wf[19]), a2_105);
        a2_105 = fma_f32x2_rn_noftz(make_float2(tap_23[26], tap_23[27]),
                                    make_float2(wf[26], wf[27]), a2_105);
        float _tanh_754;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_754)
                     : "f"(a2_105.x));
        float _tanh_755;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_755)
                     : "f"(a2_105.y));
        float2 o2_105 = fma_f32x2_rn_noftz(
            a2_105, make_float2(_tanh_754, _tanh_755), a2_105);
        yv[2] = o2_105.x;
        yv[3] = o2_105.y;
        float2 _f32x2_mul_a_756 = make_float2(tap_23[4], tap_23[5]);
        float2 _f32x2_mul_b_757 = make_float2(wf[4], wf[5]);
        float2 a2_106;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_106)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_756),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_757));
        a2_106 = fma_f32x2_rn_noftz(make_float2(tap_23[12], tap_23[13]),
                                    make_float2(wf[12], wf[13]), a2_106);
        a2_106 = fma_f32x2_rn_noftz(make_float2(tap_23[20], tap_23[21]),
                                    make_float2(wf[20], wf[21]), a2_106);
        a2_106 = fma_f32x2_rn_noftz(make_float2(tap_23[28], tap_23[29]),
                                    make_float2(wf[28], wf[29]), a2_106);
        float _tanh_758;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_758)
                     : "f"(a2_106.x));
        float _tanh_759;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_759)
                     : "f"(a2_106.y));
        float2 o2_106 = fma_f32x2_rn_noftz(
            a2_106, make_float2(_tanh_758, _tanh_759), a2_106);
        yv[4] = o2_106.x;
        yv[5] = o2_106.y;
        float2 _f32x2_mul_a_760 = make_float2(tap_23[6], tap_23[7]);
        float2 _f32x2_mul_b_761 = make_float2(wf[6], wf[7]);
        float2 a2_107;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_107)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_760),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_761));
        a2_107 = fma_f32x2_rn_noftz(make_float2(tap_23[14], tap_23[15]),
                                    make_float2(wf[14], wf[15]), a2_107);
        a2_107 = fma_f32x2_rn_noftz(make_float2(tap_23[22], tap_23[23]),
                                    make_float2(wf[22], wf[23]), a2_107);
        a2_107 = fma_f32x2_rn_noftz(make_float2(tap_23[30], tap_23[31]),
                                    make_float2(wf[30], wf[31]), a2_107);
        float _tanh_762;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_762)
                     : "f"(a2_107.x));
        float _tanh_763;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_763)
                     : "f"(a2_107.y));
        float2 o2_107 = fma_f32x2_rn_noftz(
            a2_107, make_float2(_tanh_762, _tanh_763), a2_107);
        yv[6] = o2_107.x;
        yv[7] = o2_107.y;
        alignas(8) unsigned int yb_7[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_7[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_2 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_7)[0];
        } else {
          alignas(8) float yr_16[8];
          yr_16[0] = __uint_as_float(yb_7[0] << 16);
          yr_16[1] = __uint_as_float(yb_7[0] & 4294901760u);
          yr_16[2] = __uint_as_float(yb_7[1] << 16);
          yr_16[3] = __uint_as_float(yb_7[1] & 4294901760u);
          yr_16[4] = __uint_as_float(yb_7[2] << 16);
          yr_16[5] = __uint_as_float(yb_7[2] & 4294901760u);
          yr_16[6] = __uint_as_float(yb_7[3] << 16);
          yr_16[7] = __uint_as_float(yb_7[3] & 4294901760u);
          float2 _f32x2_mul_a_764 = make_float2(yr_16[0], yr_16[1]);
          float2 _f32x2_mul_b_765 = make_float2(yr_16[0], yr_16[1]);
          float2 s2_16;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_16)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_764),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_765));
          s2_16 = fma_f32x2_rn_noftz(make_float2(yr_16[2], yr_16[3]),
                                     make_float2(yr_16[2], yr_16[3]), s2_16);
          s2_16 = fma_f32x2_rn_noftz(make_float2(yr_16[4], yr_16[5]),
                                     make_float2(yr_16[4], yr_16[5]), s2_16);
          s2_16 = fma_f32x2_rn_noftz(make_float2(yr_16[6], yr_16[7]),
                                     make_float2(yr_16[6], yr_16[7]), s2_16);
          float ss_2;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(ss_2)
              : "f"(s2_16.x), "f"(s2_16.y));
          float _shfl_xor_sync_767 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 8);
          float _add_766;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_766)
              : "f"(ss_2), "f"(_shfl_xor_sync_767));
          ss_2 = _add_766;
          float _shfl_xor_sync_769 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 4);
          float _add_768;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_768)
              : "f"(ss_2), "f"(_shfl_xor_sync_769));
          ss_2 = _add_768;
          float _shfl_xor_sync_771 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 2);
          float _add_770;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_770)
              : "f"(ss_2), "f"(_shfl_xor_sync_771));
          ss_2 = _add_770;
          float _shfl_xor_sync_773 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 1);
          float _add_772;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_772)
              : "f"(ss_2), "f"(_shfl_xor_sync_773));
          ss_2 = _add_772;
          float _add_774;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_774)
              : "f"(ss_2), "f"(1e-06f));
          float rs_4;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_4) : "f"(_add_774));
          alignas(8) float on_17[8];
          float2 _f32x2_mul_a_775 = make_float2(yr_16[0], yr_16[1]);
          float2 _f32x2_mul_b_776 = make_float2(rs_4, rs_4);
          float2 n2_72;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_72)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_775),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_776));
          on_17[0] = n2_72.x;
          on_17[1] = n2_72.y;
          float2 _f32x2_mul_a_777 = make_float2(yr_16[2], yr_16[3]);
          float2 _f32x2_mul_b_778 = make_float2(rs_4, rs_4);
          float2 n2_73;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_73)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_777),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_778));
          on_17[2] = n2_73.x;
          on_17[3] = n2_73.y;
          float2 _f32x2_mul_a_779 = make_float2(yr_16[4], yr_16[5]);
          float2 _f32x2_mul_b_780 = make_float2(rs_4, rs_4);
          float2 n2_74;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_74)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_779),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_780));
          on_17[4] = n2_74.x;
          on_17[5] = n2_74.y;
          float2 _f32x2_mul_a_781 = make_float2(yr_16[6], yr_16[7]);
          float2 _f32x2_mul_b_782 = make_float2(rs_4, rs_4);
          float2 n2_75;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_75)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_781),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_782));
          on_17[6] = n2_75.x;
          on_17[7] = n2_75.y;
          alignas(8) unsigned int ob_4[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_17[_lp * 2 + 0], on_17[_lp * 2 + 1 + 0]));
            ob_4[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_2 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_4)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_2 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_4)[0];
          }
        }
      }
      int t_3 = tb + 3;
      if (t_3 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_783[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_783[0]), "=l"(_smem_raw_783[1])
            : "r"(sbase + 3072));
#else
        __int128_t _smem_raw_783;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_783)
                     : "r"(sbase + 3072));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_783)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_783)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_783)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_783)[3];
        win[24] = __uint_as_float(pk[0] << 16);
        win[25] = __uint_as_float(pk[0] & 4294901760u);
        win[26] = __uint_as_float(pk[1] << 16);
        win[27] = __uint_as_float(pk[1] & 4294901760u);
        win[28] = __uint_as_float(pk[2] << 16);
        win[29] = __uint_as_float(pk[2] & 4294901760u);
        win[30] = __uint_as_float(pk[3] << 16);
        win[31] = __uint_as_float(pk[3] & 4294901760u);
        if (t_3 == ce) {
          if (B <= 31) {
            int pv_4 = 0;
            if (lane_1 < B && qj <= t_3) {
              pv_4 = 1;
            }
            unsigned int m_4 = __ballot_sync(0xFFFFFFFF, pv_4 != 0);
            int _find_msb_784;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_784) : "r"(m_4));
            cb = (int)_find_msb_784;
            int _shfl_sync_785 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_785;
            int _shfl_sync_786 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_786;
            int _shfl_sync_787 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_787;
            int _shfl_sync_788 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_788;
          } else {
            int lo_72 = 0;
            int hi_80 = B - 1;
#pragma unroll 1
            for (int it_4 = 0; it_4 < steps; it_4++) {
              int mid_4 = lo_72 + hi_80 + 1 >> 1;
              if (qsl[mid_4] <= t_3) {
                lo_72 = mid_4;
              } else {
                hi_80 = mid_4 - 1;
              }
            }
            cb = lo_72;
            cs0 = qsl[lo_72];
            ce = qsl[lo_72 + 1];
            cinit = (int)his[lo_72];
            cslot = ci[lo_72];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_6[12];
            const uint16_t* s16_6 = reinterpret_cast<const uint16_t*>(cs);
            long long base_6 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_72_1 = (unsigned int)s16_6[base_6];
            unsigned int hi_80_1 = (unsigned int)s16_6[base_6 + cs_stride_m1];
            sw_6[0] = lo_72_1 | hi_80_1 << 16;
            unsigned int lo_73 =
                (unsigned int)s16_6[base_6 + cs_stride_m1 * 2ll];
            unsigned int hi_81 = (unsigned int)s16_6[base_6 + cs_stride_m2];
            sw_6[1] = lo_73 | hi_81 << 16;
            unsigned int lo_74 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_82 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_6[2] = lo_74 | hi_82 << 16;
            unsigned int lo_75 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 2ll];
            unsigned int hi_83 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_6[3] = lo_75 | hi_83 << 16;
            unsigned int lo_76 = (unsigned int)
                s16_6[base_6 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_84 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 3ll];
            sw_6[4] = lo_76 | hi_84 << 16;
            unsigned int lo_77 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_85 = (unsigned int)
                s16_6[base_6 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_6[5] = lo_77 | hi_85 << 16;
            unsigned int lo_78 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 4ll];
            unsigned int hi_86 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_6[6] = lo_78 | hi_86 << 16;
            unsigned int lo_79 = (unsigned int)
                s16_6[base_6 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_87 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 5ll];
            sw_6[7] = lo_79 | hi_87 << 16;
            unsigned int lo_80 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_88 = (unsigned int)
                s16_6[base_6 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_6[8] = lo_80 | hi_88 << 16;
            unsigned int lo_81 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 6ll];
            unsigned int hi_89 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_6[9] = lo_81 | hi_89 << 16;
            unsigned int lo_82 = (unsigned int)
                s16_6[base_6 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_90 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 7ll];
            sw_6[10] = lo_82 | hi_90 << 16;
            unsigned int lo_83 =
                (unsigned int)s16_6[base_6 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_91 = (unsigned int)
                s16_6[base_6 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_6[11] = lo_83 | hi_91 << 16;
            win[0] = __uint_as_float(sw_6[0] << 16);
            win[1] = __uint_as_float(sw_6[1] & 4294901760u);
            win[2] = __uint_as_float(sw_6[3] << 16);
            win[3] = __uint_as_float(sw_6[4] & 4294901760u);
            win[4] = __uint_as_float(sw_6[6] << 16);
            win[5] = __uint_as_float(sw_6[7] & 4294901760u);
            win[6] = __uint_as_float(sw_6[9] << 16);
            win[7] = __uint_as_float(sw_6[10] & 4294901760u);
            win[8] = __uint_as_float(sw_6[0] & 4294901760u);
            win[9] = __uint_as_float(sw_6[2] << 16);
            win[10] = __uint_as_float(sw_6[3] & 4294901760u);
            win[11] = __uint_as_float(sw_6[5] << 16);
            win[12] = __uint_as_float(sw_6[6] & 4294901760u);
            win[13] = __uint_as_float(sw_6[8] << 16);
            win[14] = __uint_as_float(sw_6[9] & 4294901760u);
            win[15] = __uint_as_float(sw_6[11] << 16);
            win[16] = __uint_as_float(sw_6[1] << 16);
            win[17] = __uint_as_float(sw_6[2] & 4294901760u);
            win[18] = __uint_as_float(sw_6[4] << 16);
            win[19] = __uint_as_float(sw_6[5] & 4294901760u);
            win[20] = __uint_as_float(sw_6[7] << 16);
            win[21] = __uint_as_float(sw_6[8] & 4294901760u);
            win[22] = __uint_as_float(sw_6[10] << 16);
            win[23] = __uint_as_float(sw_6[11] & 4294901760u);
          } else {
            win[0] = 0.0f;
            win[1] = 0.0f;
            win[2] = 0.0f;
            win[3] = 0.0f;
            win[4] = 0.0f;
            win[5] = 0.0f;
            win[6] = 0.0f;
            win[7] = 0.0f;
            win[8] = 0.0f;
            win[9] = 0.0f;
            win[10] = 0.0f;
            win[11] = 0.0f;
            win[12] = 0.0f;
            win[13] = 0.0f;
            win[14] = 0.0f;
            win[15] = 0.0f;
            win[16] = 0.0f;
            win[17] = 0.0f;
            win[18] = 0.0f;
            win[19] = 0.0f;
            win[20] = 0.0f;
            win[21] = 0.0f;
            win[22] = 0.0f;
            win[23] = 0.0f;
          }
        }
        alignas(8) float tap_24[32];
        tap_24[0] = win[0];
        tap_24[1] = win[1];
        tap_24[2] = win[2];
        tap_24[3] = win[3];
        tap_24[4] = win[4];
        tap_24[5] = win[5];
        tap_24[6] = win[6];
        tap_24[7] = win[7];
        tap_24[8] = win[8];
        tap_24[9] = win[9];
        tap_24[10] = win[10];
        tap_24[11] = win[11];
        tap_24[12] = win[12];
        tap_24[13] = win[13];
        tap_24[14] = win[14];
        tap_24[15] = win[15];
        tap_24[16] = win[16];
        tap_24[17] = win[17];
        tap_24[18] = win[18];
        tap_24[19] = win[19];
        tap_24[20] = win[20];
        tap_24[21] = win[21];
        tap_24[22] = win[22];
        tap_24[23] = win[23];
        tap_24[24] = win[24];
        tap_24[25] = win[25];
        tap_24[26] = win[26];
        tap_24[27] = win[27];
        tap_24[28] = win[28];
        tap_24[29] = win[29];
        tap_24[30] = win[30];
        tap_24[31] = win[31];
        float2 _f32x2_mul_a_789 = make_float2(tap_24[0], tap_24[1]);
        float2 _f32x2_mul_b_790 = make_float2(wf[0], wf[1]);
        float2 a2_108;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_108)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_789),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_790));
        a2_108 = fma_f32x2_rn_noftz(make_float2(tap_24[8], tap_24[9]),
                                    make_float2(wf[8], wf[9]), a2_108);
        a2_108 = fma_f32x2_rn_noftz(make_float2(tap_24[16], tap_24[17]),
                                    make_float2(wf[16], wf[17]), a2_108);
        a2_108 = fma_f32x2_rn_noftz(make_float2(tap_24[24], tap_24[25]),
                                    make_float2(wf[24], wf[25]), a2_108);
        float _tanh_791;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_791)
                     : "f"(a2_108.x));
        float _tanh_792;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_792)
                     : "f"(a2_108.y));
        float2 o2_108 = fma_f32x2_rn_noftz(
            a2_108, make_float2(_tanh_791, _tanh_792), a2_108);
        yv[0] = o2_108.x;
        yv[1] = o2_108.y;
        float2 _f32x2_mul_a_793 = make_float2(tap_24[2], tap_24[3]);
        float2 _f32x2_mul_b_794 = make_float2(wf[2], wf[3]);
        float2 a2_109;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_109)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_793),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_794));
        a2_109 = fma_f32x2_rn_noftz(make_float2(tap_24[10], tap_24[11]),
                                    make_float2(wf[10], wf[11]), a2_109);
        a2_109 = fma_f32x2_rn_noftz(make_float2(tap_24[18], tap_24[19]),
                                    make_float2(wf[18], wf[19]), a2_109);
        a2_109 = fma_f32x2_rn_noftz(make_float2(tap_24[26], tap_24[27]),
                                    make_float2(wf[26], wf[27]), a2_109);
        float _tanh_795;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_795)
                     : "f"(a2_109.x));
        float _tanh_796;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_796)
                     : "f"(a2_109.y));
        float2 o2_109 = fma_f32x2_rn_noftz(
            a2_109, make_float2(_tanh_795, _tanh_796), a2_109);
        yv[2] = o2_109.x;
        yv[3] = o2_109.y;
        float2 _f32x2_mul_a_797 = make_float2(tap_24[4], tap_24[5]);
        float2 _f32x2_mul_b_798 = make_float2(wf[4], wf[5]);
        float2 a2_110;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_110)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_797),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_798));
        a2_110 = fma_f32x2_rn_noftz(make_float2(tap_24[12], tap_24[13]),
                                    make_float2(wf[12], wf[13]), a2_110);
        a2_110 = fma_f32x2_rn_noftz(make_float2(tap_24[20], tap_24[21]),
                                    make_float2(wf[20], wf[21]), a2_110);
        a2_110 = fma_f32x2_rn_noftz(make_float2(tap_24[28], tap_24[29]),
                                    make_float2(wf[28], wf[29]), a2_110);
        float _tanh_799;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_799)
                     : "f"(a2_110.x));
        float _tanh_800;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_800)
                     : "f"(a2_110.y));
        float2 o2_110 = fma_f32x2_rn_noftz(
            a2_110, make_float2(_tanh_799, _tanh_800), a2_110);
        yv[4] = o2_110.x;
        yv[5] = o2_110.y;
        float2 _f32x2_mul_a_801 = make_float2(tap_24[6], tap_24[7]);
        float2 _f32x2_mul_b_802 = make_float2(wf[6], wf[7]);
        float2 a2_111;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_111)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_801),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_802));
        a2_111 = fma_f32x2_rn_noftz(make_float2(tap_24[14], tap_24[15]),
                                    make_float2(wf[14], wf[15]), a2_111);
        a2_111 = fma_f32x2_rn_noftz(make_float2(tap_24[22], tap_24[23]),
                                    make_float2(wf[22], wf[23]), a2_111);
        a2_111 = fma_f32x2_rn_noftz(make_float2(tap_24[30], tap_24[31]),
                                    make_float2(wf[30], wf[31]), a2_111);
        float _tanh_803;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_803)
                     : "f"(a2_111.x));
        float _tanh_804;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_804)
                     : "f"(a2_111.y));
        float2 o2_111 = fma_f32x2_rn_noftz(
            a2_111, make_float2(_tanh_803, _tanh_804), a2_111);
        yv[6] = o2_111.x;
        yv[7] = o2_111.y;
        alignas(8) unsigned int yb_8[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_8[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_3 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_8)[0];
        } else {
          alignas(8) float yr_17[8];
          yr_17[0] = __uint_as_float(yb_8[0] << 16);
          yr_17[1] = __uint_as_float(yb_8[0] & 4294901760u);
          yr_17[2] = __uint_as_float(yb_8[1] << 16);
          yr_17[3] = __uint_as_float(yb_8[1] & 4294901760u);
          yr_17[4] = __uint_as_float(yb_8[2] << 16);
          yr_17[5] = __uint_as_float(yb_8[2] & 4294901760u);
          yr_17[6] = __uint_as_float(yb_8[3] << 16);
          yr_17[7] = __uint_as_float(yb_8[3] & 4294901760u);
          float2 _f32x2_mul_a_805 = make_float2(yr_17[0], yr_17[1]);
          float2 _f32x2_mul_b_806 = make_float2(yr_17[0], yr_17[1]);
          float2 s2_17;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_17)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_805),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_806));
          s2_17 = fma_f32x2_rn_noftz(make_float2(yr_17[2], yr_17[3]),
                                     make_float2(yr_17[2], yr_17[3]), s2_17);
          s2_17 = fma_f32x2_rn_noftz(make_float2(yr_17[4], yr_17[5]),
                                     make_float2(yr_17[4], yr_17[5]), s2_17);
          s2_17 = fma_f32x2_rn_noftz(make_float2(yr_17[6], yr_17[7]),
                                     make_float2(yr_17[6], yr_17[7]), s2_17);
          float ss_3;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(ss_3)
              : "f"(s2_17.x), "f"(s2_17.y));
          float _shfl_xor_sync_808 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 8);
          float _add_807;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_807)
              : "f"(ss_3), "f"(_shfl_xor_sync_808));
          ss_3 = _add_807;
          float _shfl_xor_sync_810 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 4);
          float _add_809;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_809)
              : "f"(ss_3), "f"(_shfl_xor_sync_810));
          ss_3 = _add_809;
          float _shfl_xor_sync_812 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 2);
          float _add_811;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_811)
              : "f"(ss_3), "f"(_shfl_xor_sync_812));
          ss_3 = _add_811;
          float _shfl_xor_sync_814 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 1);
          float _add_813;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_813)
              : "f"(ss_3), "f"(_shfl_xor_sync_814));
          ss_3 = _add_813;
          float _add_815;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_815)
              : "f"(ss_3), "f"(1e-06f));
          float rs_5;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_5) : "f"(_add_815));
          alignas(8) float on_18[8];
          float2 _f32x2_mul_a_816 = make_float2(yr_17[0], yr_17[1]);
          float2 _f32x2_mul_b_817 = make_float2(rs_5, rs_5);
          float2 n2_76;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_76)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_816),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_817));
          on_18[0] = n2_76.x;
          on_18[1] = n2_76.y;
          float2 _f32x2_mul_a_818 = make_float2(yr_17[2], yr_17[3]);
          float2 _f32x2_mul_b_819 = make_float2(rs_5, rs_5);
          float2 n2_77;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_77)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_818),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_819));
          on_18[2] = n2_77.x;
          on_18[3] = n2_77.y;
          float2 _f32x2_mul_a_820 = make_float2(yr_17[4], yr_17[5]);
          float2 _f32x2_mul_b_821 = make_float2(rs_5, rs_5);
          float2 n2_78;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_78)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_820),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_821));
          on_18[4] = n2_78.x;
          on_18[5] = n2_78.y;
          float2 _f32x2_mul_a_822 = make_float2(yr_17[6], yr_17[7]);
          float2 _f32x2_mul_b_823 = make_float2(rs_5, rs_5);
          float2 n2_79;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_79)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_822),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_823));
          on_18[6] = n2_79.x;
          on_18[7] = n2_79.y;
          alignas(8) unsigned int ob_5[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_18[_lp * 2 + 0], on_18[_lp * 2 + 1 + 0]));
            ob_5[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_3 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_5)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_3 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_5)[0];
          }
        }
      }
      int t_4 = tb + 4;
      if (t_4 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_824[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_824[0]), "=l"(_smem_raw_824[1])
            : "r"(sbase + 4096));
#else
        __int128_t _smem_raw_824;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_824)
                     : "r"(sbase + 4096));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_824)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_824)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_824)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_824)[3];
        win[0] = __uint_as_float(pk[0] << 16);
        win[1] = __uint_as_float(pk[0] & 4294901760u);
        win[2] = __uint_as_float(pk[1] << 16);
        win[3] = __uint_as_float(pk[1] & 4294901760u);
        win[4] = __uint_as_float(pk[2] << 16);
        win[5] = __uint_as_float(pk[2] & 4294901760u);
        win[6] = __uint_as_float(pk[3] << 16);
        win[7] = __uint_as_float(pk[3] & 4294901760u);
        if (t_4 == ce) {
          if (B <= 31) {
            int pv_5 = 0;
            if (lane_1 < B && qj <= t_4) {
              pv_5 = 1;
            }
            unsigned int m_5 = __ballot_sync(0xFFFFFFFF, pv_5 != 0);
            int _find_msb_825;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_825) : "r"(m_5));
            cb = (int)_find_msb_825;
            int _shfl_sync_826 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_826;
            int _shfl_sync_827 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_827;
            int _shfl_sync_828 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_828;
            int _shfl_sync_829 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_829;
          } else {
            int lo_84 = 0;
            int hi_92 = B - 1;
#pragma unroll 1
            for (int it_5 = 0; it_5 < steps; it_5++) {
              int mid_5 = lo_84 + hi_92 + 1 >> 1;
              if (qsl[mid_5] <= t_4) {
                lo_84 = mid_5;
              } else {
                hi_92 = mid_5 - 1;
              }
            }
            cb = lo_84;
            cs0 = qsl[lo_84];
            ce = qsl[lo_84 + 1];
            cinit = (int)his[lo_84];
            cslot = ci[lo_84];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_7[12];
            const uint16_t* s16_7 = reinterpret_cast<const uint16_t*>(cs);
            long long base_7 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_84_1 = (unsigned int)s16_7[base_7];
            unsigned int hi_92_1 = (unsigned int)s16_7[base_7 + cs_stride_m1];
            sw_7[0] = lo_84_1 | hi_92_1 << 16;
            unsigned int lo_85 =
                (unsigned int)s16_7[base_7 + cs_stride_m1 * 2ll];
            unsigned int hi_93 = (unsigned int)s16_7[base_7 + cs_stride_m2];
            sw_7[1] = lo_85 | hi_93 << 16;
            unsigned int lo_86 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_94 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_7[2] = lo_86 | hi_94 << 16;
            unsigned int lo_87 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 2ll];
            unsigned int hi_95 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_7[3] = lo_87 | hi_95 << 16;
            unsigned int lo_88 = (unsigned int)
                s16_7[base_7 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_96 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 3ll];
            sw_7[4] = lo_88 | hi_96 << 16;
            unsigned int lo_89 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_97 = (unsigned int)
                s16_7[base_7 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_7[5] = lo_89 | hi_97 << 16;
            unsigned int lo_90 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 4ll];
            unsigned int hi_98 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_7[6] = lo_90 | hi_98 << 16;
            unsigned int lo_91 = (unsigned int)
                s16_7[base_7 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_99 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 5ll];
            sw_7[7] = lo_91 | hi_99 << 16;
            unsigned int lo_92 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_100 = (unsigned int)
                s16_7[base_7 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_7[8] = lo_92 | hi_100 << 16;
            unsigned int lo_93 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 6ll];
            unsigned int hi_101 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_7[9] = lo_93 | hi_101 << 16;
            unsigned int lo_94 = (unsigned int)
                s16_7[base_7 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_102 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 7ll];
            sw_7[10] = lo_94 | hi_102 << 16;
            unsigned int lo_95 =
                (unsigned int)s16_7[base_7 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_103 = (unsigned int)
                s16_7[base_7 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_7[11] = lo_95 | hi_103 << 16;
            win[8] = __uint_as_float(sw_7[0] << 16);
            win[9] = __uint_as_float(sw_7[1] & 4294901760u);
            win[10] = __uint_as_float(sw_7[3] << 16);
            win[11] = __uint_as_float(sw_7[4] & 4294901760u);
            win[12] = __uint_as_float(sw_7[6] << 16);
            win[13] = __uint_as_float(sw_7[7] & 4294901760u);
            win[14] = __uint_as_float(sw_7[9] << 16);
            win[15] = __uint_as_float(sw_7[10] & 4294901760u);
            win[16] = __uint_as_float(sw_7[0] & 4294901760u);
            win[17] = __uint_as_float(sw_7[2] << 16);
            win[18] = __uint_as_float(sw_7[3] & 4294901760u);
            win[19] = __uint_as_float(sw_7[5] << 16);
            win[20] = __uint_as_float(sw_7[6] & 4294901760u);
            win[21] = __uint_as_float(sw_7[8] << 16);
            win[22] = __uint_as_float(sw_7[9] & 4294901760u);
            win[23] = __uint_as_float(sw_7[11] << 16);
            win[24] = __uint_as_float(sw_7[1] << 16);
            win[25] = __uint_as_float(sw_7[2] & 4294901760u);
            win[26] = __uint_as_float(sw_7[4] << 16);
            win[27] = __uint_as_float(sw_7[5] & 4294901760u);
            win[28] = __uint_as_float(sw_7[7] << 16);
            win[29] = __uint_as_float(sw_7[8] & 4294901760u);
            win[30] = __uint_as_float(sw_7[10] << 16);
            win[31] = __uint_as_float(sw_7[11] & 4294901760u);
          } else {
            win[8] = 0.0f;
            win[9] = 0.0f;
            win[10] = 0.0f;
            win[11] = 0.0f;
            win[12] = 0.0f;
            win[13] = 0.0f;
            win[14] = 0.0f;
            win[15] = 0.0f;
            win[16] = 0.0f;
            win[17] = 0.0f;
            win[18] = 0.0f;
            win[19] = 0.0f;
            win[20] = 0.0f;
            win[21] = 0.0f;
            win[22] = 0.0f;
            win[23] = 0.0f;
            win[24] = 0.0f;
            win[25] = 0.0f;
            win[26] = 0.0f;
            win[27] = 0.0f;
            win[28] = 0.0f;
            win[29] = 0.0f;
            win[30] = 0.0f;
            win[31] = 0.0f;
          }
        }
        alignas(8) float tap_25[32];
        tap_25[0] = win[8];
        tap_25[1] = win[9];
        tap_25[2] = win[10];
        tap_25[3] = win[11];
        tap_25[4] = win[12];
        tap_25[5] = win[13];
        tap_25[6] = win[14];
        tap_25[7] = win[15];
        tap_25[8] = win[16];
        tap_25[9] = win[17];
        tap_25[10] = win[18];
        tap_25[11] = win[19];
        tap_25[12] = win[20];
        tap_25[13] = win[21];
        tap_25[14] = win[22];
        tap_25[15] = win[23];
        tap_25[16] = win[24];
        tap_25[17] = win[25];
        tap_25[18] = win[26];
        tap_25[19] = win[27];
        tap_25[20] = win[28];
        tap_25[21] = win[29];
        tap_25[22] = win[30];
        tap_25[23] = win[31];
        tap_25[24] = win[0];
        tap_25[25] = win[1];
        tap_25[26] = win[2];
        tap_25[27] = win[3];
        tap_25[28] = win[4];
        tap_25[29] = win[5];
        tap_25[30] = win[6];
        tap_25[31] = win[7];
        float2 _f32x2_mul_a_830 = make_float2(tap_25[0], tap_25[1]);
        float2 _f32x2_mul_b_831 = make_float2(wf[0], wf[1]);
        float2 a2_112;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_112)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_830),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_831));
        a2_112 = fma_f32x2_rn_noftz(make_float2(tap_25[8], tap_25[9]),
                                    make_float2(wf[8], wf[9]), a2_112);
        a2_112 = fma_f32x2_rn_noftz(make_float2(tap_25[16], tap_25[17]),
                                    make_float2(wf[16], wf[17]), a2_112);
        a2_112 = fma_f32x2_rn_noftz(make_float2(tap_25[24], tap_25[25]),
                                    make_float2(wf[24], wf[25]), a2_112);
        float _tanh_832;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_832)
                     : "f"(a2_112.x));
        float _tanh_833;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_833)
                     : "f"(a2_112.y));
        float2 o2_112 = fma_f32x2_rn_noftz(
            a2_112, make_float2(_tanh_832, _tanh_833), a2_112);
        yv[0] = o2_112.x;
        yv[1] = o2_112.y;
        float2 _f32x2_mul_a_834 = make_float2(tap_25[2], tap_25[3]);
        float2 _f32x2_mul_b_835 = make_float2(wf[2], wf[3]);
        float2 a2_113;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_113)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_834),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_835));
        a2_113 = fma_f32x2_rn_noftz(make_float2(tap_25[10], tap_25[11]),
                                    make_float2(wf[10], wf[11]), a2_113);
        a2_113 = fma_f32x2_rn_noftz(make_float2(tap_25[18], tap_25[19]),
                                    make_float2(wf[18], wf[19]), a2_113);
        a2_113 = fma_f32x2_rn_noftz(make_float2(tap_25[26], tap_25[27]),
                                    make_float2(wf[26], wf[27]), a2_113);
        float _tanh_836;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_836)
                     : "f"(a2_113.x));
        float _tanh_837;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_837)
                     : "f"(a2_113.y));
        float2 o2_113 = fma_f32x2_rn_noftz(
            a2_113, make_float2(_tanh_836, _tanh_837), a2_113);
        yv[2] = o2_113.x;
        yv[3] = o2_113.y;
        float2 _f32x2_mul_a_838 = make_float2(tap_25[4], tap_25[5]);
        float2 _f32x2_mul_b_839 = make_float2(wf[4], wf[5]);
        float2 a2_114;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_114)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_838),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_839));
        a2_114 = fma_f32x2_rn_noftz(make_float2(tap_25[12], tap_25[13]),
                                    make_float2(wf[12], wf[13]), a2_114);
        a2_114 = fma_f32x2_rn_noftz(make_float2(tap_25[20], tap_25[21]),
                                    make_float2(wf[20], wf[21]), a2_114);
        a2_114 = fma_f32x2_rn_noftz(make_float2(tap_25[28], tap_25[29]),
                                    make_float2(wf[28], wf[29]), a2_114);
        float _tanh_840;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_840)
                     : "f"(a2_114.x));
        float _tanh_841;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_841)
                     : "f"(a2_114.y));
        float2 o2_114 = fma_f32x2_rn_noftz(
            a2_114, make_float2(_tanh_840, _tanh_841), a2_114);
        yv[4] = o2_114.x;
        yv[5] = o2_114.y;
        float2 _f32x2_mul_a_842 = make_float2(tap_25[6], tap_25[7]);
        float2 _f32x2_mul_b_843 = make_float2(wf[6], wf[7]);
        float2 a2_115;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_115)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_842),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_843));
        a2_115 = fma_f32x2_rn_noftz(make_float2(tap_25[14], tap_25[15]),
                                    make_float2(wf[14], wf[15]), a2_115);
        a2_115 = fma_f32x2_rn_noftz(make_float2(tap_25[22], tap_25[23]),
                                    make_float2(wf[22], wf[23]), a2_115);
        a2_115 = fma_f32x2_rn_noftz(make_float2(tap_25[30], tap_25[31]),
                                    make_float2(wf[30], wf[31]), a2_115);
        float _tanh_844;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_844)
                     : "f"(a2_115.x));
        float _tanh_845;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_845)
                     : "f"(a2_115.y));
        float2 o2_115 = fma_f32x2_rn_noftz(
            a2_115, make_float2(_tanh_844, _tanh_845), a2_115);
        yv[6] = o2_115.x;
        yv[7] = o2_115.y;
        alignas(8) unsigned int yb_9[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_9[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_4 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_9)[0];
        } else {
          alignas(8) float yr_18[8];
          yr_18[0] = __uint_as_float(yb_9[0] << 16);
          yr_18[1] = __uint_as_float(yb_9[0] & 4294901760u);
          yr_18[2] = __uint_as_float(yb_9[1] << 16);
          yr_18[3] = __uint_as_float(yb_9[1] & 4294901760u);
          yr_18[4] = __uint_as_float(yb_9[2] << 16);
          yr_18[5] = __uint_as_float(yb_9[2] & 4294901760u);
          yr_18[6] = __uint_as_float(yb_9[3] << 16);
          yr_18[7] = __uint_as_float(yb_9[3] & 4294901760u);
          float2 _f32x2_mul_a_846 = make_float2(yr_18[0], yr_18[1]);
          float2 _f32x2_mul_b_847 = make_float2(yr_18[0], yr_18[1]);
          float2 s2_18;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_18)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_846),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_847));
          s2_18 = fma_f32x2_rn_noftz(make_float2(yr_18[2], yr_18[3]),
                                     make_float2(yr_18[2], yr_18[3]), s2_18);
          s2_18 = fma_f32x2_rn_noftz(make_float2(yr_18[4], yr_18[5]),
                                     make_float2(yr_18[4], yr_18[5]), s2_18);
          s2_18 = fma_f32x2_rn_noftz(make_float2(yr_18[6], yr_18[7]),
                                     make_float2(yr_18[6], yr_18[7]), s2_18);
          float ss_4;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(ss_4)
              : "f"(s2_18.x), "f"(s2_18.y));
          float _shfl_xor_sync_849 = __shfl_xor_sync(0xFFFFFFFF, ss_4, 8);
          float _add_848;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_848)
              : "f"(ss_4), "f"(_shfl_xor_sync_849));
          ss_4 = _add_848;
          float _shfl_xor_sync_851 = __shfl_xor_sync(0xFFFFFFFF, ss_4, 4);
          float _add_850;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_850)
              : "f"(ss_4), "f"(_shfl_xor_sync_851));
          ss_4 = _add_850;
          float _shfl_xor_sync_853 = __shfl_xor_sync(0xFFFFFFFF, ss_4, 2);
          float _add_852;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_852)
              : "f"(ss_4), "f"(_shfl_xor_sync_853));
          ss_4 = _add_852;
          float _shfl_xor_sync_855 = __shfl_xor_sync(0xFFFFFFFF, ss_4, 1);
          float _add_854;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_854)
              : "f"(ss_4), "f"(_shfl_xor_sync_855));
          ss_4 = _add_854;
          float _add_856;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_856)
              : "f"(ss_4), "f"(1e-06f));
          float rs_6;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_6) : "f"(_add_856));
          alignas(8) float on_19[8];
          float2 _f32x2_mul_a_857 = make_float2(yr_18[0], yr_18[1]);
          float2 _f32x2_mul_b_858 = make_float2(rs_6, rs_6);
          float2 n2_80;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_80)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_857),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_858));
          on_19[0] = n2_80.x;
          on_19[1] = n2_80.y;
          float2 _f32x2_mul_a_859 = make_float2(yr_18[2], yr_18[3]);
          float2 _f32x2_mul_b_860 = make_float2(rs_6, rs_6);
          float2 n2_81;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_81)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_859),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_860));
          on_19[2] = n2_81.x;
          on_19[3] = n2_81.y;
          float2 _f32x2_mul_a_861 = make_float2(yr_18[4], yr_18[5]);
          float2 _f32x2_mul_b_862 = make_float2(rs_6, rs_6);
          float2 n2_82;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_82)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_861),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_862));
          on_19[4] = n2_82.x;
          on_19[5] = n2_82.y;
          float2 _f32x2_mul_a_863 = make_float2(yr_18[6], yr_18[7]);
          float2 _f32x2_mul_b_864 = make_float2(rs_6, rs_6);
          float2 n2_83;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_83)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_863),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_864));
          on_19[6] = n2_83.x;
          on_19[7] = n2_83.y;
          alignas(8) unsigned int ob_6[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_19[_lp * 2 + 0], on_19[_lp * 2 + 1 + 0]));
            ob_6[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_4 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_6)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_4 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_6)[0];
          }
        }
      }
      int t_5 = tb + 5;
      if (t_5 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_865[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_865[0]), "=l"(_smem_raw_865[1])
            : "r"(sbase + 5120));
#else
        __int128_t _smem_raw_865;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_865)
                     : "r"(sbase + 5120));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_865)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_865)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_865)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_865)[3];
        win[8] = __uint_as_float(pk[0] << 16);
        win[9] = __uint_as_float(pk[0] & 4294901760u);
        win[10] = __uint_as_float(pk[1] << 16);
        win[11] = __uint_as_float(pk[1] & 4294901760u);
        win[12] = __uint_as_float(pk[2] << 16);
        win[13] = __uint_as_float(pk[2] & 4294901760u);
        win[14] = __uint_as_float(pk[3] << 16);
        win[15] = __uint_as_float(pk[3] & 4294901760u);
        if (t_5 == ce) {
          if (B <= 31) {
            int pv_6 = 0;
            if (lane_1 < B && qj <= t_5) {
              pv_6 = 1;
            }
            unsigned int m_6 = __ballot_sync(0xFFFFFFFF, pv_6 != 0);
            int _find_msb_866;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_866) : "r"(m_6));
            cb = (int)_find_msb_866;
            int _shfl_sync_867 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_867;
            int _shfl_sync_868 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_868;
            int _shfl_sync_869 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_869;
            int _shfl_sync_870 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_870;
          } else {
            int lo_96 = 0;
            int hi_104 = B - 1;
#pragma unroll 1
            for (int it_6 = 0; it_6 < steps; it_6++) {
              int mid_6 = lo_96 + hi_104 + 1 >> 1;
              if (qsl[mid_6] <= t_5) {
                lo_96 = mid_6;
              } else {
                hi_104 = mid_6 - 1;
              }
            }
            cb = lo_96;
            cs0 = qsl[lo_96];
            ce = qsl[lo_96 + 1];
            cinit = (int)his[lo_96];
            cslot = ci[lo_96];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_8[12];
            const uint16_t* s16_8 = reinterpret_cast<const uint16_t*>(cs);
            long long base_8 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_96_1 = (unsigned int)s16_8[base_8];
            unsigned int hi_104_1 = (unsigned int)s16_8[base_8 + cs_stride_m1];
            sw_8[0] = lo_96_1 | hi_104_1 << 16;
            unsigned int lo_97 =
                (unsigned int)s16_8[base_8 + cs_stride_m1 * 2ll];
            unsigned int hi_105 = (unsigned int)s16_8[base_8 + cs_stride_m2];
            sw_8[1] = lo_97 | hi_105 << 16;
            unsigned int lo_98 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_106 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_8[2] = lo_98 | hi_106 << 16;
            unsigned int lo_99 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 2ll];
            unsigned int hi_107 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_8[3] = lo_99 | hi_107 << 16;
            unsigned int lo_100 = (unsigned int)
                s16_8[base_8 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_108 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 3ll];
            sw_8[4] = lo_100 | hi_108 << 16;
            unsigned int lo_101 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_109 = (unsigned int)
                s16_8[base_8 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_8[5] = lo_101 | hi_109 << 16;
            unsigned int lo_102 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 4ll];
            unsigned int hi_110 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_8[6] = lo_102 | hi_110 << 16;
            unsigned int lo_103 = (unsigned int)
                s16_8[base_8 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_111 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 5ll];
            sw_8[7] = lo_103 | hi_111 << 16;
            unsigned int lo_104 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_112 = (unsigned int)
                s16_8[base_8 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_8[8] = lo_104 | hi_112 << 16;
            unsigned int lo_105 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 6ll];
            unsigned int hi_113 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_8[9] = lo_105 | hi_113 << 16;
            unsigned int lo_106 = (unsigned int)
                s16_8[base_8 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_114 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 7ll];
            sw_8[10] = lo_106 | hi_114 << 16;
            unsigned int lo_107 =
                (unsigned int)s16_8[base_8 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_115 = (unsigned int)
                s16_8[base_8 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_8[11] = lo_107 | hi_115 << 16;
            win[16] = __uint_as_float(sw_8[0] << 16);
            win[17] = __uint_as_float(sw_8[1] & 4294901760u);
            win[18] = __uint_as_float(sw_8[3] << 16);
            win[19] = __uint_as_float(sw_8[4] & 4294901760u);
            win[20] = __uint_as_float(sw_8[6] << 16);
            win[21] = __uint_as_float(sw_8[7] & 4294901760u);
            win[22] = __uint_as_float(sw_8[9] << 16);
            win[23] = __uint_as_float(sw_8[10] & 4294901760u);
            win[24] = __uint_as_float(sw_8[0] & 4294901760u);
            win[25] = __uint_as_float(sw_8[2] << 16);
            win[26] = __uint_as_float(sw_8[3] & 4294901760u);
            win[27] = __uint_as_float(sw_8[5] << 16);
            win[28] = __uint_as_float(sw_8[6] & 4294901760u);
            win[29] = __uint_as_float(sw_8[8] << 16);
            win[30] = __uint_as_float(sw_8[9] & 4294901760u);
            win[31] = __uint_as_float(sw_8[11] << 16);
            win[0] = __uint_as_float(sw_8[1] << 16);
            win[1] = __uint_as_float(sw_8[2] & 4294901760u);
            win[2] = __uint_as_float(sw_8[4] << 16);
            win[3] = __uint_as_float(sw_8[5] & 4294901760u);
            win[4] = __uint_as_float(sw_8[7] << 16);
            win[5] = __uint_as_float(sw_8[8] & 4294901760u);
            win[6] = __uint_as_float(sw_8[10] << 16);
            win[7] = __uint_as_float(sw_8[11] & 4294901760u);
          } else {
            win[16] = 0.0f;
            win[17] = 0.0f;
            win[18] = 0.0f;
            win[19] = 0.0f;
            win[20] = 0.0f;
            win[21] = 0.0f;
            win[22] = 0.0f;
            win[23] = 0.0f;
            win[24] = 0.0f;
            win[25] = 0.0f;
            win[26] = 0.0f;
            win[27] = 0.0f;
            win[28] = 0.0f;
            win[29] = 0.0f;
            win[30] = 0.0f;
            win[31] = 0.0f;
            win[0] = 0.0f;
            win[1] = 0.0f;
            win[2] = 0.0f;
            win[3] = 0.0f;
            win[4] = 0.0f;
            win[5] = 0.0f;
            win[6] = 0.0f;
            win[7] = 0.0f;
          }
        }
        alignas(8) float tap_26[32];
        tap_26[0] = win[16];
        tap_26[1] = win[17];
        tap_26[2] = win[18];
        tap_26[3] = win[19];
        tap_26[4] = win[20];
        tap_26[5] = win[21];
        tap_26[6] = win[22];
        tap_26[7] = win[23];
        tap_26[8] = win[24];
        tap_26[9] = win[25];
        tap_26[10] = win[26];
        tap_26[11] = win[27];
        tap_26[12] = win[28];
        tap_26[13] = win[29];
        tap_26[14] = win[30];
        tap_26[15] = win[31];
        tap_26[16] = win[0];
        tap_26[17] = win[1];
        tap_26[18] = win[2];
        tap_26[19] = win[3];
        tap_26[20] = win[4];
        tap_26[21] = win[5];
        tap_26[22] = win[6];
        tap_26[23] = win[7];
        tap_26[24] = win[8];
        tap_26[25] = win[9];
        tap_26[26] = win[10];
        tap_26[27] = win[11];
        tap_26[28] = win[12];
        tap_26[29] = win[13];
        tap_26[30] = win[14];
        tap_26[31] = win[15];
        float2 _f32x2_mul_a_871 = make_float2(tap_26[0], tap_26[1]);
        float2 _f32x2_mul_b_872 = make_float2(wf[0], wf[1]);
        float2 a2_116;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_116)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_871),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_872));
        a2_116 = fma_f32x2_rn_noftz(make_float2(tap_26[8], tap_26[9]),
                                    make_float2(wf[8], wf[9]), a2_116);
        a2_116 = fma_f32x2_rn_noftz(make_float2(tap_26[16], tap_26[17]),
                                    make_float2(wf[16], wf[17]), a2_116);
        a2_116 = fma_f32x2_rn_noftz(make_float2(tap_26[24], tap_26[25]),
                                    make_float2(wf[24], wf[25]), a2_116);
        float _tanh_873;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_873)
                     : "f"(a2_116.x));
        float _tanh_874;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_874)
                     : "f"(a2_116.y));
        float2 o2_116 = fma_f32x2_rn_noftz(
            a2_116, make_float2(_tanh_873, _tanh_874), a2_116);
        yv[0] = o2_116.x;
        yv[1] = o2_116.y;
        float2 _f32x2_mul_a_875 = make_float2(tap_26[2], tap_26[3]);
        float2 _f32x2_mul_b_876 = make_float2(wf[2], wf[3]);
        float2 a2_117;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_117)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_875),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_876));
        a2_117 = fma_f32x2_rn_noftz(make_float2(tap_26[10], tap_26[11]),
                                    make_float2(wf[10], wf[11]), a2_117);
        a2_117 = fma_f32x2_rn_noftz(make_float2(tap_26[18], tap_26[19]),
                                    make_float2(wf[18], wf[19]), a2_117);
        a2_117 = fma_f32x2_rn_noftz(make_float2(tap_26[26], tap_26[27]),
                                    make_float2(wf[26], wf[27]), a2_117);
        float _tanh_877;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_877)
                     : "f"(a2_117.x));
        float _tanh_878;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_878)
                     : "f"(a2_117.y));
        float2 o2_117 = fma_f32x2_rn_noftz(
            a2_117, make_float2(_tanh_877, _tanh_878), a2_117);
        yv[2] = o2_117.x;
        yv[3] = o2_117.y;
        float2 _f32x2_mul_a_879 = make_float2(tap_26[4], tap_26[5]);
        float2 _f32x2_mul_b_880 = make_float2(wf[4], wf[5]);
        float2 a2_118;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_118)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_879),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_880));
        a2_118 = fma_f32x2_rn_noftz(make_float2(tap_26[12], tap_26[13]),
                                    make_float2(wf[12], wf[13]), a2_118);
        a2_118 = fma_f32x2_rn_noftz(make_float2(tap_26[20], tap_26[21]),
                                    make_float2(wf[20], wf[21]), a2_118);
        a2_118 = fma_f32x2_rn_noftz(make_float2(tap_26[28], tap_26[29]),
                                    make_float2(wf[28], wf[29]), a2_118);
        float _tanh_881;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_881)
                     : "f"(a2_118.x));
        float _tanh_882;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_882)
                     : "f"(a2_118.y));
        float2 o2_118 = fma_f32x2_rn_noftz(
            a2_118, make_float2(_tanh_881, _tanh_882), a2_118);
        yv[4] = o2_118.x;
        yv[5] = o2_118.y;
        float2 _f32x2_mul_a_883 = make_float2(tap_26[6], tap_26[7]);
        float2 _f32x2_mul_b_884 = make_float2(wf[6], wf[7]);
        float2 a2_119;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_119)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_883),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_884));
        a2_119 = fma_f32x2_rn_noftz(make_float2(tap_26[14], tap_26[15]),
                                    make_float2(wf[14], wf[15]), a2_119);
        a2_119 = fma_f32x2_rn_noftz(make_float2(tap_26[22], tap_26[23]),
                                    make_float2(wf[22], wf[23]), a2_119);
        a2_119 = fma_f32x2_rn_noftz(make_float2(tap_26[30], tap_26[31]),
                                    make_float2(wf[30], wf[31]), a2_119);
        float _tanh_885;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_885)
                     : "f"(a2_119.x));
        float _tanh_886;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_886)
                     : "f"(a2_119.y));
        float2 o2_119 = fma_f32x2_rn_noftz(
            a2_119, make_float2(_tanh_885, _tanh_886), a2_119);
        yv[6] = o2_119.x;
        yv[7] = o2_119.y;
        alignas(8) unsigned int yb_10[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_10[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_5 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_10)[0];
        } else {
          alignas(8) float yr_19[8];
          yr_19[0] = __uint_as_float(yb_10[0] << 16);
          yr_19[1] = __uint_as_float(yb_10[0] & 4294901760u);
          yr_19[2] = __uint_as_float(yb_10[1] << 16);
          yr_19[3] = __uint_as_float(yb_10[1] & 4294901760u);
          yr_19[4] = __uint_as_float(yb_10[2] << 16);
          yr_19[5] = __uint_as_float(yb_10[2] & 4294901760u);
          yr_19[6] = __uint_as_float(yb_10[3] << 16);
          yr_19[7] = __uint_as_float(yb_10[3] & 4294901760u);
          float2 _f32x2_mul_a_887 = make_float2(yr_19[0], yr_19[1]);
          float2 _f32x2_mul_b_888 = make_float2(yr_19[0], yr_19[1]);
          float2 s2_19;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_19)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_887),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_888));
          s2_19 = fma_f32x2_rn_noftz(make_float2(yr_19[2], yr_19[3]),
                                     make_float2(yr_19[2], yr_19[3]), s2_19);
          s2_19 = fma_f32x2_rn_noftz(make_float2(yr_19[4], yr_19[5]),
                                     make_float2(yr_19[4], yr_19[5]), s2_19);
          s2_19 = fma_f32x2_rn_noftz(make_float2(yr_19[6], yr_19[7]),
                                     make_float2(yr_19[6], yr_19[7]), s2_19);
          float ss_5;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(ss_5)
              : "f"(s2_19.x), "f"(s2_19.y));
          float _shfl_xor_sync_890 = __shfl_xor_sync(0xFFFFFFFF, ss_5, 8);
          float _add_889;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_889)
              : "f"(ss_5), "f"(_shfl_xor_sync_890));
          ss_5 = _add_889;
          float _shfl_xor_sync_892 = __shfl_xor_sync(0xFFFFFFFF, ss_5, 4);
          float _add_891;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_891)
              : "f"(ss_5), "f"(_shfl_xor_sync_892));
          ss_5 = _add_891;
          float _shfl_xor_sync_894 = __shfl_xor_sync(0xFFFFFFFF, ss_5, 2);
          float _add_893;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_893)
              : "f"(ss_5), "f"(_shfl_xor_sync_894));
          ss_5 = _add_893;
          float _shfl_xor_sync_896 = __shfl_xor_sync(0xFFFFFFFF, ss_5, 1);
          float _add_895;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_895)
              : "f"(ss_5), "f"(_shfl_xor_sync_896));
          ss_5 = _add_895;
          float _add_897;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_897)
              : "f"(ss_5), "f"(1e-06f));
          float rs_7;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_7) : "f"(_add_897));
          alignas(8) float on_20[8];
          float2 _f32x2_mul_a_898 = make_float2(yr_19[0], yr_19[1]);
          float2 _f32x2_mul_b_899 = make_float2(rs_7, rs_7);
          float2 n2_84;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_84)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_898),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_899));
          on_20[0] = n2_84.x;
          on_20[1] = n2_84.y;
          float2 _f32x2_mul_a_900 = make_float2(yr_19[2], yr_19[3]);
          float2 _f32x2_mul_b_901 = make_float2(rs_7, rs_7);
          float2 n2_85;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_85)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_900),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_901));
          on_20[2] = n2_85.x;
          on_20[3] = n2_85.y;
          float2 _f32x2_mul_a_902 = make_float2(yr_19[4], yr_19[5]);
          float2 _f32x2_mul_b_903 = make_float2(rs_7, rs_7);
          float2 n2_86;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_86)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_902),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_903));
          on_20[4] = n2_86.x;
          on_20[5] = n2_86.y;
          float2 _f32x2_mul_a_904 = make_float2(yr_19[6], yr_19[7]);
          float2 _f32x2_mul_b_905 = make_float2(rs_7, rs_7);
          float2 n2_87;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_87)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_904),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_905));
          on_20[6] = n2_87.x;
          on_20[7] = n2_87.y;
          alignas(8) unsigned int ob_7[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_20[_lp * 2 + 0], on_20[_lp * 2 + 1 + 0]));
            ob_7[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_5 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_7)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_5 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_7)[0];
          }
        }
      }
      int t_6 = tb + 6;
      if (t_6 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_906[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_906[0]), "=l"(_smem_raw_906[1])
            : "r"(sbase + 6144));
#else
        __int128_t _smem_raw_906;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_906)
                     : "r"(sbase + 6144));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_906)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_906)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_906)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_906)[3];
        win[16] = __uint_as_float(pk[0] << 16);
        win[17] = __uint_as_float(pk[0] & 4294901760u);
        win[18] = __uint_as_float(pk[1] << 16);
        win[19] = __uint_as_float(pk[1] & 4294901760u);
        win[20] = __uint_as_float(pk[2] << 16);
        win[21] = __uint_as_float(pk[2] & 4294901760u);
        win[22] = __uint_as_float(pk[3] << 16);
        win[23] = __uint_as_float(pk[3] & 4294901760u);
        if (t_6 == ce) {
          if (B <= 31) {
            int pv_7 = 0;
            if (lane_1 < B && qj <= t_6) {
              pv_7 = 1;
            }
            unsigned int m_7 = __ballot_sync(0xFFFFFFFF, pv_7 != 0);
            int _find_msb_907;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_907) : "r"(m_7));
            cb = (int)_find_msb_907;
            int _shfl_sync_908 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_908;
            int _shfl_sync_909 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_909;
            int _shfl_sync_910 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_910;
            int _shfl_sync_911 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_911;
          } else {
            int lo_108 = 0;
            int hi_116 = B - 1;
#pragma unroll 1
            for (int it_7 = 0; it_7 < steps; it_7++) {
              int mid_7 = lo_108 + hi_116 + 1 >> 1;
              if (qsl[mid_7] <= t_6) {
                lo_108 = mid_7;
              } else {
                hi_116 = mid_7 - 1;
              }
            }
            cb = lo_108;
            cs0 = qsl[lo_108];
            ce = qsl[lo_108 + 1];
            cinit = (int)his[lo_108];
            cslot = ci[lo_108];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_9[12];
            const uint16_t* s16_9 = reinterpret_cast<const uint16_t*>(cs);
            long long base_9 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_108_1 = (unsigned int)s16_9[base_9];
            unsigned int hi_116_1 = (unsigned int)s16_9[base_9 + cs_stride_m1];
            sw_9[0] = lo_108_1 | hi_116_1 << 16;
            unsigned int lo_109 =
                (unsigned int)s16_9[base_9 + cs_stride_m1 * 2ll];
            unsigned int hi_117 = (unsigned int)s16_9[base_9 + cs_stride_m2];
            sw_9[1] = lo_109 | hi_117 << 16;
            unsigned int lo_110 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_118 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_9[2] = lo_110 | hi_118 << 16;
            unsigned int lo_111 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 2ll];
            unsigned int hi_119 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_9[3] = lo_111 | hi_119 << 16;
            unsigned int lo_112 = (unsigned int)
                s16_9[base_9 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_120 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 3ll];
            sw_9[4] = lo_112 | hi_120 << 16;
            unsigned int lo_113 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_121 = (unsigned int)
                s16_9[base_9 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_9[5] = lo_113 | hi_121 << 16;
            unsigned int lo_114 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 4ll];
            unsigned int hi_122 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_9[6] = lo_114 | hi_122 << 16;
            unsigned int lo_115 = (unsigned int)
                s16_9[base_9 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_123 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 5ll];
            sw_9[7] = lo_115 | hi_123 << 16;
            unsigned int lo_116 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_124 = (unsigned int)
                s16_9[base_9 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_9[8] = lo_116 | hi_124 << 16;
            unsigned int lo_117 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 6ll];
            unsigned int hi_125 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_9[9] = lo_117 | hi_125 << 16;
            unsigned int lo_118 = (unsigned int)
                s16_9[base_9 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_126 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 7ll];
            sw_9[10] = lo_118 | hi_126 << 16;
            unsigned int lo_119 =
                (unsigned int)s16_9[base_9 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_127 = (unsigned int)
                s16_9[base_9 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_9[11] = lo_119 | hi_127 << 16;
            win[24] = __uint_as_float(sw_9[0] << 16);
            win[25] = __uint_as_float(sw_9[1] & 4294901760u);
            win[26] = __uint_as_float(sw_9[3] << 16);
            win[27] = __uint_as_float(sw_9[4] & 4294901760u);
            win[28] = __uint_as_float(sw_9[6] << 16);
            win[29] = __uint_as_float(sw_9[7] & 4294901760u);
            win[30] = __uint_as_float(sw_9[9] << 16);
            win[31] = __uint_as_float(sw_9[10] & 4294901760u);
            win[0] = __uint_as_float(sw_9[0] & 4294901760u);
            win[1] = __uint_as_float(sw_9[2] << 16);
            win[2] = __uint_as_float(sw_9[3] & 4294901760u);
            win[3] = __uint_as_float(sw_9[5] << 16);
            win[4] = __uint_as_float(sw_9[6] & 4294901760u);
            win[5] = __uint_as_float(sw_9[8] << 16);
            win[6] = __uint_as_float(sw_9[9] & 4294901760u);
            win[7] = __uint_as_float(sw_9[11] << 16);
            win[8] = __uint_as_float(sw_9[1] << 16);
            win[9] = __uint_as_float(sw_9[2] & 4294901760u);
            win[10] = __uint_as_float(sw_9[4] << 16);
            win[11] = __uint_as_float(sw_9[5] & 4294901760u);
            win[12] = __uint_as_float(sw_9[7] << 16);
            win[13] = __uint_as_float(sw_9[8] & 4294901760u);
            win[14] = __uint_as_float(sw_9[10] << 16);
            win[15] = __uint_as_float(sw_9[11] & 4294901760u);
          } else {
            win[24] = 0.0f;
            win[25] = 0.0f;
            win[26] = 0.0f;
            win[27] = 0.0f;
            win[28] = 0.0f;
            win[29] = 0.0f;
            win[30] = 0.0f;
            win[31] = 0.0f;
            win[0] = 0.0f;
            win[1] = 0.0f;
            win[2] = 0.0f;
            win[3] = 0.0f;
            win[4] = 0.0f;
            win[5] = 0.0f;
            win[6] = 0.0f;
            win[7] = 0.0f;
            win[8] = 0.0f;
            win[9] = 0.0f;
            win[10] = 0.0f;
            win[11] = 0.0f;
            win[12] = 0.0f;
            win[13] = 0.0f;
            win[14] = 0.0f;
            win[15] = 0.0f;
          }
        }
        alignas(8) float tap_27[32];
        tap_27[0] = win[24];
        tap_27[1] = win[25];
        tap_27[2] = win[26];
        tap_27[3] = win[27];
        tap_27[4] = win[28];
        tap_27[5] = win[29];
        tap_27[6] = win[30];
        tap_27[7] = win[31];
        tap_27[8] = win[0];
        tap_27[9] = win[1];
        tap_27[10] = win[2];
        tap_27[11] = win[3];
        tap_27[12] = win[4];
        tap_27[13] = win[5];
        tap_27[14] = win[6];
        tap_27[15] = win[7];
        tap_27[16] = win[8];
        tap_27[17] = win[9];
        tap_27[18] = win[10];
        tap_27[19] = win[11];
        tap_27[20] = win[12];
        tap_27[21] = win[13];
        tap_27[22] = win[14];
        tap_27[23] = win[15];
        tap_27[24] = win[16];
        tap_27[25] = win[17];
        tap_27[26] = win[18];
        tap_27[27] = win[19];
        tap_27[28] = win[20];
        tap_27[29] = win[21];
        tap_27[30] = win[22];
        tap_27[31] = win[23];
        float2 _f32x2_mul_a_912 = make_float2(tap_27[0], tap_27[1]);
        float2 _f32x2_mul_b_913 = make_float2(wf[0], wf[1]);
        float2 a2_120;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_120)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_912),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_913));
        a2_120 = fma_f32x2_rn_noftz(make_float2(tap_27[8], tap_27[9]),
                                    make_float2(wf[8], wf[9]), a2_120);
        a2_120 = fma_f32x2_rn_noftz(make_float2(tap_27[16], tap_27[17]),
                                    make_float2(wf[16], wf[17]), a2_120);
        a2_120 = fma_f32x2_rn_noftz(make_float2(tap_27[24], tap_27[25]),
                                    make_float2(wf[24], wf[25]), a2_120);
        float _tanh_914;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_914)
                     : "f"(a2_120.x));
        float _tanh_915;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_915)
                     : "f"(a2_120.y));
        float2 o2_120 = fma_f32x2_rn_noftz(
            a2_120, make_float2(_tanh_914, _tanh_915), a2_120);
        yv[0] = o2_120.x;
        yv[1] = o2_120.y;
        float2 _f32x2_mul_a_916 = make_float2(tap_27[2], tap_27[3]);
        float2 _f32x2_mul_b_917 = make_float2(wf[2], wf[3]);
        float2 a2_121;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_121)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_916),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_917));
        a2_121 = fma_f32x2_rn_noftz(make_float2(tap_27[10], tap_27[11]),
                                    make_float2(wf[10], wf[11]), a2_121);
        a2_121 = fma_f32x2_rn_noftz(make_float2(tap_27[18], tap_27[19]),
                                    make_float2(wf[18], wf[19]), a2_121);
        a2_121 = fma_f32x2_rn_noftz(make_float2(tap_27[26], tap_27[27]),
                                    make_float2(wf[26], wf[27]), a2_121);
        float _tanh_918;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_918)
                     : "f"(a2_121.x));
        float _tanh_919;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_919)
                     : "f"(a2_121.y));
        float2 o2_121 = fma_f32x2_rn_noftz(
            a2_121, make_float2(_tanh_918, _tanh_919), a2_121);
        yv[2] = o2_121.x;
        yv[3] = o2_121.y;
        float2 _f32x2_mul_a_920 = make_float2(tap_27[4], tap_27[5]);
        float2 _f32x2_mul_b_921 = make_float2(wf[4], wf[5]);
        float2 a2_122;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_122)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_920),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_921));
        a2_122 = fma_f32x2_rn_noftz(make_float2(tap_27[12], tap_27[13]),
                                    make_float2(wf[12], wf[13]), a2_122);
        a2_122 = fma_f32x2_rn_noftz(make_float2(tap_27[20], tap_27[21]),
                                    make_float2(wf[20], wf[21]), a2_122);
        a2_122 = fma_f32x2_rn_noftz(make_float2(tap_27[28], tap_27[29]),
                                    make_float2(wf[28], wf[29]), a2_122);
        float _tanh_922;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_922)
                     : "f"(a2_122.x));
        float _tanh_923;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_923)
                     : "f"(a2_122.y));
        float2 o2_122 = fma_f32x2_rn_noftz(
            a2_122, make_float2(_tanh_922, _tanh_923), a2_122);
        yv[4] = o2_122.x;
        yv[5] = o2_122.y;
        float2 _f32x2_mul_a_924 = make_float2(tap_27[6], tap_27[7]);
        float2 _f32x2_mul_b_925 = make_float2(wf[6], wf[7]);
        float2 a2_123;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_123)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_924),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_925));
        a2_123 = fma_f32x2_rn_noftz(make_float2(tap_27[14], tap_27[15]),
                                    make_float2(wf[14], wf[15]), a2_123);
        a2_123 = fma_f32x2_rn_noftz(make_float2(tap_27[22], tap_27[23]),
                                    make_float2(wf[22], wf[23]), a2_123);
        a2_123 = fma_f32x2_rn_noftz(make_float2(tap_27[30], tap_27[31]),
                                    make_float2(wf[30], wf[31]), a2_123);
        float _tanh_926;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_926)
                     : "f"(a2_123.x));
        float _tanh_927;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_927)
                     : "f"(a2_123.y));
        float2 o2_123 = fma_f32x2_rn_noftz(
            a2_123, make_float2(_tanh_926, _tanh_927), a2_123);
        yv[6] = o2_123.x;
        yv[7] = o2_123.y;
        alignas(8) unsigned int yb_11[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_11[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_6 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_11)[0];
        } else {
          alignas(8) float yr_20[8];
          yr_20[0] = __uint_as_float(yb_11[0] << 16);
          yr_20[1] = __uint_as_float(yb_11[0] & 4294901760u);
          yr_20[2] = __uint_as_float(yb_11[1] << 16);
          yr_20[3] = __uint_as_float(yb_11[1] & 4294901760u);
          yr_20[4] = __uint_as_float(yb_11[2] << 16);
          yr_20[5] = __uint_as_float(yb_11[2] & 4294901760u);
          yr_20[6] = __uint_as_float(yb_11[3] << 16);
          yr_20[7] = __uint_as_float(yb_11[3] & 4294901760u);
          float2 _f32x2_mul_a_928 = make_float2(yr_20[0], yr_20[1]);
          float2 _f32x2_mul_b_929 = make_float2(yr_20[0], yr_20[1]);
          float2 s2_20;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_20)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_928),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_929));
          s2_20 = fma_f32x2_rn_noftz(make_float2(yr_20[2], yr_20[3]),
                                     make_float2(yr_20[2], yr_20[3]), s2_20);
          s2_20 = fma_f32x2_rn_noftz(make_float2(yr_20[4], yr_20[5]),
                                     make_float2(yr_20[4], yr_20[5]), s2_20);
          s2_20 = fma_f32x2_rn_noftz(make_float2(yr_20[6], yr_20[7]),
                                     make_float2(yr_20[6], yr_20[7]), s2_20);
          float ss_6;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(ss_6)
              : "f"(s2_20.x), "f"(s2_20.y));
          float _shfl_xor_sync_931 = __shfl_xor_sync(0xFFFFFFFF, ss_6, 8);
          float _add_930;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_930)
              : "f"(ss_6), "f"(_shfl_xor_sync_931));
          ss_6 = _add_930;
          float _shfl_xor_sync_933 = __shfl_xor_sync(0xFFFFFFFF, ss_6, 4);
          float _add_932;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_932)
              : "f"(ss_6), "f"(_shfl_xor_sync_933));
          ss_6 = _add_932;
          float _shfl_xor_sync_935 = __shfl_xor_sync(0xFFFFFFFF, ss_6, 2);
          float _add_934;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_934)
              : "f"(ss_6), "f"(_shfl_xor_sync_935));
          ss_6 = _add_934;
          float _shfl_xor_sync_937 = __shfl_xor_sync(0xFFFFFFFF, ss_6, 1);
          float _add_936;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_936)
              : "f"(ss_6), "f"(_shfl_xor_sync_937));
          ss_6 = _add_936;
          float _add_938;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_938)
              : "f"(ss_6), "f"(1e-06f));
          float rs_8;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_8) : "f"(_add_938));
          alignas(8) float on_21[8];
          float2 _f32x2_mul_a_939 = make_float2(yr_20[0], yr_20[1]);
          float2 _f32x2_mul_b_940 = make_float2(rs_8, rs_8);
          float2 n2_88;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_88)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_939),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_940));
          on_21[0] = n2_88.x;
          on_21[1] = n2_88.y;
          float2 _f32x2_mul_a_941 = make_float2(yr_20[2], yr_20[3]);
          float2 _f32x2_mul_b_942 = make_float2(rs_8, rs_8);
          float2 n2_89;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_89)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_941),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_942));
          on_21[2] = n2_89.x;
          on_21[3] = n2_89.y;
          float2 _f32x2_mul_a_943 = make_float2(yr_20[4], yr_20[5]);
          float2 _f32x2_mul_b_944 = make_float2(rs_8, rs_8);
          float2 n2_90;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_90)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_943),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_944));
          on_21[4] = n2_90.x;
          on_21[5] = n2_90.y;
          float2 _f32x2_mul_a_945 = make_float2(yr_20[6], yr_20[7]);
          float2 _f32x2_mul_b_946 = make_float2(rs_8, rs_8);
          float2 n2_91;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_91)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_945),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_946));
          on_21[6] = n2_91.x;
          on_21[7] = n2_91.y;
          alignas(8) unsigned int ob_8[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_21[_lp * 2 + 0], on_21[_lp * 2 + 1 + 0]));
            ob_8[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_6 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_8)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_6 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_8)[0];
          }
        }
      }
      int t_7 = tb + 7;
      if (t_7 < t_end) {
#if defined(_MSC_VER)
        uint64_t _smem_raw_947[2];
        asm volatile(
            "{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }"
            : "=l"(_smem_raw_947[0]), "=l"(_smem_raw_947[1])
            : "r"(sbase + 7168));
#else
        __int128_t _smem_raw_947;
        asm volatile("ld.shared.b128 %0, [%1];"
                     : "=q"(_smem_raw_947)
                     : "r"(sbase + 7168));
#endif
        pk[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_947)[0];
        pk[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_947)[1];
        pk[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_947)[2];
        pk[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_947)[3];
        win[24] = __uint_as_float(pk[0] << 16);
        win[25] = __uint_as_float(pk[0] & 4294901760u);
        win[26] = __uint_as_float(pk[1] << 16);
        win[27] = __uint_as_float(pk[1] & 4294901760u);
        win[28] = __uint_as_float(pk[2] << 16);
        win[29] = __uint_as_float(pk[2] & 4294901760u);
        win[30] = __uint_as_float(pk[3] << 16);
        win[31] = __uint_as_float(pk[3] & 4294901760u);
        if (t_7 == ce) {
          if (B <= 31) {
            int pv_8 = 0;
            if (lane_1 < B && qj <= t_7) {
              pv_8 = 1;
            }
            unsigned int m_8 = __ballot_sync(0xFFFFFFFF, pv_8 != 0);
            int _find_msb_948;
            asm volatile("bfind.u32 %0, %1;" : "=r"(_find_msb_948) : "r"(m_8));
            cb = (int)_find_msb_948;
            int _shfl_sync_949 = __shfl_sync(0xFFFFFFFF, qj, cb);
            cs0 = _shfl_sync_949;
            int _shfl_sync_950 = __shfl_sync(0xFFFFFFFF, qj, cb + 1);
            ce = _shfl_sync_950;
            int _shfl_sync_951 = __shfl_sync(0xFFFFFFFF, hj, cb);
            cinit = _shfl_sync_951;
            int _shfl_sync_952 = __shfl_sync(0xFFFFFFFF, cj, cb);
            cslot = _shfl_sync_952;
          } else {
            int lo_120 = 0;
            int hi_128 = B - 1;
#pragma unroll 1
            for (int it_8 = 0; it_8 < steps; it_8++) {
              int mid_8 = lo_120 + hi_128 + 1 >> 1;
              if (qsl[mid_8] <= t_7) {
                lo_120 = mid_8;
              } else {
                hi_128 = mid_8 - 1;
              }
            }
            cb = lo_120;
            cs0 = qsl[lo_120];
            ce = qsl[lo_120 + 1];
            cinit = (int)his[lo_120];
            cslot = ci[lo_120];
          }
          if (cslot < 0) {
            cinit = 0;
          }
          if (cinit != 0) {
            alignas(8) unsigned int sw_10[12];
            const uint16_t* s16_10 = reinterpret_cast<const uint16_t*>(cs);
            long long base_10 =
                (long long)cslot * cs_stride_m3 + (long long)c0 * cs_stride_m2;
            unsigned int lo_120_1 = (unsigned int)s16_10[base_10];
            unsigned int hi_128_1 =
                (unsigned int)s16_10[base_10 + cs_stride_m1];
            sw_10[0] = lo_120_1 | hi_128_1 << 16;
            unsigned int lo_121 =
                (unsigned int)s16_10[base_10 + cs_stride_m1 * 2ll];
            unsigned int hi_129 = (unsigned int)s16_10[base_10 + cs_stride_m2];
            sw_10[1] = lo_121 | hi_129 << 16;
            unsigned int lo_122 =
                (unsigned int)s16_10[base_10 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_130 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw_10[2] = lo_122 | hi_130 << 16;
            unsigned int lo_123 =
                (unsigned int)s16_10[base_10 + cs_stride_m2 * 2ll];
            unsigned int hi_131 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw_10[3] = lo_123 | hi_131 << 16;
            unsigned int lo_124 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_132 =
                (unsigned int)s16_10[base_10 + cs_stride_m2 * 3ll];
            sw_10[4] = lo_124 | hi_132 << 16;
            unsigned int lo_125 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_133 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw_10[5] = lo_125 | hi_133 << 16;
            unsigned int lo_126 =
                (unsigned int)s16_10[base_10 + cs_stride_m2 * 4ll];
            unsigned int hi_134 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw_10[6] = lo_126 | hi_134 << 16;
            unsigned int lo_127 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_135 =
                (unsigned int)s16_10[base_10 + cs_stride_m2 * 5ll];
            sw_10[7] = lo_127 | hi_135 << 16;
            unsigned int lo_128 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_136 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw_10[8] = lo_128 | hi_136 << 16;
            unsigned int lo_129 =
                (unsigned int)s16_10[base_10 + cs_stride_m2 * 6ll];
            unsigned int hi_137 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw_10[9] = lo_129 | hi_137 << 16;
            unsigned int lo_130 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_138 =
                (unsigned int)s16_10[base_10 + cs_stride_m2 * 7ll];
            sw_10[10] = lo_130 | hi_138 << 16;
            unsigned int lo_131 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_139 = (unsigned int)
                s16_10[base_10 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw_10[11] = lo_131 | hi_139 << 16;
            win[0] = __uint_as_float(sw_10[0] << 16);
            win[1] = __uint_as_float(sw_10[1] & 4294901760u);
            win[2] = __uint_as_float(sw_10[3] << 16);
            win[3] = __uint_as_float(sw_10[4] & 4294901760u);
            win[4] = __uint_as_float(sw_10[6] << 16);
            win[5] = __uint_as_float(sw_10[7] & 4294901760u);
            win[6] = __uint_as_float(sw_10[9] << 16);
            win[7] = __uint_as_float(sw_10[10] & 4294901760u);
            win[8] = __uint_as_float(sw_10[0] & 4294901760u);
            win[9] = __uint_as_float(sw_10[2] << 16);
            win[10] = __uint_as_float(sw_10[3] & 4294901760u);
            win[11] = __uint_as_float(sw_10[5] << 16);
            win[12] = __uint_as_float(sw_10[6] & 4294901760u);
            win[13] = __uint_as_float(sw_10[8] << 16);
            win[14] = __uint_as_float(sw_10[9] & 4294901760u);
            win[15] = __uint_as_float(sw_10[11] << 16);
            win[16] = __uint_as_float(sw_10[1] << 16);
            win[17] = __uint_as_float(sw_10[2] & 4294901760u);
            win[18] = __uint_as_float(sw_10[4] << 16);
            win[19] = __uint_as_float(sw_10[5] & 4294901760u);
            win[20] = __uint_as_float(sw_10[7] << 16);
            win[21] = __uint_as_float(sw_10[8] & 4294901760u);
            win[22] = __uint_as_float(sw_10[10] << 16);
            win[23] = __uint_as_float(sw_10[11] & 4294901760u);
          } else {
            win[0] = 0.0f;
            win[1] = 0.0f;
            win[2] = 0.0f;
            win[3] = 0.0f;
            win[4] = 0.0f;
            win[5] = 0.0f;
            win[6] = 0.0f;
            win[7] = 0.0f;
            win[8] = 0.0f;
            win[9] = 0.0f;
            win[10] = 0.0f;
            win[11] = 0.0f;
            win[12] = 0.0f;
            win[13] = 0.0f;
            win[14] = 0.0f;
            win[15] = 0.0f;
            win[16] = 0.0f;
            win[17] = 0.0f;
            win[18] = 0.0f;
            win[19] = 0.0f;
            win[20] = 0.0f;
            win[21] = 0.0f;
            win[22] = 0.0f;
            win[23] = 0.0f;
          }
        }
        alignas(8) float tap_28[32];
        tap_28[0] = win[0];
        tap_28[1] = win[1];
        tap_28[2] = win[2];
        tap_28[3] = win[3];
        tap_28[4] = win[4];
        tap_28[5] = win[5];
        tap_28[6] = win[6];
        tap_28[7] = win[7];
        tap_28[8] = win[8];
        tap_28[9] = win[9];
        tap_28[10] = win[10];
        tap_28[11] = win[11];
        tap_28[12] = win[12];
        tap_28[13] = win[13];
        tap_28[14] = win[14];
        tap_28[15] = win[15];
        tap_28[16] = win[16];
        tap_28[17] = win[17];
        tap_28[18] = win[18];
        tap_28[19] = win[19];
        tap_28[20] = win[20];
        tap_28[21] = win[21];
        tap_28[22] = win[22];
        tap_28[23] = win[23];
        tap_28[24] = win[24];
        tap_28[25] = win[25];
        tap_28[26] = win[26];
        tap_28[27] = win[27];
        tap_28[28] = win[28];
        tap_28[29] = win[29];
        tap_28[30] = win[30];
        tap_28[31] = win[31];
        float2 _f32x2_mul_a_953 = make_float2(tap_28[0], tap_28[1]);
        float2 _f32x2_mul_b_954 = make_float2(wf[0], wf[1]);
        float2 a2_124;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_124)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_953),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_954));
        a2_124 = fma_f32x2_rn_noftz(make_float2(tap_28[8], tap_28[9]),
                                    make_float2(wf[8], wf[9]), a2_124);
        a2_124 = fma_f32x2_rn_noftz(make_float2(tap_28[16], tap_28[17]),
                                    make_float2(wf[16], wf[17]), a2_124);
        a2_124 = fma_f32x2_rn_noftz(make_float2(tap_28[24], tap_28[25]),
                                    make_float2(wf[24], wf[25]), a2_124);
        float _tanh_955;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_955)
                     : "f"(a2_124.x));
        float _tanh_956;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_956)
                     : "f"(a2_124.y));
        float2 o2_124 = fma_f32x2_rn_noftz(
            a2_124, make_float2(_tanh_955, _tanh_956), a2_124);
        yv[0] = o2_124.x;
        yv[1] = o2_124.y;
        float2 _f32x2_mul_a_957 = make_float2(tap_28[2], tap_28[3]);
        float2 _f32x2_mul_b_958 = make_float2(wf[2], wf[3]);
        float2 a2_125;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_125)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_957),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_958));
        a2_125 = fma_f32x2_rn_noftz(make_float2(tap_28[10], tap_28[11]),
                                    make_float2(wf[10], wf[11]), a2_125);
        a2_125 = fma_f32x2_rn_noftz(make_float2(tap_28[18], tap_28[19]),
                                    make_float2(wf[18], wf[19]), a2_125);
        a2_125 = fma_f32x2_rn_noftz(make_float2(tap_28[26], tap_28[27]),
                                    make_float2(wf[26], wf[27]), a2_125);
        float _tanh_959;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_959)
                     : "f"(a2_125.x));
        float _tanh_960;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_960)
                     : "f"(a2_125.y));
        float2 o2_125 = fma_f32x2_rn_noftz(
            a2_125, make_float2(_tanh_959, _tanh_960), a2_125);
        yv[2] = o2_125.x;
        yv[3] = o2_125.y;
        float2 _f32x2_mul_a_961 = make_float2(tap_28[4], tap_28[5]);
        float2 _f32x2_mul_b_962 = make_float2(wf[4], wf[5]);
        float2 a2_126;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_126)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_961),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_962));
        a2_126 = fma_f32x2_rn_noftz(make_float2(tap_28[12], tap_28[13]),
                                    make_float2(wf[12], wf[13]), a2_126);
        a2_126 = fma_f32x2_rn_noftz(make_float2(tap_28[20], tap_28[21]),
                                    make_float2(wf[20], wf[21]), a2_126);
        a2_126 = fma_f32x2_rn_noftz(make_float2(tap_28[28], tap_28[29]),
                                    make_float2(wf[28], wf[29]), a2_126);
        float _tanh_963;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_963)
                     : "f"(a2_126.x));
        float _tanh_964;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_964)
                     : "f"(a2_126.y));
        float2 o2_126 = fma_f32x2_rn_noftz(
            a2_126, make_float2(_tanh_963, _tanh_964), a2_126);
        yv[4] = o2_126.x;
        yv[5] = o2_126.y;
        float2 _f32x2_mul_a_965 = make_float2(tap_28[6], tap_28[7]);
        float2 _f32x2_mul_b_966 = make_float2(wf[6], wf[7]);
        float2 a2_127;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_127)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_965),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_966));
        a2_127 = fma_f32x2_rn_noftz(make_float2(tap_28[14], tap_28[15]),
                                    make_float2(wf[14], wf[15]), a2_127);
        a2_127 = fma_f32x2_rn_noftz(make_float2(tap_28[22], tap_28[23]),
                                    make_float2(wf[22], wf[23]), a2_127);
        a2_127 = fma_f32x2_rn_noftz(make_float2(tap_28[30], tap_28[31]),
                                    make_float2(wf[30], wf[31]), a2_127);
        float _tanh_967;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_967)
                     : "f"(a2_127.x));
        float _tanh_968;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_968)
                     : "f"(a2_127.y));
        float2 o2_127 = fma_f32x2_rn_noftz(
            a2_127, make_float2(_tanh_967, _tanh_968), a2_127);
        yv[6] = o2_127.x;
        yv[7] = o2_127.y;
        alignas(8) unsigned int yb_12[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_12[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_7 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_12)[0];
        } else {
          alignas(8) float yr_21[8];
          yr_21[0] = __uint_as_float(yb_12[0] << 16);
          yr_21[1] = __uint_as_float(yb_12[0] & 4294901760u);
          yr_21[2] = __uint_as_float(yb_12[1] << 16);
          yr_21[3] = __uint_as_float(yb_12[1] & 4294901760u);
          yr_21[4] = __uint_as_float(yb_12[2] << 16);
          yr_21[5] = __uint_as_float(yb_12[2] & 4294901760u);
          yr_21[6] = __uint_as_float(yb_12[3] << 16);
          yr_21[7] = __uint_as_float(yb_12[3] & 4294901760u);
          float2 _f32x2_mul_a_969 = make_float2(yr_21[0], yr_21[1]);
          float2 _f32x2_mul_b_970 = make_float2(yr_21[0], yr_21[1]);
          float2 s2_21;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_21)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_969),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_970));
          s2_21 = fma_f32x2_rn_noftz(make_float2(yr_21[2], yr_21[3]),
                                     make_float2(yr_21[2], yr_21[3]), s2_21);
          s2_21 = fma_f32x2_rn_noftz(make_float2(yr_21[4], yr_21[5]),
                                     make_float2(yr_21[4], yr_21[5]), s2_21);
          s2_21 = fma_f32x2_rn_noftz(make_float2(yr_21[6], yr_21[7]),
                                     make_float2(yr_21[6], yr_21[7]), s2_21);
          float ss_7;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(ss_7)
              : "f"(s2_21.x), "f"(s2_21.y));
          float _shfl_xor_sync_972 = __shfl_xor_sync(0xFFFFFFFF, ss_7, 8);
          float _add_971;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_971)
              : "f"(ss_7), "f"(_shfl_xor_sync_972));
          ss_7 = _add_971;
          float _shfl_xor_sync_974 = __shfl_xor_sync(0xFFFFFFFF, ss_7, 4);
          float _add_973;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_973)
              : "f"(ss_7), "f"(_shfl_xor_sync_974));
          ss_7 = _add_973;
          float _shfl_xor_sync_976 = __shfl_xor_sync(0xFFFFFFFF, ss_7, 2);
          float _add_975;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_975)
              : "f"(ss_7), "f"(_shfl_xor_sync_976));
          ss_7 = _add_975;
          float _shfl_xor_sync_978 = __shfl_xor_sync(0xFFFFFFFF, ss_7, 1);
          float _add_977;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_977)
              : "f"(ss_7), "f"(_shfl_xor_sync_978));
          ss_7 = _add_977;
          float _add_979;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_979)
              : "f"(ss_7), "f"(1e-06f));
          float rs_9;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_9) : "f"(_add_979));
          alignas(8) float on_22[8];
          float2 _f32x2_mul_a_980 = make_float2(yr_21[0], yr_21[1]);
          float2 _f32x2_mul_b_981 = make_float2(rs_9, rs_9);
          float2 n2_92;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_92)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_980),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_981));
          on_22[0] = n2_92.x;
          on_22[1] = n2_92.y;
          float2 _f32x2_mul_a_982 = make_float2(yr_21[2], yr_21[3]);
          float2 _f32x2_mul_b_983 = make_float2(rs_9, rs_9);
          float2 n2_93;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_93)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_982),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_983));
          on_22[2] = n2_93.x;
          on_22[3] = n2_93.y;
          float2 _f32x2_mul_a_984 = make_float2(yr_21[4], yr_21[5]);
          float2 _f32x2_mul_b_985 = make_float2(rs_9, rs_9);
          float2 n2_94;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_94)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_984),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_985));
          on_22[4] = n2_94.x;
          on_22[5] = n2_94.y;
          float2 _f32x2_mul_a_986 = make_float2(yr_21[6], yr_21[7]);
          float2 _f32x2_mul_b_987 = make_float2(rs_9, rs_9);
          float2 n2_95;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_95)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_986),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_987));
          on_22[6] = n2_95.x;
          on_22[7] = n2_95.y;
          alignas(8) unsigned int ob_9[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_22[_lp * 2 + 0], on_22[_lp * 2 + 1 + 0]));
            ob_9[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_7 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_9)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_7 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_9)[0];
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (kst + 2 < n_stages) {
      int rows_kn =
          ((n_rows - (kst + 2) * 8) < (8) ? (n_rows - (kst + 2) * 8) : (8));
      if (tid == 0) {
        mbarrier_arrive_expect_tx(
            stage_full_addr + ((int)((unsigned int)(kst + 2) % 2)) * 8,
            (unsigned int)(rows_kn * 1024));
      }
      if (tid < rows_kn) {
        long long srcn =
            (long long)(t0 + (kst + 2) * 8 + tid) * 30880ll + tbase;
        int dstn = (int)stage_buf_addr + (sl * 8 + tid) * 1024;
        cp_async_bulk_gmem2smem(
            dstn, reinterpret_cast<const uint8_t*>(xp + srcn), 1024,
            stage_full_addr + ((int)((unsigned int)(kst + 2) % 2)) * 8);
      }
    }
  }

  // Cleanup
  __syncthreads();
}

}  // extern "C"
