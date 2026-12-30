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

__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

extern "C" {

__global__
__launch_bounds__(128, LAUNCH_MIN_BLOCKS) void kernel_gdp_conv_l2norm_direct(
    __nv_bfloat16* __restrict__ xp, __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ cs, int* __restrict__ ci,
    uint8_t* __restrict__ his, int* __restrict__ qsl,
    __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ q, int T, int B, int steps,
    long long cs_stride_m3, long long cs_stride_m2, long long cs_stride_m1) {
  const int tid = threadIdx.x;
  const int warp = make_warp_uniform(tid / 32);
  const int lane = tid % 32;

  const int bid = blockIdx.x;
  const int num_bids = gridDim.x;

  const int cta_rank = 0;

  // === Task calls (declaration order) ===
  int col = blockIdx.x;
  int rb = blockIdx.y;
  int lane_1 = tid & 31;
  int wid = tid >> 5;
  int t0 = rb * 16 + wid * 4;
  if (t0 < T) {
    int c0 = col * 256 + lane_1 * 8;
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
    int b0 = lo;
    int s0 = qsl[b0];
    int e0 = qsl[b0 + 1];
    alignas(8) unsigned int wr[16];
    {
      uint4 _uv4_0 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4)) + 0);
      wr[0 + 0] = _uv4_0.x;
      wr[0 + 1] = _uv4_0.y;
      wr[0 + 2] = _uv4_0.z;
      wr[0 + 3] = _uv4_0.w;
    }
    {
      uint4 _uv4_1 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4 + 8)) +
          0);
      wr[4 + 0] = _uv4_1.x;
      wr[4 + 1] = _uv4_1.y;
      wr[4 + 2] = _uv4_1.z;
      wr[4 + 3] = _uv4_1.w;
    }
    {
      uint4 _uv4_2 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4 + 16)) +
          0);
      wr[8 + 0] = _uv4_2.x;
      wr[8 + 1] = _uv4_2.y;
      wr[8 + 2] = _uv4_2.z;
      wr[8 + 3] = _uv4_2.w;
    }
    {
      uint4 _uv4_3 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4 + 24)) +
          0);
      wr[12 + 0] = _uv4_3.x;
      wr[12 + 1] = _uv4_3.y;
      wr[12 + 2] = _uv4_3.z;
      wr[12 + 3] = _uv4_3.w;
    }
    alignas(8) unsigned int xr[28];
    int _max_4 = ((t0 - 3) > (0) ? (t0 - 3) : (0));
    int pr_0 = ((_max_4) < (T - 1) ? (_max_4) : (T - 1));
    {
      uint4 _uv4_5 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(
              xp + ((long long)pr_0 * 30880ll + (long long)c0)) +
          0);
      xr[0 + 0] = _uv4_5.x;
      xr[0 + 1] = _uv4_5.y;
      xr[0 + 2] = _uv4_5.z;
      xr[0 + 3] = _uv4_5.w;
    }
    int _max_6 = ((t0 - 3 + 1) > (0) ? (t0 - 3 + 1) : (0));
    int pr_1 = ((_max_6) < (T - 1) ? (_max_6) : (T - 1));
    {
      uint4 _uv4_7 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(
              xp + ((long long)pr_1 * 30880ll + (long long)c0)) +
          0);
      xr[4 + 0] = _uv4_7.x;
      xr[4 + 1] = _uv4_7.y;
      xr[4 + 2] = _uv4_7.z;
      xr[4 + 3] = _uv4_7.w;
    }
    int _max_8 = ((t0 - 3 + 2) > (0) ? (t0 - 3 + 2) : (0));
    int pr_2 = ((_max_8) < (T - 1) ? (_max_8) : (T - 1));
    {
      uint4 _uv4_9 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(
              xp + ((long long)pr_2 * 30880ll + (long long)c0)) +
          0);
      xr[8 + 0] = _uv4_9.x;
      xr[8 + 1] = _uv4_9.y;
      xr[8 + 2] = _uv4_9.z;
      xr[8 + 3] = _uv4_9.w;
    }
    int _max_10 = ((t0 - 3 + 3) > (0) ? (t0 - 3 + 3) : (0));
    int pr_3 = ((_max_10) < (T - 1) ? (_max_10) : (T - 1));
    {
      uint4 _uv4_11 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(
              xp + ((long long)pr_3 * 30880ll + (long long)c0)) +
          0);
      xr[12 + 0] = _uv4_11.x;
      xr[12 + 1] = _uv4_11.y;
      xr[12 + 2] = _uv4_11.z;
      xr[12 + 3] = _uv4_11.w;
    }
    int _max_12 = ((t0 - 3 + 4) > (0) ? (t0 - 3 + 4) : (0));
    int pr_4 = ((_max_12) < (T - 1) ? (_max_12) : (T - 1));
    {
      uint4 _uv4_13 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(
              xp + ((long long)pr_4 * 30880ll + (long long)c0)) +
          0);
      xr[16 + 0] = _uv4_13.x;
      xr[16 + 1] = _uv4_13.y;
      xr[16 + 2] = _uv4_13.z;
      xr[16 + 3] = _uv4_13.w;
    }
    int _max_14 = ((t0 - 3 + 5) > (0) ? (t0 - 3 + 5) : (0));
    int pr_5 = ((_max_14) < (T - 1) ? (_max_14) : (T - 1));
    {
      uint4 _uv4_15 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(
              xp + ((long long)pr_5 * 30880ll + (long long)c0)) +
          0);
      xr[20 + 0] = _uv4_15.x;
      xr[20 + 1] = _uv4_15.y;
      xr[20 + 2] = _uv4_15.z;
      xr[20 + 3] = _uv4_15.w;
    }
    int _max_16 = ((t0 - 3 + 6) > (0) ? (t0 - 3 + 6) : (0));
    int pr_6 = ((_max_16) < (T - 1) ? (_max_16) : (T - 1));
    {
      uint4 _uv4_17 = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned int*>(
              xp + ((long long)pr_6 * 30880ll + (long long)c0)) +
          0);
      xr[24 + 0] = _uv4_17.x;
      xr[24 + 1] = _uv4_17.y;
      xr[24 + 2] = _uv4_17.z;
      xr[24 + 3] = _uv4_17.w;
    }
    alignas(8) float wf[32];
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
    alignas(8) float tap[32];
    alignas(8) float yv[8];
    if (t0 + 4 <= e0) {
      int d0 = t0 - s0;
      if (d0 < 3) {
        int init0 = (int)his[b0];
        int slot0 = ci[b0];
        if (init0 != 0 && slot0 >= 0) {
          alignas(8) unsigned int sw[12];
          const uint16_t* s16 = reinterpret_cast<const uint16_t*>(cs);
          long long base =
              (long long)slot0 * cs_stride_m3 + (long long)c0 * cs_stride_m2;
          unsigned int lo_0 = (unsigned int)s16[base];
          unsigned int hi_0 = (unsigned int)s16[base + cs_stride_m1];
          sw[0] = lo_0 | hi_0 << 16;
          unsigned int lo_1 = (unsigned int)s16[base + cs_stride_m1 * 2ll];
          unsigned int hi_1 = (unsigned int)s16[base + cs_stride_m2];
          sw[1] = lo_1 | hi_1 << 16;
          unsigned int lo_2 =
              (unsigned int)s16[base + cs_stride_m2 + cs_stride_m1];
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
          if (d0 == 0) {
            uint32_t _prmt_18;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_18)
                : "r"(sw[0]), "r"(sw[1]));
            xr[0] = _prmt_18;
            uint32_t _prmt_19;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_19)
                : "r"(sw[3]), "r"(sw[4]));
            xr[1] = _prmt_19;
            uint32_t _prmt_20;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_20)
                : "r"(sw[6]), "r"(sw[7]));
            xr[2] = _prmt_20;
            uint32_t _prmt_21;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_21)
                : "r"(sw[9]), "r"(sw[10]));
            xr[3] = _prmt_21;
            uint32_t _prmt_22;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_22)
                : "r"(sw[0]), "r"(sw[2]));
            xr[4] = _prmt_22;
            uint32_t _prmt_23;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_23)
                : "r"(sw[3]), "r"(sw[5]));
            xr[5] = _prmt_23;
            uint32_t _prmt_24;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_24)
                : "r"(sw[6]), "r"(sw[8]));
            xr[6] = _prmt_24;
            uint32_t _prmt_25;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_25)
                : "r"(sw[9]), "r"(sw[11]));
            xr[7] = _prmt_25;
            uint32_t _prmt_26;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_26)
                : "r"(sw[1]), "r"(sw[2]));
            xr[8] = _prmt_26;
            uint32_t _prmt_27;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_27)
                : "r"(sw[4]), "r"(sw[5]));
            xr[9] = _prmt_27;
            uint32_t _prmt_28;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_28)
                : "r"(sw[7]), "r"(sw[8]));
            xr[10] = _prmt_28;
            uint32_t _prmt_29;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_29)
                : "r"(sw[10]), "r"(sw[11]));
            xr[11] = _prmt_29;
          } else if (d0 == 1) {
            uint32_t _prmt_30;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_30)
                : "r"(sw[0]), "r"(sw[2]));
            xr[0] = _prmt_30;
            uint32_t _prmt_31;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_31)
                : "r"(sw[3]), "r"(sw[5]));
            xr[1] = _prmt_31;
            uint32_t _prmt_32;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_32)
                : "r"(sw[6]), "r"(sw[8]));
            xr[2] = _prmt_32;
            uint32_t _prmt_33;
            asm("prmt.b32 %0, %1, %2, 0x5432;"
                : "=r"(_prmt_33)
                : "r"(sw[9]), "r"(sw[11]));
            xr[3] = _prmt_33;
            uint32_t _prmt_34;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_34)
                : "r"(sw[1]), "r"(sw[2]));
            xr[4] = _prmt_34;
            uint32_t _prmt_35;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_35)
                : "r"(sw[4]), "r"(sw[5]));
            xr[5] = _prmt_35;
            uint32_t _prmt_36;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_36)
                : "r"(sw[7]), "r"(sw[8]));
            xr[6] = _prmt_36;
            uint32_t _prmt_37;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_37)
                : "r"(sw[10]), "r"(sw[11]));
            xr[7] = _prmt_37;
          } else {
            uint32_t _prmt_38;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_38)
                : "r"(sw[1]), "r"(sw[2]));
            xr[0] = _prmt_38;
            uint32_t _prmt_39;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_39)
                : "r"(sw[4]), "r"(sw[5]));
            xr[1] = _prmt_39;
            uint32_t _prmt_40;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_40)
                : "r"(sw[7]), "r"(sw[8]));
            xr[2] = _prmt_40;
            uint32_t _prmt_41;
            asm("prmt.b32 %0, %1, %2, 0x7610;"
                : "=r"(_prmt_41)
                : "r"(sw[10]), "r"(sw[11]));
            xr[3] = _prmt_41;
          }
        } else if (d0 == 0) {
          xr[0] = 0;
          xr[1] = 0;
          xr[2] = 0;
          xr[3] = 0;
          xr[4] = 0;
          xr[5] = 0;
          xr[6] = 0;
          xr[7] = 0;
          xr[8] = 0;
          xr[9] = 0;
          xr[10] = 0;
          xr[11] = 0;
        } else {
          if (d0 == 1) {
            xr[0] = 0;
            xr[1] = 0;
            xr[2] = 0;
            xr[3] = 0;
            xr[4] = 0;
            xr[5] = 0;
            xr[6] = 0;
            xr[7] = 0;
          } else {
            xr[0] = 0;
            xr[1] = 0;
            xr[2] = 0;
            xr[3] = 0;
          }
        }
      }
      alignas(8) unsigned int yb_0[16];
      alignas(8) float ssv_0[4];
      float val = __uint_as_float(xr[0] << 16);
      tap[0] = val;
      float val_0 = __uint_as_float(xr[0] & 4294901760u);
      tap[1] = val_0;
      float val_1 = __uint_as_float(xr[1] << 16);
      tap[2] = val_1;
      float val_2 = __uint_as_float(xr[1] & 4294901760u);
      tap[3] = val_2;
      float val_3 = __uint_as_float(xr[2] << 16);
      tap[4] = val_3;
      float val_4 = __uint_as_float(xr[2] & 4294901760u);
      tap[5] = val_4;
      float val_5 = __uint_as_float(xr[3] << 16);
      tap[6] = val_5;
      float val_6 = __uint_as_float(xr[3] & 4294901760u);
      tap[7] = val_6;
      float val_7 = __uint_as_float(xr[4] << 16);
      tap[8] = val_7;
      float val_8 = __uint_as_float(xr[4] & 4294901760u);
      tap[9] = val_8;
      float val_9 = __uint_as_float(xr[5] << 16);
      tap[10] = val_9;
      float val_10 = __uint_as_float(xr[5] & 4294901760u);
      tap[11] = val_10;
      float val_11 = __uint_as_float(xr[6] << 16);
      tap[12] = val_11;
      float val_12 = __uint_as_float(xr[6] & 4294901760u);
      tap[13] = val_12;
      float val_13 = __uint_as_float(xr[7] << 16);
      tap[14] = val_13;
      float val_14 = __uint_as_float(xr[7] & 4294901760u);
      tap[15] = val_14;
      float val_15 = __uint_as_float(xr[8] << 16);
      tap[16] = val_15;
      float val_16 = __uint_as_float(xr[8] & 4294901760u);
      tap[17] = val_16;
      float val_17 = __uint_as_float(xr[9] << 16);
      tap[18] = val_17;
      float val_18 = __uint_as_float(xr[9] & 4294901760u);
      tap[19] = val_18;
      float val_19 = __uint_as_float(xr[10] << 16);
      tap[20] = val_19;
      float val_20 = __uint_as_float(xr[10] & 4294901760u);
      tap[21] = val_20;
      float val_21 = __uint_as_float(xr[11] << 16);
      tap[22] = val_21;
      float val_22 = __uint_as_float(xr[11] & 4294901760u);
      tap[23] = val_22;
      float val_23 = __uint_as_float(xr[12] << 16);
      tap[24] = val_23;
      float val_24 = __uint_as_float(xr[12] & 4294901760u);
      tap[25] = val_24;
      float val_25 = __uint_as_float(xr[13] << 16);
      tap[26] = val_25;
      float val_26 = __uint_as_float(xr[13] & 4294901760u);
      tap[27] = val_26;
      float val_27 = __uint_as_float(xr[14] << 16);
      tap[28] = val_27;
      float val_28 = __uint_as_float(xr[14] & 4294901760u);
      tap[29] = val_28;
      float val_29 = __uint_as_float(xr[15] << 16);
      tap[30] = val_29;
      float val_30 = __uint_as_float(xr[15] & 4294901760u);
      tap[31] = val_30;
      float2 _f32x2_mul_a_42 = make_float2(tap[0], tap[1]);
      float2 _f32x2_mul_b_43 = make_float2(wf[0], wf[1]);
      float2 a2_0;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_0)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_42),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_43));
      a2_0 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                make_float2(wf[8], wf[9]), a2_0);
      a2_0 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                make_float2(wf[16], wf[17]), a2_0);
      a2_0 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                make_float2(wf[24], wf[25]), a2_0);
      float _tanh_44;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_44) : "f"(a2_0.x));
      float _tanh_45;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_45) : "f"(a2_0.y));
      float2 o2_0 =
          fma_f32x2_rn_noftz(a2_0, make_float2(_tanh_44, _tanh_45), a2_0);
      yv[0] = o2_0.x;
      yv[1] = o2_0.y;
      float2 _f32x2_mul_a_46 = make_float2(tap[2], tap[3]);
      float2 _f32x2_mul_b_47 = make_float2(wf[2], wf[3]);
      float2 a2_1;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_1)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_46),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_47));
      a2_1 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                make_float2(wf[10], wf[11]), a2_1);
      a2_1 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                make_float2(wf[18], wf[19]), a2_1);
      a2_1 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                make_float2(wf[26], wf[27]), a2_1);
      float _tanh_48;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_48) : "f"(a2_1.x));
      float _tanh_49;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_49) : "f"(a2_1.y));
      float2 o2_1 =
          fma_f32x2_rn_noftz(a2_1, make_float2(_tanh_48, _tanh_49), a2_1);
      yv[2] = o2_1.x;
      yv[3] = o2_1.y;
      float2 _f32x2_mul_a_50 = make_float2(tap[4], tap[5]);
      float2 _f32x2_mul_b_51 = make_float2(wf[4], wf[5]);
      float2 a2_2;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_2)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_50),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_51));
      a2_2 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                make_float2(wf[12], wf[13]), a2_2);
      a2_2 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                make_float2(wf[20], wf[21]), a2_2);
      a2_2 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                make_float2(wf[28], wf[29]), a2_2);
      float _tanh_52;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_52) : "f"(a2_2.x));
      float _tanh_53;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_53) : "f"(a2_2.y));
      float2 o2_2 =
          fma_f32x2_rn_noftz(a2_2, make_float2(_tanh_52, _tanh_53), a2_2);
      yv[4] = o2_2.x;
      yv[5] = o2_2.y;
      float2 _f32x2_mul_a_54 = make_float2(tap[6], tap[7]);
      float2 _f32x2_mul_b_55 = make_float2(wf[6], wf[7]);
      float2 a2_3;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_3)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_54),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_55));
      a2_3 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                make_float2(wf[14], wf[15]), a2_3);
      a2_3 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                make_float2(wf[22], wf[23]), a2_3);
      a2_3 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                make_float2(wf[30], wf[31]), a2_3);
      float _tanh_56;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_56) : "f"(a2_3.x));
      float _tanh_57;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_57) : "f"(a2_3.y));
      float2 o2_3 =
          fma_f32x2_rn_noftz(a2_3, make_float2(_tanh_56, _tanh_57), a2_3);
      yv[6] = o2_3.x;
      yv[7] = o2_3.y;
#pragma unroll
      for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(
            make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
        yb_0[_lp] = *(uint32_t*)&_bf2;
      }
      alignas(8) float yr[8];
      yr[0] = __uint_as_float(yb_0[0] << 16);
      yr[1] = __uint_as_float(yb_0[0] & 4294901760u);
      yr[2] = __uint_as_float(yb_0[1] << 16);
      yr[3] = __uint_as_float(yb_0[1] & 4294901760u);
      yr[4] = __uint_as_float(yb_0[2] << 16);
      yr[5] = __uint_as_float(yb_0[2] & 4294901760u);
      yr[6] = __uint_as_float(yb_0[3] << 16);
      yr[7] = __uint_as_float(yb_0[3] & 4294901760u);
      float2 _f32x2_mul_a_58 = make_float2(yr[0], yr[1]);
      float2 _f32x2_mul_b_59 = make_float2(yr[0], yr[1]);
      float2 s2;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&s2)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_58),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_59));
      s2 = fma_f32x2_rn_noftz(make_float2(yr[2], yr[3]),
                              make_float2(yr[2], yr[3]), s2);
      s2 = fma_f32x2_rn_noftz(make_float2(yr[4], yr[5]),
                              make_float2(yr[4], yr[5]), s2);
      s2 = fma_f32x2_rn_noftz(make_float2(yr[6], yr[7]),
                              make_float2(yr[6], yr[7]), s2);
      float _add_60;
      asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_60) : "f"(s2.x), "f"(s2.y));
      ssv_0[0] = _add_60;
      float val_31 = __uint_as_float(xr[4] << 16);
      tap[0] = val_31;
      float val_32 = __uint_as_float(xr[4] & 4294901760u);
      tap[1] = val_32;
      float val_33 = __uint_as_float(xr[5] << 16);
      tap[2] = val_33;
      float val_34 = __uint_as_float(xr[5] & 4294901760u);
      tap[3] = val_34;
      float val_35 = __uint_as_float(xr[6] << 16);
      tap[4] = val_35;
      float val_36 = __uint_as_float(xr[6] & 4294901760u);
      tap[5] = val_36;
      float val_37 = __uint_as_float(xr[7] << 16);
      tap[6] = val_37;
      float val_38 = __uint_as_float(xr[7] & 4294901760u);
      tap[7] = val_38;
      float val_39 = __uint_as_float(xr[8] << 16);
      tap[8] = val_39;
      float val_40 = __uint_as_float(xr[8] & 4294901760u);
      tap[9] = val_40;
      float val_41 = __uint_as_float(xr[9] << 16);
      tap[10] = val_41;
      float val_42 = __uint_as_float(xr[9] & 4294901760u);
      tap[11] = val_42;
      float val_43 = __uint_as_float(xr[10] << 16);
      tap[12] = val_43;
      float val_44 = __uint_as_float(xr[10] & 4294901760u);
      tap[13] = val_44;
      float val_45 = __uint_as_float(xr[11] << 16);
      tap[14] = val_45;
      float val_46 = __uint_as_float(xr[11] & 4294901760u);
      tap[15] = val_46;
      float val_47 = __uint_as_float(xr[12] << 16);
      tap[16] = val_47;
      float val_48 = __uint_as_float(xr[12] & 4294901760u);
      tap[17] = val_48;
      float val_49 = __uint_as_float(xr[13] << 16);
      tap[18] = val_49;
      float val_50 = __uint_as_float(xr[13] & 4294901760u);
      tap[19] = val_50;
      float val_51 = __uint_as_float(xr[14] << 16);
      tap[20] = val_51;
      float val_52 = __uint_as_float(xr[14] & 4294901760u);
      tap[21] = val_52;
      float val_53 = __uint_as_float(xr[15] << 16);
      tap[22] = val_53;
      float val_54 = __uint_as_float(xr[15] & 4294901760u);
      tap[23] = val_54;
      float val_55 = __uint_as_float(xr[16] << 16);
      tap[24] = val_55;
      float val_56 = __uint_as_float(xr[16] & 4294901760u);
      tap[25] = val_56;
      float val_57 = __uint_as_float(xr[17] << 16);
      tap[26] = val_57;
      float val_58 = __uint_as_float(xr[17] & 4294901760u);
      tap[27] = val_58;
      float val_59 = __uint_as_float(xr[18] << 16);
      tap[28] = val_59;
      float val_60 = __uint_as_float(xr[18] & 4294901760u);
      tap[29] = val_60;
      float val_61 = __uint_as_float(xr[19] << 16);
      tap[30] = val_61;
      float val_62 = __uint_as_float(xr[19] & 4294901760u);
      tap[31] = val_62;
      float2 _f32x2_mul_a_61 = make_float2(tap[0], tap[1]);
      float2 _f32x2_mul_b_62 = make_float2(wf[0], wf[1]);
      float2 a2_4;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_4)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_61),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_62));
      a2_4 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                make_float2(wf[8], wf[9]), a2_4);
      a2_4 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                make_float2(wf[16], wf[17]), a2_4);
      a2_4 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                make_float2(wf[24], wf[25]), a2_4);
      float _tanh_63;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_63) : "f"(a2_4.x));
      float _tanh_64;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_64) : "f"(a2_4.y));
      float2 o2_4 =
          fma_f32x2_rn_noftz(a2_4, make_float2(_tanh_63, _tanh_64), a2_4);
      yv[0] = o2_4.x;
      yv[1] = o2_4.y;
      float2 _f32x2_mul_a_65 = make_float2(tap[2], tap[3]);
      float2 _f32x2_mul_b_66 = make_float2(wf[2], wf[3]);
      float2 a2_5;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_5)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_65),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_66));
      a2_5 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                make_float2(wf[10], wf[11]), a2_5);
      a2_5 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                make_float2(wf[18], wf[19]), a2_5);
      a2_5 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                make_float2(wf[26], wf[27]), a2_5);
      float _tanh_67;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_67) : "f"(a2_5.x));
      float _tanh_68;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_68) : "f"(a2_5.y));
      float2 o2_5 =
          fma_f32x2_rn_noftz(a2_5, make_float2(_tanh_67, _tanh_68), a2_5);
      yv[2] = o2_5.x;
      yv[3] = o2_5.y;
      float2 _f32x2_mul_a_69 = make_float2(tap[4], tap[5]);
      float2 _f32x2_mul_b_70 = make_float2(wf[4], wf[5]);
      float2 a2_6;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_6)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_69),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_70));
      a2_6 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                make_float2(wf[12], wf[13]), a2_6);
      a2_6 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                make_float2(wf[20], wf[21]), a2_6);
      a2_6 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                make_float2(wf[28], wf[29]), a2_6);
      float _tanh_71;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_71) : "f"(a2_6.x));
      float _tanh_72;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_72) : "f"(a2_6.y));
      float2 o2_6 =
          fma_f32x2_rn_noftz(a2_6, make_float2(_tanh_71, _tanh_72), a2_6);
      yv[4] = o2_6.x;
      yv[5] = o2_6.y;
      float2 _f32x2_mul_a_73 = make_float2(tap[6], tap[7]);
      float2 _f32x2_mul_b_74 = make_float2(wf[6], wf[7]);
      float2 a2_7;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_7)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_73),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_74));
      a2_7 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                make_float2(wf[14], wf[15]), a2_7);
      a2_7 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                make_float2(wf[22], wf[23]), a2_7);
      a2_7 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                make_float2(wf[30], wf[31]), a2_7);
      float _tanh_75;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_75) : "f"(a2_7.x));
      float _tanh_76;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_76) : "f"(a2_7.y));
      float2 o2_7 =
          fma_f32x2_rn_noftz(a2_7, make_float2(_tanh_75, _tanh_76), a2_7);
      yv[6] = o2_7.x;
      yv[7] = o2_7.y;
#pragma unroll
      for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(
            make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
        yb_0[_lp + 4] = *(uint32_t*)&_bf2;
      }
      alignas(8) float yr_0[8];
      yr_0[0] = __uint_as_float(yb_0[4] << 16);
      yr_0[1] = __uint_as_float(yb_0[4] & 4294901760u);
      yr_0[2] = __uint_as_float(yb_0[5] << 16);
      yr_0[3] = __uint_as_float(yb_0[5] & 4294901760u);
      yr_0[4] = __uint_as_float(yb_0[6] << 16);
      yr_0[5] = __uint_as_float(yb_0[6] & 4294901760u);
      yr_0[6] = __uint_as_float(yb_0[7] << 16);
      yr_0[7] = __uint_as_float(yb_0[7] & 4294901760u);
      float2 _f32x2_mul_a_77 = make_float2(yr_0[0], yr_0[1]);
      float2 _f32x2_mul_b_78 = make_float2(yr_0[0], yr_0[1]);
      float2 s2_0;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&s2_0)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_77),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_78));
      s2_0 = fma_f32x2_rn_noftz(make_float2(yr_0[2], yr_0[3]),
                                make_float2(yr_0[2], yr_0[3]), s2_0);
      s2_0 = fma_f32x2_rn_noftz(make_float2(yr_0[4], yr_0[5]),
                                make_float2(yr_0[4], yr_0[5]), s2_0);
      s2_0 = fma_f32x2_rn_noftz(make_float2(yr_0[6], yr_0[7]),
                                make_float2(yr_0[6], yr_0[7]), s2_0);
      float _add_79;
      asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_79) : "f"(s2_0.x), "f"(s2_0.y));
      ssv_0[1] = _add_79;
      float val_63 = __uint_as_float(xr[8] << 16);
      tap[0] = val_63;
      float val_64 = __uint_as_float(xr[8] & 4294901760u);
      tap[1] = val_64;
      float val_65 = __uint_as_float(xr[9] << 16);
      tap[2] = val_65;
      float val_66 = __uint_as_float(xr[9] & 4294901760u);
      tap[3] = val_66;
      float val_67 = __uint_as_float(xr[10] << 16);
      tap[4] = val_67;
      float val_68 = __uint_as_float(xr[10] & 4294901760u);
      tap[5] = val_68;
      float val_69 = __uint_as_float(xr[11] << 16);
      tap[6] = val_69;
      float val_70 = __uint_as_float(xr[11] & 4294901760u);
      tap[7] = val_70;
      float val_71 = __uint_as_float(xr[12] << 16);
      tap[8] = val_71;
      float val_72 = __uint_as_float(xr[12] & 4294901760u);
      tap[9] = val_72;
      float val_73 = __uint_as_float(xr[13] << 16);
      tap[10] = val_73;
      float val_74 = __uint_as_float(xr[13] & 4294901760u);
      tap[11] = val_74;
      float val_75 = __uint_as_float(xr[14] << 16);
      tap[12] = val_75;
      float val_76 = __uint_as_float(xr[14] & 4294901760u);
      tap[13] = val_76;
      float val_77 = __uint_as_float(xr[15] << 16);
      tap[14] = val_77;
      float val_78 = __uint_as_float(xr[15] & 4294901760u);
      tap[15] = val_78;
      float val_79 = __uint_as_float(xr[16] << 16);
      tap[16] = val_79;
      float val_80 = __uint_as_float(xr[16] & 4294901760u);
      tap[17] = val_80;
      float val_81 = __uint_as_float(xr[17] << 16);
      tap[18] = val_81;
      float val_82 = __uint_as_float(xr[17] & 4294901760u);
      tap[19] = val_82;
      float val_83 = __uint_as_float(xr[18] << 16);
      tap[20] = val_83;
      float val_84 = __uint_as_float(xr[18] & 4294901760u);
      tap[21] = val_84;
      float val_85 = __uint_as_float(xr[19] << 16);
      tap[22] = val_85;
      float val_86 = __uint_as_float(xr[19] & 4294901760u);
      tap[23] = val_86;
      float val_87 = __uint_as_float(xr[20] << 16);
      tap[24] = val_87;
      float val_88 = __uint_as_float(xr[20] & 4294901760u);
      tap[25] = val_88;
      float val_89 = __uint_as_float(xr[21] << 16);
      tap[26] = val_89;
      float val_90 = __uint_as_float(xr[21] & 4294901760u);
      tap[27] = val_90;
      float val_91 = __uint_as_float(xr[22] << 16);
      tap[28] = val_91;
      float val_92 = __uint_as_float(xr[22] & 4294901760u);
      tap[29] = val_92;
      float val_93 = __uint_as_float(xr[23] << 16);
      tap[30] = val_93;
      float val_94 = __uint_as_float(xr[23] & 4294901760u);
      tap[31] = val_94;
      float2 _f32x2_mul_a_80 = make_float2(tap[0], tap[1]);
      float2 _f32x2_mul_b_81 = make_float2(wf[0], wf[1]);
      float2 a2_8;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_8)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_80),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_81));
      a2_8 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                make_float2(wf[8], wf[9]), a2_8);
      a2_8 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                make_float2(wf[16], wf[17]), a2_8);
      a2_8 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                make_float2(wf[24], wf[25]), a2_8);
      float _tanh_82;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_82) : "f"(a2_8.x));
      float _tanh_83;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_83) : "f"(a2_8.y));
      float2 o2_8 =
          fma_f32x2_rn_noftz(a2_8, make_float2(_tanh_82, _tanh_83), a2_8);
      yv[0] = o2_8.x;
      yv[1] = o2_8.y;
      float2 _f32x2_mul_a_84 = make_float2(tap[2], tap[3]);
      float2 _f32x2_mul_b_85 = make_float2(wf[2], wf[3]);
      float2 a2_9;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_9)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_84),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_85));
      a2_9 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                make_float2(wf[10], wf[11]), a2_9);
      a2_9 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                make_float2(wf[18], wf[19]), a2_9);
      a2_9 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                make_float2(wf[26], wf[27]), a2_9);
      float _tanh_86;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_86) : "f"(a2_9.x));
      float _tanh_87;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_87) : "f"(a2_9.y));
      float2 o2_9 =
          fma_f32x2_rn_noftz(a2_9, make_float2(_tanh_86, _tanh_87), a2_9);
      yv[2] = o2_9.x;
      yv[3] = o2_9.y;
      float2 _f32x2_mul_a_88 = make_float2(tap[4], tap[5]);
      float2 _f32x2_mul_b_89 = make_float2(wf[4], wf[5]);
      float2 a2_10;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_10)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_88),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_89));
      a2_10 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                 make_float2(wf[12], wf[13]), a2_10);
      a2_10 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                 make_float2(wf[20], wf[21]), a2_10);
      a2_10 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                 make_float2(wf[28], wf[29]), a2_10);
      float _tanh_90;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_90) : "f"(a2_10.x));
      float _tanh_91;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_91) : "f"(a2_10.y));
      float2 o2_10 =
          fma_f32x2_rn_noftz(a2_10, make_float2(_tanh_90, _tanh_91), a2_10);
      yv[4] = o2_10.x;
      yv[5] = o2_10.y;
      float2 _f32x2_mul_a_92 = make_float2(tap[6], tap[7]);
      float2 _f32x2_mul_b_93 = make_float2(wf[6], wf[7]);
      float2 a2_11;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_11)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_92),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_93));
      a2_11 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                 make_float2(wf[14], wf[15]), a2_11);
      a2_11 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                 make_float2(wf[22], wf[23]), a2_11);
      a2_11 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                 make_float2(wf[30], wf[31]), a2_11);
      float _tanh_94;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_94) : "f"(a2_11.x));
      float _tanh_95;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_95) : "f"(a2_11.y));
      float2 o2_11 =
          fma_f32x2_rn_noftz(a2_11, make_float2(_tanh_94, _tanh_95), a2_11);
      yv[6] = o2_11.x;
      yv[7] = o2_11.y;
#pragma unroll
      for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(
            make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
        yb_0[_lp + 8] = *(uint32_t*)&_bf2;
      }
      alignas(8) float yr_1[8];
      yr_1[0] = __uint_as_float(yb_0[8] << 16);
      yr_1[1] = __uint_as_float(yb_0[8] & 4294901760u);
      yr_1[2] = __uint_as_float(yb_0[9] << 16);
      yr_1[3] = __uint_as_float(yb_0[9] & 4294901760u);
      yr_1[4] = __uint_as_float(yb_0[10] << 16);
      yr_1[5] = __uint_as_float(yb_0[10] & 4294901760u);
      yr_1[6] = __uint_as_float(yb_0[11] << 16);
      yr_1[7] = __uint_as_float(yb_0[11] & 4294901760u);
      float2 _f32x2_mul_a_96 = make_float2(yr_1[0], yr_1[1]);
      float2 _f32x2_mul_b_97 = make_float2(yr_1[0], yr_1[1]);
      float2 s2_1;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&s2_1)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_96),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_97));
      s2_1 = fma_f32x2_rn_noftz(make_float2(yr_1[2], yr_1[3]),
                                make_float2(yr_1[2], yr_1[3]), s2_1);
      s2_1 = fma_f32x2_rn_noftz(make_float2(yr_1[4], yr_1[5]),
                                make_float2(yr_1[4], yr_1[5]), s2_1);
      s2_1 = fma_f32x2_rn_noftz(make_float2(yr_1[6], yr_1[7]),
                                make_float2(yr_1[6], yr_1[7]), s2_1);
      float _add_98;
      asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_98) : "f"(s2_1.x), "f"(s2_1.y));
      ssv_0[2] = _add_98;
      float val_95 = __uint_as_float(xr[12] << 16);
      tap[0] = val_95;
      float val_96 = __uint_as_float(xr[12] & 4294901760u);
      tap[1] = val_96;
      float val_97 = __uint_as_float(xr[13] << 16);
      tap[2] = val_97;
      float val_98 = __uint_as_float(xr[13] & 4294901760u);
      tap[3] = val_98;
      float val_99 = __uint_as_float(xr[14] << 16);
      tap[4] = val_99;
      float val_100 = __uint_as_float(xr[14] & 4294901760u);
      tap[5] = val_100;
      float val_101 = __uint_as_float(xr[15] << 16);
      tap[6] = val_101;
      float val_102 = __uint_as_float(xr[15] & 4294901760u);
      tap[7] = val_102;
      float val_103 = __uint_as_float(xr[16] << 16);
      tap[8] = val_103;
      float val_104 = __uint_as_float(xr[16] & 4294901760u);
      tap[9] = val_104;
      float val_105 = __uint_as_float(xr[17] << 16);
      tap[10] = val_105;
      float val_106 = __uint_as_float(xr[17] & 4294901760u);
      tap[11] = val_106;
      float val_107 = __uint_as_float(xr[18] << 16);
      tap[12] = val_107;
      float val_108 = __uint_as_float(xr[18] & 4294901760u);
      tap[13] = val_108;
      float val_109 = __uint_as_float(xr[19] << 16);
      tap[14] = val_109;
      float val_110 = __uint_as_float(xr[19] & 4294901760u);
      tap[15] = val_110;
      float val_111 = __uint_as_float(xr[20] << 16);
      tap[16] = val_111;
      float val_112 = __uint_as_float(xr[20] & 4294901760u);
      tap[17] = val_112;
      float val_113 = __uint_as_float(xr[21] << 16);
      tap[18] = val_113;
      float val_114 = __uint_as_float(xr[21] & 4294901760u);
      tap[19] = val_114;
      float val_115 = __uint_as_float(xr[22] << 16);
      tap[20] = val_115;
      float val_116 = __uint_as_float(xr[22] & 4294901760u);
      tap[21] = val_116;
      float val_117 = __uint_as_float(xr[23] << 16);
      tap[22] = val_117;
      float val_118 = __uint_as_float(xr[23] & 4294901760u);
      tap[23] = val_118;
      float val_119 = __uint_as_float(xr[24] << 16);
      tap[24] = val_119;
      float val_120 = __uint_as_float(xr[24] & 4294901760u);
      tap[25] = val_120;
      float val_121 = __uint_as_float(xr[25] << 16);
      tap[26] = val_121;
      float val_122 = __uint_as_float(xr[25] & 4294901760u);
      tap[27] = val_122;
      float val_123 = __uint_as_float(xr[26] << 16);
      tap[28] = val_123;
      float val_124 = __uint_as_float(xr[26] & 4294901760u);
      tap[29] = val_124;
      float val_125 = __uint_as_float(xr[27] << 16);
      tap[30] = val_125;
      float val_126 = __uint_as_float(xr[27] & 4294901760u);
      tap[31] = val_126;
      float2 _f32x2_mul_a_99 = make_float2(tap[0], tap[1]);
      float2 _f32x2_mul_b_100 = make_float2(wf[0], wf[1]);
      float2 a2_12;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_12)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_99),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_100));
      a2_12 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                 make_float2(wf[8], wf[9]), a2_12);
      a2_12 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                 make_float2(wf[16], wf[17]), a2_12);
      a2_12 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                 make_float2(wf[24], wf[25]), a2_12);
      float _tanh_101;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_101) : "f"(a2_12.x));
      float _tanh_102;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_102) : "f"(a2_12.y));
      float2 o2_12 =
          fma_f32x2_rn_noftz(a2_12, make_float2(_tanh_101, _tanh_102), a2_12);
      yv[0] = o2_12.x;
      yv[1] = o2_12.y;
      float2 _f32x2_mul_a_103 = make_float2(tap[2], tap[3]);
      float2 _f32x2_mul_b_104 = make_float2(wf[2], wf[3]);
      float2 a2_13;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_13)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_103),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_104));
      a2_13 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                 make_float2(wf[10], wf[11]), a2_13);
      a2_13 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                 make_float2(wf[18], wf[19]), a2_13);
      a2_13 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                 make_float2(wf[26], wf[27]), a2_13);
      float _tanh_105;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_105) : "f"(a2_13.x));
      float _tanh_106;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_106) : "f"(a2_13.y));
      float2 o2_13 =
          fma_f32x2_rn_noftz(a2_13, make_float2(_tanh_105, _tanh_106), a2_13);
      yv[2] = o2_13.x;
      yv[3] = o2_13.y;
      float2 _f32x2_mul_a_107 = make_float2(tap[4], tap[5]);
      float2 _f32x2_mul_b_108 = make_float2(wf[4], wf[5]);
      float2 a2_14;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_14)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_107),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_108));
      a2_14 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                 make_float2(wf[12], wf[13]), a2_14);
      a2_14 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                 make_float2(wf[20], wf[21]), a2_14);
      a2_14 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                 make_float2(wf[28], wf[29]), a2_14);
      float _tanh_109;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_109) : "f"(a2_14.x));
      float _tanh_110;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_110) : "f"(a2_14.y));
      float2 o2_14 =
          fma_f32x2_rn_noftz(a2_14, make_float2(_tanh_109, _tanh_110), a2_14);
      yv[4] = o2_14.x;
      yv[5] = o2_14.y;
      float2 _f32x2_mul_a_111 = make_float2(tap[6], tap[7]);
      float2 _f32x2_mul_b_112 = make_float2(wf[6], wf[7]);
      float2 a2_15;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&a2_15)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_111),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_112));
      a2_15 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                 make_float2(wf[14], wf[15]), a2_15);
      a2_15 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                 make_float2(wf[22], wf[23]), a2_15);
      a2_15 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                 make_float2(wf[30], wf[31]), a2_15);
      float _tanh_113;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_113) : "f"(a2_15.x));
      float _tanh_114;
      asm volatile("tanh.approx.f32 %0, %1;" : "=f"(_tanh_114) : "f"(a2_15.y));
      float2 o2_15 =
          fma_f32x2_rn_noftz(a2_15, make_float2(_tanh_113, _tanh_114), a2_15);
      yv[6] = o2_15.x;
      yv[7] = o2_15.y;
#pragma unroll
      for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(
            make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
        yb_0[_lp + 12] = *(uint32_t*)&_bf2;
      }
      alignas(8) float yr_2[8];
      yr_2[0] = __uint_as_float(yb_0[12] << 16);
      yr_2[1] = __uint_as_float(yb_0[12] & 4294901760u);
      yr_2[2] = __uint_as_float(yb_0[13] << 16);
      yr_2[3] = __uint_as_float(yb_0[13] & 4294901760u);
      yr_2[4] = __uint_as_float(yb_0[14] << 16);
      yr_2[5] = __uint_as_float(yb_0[14] & 4294901760u);
      yr_2[6] = __uint_as_float(yb_0[15] << 16);
      yr_2[7] = __uint_as_float(yb_0[15] & 4294901760u);
      float2 _f32x2_mul_a_115 = make_float2(yr_2[0], yr_2[1]);
      float2 _f32x2_mul_b_116 = make_float2(yr_2[0], yr_2[1]);
      float2 s2_2;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(*(unsigned long long*)&s2_2)
          : "l"(*(const unsigned long long*)&_f32x2_mul_a_115),
            "l"(*(const unsigned long long*)&_f32x2_mul_b_116));
      s2_2 = fma_f32x2_rn_noftz(make_float2(yr_2[2], yr_2[3]),
                                make_float2(yr_2[2], yr_2[3]), s2_2);
      s2_2 = fma_f32x2_rn_noftz(make_float2(yr_2[4], yr_2[5]),
                                make_float2(yr_2[4], yr_2[5]), s2_2);
      s2_2 = fma_f32x2_rn_noftz(make_float2(yr_2[6], yr_2[7]),
                                make_float2(yr_2[6], yr_2[7]), s2_2);
      float _add_117;
      asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_117) : "f"(s2_2.x), "f"(s2_2.y));
      ssv_0[3] = _add_117;
      if (col < 30) {
        reinterpret_cast<int4*>(v +
                                ((long long)t0 * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0)[0];
        reinterpret_cast<int4*>(
            v + ((long long)(t0 + 1) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0 + (4))[0];
        reinterpret_cast<int4*>(
            v + ((long long)(t0 + 2) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0 + (8))[0];
        reinterpret_cast<int4*>(
            v + ((long long)(t0 + 3) * 7680ll + (long long)c0))[0] =
            reinterpret_cast<int4*>(yb_0 + (12))[0];
      } else {
        alignas(8) float rsv[4];
        alignas(8) float vals[4];
        vals[0] = ssv_0[0];
        vals[1] = ssv_0[1];
        vals[2] = ssv_0[2];
        vals[3] = ssv_0[3];
        int hi_12 = lane_1 & 8;
        float send_0 = ((hi_12 != 0) ? vals[0] : vals[2]);
        float keep_0 = ((hi_12 != 0) ? vals[2] : vals[0]);
        float _shfl_xor_sync_119 = __shfl_xor_sync(0xFFFFFFFF, send_0, 8);
        float _add_118;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_118)
            : "f"(keep_0), "f"(_shfl_xor_sync_119));
        vals[0] = _add_118;
        float send_1 = ((hi_12 != 0) ? vals[1] : vals[3]);
        float keep_1 = ((hi_12 != 0) ? vals[3] : vals[1]);
        float _shfl_xor_sync_121 = __shfl_xor_sync(0xFFFFFFFF, send_1, 8);
        float _add_120;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_120)
            : "f"(keep_1), "f"(_shfl_xor_sync_121));
        vals[1] = _add_120;
        int hi_13 = lane_1 & 4;
        float send_2 = ((hi_13 != 0) ? vals[0] : vals[1]);
        float keep_2 = ((hi_13 != 0) ? vals[1] : vals[0]);
        float _shfl_xor_sync_123 = __shfl_xor_sync(0xFFFFFFFF, send_2, 4);
        float _add_122;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_122)
            : "f"(keep_2), "f"(_shfl_xor_sync_123));
        vals[0] = _add_122;
        float _shfl_xor_sync_125 = __shfl_xor_sync(0xFFFFFFFF, vals[0], 2);
        float _add_124;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_124)
            : "f"(vals[0]), "f"(_shfl_xor_sync_125));
        vals[0] = _add_124;
        float _shfl_xor_sync_127 = __shfl_xor_sync(0xFFFFFFFF, vals[0], 1);
        float _add_126;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_126)
            : "f"(vals[0]), "f"(_shfl_xor_sync_127));
        vals[0] = _add_126;
        float _add_128;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(_add_128)
            : "f"(vals[0]), "f"(1e-06f));
        float rs;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs) : "f"(_add_128));
        float _shfl_sync_129 = __shfl_sync(0xFFFFFFFF, rs, lane_1 & 16);
        rsv[0] = _shfl_sync_129;
        float _shfl_sync_130 = __shfl_sync(0xFFFFFFFF, rs, (lane_1 & 16) + 4);
        rsv[1] = _shfl_sync_130;
        float _shfl_sync_131 = __shfl_sync(0xFFFFFFFF, rs, (lane_1 & 16) + 8);
        rsv[2] = _shfl_sync_131;
        float _shfl_sync_132 = __shfl_sync(0xFFFFFFFF, rs, (lane_1 & 16) + 12);
        rsv[3] = _shfl_sync_132;
        alignas(8) unsigned int ob[16];
        alignas(8) float on_0[8];
        float2 _f32x2_mul_a_133 =
            make_float2(__uint_as_float(yb_0[0] << 16),
                        __uint_as_float(yb_0[0] & 4294901760u));
        float2 _f32x2_mul_b_134 = make_float2(rsv[0], rsv[0]);
        float2 n2_0;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_0)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_133),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_134));
        on_0[0] = n2_0.x;
        on_0[1] = n2_0.y;
        float2 _f32x2_mul_a_135 =
            make_float2(__uint_as_float(yb_0[1] << 16),
                        __uint_as_float(yb_0[1] & 4294901760u));
        float2 _f32x2_mul_b_136 = make_float2(rsv[0], rsv[0]);
        float2 n2_1;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_1)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_135),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_136));
        on_0[2] = n2_1.x;
        on_0[3] = n2_1.y;
        float2 _f32x2_mul_a_137 =
            make_float2(__uint_as_float(yb_0[2] << 16),
                        __uint_as_float(yb_0[2] & 4294901760u));
        float2 _f32x2_mul_b_138 = make_float2(rsv[0], rsv[0]);
        float2 n2_2;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_2)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_137),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_138));
        on_0[4] = n2_2.x;
        on_0[5] = n2_2.y;
        float2 _f32x2_mul_a_139 =
            make_float2(__uint_as_float(yb_0[3] << 16),
                        __uint_as_float(yb_0[3] & 4294901760u));
        float2 _f32x2_mul_b_140 = make_float2(rsv[0], rsv[0]);
        float2 n2_3;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_3)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_139),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_140));
        on_0[6] = n2_3.x;
        on_0[7] = n2_3.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_0[_lp * 2 + 0], on_0[_lp * 2 + 1 + 0]));
          ob[_lp] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_1[8];
        float2 _f32x2_mul_a_141 =
            make_float2(__uint_as_float(yb_0[4] << 16),
                        __uint_as_float(yb_0[4] & 4294901760u));
        float2 _f32x2_mul_b_142 = make_float2(rsv[1], rsv[1]);
        float2 n2_4;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_4)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_141),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_142));
        on_1[0] = n2_4.x;
        on_1[1] = n2_4.y;
        float2 _f32x2_mul_a_143 =
            make_float2(__uint_as_float(yb_0[5] << 16),
                        __uint_as_float(yb_0[5] & 4294901760u));
        float2 _f32x2_mul_b_144 = make_float2(rsv[1], rsv[1]);
        float2 n2_5;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_5)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_143),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_144));
        on_1[2] = n2_5.x;
        on_1[3] = n2_5.y;
        float2 _f32x2_mul_a_145 =
            make_float2(__uint_as_float(yb_0[6] << 16),
                        __uint_as_float(yb_0[6] & 4294901760u));
        float2 _f32x2_mul_b_146 = make_float2(rsv[1], rsv[1]);
        float2 n2_6;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_6)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_145),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_146));
        on_1[4] = n2_6.x;
        on_1[5] = n2_6.y;
        float2 _f32x2_mul_a_147 =
            make_float2(__uint_as_float(yb_0[7] << 16),
                        __uint_as_float(yb_0[7] & 4294901760u));
        float2 _f32x2_mul_b_148 = make_float2(rsv[1], rsv[1]);
        float2 n2_7;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_7)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_147),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_148));
        on_1[6] = n2_7.x;
        on_1[7] = n2_7.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_1[_lp * 2 + 0], on_1[_lp * 2 + 1 + 0]));
          ob[_lp + 4] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_2[8];
        float2 _f32x2_mul_a_149 =
            make_float2(__uint_as_float(yb_0[8] << 16),
                        __uint_as_float(yb_0[8] & 4294901760u));
        float2 _f32x2_mul_b_150 = make_float2(rsv[2], rsv[2]);
        float2 n2_8;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_8)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_149),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_150));
        on_2[0] = n2_8.x;
        on_2[1] = n2_8.y;
        float2 _f32x2_mul_a_151 =
            make_float2(__uint_as_float(yb_0[9] << 16),
                        __uint_as_float(yb_0[9] & 4294901760u));
        float2 _f32x2_mul_b_152 = make_float2(rsv[2], rsv[2]);
        float2 n2_9;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_9)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_151),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_152));
        on_2[2] = n2_9.x;
        on_2[3] = n2_9.y;
        float2 _f32x2_mul_a_153 =
            make_float2(__uint_as_float(yb_0[10] << 16),
                        __uint_as_float(yb_0[10] & 4294901760u));
        float2 _f32x2_mul_b_154 = make_float2(rsv[2], rsv[2]);
        float2 n2_10;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_10)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_153),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_154));
        on_2[4] = n2_10.x;
        on_2[5] = n2_10.y;
        float2 _f32x2_mul_a_155 =
            make_float2(__uint_as_float(yb_0[11] << 16),
                        __uint_as_float(yb_0[11] & 4294901760u));
        float2 _f32x2_mul_b_156 = make_float2(rsv[2], rsv[2]);
        float2 n2_11;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_11)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_155),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_156));
        on_2[6] = n2_11.x;
        on_2[7] = n2_11.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_2[_lp * 2 + 0], on_2[_lp * 2 + 1 + 0]));
          ob[_lp + 8] = *(uint32_t*)&_bf2;
        }
        alignas(8) float on_3[8];
        float2 _f32x2_mul_a_157 =
            make_float2(__uint_as_float(yb_0[12] << 16),
                        __uint_as_float(yb_0[12] & 4294901760u));
        float2 _f32x2_mul_b_158 = make_float2(rsv[3], rsv[3]);
        float2 n2_12;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_12)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_157),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_158));
        on_3[0] = n2_12.x;
        on_3[1] = n2_12.y;
        float2 _f32x2_mul_a_159 =
            make_float2(__uint_as_float(yb_0[13] << 16),
                        __uint_as_float(yb_0[13] & 4294901760u));
        float2 _f32x2_mul_b_160 = make_float2(rsv[3], rsv[3]);
        float2 n2_13;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_13)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_159),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_160));
        on_3[2] = n2_13.x;
        on_3[3] = n2_13.y;
        float2 _f32x2_mul_a_161 =
            make_float2(__uint_as_float(yb_0[14] << 16),
                        __uint_as_float(yb_0[14] & 4294901760u));
        float2 _f32x2_mul_b_162 = make_float2(rsv[3], rsv[3]);
        float2 n2_14;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_14)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_161),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_162));
        on_3[4] = n2_14.x;
        on_3[5] = n2_14.y;
        float2 _f32x2_mul_a_163 =
            make_float2(__uint_as_float(yb_0[15] << 16),
                        __uint_as_float(yb_0[15] & 4294901760u));
        float2 _f32x2_mul_b_164 = make_float2(rsv[3], rsv[3]);
        float2 n2_15;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&n2_15)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_163),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_164));
        on_3[6] = n2_15.x;
        on_3[7] = n2_15.y;
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(on_3[_lp * 2 + 0], on_3[_lp * 2 + 1 + 0]));
          ob[_lp + 12] = *(uint32_t*)&_bf2;
        }
        if (col < 90) {
          reinterpret_cast<int4*>(
              k + ((long long)t0 * 15360ll + (long long)(c0 - 7680)))[0] =
              reinterpret_cast<int4*>(ob)[0];
          reinterpret_cast<int4*>(
              k + ((long long)(t0 + 1) * 15360ll + (long long)(c0 - 7680)))[0] =
              reinterpret_cast<int4*>(ob + (4))[0];
          reinterpret_cast<int4*>(
              k + ((long long)(t0 + 2) * 15360ll + (long long)(c0 - 7680)))[0] =
              reinterpret_cast<int4*>(ob + (8))[0];
          reinterpret_cast<int4*>(
              k + ((long long)(t0 + 3) * 15360ll + (long long)(c0 - 7680)))[0] =
              reinterpret_cast<int4*>(ob + (12))[0];
        } else {
          reinterpret_cast<int4*>(
              q + ((long long)t0 * 5120ll + (long long)(c0 - 23040)))[0] =
              reinterpret_cast<int4*>(ob)[0];
          reinterpret_cast<int4*>(
              q + ((long long)(t0 + 1) * 5120ll + (long long)(c0 - 23040)))[0] =
              reinterpret_cast<int4*>(ob + (4))[0];
          reinterpret_cast<int4*>(
              q + ((long long)(t0 + 2) * 5120ll + (long long)(c0 - 23040)))[0] =
              reinterpret_cast<int4*>(ob + (8))[0];
          reinterpret_cast<int4*>(
              q + ((long long)(t0 + 3) * 5120ll + (long long)(c0 - 23040)))[0] =
              reinterpret_cast<int4*>(ob + (12))[0];
        }
      }
    } else {
      int cb = b0;
      int cs0 = s0;
      int ce = e0;
      int t_0 = t0;
      if (t_0 < T) {
        if (t_0 == ce) {
          int lo_12 = 0;
          int hi_14 = B - 1;
#pragma unroll 1
          for (int it_1 = 0; it_1 < steps; it_1++) {
            int mid_1 = lo_12 + hi_14 + 1 >> 1;
            if (qsl[mid_1] <= t_0) {
              lo_12 = mid_1;
            } else {
              hi_14 = mid_1 - 1;
            }
          }
          cb = lo_12;
          cs0 = t_0;
          ce = qsl[cb + 1];
        }
        alignas(8) unsigned int tw_0[16];
        int pj_0 = ((t_0 - 3) > (0) ? (t_0 - 3) : (0));
        {
          uint4 _uv4_165 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_0 * 30880ll + (long long)c0)) +
              0);
          tw_0[0 + 0] = _uv4_165.x;
          tw_0[0 + 1] = _uv4_165.y;
          tw_0[0 + 2] = _uv4_165.z;
          tw_0[0 + 3] = _uv4_165.w;
        }
        int pj_1 = ((t_0 - 3 + 1) > (0) ? (t_0 - 3 + 1) : (0));
        {
          uint4 _uv4_166 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_1 * 30880ll + (long long)c0)) +
              0);
          tw_0[4 + 0] = _uv4_166.x;
          tw_0[4 + 1] = _uv4_166.y;
          tw_0[4 + 2] = _uv4_166.z;
          tw_0[4 + 3] = _uv4_166.w;
        }
        int pj_2 = ((t_0 - 3 + 2) > (0) ? (t_0 - 3 + 2) : (0));
        {
          uint4 _uv4_167 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_2 * 30880ll + (long long)c0)) +
              0);
          tw_0[8 + 0] = _uv4_167.x;
          tw_0[8 + 1] = _uv4_167.y;
          tw_0[8 + 2] = _uv4_167.z;
          tw_0[8 + 3] = _uv4_167.w;
        }
        int pj_3 = ((t_0 - 3 + 3) > (0) ? (t_0 - 3 + 3) : (0));
        {
          uint4 _uv4_168 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_3 * 30880ll + (long long)c0)) +
              0);
          tw_0[12 + 0] = _uv4_168.x;
          tw_0[12 + 1] = _uv4_168.y;
          tw_0[12 + 2] = _uv4_168.z;
          tw_0[12 + 3] = _uv4_168.w;
        }
        int dw_0 = t_0 - cs0;
        if (dw_0 < 3) {
          int slotw_0 = ci[cb];
          if ((int)his[cb] != 0 && slotw_0 >= 0) {
            alignas(8) unsigned int sw2_0[12];
            const uint16_t* s16_1 = reinterpret_cast<const uint16_t*>(cs);
            long long base_1 = (long long)slotw_0 * cs_stride_m3 +
                               (long long)c0 * cs_stride_m2;
            unsigned int lo_13 = (unsigned int)s16_1[base_1];
            unsigned int hi_15 = (unsigned int)s16_1[base_1 + cs_stride_m1];
            sw2_0[0] = lo_13 | hi_15 << 16;
            unsigned int lo_14 =
                (unsigned int)s16_1[base_1 + cs_stride_m1 * 2ll];
            unsigned int hi_16 = (unsigned int)s16_1[base_1 + cs_stride_m2];
            sw2_0[1] = lo_14 | hi_16 << 16;
            unsigned int lo_15 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_17 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw2_0[2] = lo_15 | hi_17 << 16;
            unsigned int lo_16 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 2ll];
            unsigned int hi_18 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw2_0[3] = lo_16 | hi_18 << 16;
            unsigned int lo_17 = (unsigned int)
                s16_1[base_1 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_19 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 3ll];
            sw2_0[4] = lo_17 | hi_19 << 16;
            unsigned int lo_18 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_20 = (unsigned int)
                s16_1[base_1 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw2_0[5] = lo_18 | hi_20 << 16;
            unsigned int lo_19 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 4ll];
            unsigned int hi_21 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw2_0[6] = lo_19 | hi_21 << 16;
            unsigned int lo_20 = (unsigned int)
                s16_1[base_1 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_22 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 5ll];
            sw2_0[7] = lo_20 | hi_22 << 16;
            unsigned int lo_21 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_23 = (unsigned int)
                s16_1[base_1 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw2_0[8] = lo_21 | hi_23 << 16;
            unsigned int lo_22 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 6ll];
            unsigned int hi_24 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw2_0[9] = lo_22 | hi_24 << 16;
            unsigned int lo_23 = (unsigned int)
                s16_1[base_1 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_25 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 7ll];
            sw2_0[10] = lo_23 | hi_25 << 16;
            unsigned int lo_24 =
                (unsigned int)s16_1[base_1 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_26 = (unsigned int)
                s16_1[base_1 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw2_0[11] = lo_24 | hi_26 << 16;
            if (dw_0 == 0) {
              uint32_t _prmt_169;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_169)
                  : "r"(sw2_0[0]), "r"(sw2_0[1]));
              tw_0[0] = _prmt_169;
              uint32_t _prmt_170;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_170)
                  : "r"(sw2_0[3]), "r"(sw2_0[4]));
              tw_0[1] = _prmt_170;
              uint32_t _prmt_171;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_171)
                  : "r"(sw2_0[6]), "r"(sw2_0[7]));
              tw_0[2] = _prmt_171;
              uint32_t _prmt_172;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_172)
                  : "r"(sw2_0[9]), "r"(sw2_0[10]));
              tw_0[3] = _prmt_172;
              uint32_t _prmt_173;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_173)
                  : "r"(sw2_0[0]), "r"(sw2_0[2]));
              tw_0[4] = _prmt_173;
              uint32_t _prmt_174;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_174)
                  : "r"(sw2_0[3]), "r"(sw2_0[5]));
              tw_0[5] = _prmt_174;
              uint32_t _prmt_175;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_175)
                  : "r"(sw2_0[6]), "r"(sw2_0[8]));
              tw_0[6] = _prmt_175;
              uint32_t _prmt_176;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_176)
                  : "r"(sw2_0[9]), "r"(sw2_0[11]));
              tw_0[7] = _prmt_176;
              uint32_t _prmt_177;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_177)
                  : "r"(sw2_0[1]), "r"(sw2_0[2]));
              tw_0[8] = _prmt_177;
              uint32_t _prmt_178;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_178)
                  : "r"(sw2_0[4]), "r"(sw2_0[5]));
              tw_0[9] = _prmt_178;
              uint32_t _prmt_179;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_179)
                  : "r"(sw2_0[7]), "r"(sw2_0[8]));
              tw_0[10] = _prmt_179;
              uint32_t _prmt_180;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_180)
                  : "r"(sw2_0[10]), "r"(sw2_0[11]));
              tw_0[11] = _prmt_180;
            } else if (dw_0 == 1) {
              uint32_t _prmt_181;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_181)
                  : "r"(sw2_0[0]), "r"(sw2_0[2]));
              tw_0[0] = _prmt_181;
              uint32_t _prmt_182;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_182)
                  : "r"(sw2_0[3]), "r"(sw2_0[5]));
              tw_0[1] = _prmt_182;
              uint32_t _prmt_183;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_183)
                  : "r"(sw2_0[6]), "r"(sw2_0[8]));
              tw_0[2] = _prmt_183;
              uint32_t _prmt_184;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_184)
                  : "r"(sw2_0[9]), "r"(sw2_0[11]));
              tw_0[3] = _prmt_184;
              uint32_t _prmt_185;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_185)
                  : "r"(sw2_0[1]), "r"(sw2_0[2]));
              tw_0[4] = _prmt_185;
              uint32_t _prmt_186;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_186)
                  : "r"(sw2_0[4]), "r"(sw2_0[5]));
              tw_0[5] = _prmt_186;
              uint32_t _prmt_187;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_187)
                  : "r"(sw2_0[7]), "r"(sw2_0[8]));
              tw_0[6] = _prmt_187;
              uint32_t _prmt_188;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_188)
                  : "r"(sw2_0[10]), "r"(sw2_0[11]));
              tw_0[7] = _prmt_188;
            } else {
              uint32_t _prmt_189;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_189)
                  : "r"(sw2_0[1]), "r"(sw2_0[2]));
              tw_0[0] = _prmt_189;
              uint32_t _prmt_190;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_190)
                  : "r"(sw2_0[4]), "r"(sw2_0[5]));
              tw_0[1] = _prmt_190;
              uint32_t _prmt_191;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_191)
                  : "r"(sw2_0[7]), "r"(sw2_0[8]));
              tw_0[2] = _prmt_191;
              uint32_t _prmt_192;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_192)
                  : "r"(sw2_0[10]), "r"(sw2_0[11]));
              tw_0[3] = _prmt_192;
            }
          } else if (dw_0 == 0) {
            tw_0[0] = 0;
            tw_0[1] = 0;
            tw_0[2] = 0;
            tw_0[3] = 0;
            tw_0[4] = 0;
            tw_0[5] = 0;
            tw_0[6] = 0;
            tw_0[7] = 0;
            tw_0[8] = 0;
            tw_0[9] = 0;
            tw_0[10] = 0;
            tw_0[11] = 0;
          } else {
            if (dw_0 == 1) {
              tw_0[0] = 0;
              tw_0[1] = 0;
              tw_0[2] = 0;
              tw_0[3] = 0;
              tw_0[4] = 0;
              tw_0[5] = 0;
              tw_0[6] = 0;
              tw_0[7] = 0;
            } else {
              tw_0[0] = 0;
              tw_0[1] = 0;
              tw_0[2] = 0;
              tw_0[3] = 0;
            }
          }
        }
        alignas(8) unsigned int wr2_0[16];
        {
          uint4 _uv4_193 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4)) +
              0);
          wr2_0[0 + 0] = _uv4_193.x;
          wr2_0[0 + 1] = _uv4_193.y;
          wr2_0[0 + 2] = _uv4_193.z;
          wr2_0[0 + 3] = _uv4_193.w;
        }
        {
          uint4 _uv4_194 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 8)) +
              0);
          wr2_0[4 + 0] = _uv4_194.x;
          wr2_0[4 + 1] = _uv4_194.y;
          wr2_0[4 + 2] = _uv4_194.z;
          wr2_0[4 + 3] = _uv4_194.w;
        }
        {
          uint4 _uv4_195 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 16)) +
              0);
          wr2_0[8 + 0] = _uv4_195.x;
          wr2_0[8 + 1] = _uv4_195.y;
          wr2_0[8 + 2] = _uv4_195.z;
          wr2_0[8 + 3] = _uv4_195.w;
        }
        {
          uint4 _uv4_196 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 24)) +
              0);
          wr2_0[12 + 0] = _uv4_196.x;
          wr2_0[12 + 1] = _uv4_196.y;
          wr2_0[12 + 2] = _uv4_196.z;
          wr2_0[12 + 3] = _uv4_196.w;
        }
        alignas(8) float wf2_0[32];
        float wraw2_0 = __uint_as_float(wr2_0[0] << 16);
        wf2_0[0] = mul_f32_rn_noftz(wraw2_0, 0.5f);
        float wraw2_1 = __uint_as_float(wr2_0[2] << 16);
        wf2_0[1] = mul_f32_rn_noftz(wraw2_1, 0.5f);
        float wraw2_2 = __uint_as_float(wr2_0[4] << 16);
        wf2_0[2] = mul_f32_rn_noftz(wraw2_2, 0.5f);
        float wraw2_3 = __uint_as_float(wr2_0[6] << 16);
        wf2_0[3] = mul_f32_rn_noftz(wraw2_3, 0.5f);
        float wraw2_4 = __uint_as_float(wr2_0[8] << 16);
        wf2_0[4] = mul_f32_rn_noftz(wraw2_4, 0.5f);
        float wraw2_5 = __uint_as_float(wr2_0[10] << 16);
        wf2_0[5] = mul_f32_rn_noftz(wraw2_5, 0.5f);
        float wraw2_6 = __uint_as_float(wr2_0[12] << 16);
        wf2_0[6] = mul_f32_rn_noftz(wraw2_6, 0.5f);
        float wraw2_7 = __uint_as_float(wr2_0[14] << 16);
        wf2_0[7] = mul_f32_rn_noftz(wraw2_7, 0.5f);
        float wraw2_8 = __uint_as_float(wr2_0[0] & 4294901760u);
        wf2_0[8] = mul_f32_rn_noftz(wraw2_8, 0.5f);
        float wraw2_9 = __uint_as_float(wr2_0[2] & 4294901760u);
        wf2_0[9] = mul_f32_rn_noftz(wraw2_9, 0.5f);
        float wraw2_10 = __uint_as_float(wr2_0[4] & 4294901760u);
        wf2_0[10] = mul_f32_rn_noftz(wraw2_10, 0.5f);
        float wraw2_11 = __uint_as_float(wr2_0[6] & 4294901760u);
        wf2_0[11] = mul_f32_rn_noftz(wraw2_11, 0.5f);
        float wraw2_12 = __uint_as_float(wr2_0[8] & 4294901760u);
        wf2_0[12] = mul_f32_rn_noftz(wraw2_12, 0.5f);
        float wraw2_13 = __uint_as_float(wr2_0[10] & 4294901760u);
        wf2_0[13] = mul_f32_rn_noftz(wraw2_13, 0.5f);
        float wraw2_14 = __uint_as_float(wr2_0[12] & 4294901760u);
        wf2_0[14] = mul_f32_rn_noftz(wraw2_14, 0.5f);
        float wraw2_15 = __uint_as_float(wr2_0[14] & 4294901760u);
        wf2_0[15] = mul_f32_rn_noftz(wraw2_15, 0.5f);
        float wraw2_16 = __uint_as_float(wr2_0[1] << 16);
        wf2_0[16] = mul_f32_rn_noftz(wraw2_16, 0.5f);
        float wraw2_17 = __uint_as_float(wr2_0[3] << 16);
        wf2_0[17] = mul_f32_rn_noftz(wraw2_17, 0.5f);
        float wraw2_18 = __uint_as_float(wr2_0[5] << 16);
        wf2_0[18] = mul_f32_rn_noftz(wraw2_18, 0.5f);
        float wraw2_19 = __uint_as_float(wr2_0[7] << 16);
        wf2_0[19] = mul_f32_rn_noftz(wraw2_19, 0.5f);
        float wraw2_20 = __uint_as_float(wr2_0[9] << 16);
        wf2_0[20] = mul_f32_rn_noftz(wraw2_20, 0.5f);
        float wraw2_21 = __uint_as_float(wr2_0[11] << 16);
        wf2_0[21] = mul_f32_rn_noftz(wraw2_21, 0.5f);
        float wraw2_22 = __uint_as_float(wr2_0[13] << 16);
        wf2_0[22] = mul_f32_rn_noftz(wraw2_22, 0.5f);
        float wraw2_23 = __uint_as_float(wr2_0[15] << 16);
        wf2_0[23] = mul_f32_rn_noftz(wraw2_23, 0.5f);
        float wraw2_24 = __uint_as_float(wr2_0[1] & 4294901760u);
        wf2_0[24] = mul_f32_rn_noftz(wraw2_24, 0.5f);
        float wraw2_25 = __uint_as_float(wr2_0[3] & 4294901760u);
        wf2_0[25] = mul_f32_rn_noftz(wraw2_25, 0.5f);
        float wraw2_26 = __uint_as_float(wr2_0[5] & 4294901760u);
        wf2_0[26] = mul_f32_rn_noftz(wraw2_26, 0.5f);
        float wraw2_27 = __uint_as_float(wr2_0[7] & 4294901760u);
        wf2_0[27] = mul_f32_rn_noftz(wraw2_27, 0.5f);
        float wraw2_28 = __uint_as_float(wr2_0[9] & 4294901760u);
        wf2_0[28] = mul_f32_rn_noftz(wraw2_28, 0.5f);
        float wraw2_29 = __uint_as_float(wr2_0[11] & 4294901760u);
        wf2_0[29] = mul_f32_rn_noftz(wraw2_29, 0.5f);
        float wraw2_30 = __uint_as_float(wr2_0[13] & 4294901760u);
        wf2_0[30] = mul_f32_rn_noftz(wraw2_30, 0.5f);
        float wraw2_31 = __uint_as_float(wr2_0[15] & 4294901760u);
        wf2_0[31] = mul_f32_rn_noftz(wraw2_31, 0.5f);
        float val_127 = __uint_as_float(tw_0[0] << 16);
        tap[0] = val_127;
        float val_127_1 = __uint_as_float(tw_0[0] & 4294901760u);
        tap[1] = val_127_1;
        float val_128 = __uint_as_float(tw_0[1] << 16);
        tap[2] = val_128;
        float val_129 = __uint_as_float(tw_0[1] & 4294901760u);
        tap[3] = val_129;
        float val_130 = __uint_as_float(tw_0[2] << 16);
        tap[4] = val_130;
        float val_131 = __uint_as_float(tw_0[2] & 4294901760u);
        tap[5] = val_131;
        float val_132 = __uint_as_float(tw_0[3] << 16);
        tap[6] = val_132;
        float val_133 = __uint_as_float(tw_0[3] & 4294901760u);
        tap[7] = val_133;
        float val_134 = __uint_as_float(tw_0[4] << 16);
        tap[8] = val_134;
        float val_135 = __uint_as_float(tw_0[4] & 4294901760u);
        tap[9] = val_135;
        float val_136 = __uint_as_float(tw_0[5] << 16);
        tap[10] = val_136;
        float val_137 = __uint_as_float(tw_0[5] & 4294901760u);
        tap[11] = val_137;
        float val_138 = __uint_as_float(tw_0[6] << 16);
        tap[12] = val_138;
        float val_139 = __uint_as_float(tw_0[6] & 4294901760u);
        tap[13] = val_139;
        float val_140 = __uint_as_float(tw_0[7] << 16);
        tap[14] = val_140;
        float val_141 = __uint_as_float(tw_0[7] & 4294901760u);
        tap[15] = val_141;
        float val_142 = __uint_as_float(tw_0[8] << 16);
        tap[16] = val_142;
        float val_143 = __uint_as_float(tw_0[8] & 4294901760u);
        tap[17] = val_143;
        float val_144 = __uint_as_float(tw_0[9] << 16);
        tap[18] = val_144;
        float val_145 = __uint_as_float(tw_0[9] & 4294901760u);
        tap[19] = val_145;
        float val_146 = __uint_as_float(tw_0[10] << 16);
        tap[20] = val_146;
        float val_147 = __uint_as_float(tw_0[10] & 4294901760u);
        tap[21] = val_147;
        float val_148 = __uint_as_float(tw_0[11] << 16);
        tap[22] = val_148;
        float val_149 = __uint_as_float(tw_0[11] & 4294901760u);
        tap[23] = val_149;
        float val_150 = __uint_as_float(tw_0[12] << 16);
        tap[24] = val_150;
        float val_151 = __uint_as_float(tw_0[12] & 4294901760u);
        tap[25] = val_151;
        float val_152 = __uint_as_float(tw_0[13] << 16);
        tap[26] = val_152;
        float val_153 = __uint_as_float(tw_0[13] & 4294901760u);
        tap[27] = val_153;
        float val_154 = __uint_as_float(tw_0[14] << 16);
        tap[28] = val_154;
        float val_155 = __uint_as_float(tw_0[14] & 4294901760u);
        tap[29] = val_155;
        float val_156 = __uint_as_float(tw_0[15] << 16);
        tap[30] = val_156;
        float val_157 = __uint_as_float(tw_0[15] & 4294901760u);
        tap[31] = val_157;
        float2 _f32x2_mul_a_197 = make_float2(tap[0], tap[1]);
        float2 _f32x2_mul_b_198 = make_float2(wf2_0[0], wf2_0[1]);
        float2 a2_16;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_16)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_197),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_198));
        a2_16 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                   make_float2(wf2_0[8], wf2_0[9]), a2_16);
        a2_16 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                   make_float2(wf2_0[16], wf2_0[17]), a2_16);
        a2_16 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                   make_float2(wf2_0[24], wf2_0[25]), a2_16);
        float _tanh_199;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_199)
                     : "f"(a2_16.x));
        float _tanh_200;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_200)
                     : "f"(a2_16.y));
        float2 o2_16 =
            fma_f32x2_rn_noftz(a2_16, make_float2(_tanh_199, _tanh_200), a2_16);
        yv[0] = o2_16.x;
        yv[1] = o2_16.y;
        float2 _f32x2_mul_a_201 = make_float2(tap[2], tap[3]);
        float2 _f32x2_mul_b_202 = make_float2(wf2_0[2], wf2_0[3]);
        float2 a2_17;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_17)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_201),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_202));
        a2_17 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                   make_float2(wf2_0[10], wf2_0[11]), a2_17);
        a2_17 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                   make_float2(wf2_0[18], wf2_0[19]), a2_17);
        a2_17 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                   make_float2(wf2_0[26], wf2_0[27]), a2_17);
        float _tanh_203;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_203)
                     : "f"(a2_17.x));
        float _tanh_204;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_204)
                     : "f"(a2_17.y));
        float2 o2_17 =
            fma_f32x2_rn_noftz(a2_17, make_float2(_tanh_203, _tanh_204), a2_17);
        yv[2] = o2_17.x;
        yv[3] = o2_17.y;
        float2 _f32x2_mul_a_205 = make_float2(tap[4], tap[5]);
        float2 _f32x2_mul_b_206 = make_float2(wf2_0[4], wf2_0[5]);
        float2 a2_18;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_18)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_205),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_206));
        a2_18 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                   make_float2(wf2_0[12], wf2_0[13]), a2_18);
        a2_18 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                   make_float2(wf2_0[20], wf2_0[21]), a2_18);
        a2_18 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                   make_float2(wf2_0[28], wf2_0[29]), a2_18);
        float _tanh_207;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_207)
                     : "f"(a2_18.x));
        float _tanh_208;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_208)
                     : "f"(a2_18.y));
        float2 o2_18 =
            fma_f32x2_rn_noftz(a2_18, make_float2(_tanh_207, _tanh_208), a2_18);
        yv[4] = o2_18.x;
        yv[5] = o2_18.y;
        float2 _f32x2_mul_a_209 = make_float2(tap[6], tap[7]);
        float2 _f32x2_mul_b_210 = make_float2(wf2_0[6], wf2_0[7]);
        float2 a2_19;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_19)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_209),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_210));
        a2_19 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                   make_float2(wf2_0[14], wf2_0[15]), a2_19);
        a2_19 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                   make_float2(wf2_0[22], wf2_0[23]), a2_19);
        a2_19 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                   make_float2(wf2_0[30], wf2_0[31]), a2_19);
        float _tanh_211;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_211)
                     : "f"(a2_19.x));
        float _tanh_212;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_212)
                     : "f"(a2_19.y));
        float2 o2_19 =
            fma_f32x2_rn_noftz(a2_19, make_float2(_tanh_211, _tanh_212), a2_19);
        yv[6] = o2_19.x;
        yv[7] = o2_19.y;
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
          alignas(8) float yr_3[8];
          yr_3[0] = __uint_as_float(yb[0] << 16);
          yr_3[1] = __uint_as_float(yb[0] & 4294901760u);
          yr_3[2] = __uint_as_float(yb[1] << 16);
          yr_3[3] = __uint_as_float(yb[1] & 4294901760u);
          yr_3[4] = __uint_as_float(yb[2] << 16);
          yr_3[5] = __uint_as_float(yb[2] & 4294901760u);
          yr_3[6] = __uint_as_float(yb[3] << 16);
          yr_3[7] = __uint_as_float(yb[3] & 4294901760u);
          alignas(8) float on[8];
          float2 _f32x2_mul_a_213 = make_float2(yr_3[0], yr_3[1]);
          float2 _f32x2_mul_b_214 = make_float2(yr_3[0], yr_3[1]);
          float2 s2_3;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_3)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_213),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_214));
          s2_3 = fma_f32x2_rn_noftz(make_float2(yr_3[2], yr_3[3]),
                                    make_float2(yr_3[2], yr_3[3]), s2_3);
          s2_3 = fma_f32x2_rn_noftz(make_float2(yr_3[4], yr_3[5]),
                                    make_float2(yr_3[4], yr_3[5]), s2_3);
          s2_3 = fma_f32x2_rn_noftz(make_float2(yr_3[6], yr_3[7]),
                                    make_float2(yr_3[6], yr_3[7]), s2_3);
          float ss;
          asm("add.rn.f32 %0, %1, %2;" : "=f"(ss) : "f"(s2_3.x), "f"(s2_3.y));
          float _shfl_xor_sync_216 = __shfl_xor_sync(0xFFFFFFFF, ss, 8);
          float _add_215;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_215)
              : "f"(ss), "f"(_shfl_xor_sync_216));
          ss = _add_215;
          float _shfl_xor_sync_218 = __shfl_xor_sync(0xFFFFFFFF, ss, 4);
          float _add_217;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_217)
              : "f"(ss), "f"(_shfl_xor_sync_218));
          ss = _add_217;
          float _shfl_xor_sync_220 = __shfl_xor_sync(0xFFFFFFFF, ss, 2);
          float _add_219;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_219)
              : "f"(ss), "f"(_shfl_xor_sync_220));
          ss = _add_219;
          float _shfl_xor_sync_222 = __shfl_xor_sync(0xFFFFFFFF, ss, 1);
          float _add_221;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_221)
              : "f"(ss), "f"(_shfl_xor_sync_222));
          ss = _add_221;
          float _add_223;
          asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_223) : "f"(ss), "f"(1e-06f));
          float rs_1;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_1) : "f"(_add_223));
          float2 _f32x2_mul_a_224 = make_float2(yr_3[0], yr_3[1]);
          float2 _f32x2_mul_b_225 = make_float2(rs_1, rs_1);
          float2 n2_16;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_16)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_224),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_225));
          on[0] = n2_16.x;
          on[1] = n2_16.y;
          float2 _f32x2_mul_a_226 = make_float2(yr_3[2], yr_3[3]);
          float2 _f32x2_mul_b_227 = make_float2(rs_1, rs_1);
          float2 n2_17;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_17)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_226),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_227));
          on[2] = n2_17.x;
          on[3] = n2_17.y;
          float2 _f32x2_mul_a_228 = make_float2(yr_3[4], yr_3[5]);
          float2 _f32x2_mul_b_229 = make_float2(rs_1, rs_1);
          float2 n2_18;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_18)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_228),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_229));
          on[4] = n2_18.x;
          on[5] = n2_18.y;
          float2 _f32x2_mul_a_230 = make_float2(yr_3[6], yr_3[7]);
          float2 _f32x2_mul_b_231 = make_float2(rs_1, rs_1);
          float2 n2_19;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_19)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_230),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_231));
          on[6] = n2_19.x;
          on[7] = n2_19.y;
          alignas(8) unsigned int ob_1[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on[_lp * 2 + 0], on[_lp * 2 + 1 + 0]));
            ob_1[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_0 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_1)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_0 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_1)[0];
          }
        }
      }
      int t_1 = t0 + 1;
      if (t_1 < T) {
        if (t_1 == ce) {
          int lo_25 = 0;
          int hi_27 = B - 1;
#pragma unroll 1
          for (int it_2 = 0; it_2 < steps; it_2++) {
            int mid_2 = lo_25 + hi_27 + 1 >> 1;
            if (qsl[mid_2] <= t_1) {
              lo_25 = mid_2;
            } else {
              hi_27 = mid_2 - 1;
            }
          }
          cb = lo_25;
          cs0 = t_1;
          ce = qsl[cb + 1];
        }
        alignas(8) unsigned int tw_1[16];
        int pj_4 = ((t_1 - 3) > (0) ? (t_1 - 3) : (0));
        {
          uint4 _uv4_232 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_4 * 30880ll + (long long)c0)) +
              0);
          tw_1[0 + 0] = _uv4_232.x;
          tw_1[0 + 1] = _uv4_232.y;
          tw_1[0 + 2] = _uv4_232.z;
          tw_1[0 + 3] = _uv4_232.w;
        }
        int pj_5 = ((t_1 - 3 + 1) > (0) ? (t_1 - 3 + 1) : (0));
        {
          uint4 _uv4_233 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_5 * 30880ll + (long long)c0)) +
              0);
          tw_1[4 + 0] = _uv4_233.x;
          tw_1[4 + 1] = _uv4_233.y;
          tw_1[4 + 2] = _uv4_233.z;
          tw_1[4 + 3] = _uv4_233.w;
        }
        int pj_6 = ((t_1 - 3 + 2) > (0) ? (t_1 - 3 + 2) : (0));
        {
          uint4 _uv4_234 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_6 * 30880ll + (long long)c0)) +
              0);
          tw_1[8 + 0] = _uv4_234.x;
          tw_1[8 + 1] = _uv4_234.y;
          tw_1[8 + 2] = _uv4_234.z;
          tw_1[8 + 3] = _uv4_234.w;
        }
        int pj_7 = ((t_1 - 3 + 3) > (0) ? (t_1 - 3 + 3) : (0));
        {
          uint4 _uv4_235 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_7 * 30880ll + (long long)c0)) +
              0);
          tw_1[12 + 0] = _uv4_235.x;
          tw_1[12 + 1] = _uv4_235.y;
          tw_1[12 + 2] = _uv4_235.z;
          tw_1[12 + 3] = _uv4_235.w;
        }
        int dw_1 = t_1 - cs0;
        if (dw_1 < 3) {
          int slotw_1 = ci[cb];
          if ((int)his[cb] != 0 && slotw_1 >= 0) {
            alignas(8) unsigned int sw2_1[12];
            const uint16_t* s16_2 = reinterpret_cast<const uint16_t*>(cs);
            long long base_2 = (long long)slotw_1 * cs_stride_m3 +
                               (long long)c0 * cs_stride_m2;
            unsigned int lo_26 = (unsigned int)s16_2[base_2];
            unsigned int hi_28 = (unsigned int)s16_2[base_2 + cs_stride_m1];
            sw2_1[0] = lo_26 | hi_28 << 16;
            unsigned int lo_27 =
                (unsigned int)s16_2[base_2 + cs_stride_m1 * 2ll];
            unsigned int hi_29 = (unsigned int)s16_2[base_2 + cs_stride_m2];
            sw2_1[1] = lo_27 | hi_29 << 16;
            unsigned int lo_28 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_30 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw2_1[2] = lo_28 | hi_30 << 16;
            unsigned int lo_29 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 2ll];
            unsigned int hi_31 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw2_1[3] = lo_29 | hi_31 << 16;
            unsigned int lo_30 = (unsigned int)
                s16_2[base_2 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_32 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 3ll];
            sw2_1[4] = lo_30 | hi_32 << 16;
            unsigned int lo_31 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_33 = (unsigned int)
                s16_2[base_2 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw2_1[5] = lo_31 | hi_33 << 16;
            unsigned int lo_32 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 4ll];
            unsigned int hi_34 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw2_1[6] = lo_32 | hi_34 << 16;
            unsigned int lo_33 = (unsigned int)
                s16_2[base_2 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_35 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 5ll];
            sw2_1[7] = lo_33 | hi_35 << 16;
            unsigned int lo_34 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_36 = (unsigned int)
                s16_2[base_2 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw2_1[8] = lo_34 | hi_36 << 16;
            unsigned int lo_35 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 6ll];
            unsigned int hi_37 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw2_1[9] = lo_35 | hi_37 << 16;
            unsigned int lo_36 = (unsigned int)
                s16_2[base_2 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_38 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 7ll];
            sw2_1[10] = lo_36 | hi_38 << 16;
            unsigned int lo_37 =
                (unsigned int)s16_2[base_2 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_39 = (unsigned int)
                s16_2[base_2 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw2_1[11] = lo_37 | hi_39 << 16;
            if (dw_1 == 0) {
              uint32_t _prmt_236;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_236)
                  : "r"(sw2_1[0]), "r"(sw2_1[1]));
              tw_1[0] = _prmt_236;
              uint32_t _prmt_237;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_237)
                  : "r"(sw2_1[3]), "r"(sw2_1[4]));
              tw_1[1] = _prmt_237;
              uint32_t _prmt_238;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_238)
                  : "r"(sw2_1[6]), "r"(sw2_1[7]));
              tw_1[2] = _prmt_238;
              uint32_t _prmt_239;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_239)
                  : "r"(sw2_1[9]), "r"(sw2_1[10]));
              tw_1[3] = _prmt_239;
              uint32_t _prmt_240;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_240)
                  : "r"(sw2_1[0]), "r"(sw2_1[2]));
              tw_1[4] = _prmt_240;
              uint32_t _prmt_241;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_241)
                  : "r"(sw2_1[3]), "r"(sw2_1[5]));
              tw_1[5] = _prmt_241;
              uint32_t _prmt_242;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_242)
                  : "r"(sw2_1[6]), "r"(sw2_1[8]));
              tw_1[6] = _prmt_242;
              uint32_t _prmt_243;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_243)
                  : "r"(sw2_1[9]), "r"(sw2_1[11]));
              tw_1[7] = _prmt_243;
              uint32_t _prmt_244;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_244)
                  : "r"(sw2_1[1]), "r"(sw2_1[2]));
              tw_1[8] = _prmt_244;
              uint32_t _prmt_245;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_245)
                  : "r"(sw2_1[4]), "r"(sw2_1[5]));
              tw_1[9] = _prmt_245;
              uint32_t _prmt_246;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_246)
                  : "r"(sw2_1[7]), "r"(sw2_1[8]));
              tw_1[10] = _prmt_246;
              uint32_t _prmt_247;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_247)
                  : "r"(sw2_1[10]), "r"(sw2_1[11]));
              tw_1[11] = _prmt_247;
            } else if (dw_1 == 1) {
              uint32_t _prmt_248;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_248)
                  : "r"(sw2_1[0]), "r"(sw2_1[2]));
              tw_1[0] = _prmt_248;
              uint32_t _prmt_249;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_249)
                  : "r"(sw2_1[3]), "r"(sw2_1[5]));
              tw_1[1] = _prmt_249;
              uint32_t _prmt_250;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_250)
                  : "r"(sw2_1[6]), "r"(sw2_1[8]));
              tw_1[2] = _prmt_250;
              uint32_t _prmt_251;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_251)
                  : "r"(sw2_1[9]), "r"(sw2_1[11]));
              tw_1[3] = _prmt_251;
              uint32_t _prmt_252;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_252)
                  : "r"(sw2_1[1]), "r"(sw2_1[2]));
              tw_1[4] = _prmt_252;
              uint32_t _prmt_253;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_253)
                  : "r"(sw2_1[4]), "r"(sw2_1[5]));
              tw_1[5] = _prmt_253;
              uint32_t _prmt_254;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_254)
                  : "r"(sw2_1[7]), "r"(sw2_1[8]));
              tw_1[6] = _prmt_254;
              uint32_t _prmt_255;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_255)
                  : "r"(sw2_1[10]), "r"(sw2_1[11]));
              tw_1[7] = _prmt_255;
            } else {
              uint32_t _prmt_256;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_256)
                  : "r"(sw2_1[1]), "r"(sw2_1[2]));
              tw_1[0] = _prmt_256;
              uint32_t _prmt_257;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_257)
                  : "r"(sw2_1[4]), "r"(sw2_1[5]));
              tw_1[1] = _prmt_257;
              uint32_t _prmt_258;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_258)
                  : "r"(sw2_1[7]), "r"(sw2_1[8]));
              tw_1[2] = _prmt_258;
              uint32_t _prmt_259;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_259)
                  : "r"(sw2_1[10]), "r"(sw2_1[11]));
              tw_1[3] = _prmt_259;
            }
          } else if (dw_1 == 0) {
            tw_1[0] = 0;
            tw_1[1] = 0;
            tw_1[2] = 0;
            tw_1[3] = 0;
            tw_1[4] = 0;
            tw_1[5] = 0;
            tw_1[6] = 0;
            tw_1[7] = 0;
            tw_1[8] = 0;
            tw_1[9] = 0;
            tw_1[10] = 0;
            tw_1[11] = 0;
          } else {
            if (dw_1 == 1) {
              tw_1[0] = 0;
              tw_1[1] = 0;
              tw_1[2] = 0;
              tw_1[3] = 0;
              tw_1[4] = 0;
              tw_1[5] = 0;
              tw_1[6] = 0;
              tw_1[7] = 0;
            } else {
              tw_1[0] = 0;
              tw_1[1] = 0;
              tw_1[2] = 0;
              tw_1[3] = 0;
            }
          }
        }
        alignas(8) unsigned int wr2_1[16];
        {
          uint4 _uv4_260 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4)) +
              0);
          wr2_1[0 + 0] = _uv4_260.x;
          wr2_1[0 + 1] = _uv4_260.y;
          wr2_1[0 + 2] = _uv4_260.z;
          wr2_1[0 + 3] = _uv4_260.w;
        }
        {
          uint4 _uv4_261 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 8)) +
              0);
          wr2_1[4 + 0] = _uv4_261.x;
          wr2_1[4 + 1] = _uv4_261.y;
          wr2_1[4 + 2] = _uv4_261.z;
          wr2_1[4 + 3] = _uv4_261.w;
        }
        {
          uint4 _uv4_262 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 16)) +
              0);
          wr2_1[8 + 0] = _uv4_262.x;
          wr2_1[8 + 1] = _uv4_262.y;
          wr2_1[8 + 2] = _uv4_262.z;
          wr2_1[8 + 3] = _uv4_262.w;
        }
        {
          uint4 _uv4_263 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 24)) +
              0);
          wr2_1[12 + 0] = _uv4_263.x;
          wr2_1[12 + 1] = _uv4_263.y;
          wr2_1[12 + 2] = _uv4_263.z;
          wr2_1[12 + 3] = _uv4_263.w;
        }
        alignas(8) float wf2_1[32];
        float wraw2_32 = __uint_as_float(wr2_1[0] << 16);
        wf2_1[0] = mul_f32_rn_noftz(wraw2_32, 0.5f);
        float wraw2_33 = __uint_as_float(wr2_1[2] << 16);
        wf2_1[1] = mul_f32_rn_noftz(wraw2_33, 0.5f);
        float wraw2_34 = __uint_as_float(wr2_1[4] << 16);
        wf2_1[2] = mul_f32_rn_noftz(wraw2_34, 0.5f);
        float wraw2_35 = __uint_as_float(wr2_1[6] << 16);
        wf2_1[3] = mul_f32_rn_noftz(wraw2_35, 0.5f);
        float wraw2_36 = __uint_as_float(wr2_1[8] << 16);
        wf2_1[4] = mul_f32_rn_noftz(wraw2_36, 0.5f);
        float wraw2_37 = __uint_as_float(wr2_1[10] << 16);
        wf2_1[5] = mul_f32_rn_noftz(wraw2_37, 0.5f);
        float wraw2_38 = __uint_as_float(wr2_1[12] << 16);
        wf2_1[6] = mul_f32_rn_noftz(wraw2_38, 0.5f);
        float wraw2_39 = __uint_as_float(wr2_1[14] << 16);
        wf2_1[7] = mul_f32_rn_noftz(wraw2_39, 0.5f);
        float wraw2_40 = __uint_as_float(wr2_1[0] & 4294901760u);
        wf2_1[8] = mul_f32_rn_noftz(wraw2_40, 0.5f);
        float wraw2_41 = __uint_as_float(wr2_1[2] & 4294901760u);
        wf2_1[9] = mul_f32_rn_noftz(wraw2_41, 0.5f);
        float wraw2_42 = __uint_as_float(wr2_1[4] & 4294901760u);
        wf2_1[10] = mul_f32_rn_noftz(wraw2_42, 0.5f);
        float wraw2_43 = __uint_as_float(wr2_1[6] & 4294901760u);
        wf2_1[11] = mul_f32_rn_noftz(wraw2_43, 0.5f);
        float wraw2_44 = __uint_as_float(wr2_1[8] & 4294901760u);
        wf2_1[12] = mul_f32_rn_noftz(wraw2_44, 0.5f);
        float wraw2_45 = __uint_as_float(wr2_1[10] & 4294901760u);
        wf2_1[13] = mul_f32_rn_noftz(wraw2_45, 0.5f);
        float wraw2_46 = __uint_as_float(wr2_1[12] & 4294901760u);
        wf2_1[14] = mul_f32_rn_noftz(wraw2_46, 0.5f);
        float wraw2_47 = __uint_as_float(wr2_1[14] & 4294901760u);
        wf2_1[15] = mul_f32_rn_noftz(wraw2_47, 0.5f);
        float wraw2_48 = __uint_as_float(wr2_1[1] << 16);
        wf2_1[16] = mul_f32_rn_noftz(wraw2_48, 0.5f);
        float wraw2_49 = __uint_as_float(wr2_1[3] << 16);
        wf2_1[17] = mul_f32_rn_noftz(wraw2_49, 0.5f);
        float wraw2_50 = __uint_as_float(wr2_1[5] << 16);
        wf2_1[18] = mul_f32_rn_noftz(wraw2_50, 0.5f);
        float wraw2_51 = __uint_as_float(wr2_1[7] << 16);
        wf2_1[19] = mul_f32_rn_noftz(wraw2_51, 0.5f);
        float wraw2_52 = __uint_as_float(wr2_1[9] << 16);
        wf2_1[20] = mul_f32_rn_noftz(wraw2_52, 0.5f);
        float wraw2_53 = __uint_as_float(wr2_1[11] << 16);
        wf2_1[21] = mul_f32_rn_noftz(wraw2_53, 0.5f);
        float wraw2_54 = __uint_as_float(wr2_1[13] << 16);
        wf2_1[22] = mul_f32_rn_noftz(wraw2_54, 0.5f);
        float wraw2_55 = __uint_as_float(wr2_1[15] << 16);
        wf2_1[23] = mul_f32_rn_noftz(wraw2_55, 0.5f);
        float wraw2_56 = __uint_as_float(wr2_1[1] & 4294901760u);
        wf2_1[24] = mul_f32_rn_noftz(wraw2_56, 0.5f);
        float wraw2_57 = __uint_as_float(wr2_1[3] & 4294901760u);
        wf2_1[25] = mul_f32_rn_noftz(wraw2_57, 0.5f);
        float wraw2_58 = __uint_as_float(wr2_1[5] & 4294901760u);
        wf2_1[26] = mul_f32_rn_noftz(wraw2_58, 0.5f);
        float wraw2_59 = __uint_as_float(wr2_1[7] & 4294901760u);
        wf2_1[27] = mul_f32_rn_noftz(wraw2_59, 0.5f);
        float wraw2_60 = __uint_as_float(wr2_1[9] & 4294901760u);
        wf2_1[28] = mul_f32_rn_noftz(wraw2_60, 0.5f);
        float wraw2_61 = __uint_as_float(wr2_1[11] & 4294901760u);
        wf2_1[29] = mul_f32_rn_noftz(wraw2_61, 0.5f);
        float wraw2_62 = __uint_as_float(wr2_1[13] & 4294901760u);
        wf2_1[30] = mul_f32_rn_noftz(wraw2_62, 0.5f);
        float wraw2_63 = __uint_as_float(wr2_1[15] & 4294901760u);
        wf2_1[31] = mul_f32_rn_noftz(wraw2_63, 0.5f);
        float val_158 = __uint_as_float(tw_1[0] << 16);
        tap[0] = val_158;
        float val_158_1 = __uint_as_float(tw_1[0] & 4294901760u);
        tap[1] = val_158_1;
        float val_159 = __uint_as_float(tw_1[1] << 16);
        tap[2] = val_159;
        float val_160 = __uint_as_float(tw_1[1] & 4294901760u);
        tap[3] = val_160;
        float val_161 = __uint_as_float(tw_1[2] << 16);
        tap[4] = val_161;
        float val_162 = __uint_as_float(tw_1[2] & 4294901760u);
        tap[5] = val_162;
        float val_163 = __uint_as_float(tw_1[3] << 16);
        tap[6] = val_163;
        float val_164 = __uint_as_float(tw_1[3] & 4294901760u);
        tap[7] = val_164;
        float val_165 = __uint_as_float(tw_1[4] << 16);
        tap[8] = val_165;
        float val_166 = __uint_as_float(tw_1[4] & 4294901760u);
        tap[9] = val_166;
        float val_167 = __uint_as_float(tw_1[5] << 16);
        tap[10] = val_167;
        float val_168 = __uint_as_float(tw_1[5] & 4294901760u);
        tap[11] = val_168;
        float val_169 = __uint_as_float(tw_1[6] << 16);
        tap[12] = val_169;
        float val_170 = __uint_as_float(tw_1[6] & 4294901760u);
        tap[13] = val_170;
        float val_171 = __uint_as_float(tw_1[7] << 16);
        tap[14] = val_171;
        float val_172 = __uint_as_float(tw_1[7] & 4294901760u);
        tap[15] = val_172;
        float val_173 = __uint_as_float(tw_1[8] << 16);
        tap[16] = val_173;
        float val_174 = __uint_as_float(tw_1[8] & 4294901760u);
        tap[17] = val_174;
        float val_175 = __uint_as_float(tw_1[9] << 16);
        tap[18] = val_175;
        float val_176 = __uint_as_float(tw_1[9] & 4294901760u);
        tap[19] = val_176;
        float val_177 = __uint_as_float(tw_1[10] << 16);
        tap[20] = val_177;
        float val_178 = __uint_as_float(tw_1[10] & 4294901760u);
        tap[21] = val_178;
        float val_179 = __uint_as_float(tw_1[11] << 16);
        tap[22] = val_179;
        float val_180 = __uint_as_float(tw_1[11] & 4294901760u);
        tap[23] = val_180;
        float val_181 = __uint_as_float(tw_1[12] << 16);
        tap[24] = val_181;
        float val_182 = __uint_as_float(tw_1[12] & 4294901760u);
        tap[25] = val_182;
        float val_183 = __uint_as_float(tw_1[13] << 16);
        tap[26] = val_183;
        float val_184 = __uint_as_float(tw_1[13] & 4294901760u);
        tap[27] = val_184;
        float val_185 = __uint_as_float(tw_1[14] << 16);
        tap[28] = val_185;
        float val_186 = __uint_as_float(tw_1[14] & 4294901760u);
        tap[29] = val_186;
        float val_187 = __uint_as_float(tw_1[15] << 16);
        tap[30] = val_187;
        float val_188 = __uint_as_float(tw_1[15] & 4294901760u);
        tap[31] = val_188;
        float2 _f32x2_mul_a_264 = make_float2(tap[0], tap[1]);
        float2 _f32x2_mul_b_265 = make_float2(wf2_1[0], wf2_1[1]);
        float2 a2_20;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_20)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_264),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_265));
        a2_20 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                   make_float2(wf2_1[8], wf2_1[9]), a2_20);
        a2_20 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                   make_float2(wf2_1[16], wf2_1[17]), a2_20);
        a2_20 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                   make_float2(wf2_1[24], wf2_1[25]), a2_20);
        float _tanh_266;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_266)
                     : "f"(a2_20.x));
        float _tanh_267;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_267)
                     : "f"(a2_20.y));
        float2 o2_20 =
            fma_f32x2_rn_noftz(a2_20, make_float2(_tanh_266, _tanh_267), a2_20);
        yv[0] = o2_20.x;
        yv[1] = o2_20.y;
        float2 _f32x2_mul_a_268 = make_float2(tap[2], tap[3]);
        float2 _f32x2_mul_b_269 = make_float2(wf2_1[2], wf2_1[3]);
        float2 a2_21;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_21)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_268),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_269));
        a2_21 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                   make_float2(wf2_1[10], wf2_1[11]), a2_21);
        a2_21 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                   make_float2(wf2_1[18], wf2_1[19]), a2_21);
        a2_21 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                   make_float2(wf2_1[26], wf2_1[27]), a2_21);
        float _tanh_270;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_270)
                     : "f"(a2_21.x));
        float _tanh_271;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_271)
                     : "f"(a2_21.y));
        float2 o2_21 =
            fma_f32x2_rn_noftz(a2_21, make_float2(_tanh_270, _tanh_271), a2_21);
        yv[2] = o2_21.x;
        yv[3] = o2_21.y;
        float2 _f32x2_mul_a_272 = make_float2(tap[4], tap[5]);
        float2 _f32x2_mul_b_273 = make_float2(wf2_1[4], wf2_1[5]);
        float2 a2_22;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_22)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_272),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_273));
        a2_22 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                   make_float2(wf2_1[12], wf2_1[13]), a2_22);
        a2_22 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                   make_float2(wf2_1[20], wf2_1[21]), a2_22);
        a2_22 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                   make_float2(wf2_1[28], wf2_1[29]), a2_22);
        float _tanh_274;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_274)
                     : "f"(a2_22.x));
        float _tanh_275;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_275)
                     : "f"(a2_22.y));
        float2 o2_22 =
            fma_f32x2_rn_noftz(a2_22, make_float2(_tanh_274, _tanh_275), a2_22);
        yv[4] = o2_22.x;
        yv[5] = o2_22.y;
        float2 _f32x2_mul_a_276 = make_float2(tap[6], tap[7]);
        float2 _f32x2_mul_b_277 = make_float2(wf2_1[6], wf2_1[7]);
        float2 a2_23;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_23)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_276),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_277));
        a2_23 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                   make_float2(wf2_1[14], wf2_1[15]), a2_23);
        a2_23 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                   make_float2(wf2_1[22], wf2_1[23]), a2_23);
        a2_23 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                   make_float2(wf2_1[30], wf2_1[31]), a2_23);
        float _tanh_278;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_278)
                     : "f"(a2_23.x));
        float _tanh_279;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_279)
                     : "f"(a2_23.y));
        float2 o2_23 =
            fma_f32x2_rn_noftz(a2_23, make_float2(_tanh_278, _tanh_279), a2_23);
        yv[6] = o2_23.x;
        yv[7] = o2_23.y;
        alignas(8) unsigned int yb_1[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_1[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_1 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_1)[0];
        } else {
          alignas(8) float yr_4[8];
          yr_4[0] = __uint_as_float(yb_1[0] << 16);
          yr_4[1] = __uint_as_float(yb_1[0] & 4294901760u);
          yr_4[2] = __uint_as_float(yb_1[1] << 16);
          yr_4[3] = __uint_as_float(yb_1[1] & 4294901760u);
          yr_4[4] = __uint_as_float(yb_1[2] << 16);
          yr_4[5] = __uint_as_float(yb_1[2] & 4294901760u);
          yr_4[6] = __uint_as_float(yb_1[3] << 16);
          yr_4[7] = __uint_as_float(yb_1[3] & 4294901760u);
          alignas(8) float on_4[8];
          float2 _f32x2_mul_a_280 = make_float2(yr_4[0], yr_4[1]);
          float2 _f32x2_mul_b_281 = make_float2(yr_4[0], yr_4[1]);
          float2 s2_4;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_4)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_280),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_281));
          s2_4 = fma_f32x2_rn_noftz(make_float2(yr_4[2], yr_4[3]),
                                    make_float2(yr_4[2], yr_4[3]), s2_4);
          s2_4 = fma_f32x2_rn_noftz(make_float2(yr_4[4], yr_4[5]),
                                    make_float2(yr_4[4], yr_4[5]), s2_4);
          s2_4 = fma_f32x2_rn_noftz(make_float2(yr_4[6], yr_4[7]),
                                    make_float2(yr_4[6], yr_4[7]), s2_4);
          float ss_1;
          asm("add.rn.f32 %0, %1, %2;" : "=f"(ss_1) : "f"(s2_4.x), "f"(s2_4.y));
          float _shfl_xor_sync_283 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 8);
          float _add_282;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_282)
              : "f"(ss_1), "f"(_shfl_xor_sync_283));
          ss_1 = _add_282;
          float _shfl_xor_sync_285 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 4);
          float _add_284;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_284)
              : "f"(ss_1), "f"(_shfl_xor_sync_285));
          ss_1 = _add_284;
          float _shfl_xor_sync_287 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 2);
          float _add_286;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_286)
              : "f"(ss_1), "f"(_shfl_xor_sync_287));
          ss_1 = _add_286;
          float _shfl_xor_sync_289 = __shfl_xor_sync(0xFFFFFFFF, ss_1, 1);
          float _add_288;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_288)
              : "f"(ss_1), "f"(_shfl_xor_sync_289));
          ss_1 = _add_288;
          float _add_290;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_290)
              : "f"(ss_1), "f"(1e-06f));
          float rs_2;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_2) : "f"(_add_290));
          float2 _f32x2_mul_a_291 = make_float2(yr_4[0], yr_4[1]);
          float2 _f32x2_mul_b_292 = make_float2(rs_2, rs_2);
          float2 n2_20;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_20)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_291),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_292));
          on_4[0] = n2_20.x;
          on_4[1] = n2_20.y;
          float2 _f32x2_mul_a_293 = make_float2(yr_4[2], yr_4[3]);
          float2 _f32x2_mul_b_294 = make_float2(rs_2, rs_2);
          float2 n2_21;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_21)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_293),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_294));
          on_4[2] = n2_21.x;
          on_4[3] = n2_21.y;
          float2 _f32x2_mul_a_295 = make_float2(yr_4[4], yr_4[5]);
          float2 _f32x2_mul_b_296 = make_float2(rs_2, rs_2);
          float2 n2_22;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_22)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_295),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_296));
          on_4[4] = n2_22.x;
          on_4[5] = n2_22.y;
          float2 _f32x2_mul_a_297 = make_float2(yr_4[6], yr_4[7]);
          float2 _f32x2_mul_b_298 = make_float2(rs_2, rs_2);
          float2 n2_23;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_23)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_297),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_298));
          on_4[6] = n2_23.x;
          on_4[7] = n2_23.y;
          alignas(8) unsigned int ob_2[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_4[_lp * 2 + 0], on_4[_lp * 2 + 1 + 0]));
            ob_2[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_1 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_2)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_1 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_2)[0];
          }
        }
      }
      int t_2 = t0 + 2;
      if (t_2 < T) {
        if (t_2 == ce) {
          int lo_38 = 0;
          int hi_40 = B - 1;
#pragma unroll 1
          for (int it_3 = 0; it_3 < steps; it_3++) {
            int mid_3 = lo_38 + hi_40 + 1 >> 1;
            if (qsl[mid_3] <= t_2) {
              lo_38 = mid_3;
            } else {
              hi_40 = mid_3 - 1;
            }
          }
          cb = lo_38;
          cs0 = t_2;
          ce = qsl[cb + 1];
        }
        alignas(8) unsigned int tw_2[16];
        int pj_8 = ((t_2 - 3) > (0) ? (t_2 - 3) : (0));
        {
          uint4 _uv4_299 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_8 * 30880ll + (long long)c0)) +
              0);
          tw_2[0 + 0] = _uv4_299.x;
          tw_2[0 + 1] = _uv4_299.y;
          tw_2[0 + 2] = _uv4_299.z;
          tw_2[0 + 3] = _uv4_299.w;
        }
        int pj_9 = ((t_2 - 3 + 1) > (0) ? (t_2 - 3 + 1) : (0));
        {
          uint4 _uv4_300 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_9 * 30880ll + (long long)c0)) +
              0);
          tw_2[4 + 0] = _uv4_300.x;
          tw_2[4 + 1] = _uv4_300.y;
          tw_2[4 + 2] = _uv4_300.z;
          tw_2[4 + 3] = _uv4_300.w;
        }
        int pj_10 = ((t_2 - 3 + 2) > (0) ? (t_2 - 3 + 2) : (0));
        {
          uint4 _uv4_301 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_10 * 30880ll + (long long)c0)) +
              0);
          tw_2[8 + 0] = _uv4_301.x;
          tw_2[8 + 1] = _uv4_301.y;
          tw_2[8 + 2] = _uv4_301.z;
          tw_2[8 + 3] = _uv4_301.w;
        }
        int pj_11 = ((t_2 - 3 + 3) > (0) ? (t_2 - 3 + 3) : (0));
        {
          uint4 _uv4_302 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_11 * 30880ll + (long long)c0)) +
              0);
          tw_2[12 + 0] = _uv4_302.x;
          tw_2[12 + 1] = _uv4_302.y;
          tw_2[12 + 2] = _uv4_302.z;
          tw_2[12 + 3] = _uv4_302.w;
        }
        int dw_2 = t_2 - cs0;
        if (dw_2 < 3) {
          int slotw_2 = ci[cb];
          if ((int)his[cb] != 0 && slotw_2 >= 0) {
            alignas(8) unsigned int sw2_2[12];
            const uint16_t* s16_3 = reinterpret_cast<const uint16_t*>(cs);
            long long base_3 = (long long)slotw_2 * cs_stride_m3 +
                               (long long)c0 * cs_stride_m2;
            unsigned int lo_39 = (unsigned int)s16_3[base_3];
            unsigned int hi_41 = (unsigned int)s16_3[base_3 + cs_stride_m1];
            sw2_2[0] = lo_39 | hi_41 << 16;
            unsigned int lo_40 =
                (unsigned int)s16_3[base_3 + cs_stride_m1 * 2ll];
            unsigned int hi_42 = (unsigned int)s16_3[base_3 + cs_stride_m2];
            sw2_2[1] = lo_40 | hi_42 << 16;
            unsigned int lo_41 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_43 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw2_2[2] = lo_41 | hi_43 << 16;
            unsigned int lo_42 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 2ll];
            unsigned int hi_44 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw2_2[3] = lo_42 | hi_44 << 16;
            unsigned int lo_43 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_45 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 3ll];
            sw2_2[4] = lo_43 | hi_45 << 16;
            unsigned int lo_44 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_46 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw2_2[5] = lo_44 | hi_46 << 16;
            unsigned int lo_45 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 4ll];
            unsigned int hi_47 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw2_2[6] = lo_45 | hi_47 << 16;
            unsigned int lo_46 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_48 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 5ll];
            sw2_2[7] = lo_46 | hi_48 << 16;
            unsigned int lo_47 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_49 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw2_2[8] = lo_47 | hi_49 << 16;
            unsigned int lo_48 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 6ll];
            unsigned int hi_50 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw2_2[9] = lo_48 | hi_50 << 16;
            unsigned int lo_49 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_51 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 7ll];
            sw2_2[10] = lo_49 | hi_51 << 16;
            unsigned int lo_50 =
                (unsigned int)s16_3[base_3 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_52 = (unsigned int)
                s16_3[base_3 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw2_2[11] = lo_50 | hi_52 << 16;
            if (dw_2 == 0) {
              uint32_t _prmt_303;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_303)
                  : "r"(sw2_2[0]), "r"(sw2_2[1]));
              tw_2[0] = _prmt_303;
              uint32_t _prmt_304;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_304)
                  : "r"(sw2_2[3]), "r"(sw2_2[4]));
              tw_2[1] = _prmt_304;
              uint32_t _prmt_305;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_305)
                  : "r"(sw2_2[6]), "r"(sw2_2[7]));
              tw_2[2] = _prmt_305;
              uint32_t _prmt_306;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_306)
                  : "r"(sw2_2[9]), "r"(sw2_2[10]));
              tw_2[3] = _prmt_306;
              uint32_t _prmt_307;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_307)
                  : "r"(sw2_2[0]), "r"(sw2_2[2]));
              tw_2[4] = _prmt_307;
              uint32_t _prmt_308;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_308)
                  : "r"(sw2_2[3]), "r"(sw2_2[5]));
              tw_2[5] = _prmt_308;
              uint32_t _prmt_309;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_309)
                  : "r"(sw2_2[6]), "r"(sw2_2[8]));
              tw_2[6] = _prmt_309;
              uint32_t _prmt_310;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_310)
                  : "r"(sw2_2[9]), "r"(sw2_2[11]));
              tw_2[7] = _prmt_310;
              uint32_t _prmt_311;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_311)
                  : "r"(sw2_2[1]), "r"(sw2_2[2]));
              tw_2[8] = _prmt_311;
              uint32_t _prmt_312;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_312)
                  : "r"(sw2_2[4]), "r"(sw2_2[5]));
              tw_2[9] = _prmt_312;
              uint32_t _prmt_313;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_313)
                  : "r"(sw2_2[7]), "r"(sw2_2[8]));
              tw_2[10] = _prmt_313;
              uint32_t _prmt_314;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_314)
                  : "r"(sw2_2[10]), "r"(sw2_2[11]));
              tw_2[11] = _prmt_314;
            } else if (dw_2 == 1) {
              uint32_t _prmt_315;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_315)
                  : "r"(sw2_2[0]), "r"(sw2_2[2]));
              tw_2[0] = _prmt_315;
              uint32_t _prmt_316;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_316)
                  : "r"(sw2_2[3]), "r"(sw2_2[5]));
              tw_2[1] = _prmt_316;
              uint32_t _prmt_317;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_317)
                  : "r"(sw2_2[6]), "r"(sw2_2[8]));
              tw_2[2] = _prmt_317;
              uint32_t _prmt_318;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_318)
                  : "r"(sw2_2[9]), "r"(sw2_2[11]));
              tw_2[3] = _prmt_318;
              uint32_t _prmt_319;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_319)
                  : "r"(sw2_2[1]), "r"(sw2_2[2]));
              tw_2[4] = _prmt_319;
              uint32_t _prmt_320;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_320)
                  : "r"(sw2_2[4]), "r"(sw2_2[5]));
              tw_2[5] = _prmt_320;
              uint32_t _prmt_321;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_321)
                  : "r"(sw2_2[7]), "r"(sw2_2[8]));
              tw_2[6] = _prmt_321;
              uint32_t _prmt_322;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_322)
                  : "r"(sw2_2[10]), "r"(sw2_2[11]));
              tw_2[7] = _prmt_322;
            } else {
              uint32_t _prmt_323;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_323)
                  : "r"(sw2_2[1]), "r"(sw2_2[2]));
              tw_2[0] = _prmt_323;
              uint32_t _prmt_324;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_324)
                  : "r"(sw2_2[4]), "r"(sw2_2[5]));
              tw_2[1] = _prmt_324;
              uint32_t _prmt_325;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_325)
                  : "r"(sw2_2[7]), "r"(sw2_2[8]));
              tw_2[2] = _prmt_325;
              uint32_t _prmt_326;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_326)
                  : "r"(sw2_2[10]), "r"(sw2_2[11]));
              tw_2[3] = _prmt_326;
            }
          } else if (dw_2 == 0) {
            tw_2[0] = 0;
            tw_2[1] = 0;
            tw_2[2] = 0;
            tw_2[3] = 0;
            tw_2[4] = 0;
            tw_2[5] = 0;
            tw_2[6] = 0;
            tw_2[7] = 0;
            tw_2[8] = 0;
            tw_2[9] = 0;
            tw_2[10] = 0;
            tw_2[11] = 0;
          } else {
            if (dw_2 == 1) {
              tw_2[0] = 0;
              tw_2[1] = 0;
              tw_2[2] = 0;
              tw_2[3] = 0;
              tw_2[4] = 0;
              tw_2[5] = 0;
              tw_2[6] = 0;
              tw_2[7] = 0;
            } else {
              tw_2[0] = 0;
              tw_2[1] = 0;
              tw_2[2] = 0;
              tw_2[3] = 0;
            }
          }
        }
        alignas(8) unsigned int wr2_2[16];
        {
          uint4 _uv4_327 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4)) +
              0);
          wr2_2[0 + 0] = _uv4_327.x;
          wr2_2[0 + 1] = _uv4_327.y;
          wr2_2[0 + 2] = _uv4_327.z;
          wr2_2[0 + 3] = _uv4_327.w;
        }
        {
          uint4 _uv4_328 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 8)) +
              0);
          wr2_2[4 + 0] = _uv4_328.x;
          wr2_2[4 + 1] = _uv4_328.y;
          wr2_2[4 + 2] = _uv4_328.z;
          wr2_2[4 + 3] = _uv4_328.w;
        }
        {
          uint4 _uv4_329 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 16)) +
              0);
          wr2_2[8 + 0] = _uv4_329.x;
          wr2_2[8 + 1] = _uv4_329.y;
          wr2_2[8 + 2] = _uv4_329.z;
          wr2_2[8 + 3] = _uv4_329.w;
        }
        {
          uint4 _uv4_330 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 24)) +
              0);
          wr2_2[12 + 0] = _uv4_330.x;
          wr2_2[12 + 1] = _uv4_330.y;
          wr2_2[12 + 2] = _uv4_330.z;
          wr2_2[12 + 3] = _uv4_330.w;
        }
        alignas(8) float wf2_2[32];
        float wraw2_64 = __uint_as_float(wr2_2[0] << 16);
        wf2_2[0] = mul_f32_rn_noftz(wraw2_64, 0.5f);
        float wraw2_65 = __uint_as_float(wr2_2[2] << 16);
        wf2_2[1] = mul_f32_rn_noftz(wraw2_65, 0.5f);
        float wraw2_66 = __uint_as_float(wr2_2[4] << 16);
        wf2_2[2] = mul_f32_rn_noftz(wraw2_66, 0.5f);
        float wraw2_67 = __uint_as_float(wr2_2[6] << 16);
        wf2_2[3] = mul_f32_rn_noftz(wraw2_67, 0.5f);
        float wraw2_68 = __uint_as_float(wr2_2[8] << 16);
        wf2_2[4] = mul_f32_rn_noftz(wraw2_68, 0.5f);
        float wraw2_69 = __uint_as_float(wr2_2[10] << 16);
        wf2_2[5] = mul_f32_rn_noftz(wraw2_69, 0.5f);
        float wraw2_70 = __uint_as_float(wr2_2[12] << 16);
        wf2_2[6] = mul_f32_rn_noftz(wraw2_70, 0.5f);
        float wraw2_71 = __uint_as_float(wr2_2[14] << 16);
        wf2_2[7] = mul_f32_rn_noftz(wraw2_71, 0.5f);
        float wraw2_72 = __uint_as_float(wr2_2[0] & 4294901760u);
        wf2_2[8] = mul_f32_rn_noftz(wraw2_72, 0.5f);
        float wraw2_73 = __uint_as_float(wr2_2[2] & 4294901760u);
        wf2_2[9] = mul_f32_rn_noftz(wraw2_73, 0.5f);
        float wraw2_74 = __uint_as_float(wr2_2[4] & 4294901760u);
        wf2_2[10] = mul_f32_rn_noftz(wraw2_74, 0.5f);
        float wraw2_75 = __uint_as_float(wr2_2[6] & 4294901760u);
        wf2_2[11] = mul_f32_rn_noftz(wraw2_75, 0.5f);
        float wraw2_76 = __uint_as_float(wr2_2[8] & 4294901760u);
        wf2_2[12] = mul_f32_rn_noftz(wraw2_76, 0.5f);
        float wraw2_77 = __uint_as_float(wr2_2[10] & 4294901760u);
        wf2_2[13] = mul_f32_rn_noftz(wraw2_77, 0.5f);
        float wraw2_78 = __uint_as_float(wr2_2[12] & 4294901760u);
        wf2_2[14] = mul_f32_rn_noftz(wraw2_78, 0.5f);
        float wraw2_79 = __uint_as_float(wr2_2[14] & 4294901760u);
        wf2_2[15] = mul_f32_rn_noftz(wraw2_79, 0.5f);
        float wraw2_80 = __uint_as_float(wr2_2[1] << 16);
        wf2_2[16] = mul_f32_rn_noftz(wraw2_80, 0.5f);
        float wraw2_81 = __uint_as_float(wr2_2[3] << 16);
        wf2_2[17] = mul_f32_rn_noftz(wraw2_81, 0.5f);
        float wraw2_82 = __uint_as_float(wr2_2[5] << 16);
        wf2_2[18] = mul_f32_rn_noftz(wraw2_82, 0.5f);
        float wraw2_83 = __uint_as_float(wr2_2[7] << 16);
        wf2_2[19] = mul_f32_rn_noftz(wraw2_83, 0.5f);
        float wraw2_84 = __uint_as_float(wr2_2[9] << 16);
        wf2_2[20] = mul_f32_rn_noftz(wraw2_84, 0.5f);
        float wraw2_85 = __uint_as_float(wr2_2[11] << 16);
        wf2_2[21] = mul_f32_rn_noftz(wraw2_85, 0.5f);
        float wraw2_86 = __uint_as_float(wr2_2[13] << 16);
        wf2_2[22] = mul_f32_rn_noftz(wraw2_86, 0.5f);
        float wraw2_87 = __uint_as_float(wr2_2[15] << 16);
        wf2_2[23] = mul_f32_rn_noftz(wraw2_87, 0.5f);
        float wraw2_88 = __uint_as_float(wr2_2[1] & 4294901760u);
        wf2_2[24] = mul_f32_rn_noftz(wraw2_88, 0.5f);
        float wraw2_89 = __uint_as_float(wr2_2[3] & 4294901760u);
        wf2_2[25] = mul_f32_rn_noftz(wraw2_89, 0.5f);
        float wraw2_90 = __uint_as_float(wr2_2[5] & 4294901760u);
        wf2_2[26] = mul_f32_rn_noftz(wraw2_90, 0.5f);
        float wraw2_91 = __uint_as_float(wr2_2[7] & 4294901760u);
        wf2_2[27] = mul_f32_rn_noftz(wraw2_91, 0.5f);
        float wraw2_92 = __uint_as_float(wr2_2[9] & 4294901760u);
        wf2_2[28] = mul_f32_rn_noftz(wraw2_92, 0.5f);
        float wraw2_93 = __uint_as_float(wr2_2[11] & 4294901760u);
        wf2_2[29] = mul_f32_rn_noftz(wraw2_93, 0.5f);
        float wraw2_94 = __uint_as_float(wr2_2[13] & 4294901760u);
        wf2_2[30] = mul_f32_rn_noftz(wraw2_94, 0.5f);
        float wraw2_95 = __uint_as_float(wr2_2[15] & 4294901760u);
        wf2_2[31] = mul_f32_rn_noftz(wraw2_95, 0.5f);
        float val_189 = __uint_as_float(tw_2[0] << 16);
        tap[0] = val_189;
        float val_189_1 = __uint_as_float(tw_2[0] & 4294901760u);
        tap[1] = val_189_1;
        float val_190 = __uint_as_float(tw_2[1] << 16);
        tap[2] = val_190;
        float val_191 = __uint_as_float(tw_2[1] & 4294901760u);
        tap[3] = val_191;
        float val_192 = __uint_as_float(tw_2[2] << 16);
        tap[4] = val_192;
        float val_193 = __uint_as_float(tw_2[2] & 4294901760u);
        tap[5] = val_193;
        float val_194 = __uint_as_float(tw_2[3] << 16);
        tap[6] = val_194;
        float val_195 = __uint_as_float(tw_2[3] & 4294901760u);
        tap[7] = val_195;
        float val_196 = __uint_as_float(tw_2[4] << 16);
        tap[8] = val_196;
        float val_197 = __uint_as_float(tw_2[4] & 4294901760u);
        tap[9] = val_197;
        float val_198 = __uint_as_float(tw_2[5] << 16);
        tap[10] = val_198;
        float val_199 = __uint_as_float(tw_2[5] & 4294901760u);
        tap[11] = val_199;
        float val_200 = __uint_as_float(tw_2[6] << 16);
        tap[12] = val_200;
        float val_201 = __uint_as_float(tw_2[6] & 4294901760u);
        tap[13] = val_201;
        float val_202 = __uint_as_float(tw_2[7] << 16);
        tap[14] = val_202;
        float val_203 = __uint_as_float(tw_2[7] & 4294901760u);
        tap[15] = val_203;
        float val_204 = __uint_as_float(tw_2[8] << 16);
        tap[16] = val_204;
        float val_205 = __uint_as_float(tw_2[8] & 4294901760u);
        tap[17] = val_205;
        float val_206 = __uint_as_float(tw_2[9] << 16);
        tap[18] = val_206;
        float val_207 = __uint_as_float(tw_2[9] & 4294901760u);
        tap[19] = val_207;
        float val_208 = __uint_as_float(tw_2[10] << 16);
        tap[20] = val_208;
        float val_209 = __uint_as_float(tw_2[10] & 4294901760u);
        tap[21] = val_209;
        float val_210 = __uint_as_float(tw_2[11] << 16);
        tap[22] = val_210;
        float val_211 = __uint_as_float(tw_2[11] & 4294901760u);
        tap[23] = val_211;
        float val_212 = __uint_as_float(tw_2[12] << 16);
        tap[24] = val_212;
        float val_213 = __uint_as_float(tw_2[12] & 4294901760u);
        tap[25] = val_213;
        float val_214 = __uint_as_float(tw_2[13] << 16);
        tap[26] = val_214;
        float val_215 = __uint_as_float(tw_2[13] & 4294901760u);
        tap[27] = val_215;
        float val_216 = __uint_as_float(tw_2[14] << 16);
        tap[28] = val_216;
        float val_217 = __uint_as_float(tw_2[14] & 4294901760u);
        tap[29] = val_217;
        float val_218 = __uint_as_float(tw_2[15] << 16);
        tap[30] = val_218;
        float val_219 = __uint_as_float(tw_2[15] & 4294901760u);
        tap[31] = val_219;
        float2 _f32x2_mul_a_331 = make_float2(tap[0], tap[1]);
        float2 _f32x2_mul_b_332 = make_float2(wf2_2[0], wf2_2[1]);
        float2 a2_24;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_24)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_331),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_332));
        a2_24 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                   make_float2(wf2_2[8], wf2_2[9]), a2_24);
        a2_24 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                   make_float2(wf2_2[16], wf2_2[17]), a2_24);
        a2_24 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                   make_float2(wf2_2[24], wf2_2[25]), a2_24);
        float _tanh_333;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_333)
                     : "f"(a2_24.x));
        float _tanh_334;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_334)
                     : "f"(a2_24.y));
        float2 o2_24 =
            fma_f32x2_rn_noftz(a2_24, make_float2(_tanh_333, _tanh_334), a2_24);
        yv[0] = o2_24.x;
        yv[1] = o2_24.y;
        float2 _f32x2_mul_a_335 = make_float2(tap[2], tap[3]);
        float2 _f32x2_mul_b_336 = make_float2(wf2_2[2], wf2_2[3]);
        float2 a2_25;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_25)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_335),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_336));
        a2_25 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                   make_float2(wf2_2[10], wf2_2[11]), a2_25);
        a2_25 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                   make_float2(wf2_2[18], wf2_2[19]), a2_25);
        a2_25 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                   make_float2(wf2_2[26], wf2_2[27]), a2_25);
        float _tanh_337;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_337)
                     : "f"(a2_25.x));
        float _tanh_338;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_338)
                     : "f"(a2_25.y));
        float2 o2_25 =
            fma_f32x2_rn_noftz(a2_25, make_float2(_tanh_337, _tanh_338), a2_25);
        yv[2] = o2_25.x;
        yv[3] = o2_25.y;
        float2 _f32x2_mul_a_339 = make_float2(tap[4], tap[5]);
        float2 _f32x2_mul_b_340 = make_float2(wf2_2[4], wf2_2[5]);
        float2 a2_26;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_26)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_339),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_340));
        a2_26 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                   make_float2(wf2_2[12], wf2_2[13]), a2_26);
        a2_26 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                   make_float2(wf2_2[20], wf2_2[21]), a2_26);
        a2_26 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                   make_float2(wf2_2[28], wf2_2[29]), a2_26);
        float _tanh_341;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_341)
                     : "f"(a2_26.x));
        float _tanh_342;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_342)
                     : "f"(a2_26.y));
        float2 o2_26 =
            fma_f32x2_rn_noftz(a2_26, make_float2(_tanh_341, _tanh_342), a2_26);
        yv[4] = o2_26.x;
        yv[5] = o2_26.y;
        float2 _f32x2_mul_a_343 = make_float2(tap[6], tap[7]);
        float2 _f32x2_mul_b_344 = make_float2(wf2_2[6], wf2_2[7]);
        float2 a2_27;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_27)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_343),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_344));
        a2_27 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                   make_float2(wf2_2[14], wf2_2[15]), a2_27);
        a2_27 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                   make_float2(wf2_2[22], wf2_2[23]), a2_27);
        a2_27 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                   make_float2(wf2_2[30], wf2_2[31]), a2_27);
        float _tanh_345;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_345)
                     : "f"(a2_27.x));
        float _tanh_346;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_346)
                     : "f"(a2_27.y));
        float2 o2_27 =
            fma_f32x2_rn_noftz(a2_27, make_float2(_tanh_345, _tanh_346), a2_27);
        yv[6] = o2_27.x;
        yv[7] = o2_27.y;
        alignas(8) unsigned int yb_2[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_2[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_2 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_2)[0];
        } else {
          alignas(8) float yr_5[8];
          yr_5[0] = __uint_as_float(yb_2[0] << 16);
          yr_5[1] = __uint_as_float(yb_2[0] & 4294901760u);
          yr_5[2] = __uint_as_float(yb_2[1] << 16);
          yr_5[3] = __uint_as_float(yb_2[1] & 4294901760u);
          yr_5[4] = __uint_as_float(yb_2[2] << 16);
          yr_5[5] = __uint_as_float(yb_2[2] & 4294901760u);
          yr_5[6] = __uint_as_float(yb_2[3] << 16);
          yr_5[7] = __uint_as_float(yb_2[3] & 4294901760u);
          alignas(8) float on_5[8];
          float2 _f32x2_mul_a_347 = make_float2(yr_5[0], yr_5[1]);
          float2 _f32x2_mul_b_348 = make_float2(yr_5[0], yr_5[1]);
          float2 s2_5;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_5)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_347),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_348));
          s2_5 = fma_f32x2_rn_noftz(make_float2(yr_5[2], yr_5[3]),
                                    make_float2(yr_5[2], yr_5[3]), s2_5);
          s2_5 = fma_f32x2_rn_noftz(make_float2(yr_5[4], yr_5[5]),
                                    make_float2(yr_5[4], yr_5[5]), s2_5);
          s2_5 = fma_f32x2_rn_noftz(make_float2(yr_5[6], yr_5[7]),
                                    make_float2(yr_5[6], yr_5[7]), s2_5);
          float ss_2;
          asm("add.rn.f32 %0, %1, %2;" : "=f"(ss_2) : "f"(s2_5.x), "f"(s2_5.y));
          float _shfl_xor_sync_350 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 8);
          float _add_349;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_349)
              : "f"(ss_2), "f"(_shfl_xor_sync_350));
          ss_2 = _add_349;
          float _shfl_xor_sync_352 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 4);
          float _add_351;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_351)
              : "f"(ss_2), "f"(_shfl_xor_sync_352));
          ss_2 = _add_351;
          float _shfl_xor_sync_354 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 2);
          float _add_353;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_353)
              : "f"(ss_2), "f"(_shfl_xor_sync_354));
          ss_2 = _add_353;
          float _shfl_xor_sync_356 = __shfl_xor_sync(0xFFFFFFFF, ss_2, 1);
          float _add_355;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_355)
              : "f"(ss_2), "f"(_shfl_xor_sync_356));
          ss_2 = _add_355;
          float _add_357;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_357)
              : "f"(ss_2), "f"(1e-06f));
          float rs_3;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_3) : "f"(_add_357));
          float2 _f32x2_mul_a_358 = make_float2(yr_5[0], yr_5[1]);
          float2 _f32x2_mul_b_359 = make_float2(rs_3, rs_3);
          float2 n2_24;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_24)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_358),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_359));
          on_5[0] = n2_24.x;
          on_5[1] = n2_24.y;
          float2 _f32x2_mul_a_360 = make_float2(yr_5[2], yr_5[3]);
          float2 _f32x2_mul_b_361 = make_float2(rs_3, rs_3);
          float2 n2_25;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_25)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_360),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_361));
          on_5[2] = n2_25.x;
          on_5[3] = n2_25.y;
          float2 _f32x2_mul_a_362 = make_float2(yr_5[4], yr_5[5]);
          float2 _f32x2_mul_b_363 = make_float2(rs_3, rs_3);
          float2 n2_26;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_26)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_362),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_363));
          on_5[4] = n2_26.x;
          on_5[5] = n2_26.y;
          float2 _f32x2_mul_a_364 = make_float2(yr_5[6], yr_5[7]);
          float2 _f32x2_mul_b_365 = make_float2(rs_3, rs_3);
          float2 n2_27;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_27)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_364),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_365));
          on_5[6] = n2_27.x;
          on_5[7] = n2_27.y;
          alignas(8) unsigned int ob_3[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_5[_lp * 2 + 0], on_5[_lp * 2 + 1 + 0]));
            ob_3[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_2 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_3)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_2 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_3)[0];
          }
        }
      }
      int t_3 = t0 + 3;
      if (t_3 < T) {
        if (t_3 == ce) {
          int lo_51 = 0;
          int hi_53 = B - 1;
#pragma unroll 1
          for (int it_4 = 0; it_4 < steps; it_4++) {
            int mid_4 = lo_51 + hi_53 + 1 >> 1;
            if (qsl[mid_4] <= t_3) {
              lo_51 = mid_4;
            } else {
              hi_53 = mid_4 - 1;
            }
          }
          cb = lo_51;
          cs0 = t_3;
          ce = qsl[cb + 1];
        }
        alignas(8) unsigned int tw_3[16];
        int pj_12 = ((t_3 - 3) > (0) ? (t_3 - 3) : (0));
        {
          uint4 _uv4_366 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_12 * 30880ll + (long long)c0)) +
              0);
          tw_3[0 + 0] = _uv4_366.x;
          tw_3[0 + 1] = _uv4_366.y;
          tw_3[0 + 2] = _uv4_366.z;
          tw_3[0 + 3] = _uv4_366.w;
        }
        int pj_13 = ((t_3 - 3 + 1) > (0) ? (t_3 - 3 + 1) : (0));
        {
          uint4 _uv4_367 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_13 * 30880ll + (long long)c0)) +
              0);
          tw_3[4 + 0] = _uv4_367.x;
          tw_3[4 + 1] = _uv4_367.y;
          tw_3[4 + 2] = _uv4_367.z;
          tw_3[4 + 3] = _uv4_367.w;
        }
        int pj_14 = ((t_3 - 3 + 2) > (0) ? (t_3 - 3 + 2) : (0));
        {
          uint4 _uv4_368 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_14 * 30880ll + (long long)c0)) +
              0);
          tw_3[8 + 0] = _uv4_368.x;
          tw_3[8 + 1] = _uv4_368.y;
          tw_3[8 + 2] = _uv4_368.z;
          tw_3[8 + 3] = _uv4_368.w;
        }
        int pj_15 = ((t_3 - 3 + 3) > (0) ? (t_3 - 3 + 3) : (0));
        {
          uint4 _uv4_369 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(
                  xp + ((long long)pj_15 * 30880ll + (long long)c0)) +
              0);
          tw_3[12 + 0] = _uv4_369.x;
          tw_3[12 + 1] = _uv4_369.y;
          tw_3[12 + 2] = _uv4_369.z;
          tw_3[12 + 3] = _uv4_369.w;
        }
        int dw_3 = t_3 - cs0;
        if (dw_3 < 3) {
          int slotw_3 = ci[cb];
          if ((int)his[cb] != 0 && slotw_3 >= 0) {
            alignas(8) unsigned int sw2_3[12];
            const uint16_t* s16_4 = reinterpret_cast<const uint16_t*>(cs);
            long long base_4 = (long long)slotw_3 * cs_stride_m3 +
                               (long long)c0 * cs_stride_m2;
            unsigned int lo_52 = (unsigned int)s16_4[base_4];
            unsigned int hi_54 = (unsigned int)s16_4[base_4 + cs_stride_m1];
            sw2_3[0] = lo_52 | hi_54 << 16;
            unsigned int lo_53 =
                (unsigned int)s16_4[base_4 + cs_stride_m1 * 2ll];
            unsigned int hi_55 = (unsigned int)s16_4[base_4 + cs_stride_m2];
            sw2_3[1] = lo_53 | hi_55 << 16;
            unsigned int lo_54 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 + cs_stride_m1];
            unsigned int hi_56 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 + cs_stride_m1 * 2ll];
            sw2_3[2] = lo_54 | hi_56 << 16;
            unsigned int lo_55 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 2ll];
            unsigned int hi_57 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 2ll + cs_stride_m1];
            sw2_3[3] = lo_55 | hi_57 << 16;
            unsigned int lo_56 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 2ll + cs_stride_m1 * 2ll];
            unsigned int hi_58 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 3ll];
            sw2_3[4] = lo_56 | hi_58 << 16;
            unsigned int lo_57 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 3ll + cs_stride_m1];
            unsigned int hi_59 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 3ll + cs_stride_m1 * 2ll];
            sw2_3[5] = lo_57 | hi_59 << 16;
            unsigned int lo_58 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 4ll];
            unsigned int hi_60 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 4ll + cs_stride_m1];
            sw2_3[6] = lo_58 | hi_60 << 16;
            unsigned int lo_59 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 4ll + cs_stride_m1 * 2ll];
            unsigned int hi_61 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 5ll];
            sw2_3[7] = lo_59 | hi_61 << 16;
            unsigned int lo_60 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 5ll + cs_stride_m1];
            unsigned int hi_62 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 5ll + cs_stride_m1 * 2ll];
            sw2_3[8] = lo_60 | hi_62 << 16;
            unsigned int lo_61 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 6ll];
            unsigned int hi_63 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 6ll + cs_stride_m1];
            sw2_3[9] = lo_61 | hi_63 << 16;
            unsigned int lo_62 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 6ll + cs_stride_m1 * 2ll];
            unsigned int hi_64 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 7ll];
            sw2_3[10] = lo_62 | hi_64 << 16;
            unsigned int lo_63 =
                (unsigned int)s16_4[base_4 + cs_stride_m2 * 7ll + cs_stride_m1];
            unsigned int hi_65 = (unsigned int)
                s16_4[base_4 + cs_stride_m2 * 7ll + cs_stride_m1 * 2ll];
            sw2_3[11] = lo_63 | hi_65 << 16;
            if (dw_3 == 0) {
              uint32_t _prmt_370;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_370)
                  : "r"(sw2_3[0]), "r"(sw2_3[1]));
              tw_3[0] = _prmt_370;
              uint32_t _prmt_371;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_371)
                  : "r"(sw2_3[3]), "r"(sw2_3[4]));
              tw_3[1] = _prmt_371;
              uint32_t _prmt_372;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_372)
                  : "r"(sw2_3[6]), "r"(sw2_3[7]));
              tw_3[2] = _prmt_372;
              uint32_t _prmt_373;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_373)
                  : "r"(sw2_3[9]), "r"(sw2_3[10]));
              tw_3[3] = _prmt_373;
              uint32_t _prmt_374;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_374)
                  : "r"(sw2_3[0]), "r"(sw2_3[2]));
              tw_3[4] = _prmt_374;
              uint32_t _prmt_375;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_375)
                  : "r"(sw2_3[3]), "r"(sw2_3[5]));
              tw_3[5] = _prmt_375;
              uint32_t _prmt_376;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_376)
                  : "r"(sw2_3[6]), "r"(sw2_3[8]));
              tw_3[6] = _prmt_376;
              uint32_t _prmt_377;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_377)
                  : "r"(sw2_3[9]), "r"(sw2_3[11]));
              tw_3[7] = _prmt_377;
              uint32_t _prmt_378;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_378)
                  : "r"(sw2_3[1]), "r"(sw2_3[2]));
              tw_3[8] = _prmt_378;
              uint32_t _prmt_379;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_379)
                  : "r"(sw2_3[4]), "r"(sw2_3[5]));
              tw_3[9] = _prmt_379;
              uint32_t _prmt_380;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_380)
                  : "r"(sw2_3[7]), "r"(sw2_3[8]));
              tw_3[10] = _prmt_380;
              uint32_t _prmt_381;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_381)
                  : "r"(sw2_3[10]), "r"(sw2_3[11]));
              tw_3[11] = _prmt_381;
            } else if (dw_3 == 1) {
              uint32_t _prmt_382;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_382)
                  : "r"(sw2_3[0]), "r"(sw2_3[2]));
              tw_3[0] = _prmt_382;
              uint32_t _prmt_383;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_383)
                  : "r"(sw2_3[3]), "r"(sw2_3[5]));
              tw_3[1] = _prmt_383;
              uint32_t _prmt_384;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_384)
                  : "r"(sw2_3[6]), "r"(sw2_3[8]));
              tw_3[2] = _prmt_384;
              uint32_t _prmt_385;
              asm("prmt.b32 %0, %1, %2, 0x5432;"
                  : "=r"(_prmt_385)
                  : "r"(sw2_3[9]), "r"(sw2_3[11]));
              tw_3[3] = _prmt_385;
              uint32_t _prmt_386;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_386)
                  : "r"(sw2_3[1]), "r"(sw2_3[2]));
              tw_3[4] = _prmt_386;
              uint32_t _prmt_387;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_387)
                  : "r"(sw2_3[4]), "r"(sw2_3[5]));
              tw_3[5] = _prmt_387;
              uint32_t _prmt_388;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_388)
                  : "r"(sw2_3[7]), "r"(sw2_3[8]));
              tw_3[6] = _prmt_388;
              uint32_t _prmt_389;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_389)
                  : "r"(sw2_3[10]), "r"(sw2_3[11]));
              tw_3[7] = _prmt_389;
            } else {
              uint32_t _prmt_390;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_390)
                  : "r"(sw2_3[1]), "r"(sw2_3[2]));
              tw_3[0] = _prmt_390;
              uint32_t _prmt_391;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_391)
                  : "r"(sw2_3[4]), "r"(sw2_3[5]));
              tw_3[1] = _prmt_391;
              uint32_t _prmt_392;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_392)
                  : "r"(sw2_3[7]), "r"(sw2_3[8]));
              tw_3[2] = _prmt_392;
              uint32_t _prmt_393;
              asm("prmt.b32 %0, %1, %2, 0x7610;"
                  : "=r"(_prmt_393)
                  : "r"(sw2_3[10]), "r"(sw2_3[11]));
              tw_3[3] = _prmt_393;
            }
          } else if (dw_3 == 0) {
            tw_3[0] = 0;
            tw_3[1] = 0;
            tw_3[2] = 0;
            tw_3[3] = 0;
            tw_3[4] = 0;
            tw_3[5] = 0;
            tw_3[6] = 0;
            tw_3[7] = 0;
            tw_3[8] = 0;
            tw_3[9] = 0;
            tw_3[10] = 0;
            tw_3[11] = 0;
          } else {
            if (dw_3 == 1) {
              tw_3[0] = 0;
              tw_3[1] = 0;
              tw_3[2] = 0;
              tw_3[3] = 0;
              tw_3[4] = 0;
              tw_3[5] = 0;
              tw_3[6] = 0;
              tw_3[7] = 0;
            } else {
              tw_3[0] = 0;
              tw_3[1] = 0;
              tw_3[2] = 0;
              tw_3[3] = 0;
            }
          }
        }
        alignas(8) unsigned int wr2_3[16];
        {
          uint4 _uv4_394 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w + (long long)(c0 * 4)) +
              0);
          wr2_3[0 + 0] = _uv4_394.x;
          wr2_3[0 + 1] = _uv4_394.y;
          wr2_3[0 + 2] = _uv4_394.z;
          wr2_3[0 + 3] = _uv4_394.w;
        }
        {
          uint4 _uv4_395 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 8)) +
              0);
          wr2_3[4 + 0] = _uv4_395.x;
          wr2_3[4 + 1] = _uv4_395.y;
          wr2_3[4 + 2] = _uv4_395.z;
          wr2_3[4 + 3] = _uv4_395.w;
        }
        {
          uint4 _uv4_396 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 16)) +
              0);
          wr2_3[8 + 0] = _uv4_396.x;
          wr2_3[8 + 1] = _uv4_396.y;
          wr2_3[8 + 2] = _uv4_396.z;
          wr2_3[8 + 3] = _uv4_396.w;
        }
        {
          uint4 _uv4_397 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const unsigned int*>(w +
                                                    (long long)(c0 * 4 + 24)) +
              0);
          wr2_3[12 + 0] = _uv4_397.x;
          wr2_3[12 + 1] = _uv4_397.y;
          wr2_3[12 + 2] = _uv4_397.z;
          wr2_3[12 + 3] = _uv4_397.w;
        }
        alignas(8) float wf2_3[32];
        float wraw2_96 = __uint_as_float(wr2_3[0] << 16);
        wf2_3[0] = mul_f32_rn_noftz(wraw2_96, 0.5f);
        float wraw2_97 = __uint_as_float(wr2_3[2] << 16);
        wf2_3[1] = mul_f32_rn_noftz(wraw2_97, 0.5f);
        float wraw2_98 = __uint_as_float(wr2_3[4] << 16);
        wf2_3[2] = mul_f32_rn_noftz(wraw2_98, 0.5f);
        float wraw2_99 = __uint_as_float(wr2_3[6] << 16);
        wf2_3[3] = mul_f32_rn_noftz(wraw2_99, 0.5f);
        float wraw2_100 = __uint_as_float(wr2_3[8] << 16);
        wf2_3[4] = mul_f32_rn_noftz(wraw2_100, 0.5f);
        float wraw2_101 = __uint_as_float(wr2_3[10] << 16);
        wf2_3[5] = mul_f32_rn_noftz(wraw2_101, 0.5f);
        float wraw2_102 = __uint_as_float(wr2_3[12] << 16);
        wf2_3[6] = mul_f32_rn_noftz(wraw2_102, 0.5f);
        float wraw2_103 = __uint_as_float(wr2_3[14] << 16);
        wf2_3[7] = mul_f32_rn_noftz(wraw2_103, 0.5f);
        float wraw2_104 = __uint_as_float(wr2_3[0] & 4294901760u);
        wf2_3[8] = mul_f32_rn_noftz(wraw2_104, 0.5f);
        float wraw2_105 = __uint_as_float(wr2_3[2] & 4294901760u);
        wf2_3[9] = mul_f32_rn_noftz(wraw2_105, 0.5f);
        float wraw2_106 = __uint_as_float(wr2_3[4] & 4294901760u);
        wf2_3[10] = mul_f32_rn_noftz(wraw2_106, 0.5f);
        float wraw2_107 = __uint_as_float(wr2_3[6] & 4294901760u);
        wf2_3[11] = mul_f32_rn_noftz(wraw2_107, 0.5f);
        float wraw2_108 = __uint_as_float(wr2_3[8] & 4294901760u);
        wf2_3[12] = mul_f32_rn_noftz(wraw2_108, 0.5f);
        float wraw2_109 = __uint_as_float(wr2_3[10] & 4294901760u);
        wf2_3[13] = mul_f32_rn_noftz(wraw2_109, 0.5f);
        float wraw2_110 = __uint_as_float(wr2_3[12] & 4294901760u);
        wf2_3[14] = mul_f32_rn_noftz(wraw2_110, 0.5f);
        float wraw2_111 = __uint_as_float(wr2_3[14] & 4294901760u);
        wf2_3[15] = mul_f32_rn_noftz(wraw2_111, 0.5f);
        float wraw2_112 = __uint_as_float(wr2_3[1] << 16);
        wf2_3[16] = mul_f32_rn_noftz(wraw2_112, 0.5f);
        float wraw2_113 = __uint_as_float(wr2_3[3] << 16);
        wf2_3[17] = mul_f32_rn_noftz(wraw2_113, 0.5f);
        float wraw2_114 = __uint_as_float(wr2_3[5] << 16);
        wf2_3[18] = mul_f32_rn_noftz(wraw2_114, 0.5f);
        float wraw2_115 = __uint_as_float(wr2_3[7] << 16);
        wf2_3[19] = mul_f32_rn_noftz(wraw2_115, 0.5f);
        float wraw2_116 = __uint_as_float(wr2_3[9] << 16);
        wf2_3[20] = mul_f32_rn_noftz(wraw2_116, 0.5f);
        float wraw2_117 = __uint_as_float(wr2_3[11] << 16);
        wf2_3[21] = mul_f32_rn_noftz(wraw2_117, 0.5f);
        float wraw2_118 = __uint_as_float(wr2_3[13] << 16);
        wf2_3[22] = mul_f32_rn_noftz(wraw2_118, 0.5f);
        float wraw2_119 = __uint_as_float(wr2_3[15] << 16);
        wf2_3[23] = mul_f32_rn_noftz(wraw2_119, 0.5f);
        float wraw2_120 = __uint_as_float(wr2_3[1] & 4294901760u);
        wf2_3[24] = mul_f32_rn_noftz(wraw2_120, 0.5f);
        float wraw2_121 = __uint_as_float(wr2_3[3] & 4294901760u);
        wf2_3[25] = mul_f32_rn_noftz(wraw2_121, 0.5f);
        float wraw2_122 = __uint_as_float(wr2_3[5] & 4294901760u);
        wf2_3[26] = mul_f32_rn_noftz(wraw2_122, 0.5f);
        float wraw2_123 = __uint_as_float(wr2_3[7] & 4294901760u);
        wf2_3[27] = mul_f32_rn_noftz(wraw2_123, 0.5f);
        float wraw2_124 = __uint_as_float(wr2_3[9] & 4294901760u);
        wf2_3[28] = mul_f32_rn_noftz(wraw2_124, 0.5f);
        float wraw2_125 = __uint_as_float(wr2_3[11] & 4294901760u);
        wf2_3[29] = mul_f32_rn_noftz(wraw2_125, 0.5f);
        float wraw2_126 = __uint_as_float(wr2_3[13] & 4294901760u);
        wf2_3[30] = mul_f32_rn_noftz(wraw2_126, 0.5f);
        float wraw2_127 = __uint_as_float(wr2_3[15] & 4294901760u);
        wf2_3[31] = mul_f32_rn_noftz(wraw2_127, 0.5f);
        float val_220 = __uint_as_float(tw_3[0] << 16);
        tap[0] = val_220;
        float val_220_1 = __uint_as_float(tw_3[0] & 4294901760u);
        tap[1] = val_220_1;
        float val_221 = __uint_as_float(tw_3[1] << 16);
        tap[2] = val_221;
        float val_222 = __uint_as_float(tw_3[1] & 4294901760u);
        tap[3] = val_222;
        float val_223 = __uint_as_float(tw_3[2] << 16);
        tap[4] = val_223;
        float val_224 = __uint_as_float(tw_3[2] & 4294901760u);
        tap[5] = val_224;
        float val_225 = __uint_as_float(tw_3[3] << 16);
        tap[6] = val_225;
        float val_226 = __uint_as_float(tw_3[3] & 4294901760u);
        tap[7] = val_226;
        float val_227 = __uint_as_float(tw_3[4] << 16);
        tap[8] = val_227;
        float val_228 = __uint_as_float(tw_3[4] & 4294901760u);
        tap[9] = val_228;
        float val_229 = __uint_as_float(tw_3[5] << 16);
        tap[10] = val_229;
        float val_230 = __uint_as_float(tw_3[5] & 4294901760u);
        tap[11] = val_230;
        float val_231 = __uint_as_float(tw_3[6] << 16);
        tap[12] = val_231;
        float val_232 = __uint_as_float(tw_3[6] & 4294901760u);
        tap[13] = val_232;
        float val_233 = __uint_as_float(tw_3[7] << 16);
        tap[14] = val_233;
        float val_234 = __uint_as_float(tw_3[7] & 4294901760u);
        tap[15] = val_234;
        float val_235 = __uint_as_float(tw_3[8] << 16);
        tap[16] = val_235;
        float val_236 = __uint_as_float(tw_3[8] & 4294901760u);
        tap[17] = val_236;
        float val_237 = __uint_as_float(tw_3[9] << 16);
        tap[18] = val_237;
        float val_238 = __uint_as_float(tw_3[9] & 4294901760u);
        tap[19] = val_238;
        float val_239 = __uint_as_float(tw_3[10] << 16);
        tap[20] = val_239;
        float val_240 = __uint_as_float(tw_3[10] & 4294901760u);
        tap[21] = val_240;
        float val_241 = __uint_as_float(tw_3[11] << 16);
        tap[22] = val_241;
        float val_242 = __uint_as_float(tw_3[11] & 4294901760u);
        tap[23] = val_242;
        float val_243 = __uint_as_float(tw_3[12] << 16);
        tap[24] = val_243;
        float val_244 = __uint_as_float(tw_3[12] & 4294901760u);
        tap[25] = val_244;
        float val_245 = __uint_as_float(tw_3[13] << 16);
        tap[26] = val_245;
        float val_246 = __uint_as_float(tw_3[13] & 4294901760u);
        tap[27] = val_246;
        float val_247 = __uint_as_float(tw_3[14] << 16);
        tap[28] = val_247;
        float val_248 = __uint_as_float(tw_3[14] & 4294901760u);
        tap[29] = val_248;
        float val_249 = __uint_as_float(tw_3[15] << 16);
        tap[30] = val_249;
        float val_250 = __uint_as_float(tw_3[15] & 4294901760u);
        tap[31] = val_250;
        float2 _f32x2_mul_a_398 = make_float2(tap[0], tap[1]);
        float2 _f32x2_mul_b_399 = make_float2(wf2_3[0], wf2_3[1]);
        float2 a2_28;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_28)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_398),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_399));
        a2_28 = fma_f32x2_rn_noftz(make_float2(tap[8], tap[9]),
                                   make_float2(wf2_3[8], wf2_3[9]), a2_28);
        a2_28 = fma_f32x2_rn_noftz(make_float2(tap[16], tap[17]),
                                   make_float2(wf2_3[16], wf2_3[17]), a2_28);
        a2_28 = fma_f32x2_rn_noftz(make_float2(tap[24], tap[25]),
                                   make_float2(wf2_3[24], wf2_3[25]), a2_28);
        float _tanh_400;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_400)
                     : "f"(a2_28.x));
        float _tanh_401;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_401)
                     : "f"(a2_28.y));
        float2 o2_28 =
            fma_f32x2_rn_noftz(a2_28, make_float2(_tanh_400, _tanh_401), a2_28);
        yv[0] = o2_28.x;
        yv[1] = o2_28.y;
        float2 _f32x2_mul_a_402 = make_float2(tap[2], tap[3]);
        float2 _f32x2_mul_b_403 = make_float2(wf2_3[2], wf2_3[3]);
        float2 a2_29;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_29)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_402),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_403));
        a2_29 = fma_f32x2_rn_noftz(make_float2(tap[10], tap[11]),
                                   make_float2(wf2_3[10], wf2_3[11]), a2_29);
        a2_29 = fma_f32x2_rn_noftz(make_float2(tap[18], tap[19]),
                                   make_float2(wf2_3[18], wf2_3[19]), a2_29);
        a2_29 = fma_f32x2_rn_noftz(make_float2(tap[26], tap[27]),
                                   make_float2(wf2_3[26], wf2_3[27]), a2_29);
        float _tanh_404;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_404)
                     : "f"(a2_29.x));
        float _tanh_405;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_405)
                     : "f"(a2_29.y));
        float2 o2_29 =
            fma_f32x2_rn_noftz(a2_29, make_float2(_tanh_404, _tanh_405), a2_29);
        yv[2] = o2_29.x;
        yv[3] = o2_29.y;
        float2 _f32x2_mul_a_406 = make_float2(tap[4], tap[5]);
        float2 _f32x2_mul_b_407 = make_float2(wf2_3[4], wf2_3[5]);
        float2 a2_30;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_30)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_406),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_407));
        a2_30 = fma_f32x2_rn_noftz(make_float2(tap[12], tap[13]),
                                   make_float2(wf2_3[12], wf2_3[13]), a2_30);
        a2_30 = fma_f32x2_rn_noftz(make_float2(tap[20], tap[21]),
                                   make_float2(wf2_3[20], wf2_3[21]), a2_30);
        a2_30 = fma_f32x2_rn_noftz(make_float2(tap[28], tap[29]),
                                   make_float2(wf2_3[28], wf2_3[29]), a2_30);
        float _tanh_408;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_408)
                     : "f"(a2_30.x));
        float _tanh_409;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_409)
                     : "f"(a2_30.y));
        float2 o2_30 =
            fma_f32x2_rn_noftz(a2_30, make_float2(_tanh_408, _tanh_409), a2_30);
        yv[4] = o2_30.x;
        yv[5] = o2_30.y;
        float2 _f32x2_mul_a_410 = make_float2(tap[6], tap[7]);
        float2 _f32x2_mul_b_411 = make_float2(wf2_3[6], wf2_3[7]);
        float2 a2_31;
        asm("mul.rn.f32x2 %0, %1, %2;"
            : "=l"(*(unsigned long long*)&a2_31)
            : "l"(*(const unsigned long long*)&_f32x2_mul_a_410),
              "l"(*(const unsigned long long*)&_f32x2_mul_b_411));
        a2_31 = fma_f32x2_rn_noftz(make_float2(tap[14], tap[15]),
                                   make_float2(wf2_3[14], wf2_3[15]), a2_31);
        a2_31 = fma_f32x2_rn_noftz(make_float2(tap[22], tap[23]),
                                   make_float2(wf2_3[22], wf2_3[23]), a2_31);
        a2_31 = fma_f32x2_rn_noftz(make_float2(tap[30], tap[31]),
                                   make_float2(wf2_3[30], wf2_3[31]), a2_31);
        float _tanh_412;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_412)
                     : "f"(a2_31.x));
        float _tanh_413;
        asm volatile("tanh.approx.f32 %0, %1;"
                     : "=f"(_tanh_413)
                     : "f"(a2_31.y));
        float2 o2_31 =
            fma_f32x2_rn_noftz(a2_31, make_float2(_tanh_412, _tanh_413), a2_31);
        yv[6] = o2_31.x;
        yv[7] = o2_31.y;
        alignas(8) unsigned int yb_3[4];
#pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
          __nv_bfloat162 _bf2 = __float22bfloat162_rn(
              make_float2(yv[_lp * 2 + 0], yv[_lp * 2 + 1 + 0]));
          yb_3[_lp] = *(uint32_t*)&_bf2;
        }
        if (col < 30) {
          reinterpret_cast<int4*>(
              v + ((long long)t_3 * 7680ll + (long long)c0))[0] =
              reinterpret_cast<int4*>(yb_3)[0];
        } else {
          alignas(8) float yr_6[8];
          yr_6[0] = __uint_as_float(yb_3[0] << 16);
          yr_6[1] = __uint_as_float(yb_3[0] & 4294901760u);
          yr_6[2] = __uint_as_float(yb_3[1] << 16);
          yr_6[3] = __uint_as_float(yb_3[1] & 4294901760u);
          yr_6[4] = __uint_as_float(yb_3[2] << 16);
          yr_6[5] = __uint_as_float(yb_3[2] & 4294901760u);
          yr_6[6] = __uint_as_float(yb_3[3] << 16);
          yr_6[7] = __uint_as_float(yb_3[3] & 4294901760u);
          alignas(8) float on_6[8];
          float2 _f32x2_mul_a_414 = make_float2(yr_6[0], yr_6[1]);
          float2 _f32x2_mul_b_415 = make_float2(yr_6[0], yr_6[1]);
          float2 s2_6;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&s2_6)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_414),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_415));
          s2_6 = fma_f32x2_rn_noftz(make_float2(yr_6[2], yr_6[3]),
                                    make_float2(yr_6[2], yr_6[3]), s2_6);
          s2_6 = fma_f32x2_rn_noftz(make_float2(yr_6[4], yr_6[5]),
                                    make_float2(yr_6[4], yr_6[5]), s2_6);
          s2_6 = fma_f32x2_rn_noftz(make_float2(yr_6[6], yr_6[7]),
                                    make_float2(yr_6[6], yr_6[7]), s2_6);
          float ss_3;
          asm("add.rn.f32 %0, %1, %2;" : "=f"(ss_3) : "f"(s2_6.x), "f"(s2_6.y));
          float _shfl_xor_sync_417 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 8);
          float _add_416;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_416)
              : "f"(ss_3), "f"(_shfl_xor_sync_417));
          ss_3 = _add_416;
          float _shfl_xor_sync_419 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 4);
          float _add_418;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_418)
              : "f"(ss_3), "f"(_shfl_xor_sync_419));
          ss_3 = _add_418;
          float _shfl_xor_sync_421 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 2);
          float _add_420;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_420)
              : "f"(ss_3), "f"(_shfl_xor_sync_421));
          ss_3 = _add_420;
          float _shfl_xor_sync_423 = __shfl_xor_sync(0xFFFFFFFF, ss_3, 1);
          float _add_422;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_422)
              : "f"(ss_3), "f"(_shfl_xor_sync_423));
          ss_3 = _add_422;
          float _add_424;
          asm("add.rn.f32 %0, %1, %2;"
              : "=f"(_add_424)
              : "f"(ss_3), "f"(1e-06f));
          float rs_4;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_4) : "f"(_add_424));
          float2 _f32x2_mul_a_425 = make_float2(yr_6[0], yr_6[1]);
          float2 _f32x2_mul_b_426 = make_float2(rs_4, rs_4);
          float2 n2_28;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_28)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_425),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_426));
          on_6[0] = n2_28.x;
          on_6[1] = n2_28.y;
          float2 _f32x2_mul_a_427 = make_float2(yr_6[2], yr_6[3]);
          float2 _f32x2_mul_b_428 = make_float2(rs_4, rs_4);
          float2 n2_29;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_29)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_427),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_428));
          on_6[2] = n2_29.x;
          on_6[3] = n2_29.y;
          float2 _f32x2_mul_a_429 = make_float2(yr_6[4], yr_6[5]);
          float2 _f32x2_mul_b_430 = make_float2(rs_4, rs_4);
          float2 n2_30;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_30)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_429),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_430));
          on_6[4] = n2_30.x;
          on_6[5] = n2_30.y;
          float2 _f32x2_mul_a_431 = make_float2(yr_6[6], yr_6[7]);
          float2 _f32x2_mul_b_432 = make_float2(rs_4, rs_4);
          float2 n2_31;
          asm("mul.rn.f32x2 %0, %1, %2;"
              : "=l"(*(unsigned long long*)&n2_31)
              : "l"(*(const unsigned long long*)&_f32x2_mul_a_431),
                "l"(*(const unsigned long long*)&_f32x2_mul_b_432));
          on_6[6] = n2_31.x;
          on_6[7] = n2_31.y;
          alignas(8) unsigned int ob_4[4];
#pragma unroll
          for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(
                make_float2(on_6[_lp * 2 + 0], on_6[_lp * 2 + 1 + 0]));
            ob_4[_lp] = *(uint32_t*)&_bf2;
          }
          if (col < 90) {
            reinterpret_cast<int4*>(
                k + ((long long)t_3 * 15360ll + (long long)(c0 - 7680)))[0] =
                reinterpret_cast<int4*>(ob_4)[0];
          } else {
            reinterpret_cast<int4*>(
                q + ((long long)t_3 * 5120ll + (long long)(c0 - 23040)))[0] =
                reinterpret_cast<int4*>(ob_4)[0];
          }
        }
      }
    }
  }
}

}  // extern "C"
