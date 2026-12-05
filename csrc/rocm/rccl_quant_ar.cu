// INT8 codec for an all-reduce done as RCCL all_to_all + all_gather
// (vllm/distributed/device_communicators/rccl_quant_all_reduce.py).
//
// x (fp16, N elements) is split into W segments of S = N / W elements. A
// quantized segment ("chunk") is S int8 values followed by S / 32 fp16
// scales (one per group of 32), padded to kChunkAlign bytes.
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>
#include <torch/library.h>

namespace int8ar {

constexpr int kGroup = 32;
constexpr int kPerThread = 8;
constexpr int kThreadsPerGroup = kGroup / kPerThread;
constexpr int kBlock = 256;
constexpr int64_t kChunkAlign = 256;

__host__ __device__ inline int64_t chunk_bytes(int64_t S) {
  int64_t b = S + (S / kGroup) * 2;
  return (b + kChunkAlign - 1) / kChunkAlign * kChunkAlign;
}

struct H8 {
  __half2 h[4];
};

__device__ inline float group_absmax(float m) {
  m = fmaxf(m, __shfl_xor(m, 1));
  m = fmaxf(m, __shfl_xor(m, 2));
  return m;
}

// Quantize 8 floats of one group (4 lanes cooperate) into chunk at element g.
__device__ inline void quant_store(const float (&v)[kPerThread], bool active,
                                   uint8_t* chunk, int64_t S, int64_t g,
                                   int lane_in_group) {
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < kPerThread; i++) m = fmaxf(m, fabsf(v[i]));
  m = group_absmax(m);
  __half scale_h = __float2half(m / 127.f);
  float scale = __half2float(scale_h);
  float inv = scale > 0.f ? 1.f / scale : 0.f;
  if (!active) return;
  uint32_t packed[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < kPerThread; i++) {
    int q = __float2int_rn(v[i] * inv);
    q = max(-127, min(127, q));
    packed[i / 4] |= (uint32_t)(uint8_t)(int8_t)q << (8 * (i % 4));
  }
  *reinterpret_cast<uint2*>(chunk + g) = make_uint2(packed[0], packed[1]);
  if (lane_in_group == 0)
    reinterpret_cast<__half*>(chunk + S)[g / kGroup] = scale_h;
}

__device__ inline void dequant_load(float (&v)[kPerThread],
                                    const uint8_t* chunk, int64_t S,
                                    int64_t g) {
  uint2 p = *reinterpret_cast<const uint2*>(chunk + g);
  float scale =
      __half2float(reinterpret_cast<const __half*>(chunk + S)[g / kGroup]);
  uint32_t w[2] = {p.x, p.y};
#pragma unroll
  for (int i = 0; i < kPerThread; i++)
    v[i] = (float)(int8_t)(uint8_t)(w[i / 4] >> (8 * (i % 4))) * scale;
}

__device__ inline void load_h8(float (&v)[kPerThread], const __half* src) {
  H8 h = *reinterpret_cast<const H8*>(src);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __half22float2(h.h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

// x[N] -> send[W chunks]
__global__ void __launch_bounds__(kBlock)
    quant_kernel(const __half* __restrict__ x, uint8_t* __restrict__ send,
                 int64_t N, int64_t S, int64_t CB) {
  int64_t t = (int64_t)blockIdx.x * kBlock + threadIdx.x;
  int64_t e = t * kPerThread;
  bool active = e < N;
  float v[kPerThread] = {};
  if (active) load_h8(v, x + e);
  int64_t k = active ? e / S : 0;
  quant_store(v, active, send + k * CB, S, e - k * S,
              threadIdx.x % kThreadsPerGroup);
}

// Owner reduce: own fp16 segment + W-1 received chunks -> requantized chunk.
__global__ void __launch_bounds__(kBlock)
    reduce_kernel(const __half* __restrict__ x,
                  const uint8_t* __restrict__ recv, uint8_t* __restrict__ seg,
                  int64_t S, int64_t CB, int rank, int W) {
  int64_t t = (int64_t)blockIdx.x * kBlock + threadIdx.x;
  int64_t g = t * kPerThread;
  bool active = g < S;
  float acc[kPerThread] = {};
  if (active) {
    load_h8(acc, x + (int64_t)rank * S + g);
    for (int p = 0; p < W; p++) {
      if (p == rank) continue;
      float v[kPerThread];
      dequant_load(v, recv + p * CB, S, g);
#pragma unroll
      for (int i = 0; i < kPerThread; i++) acc[i] += v[i];
    }
  }
  quant_store(acc, active, seg, S, g, threadIdx.x % kThreadsPerGroup);
}

// gathered[W chunks] -> out[N]
__global__ void __launch_bounds__(kBlock)
    dequant_kernel(const uint8_t* __restrict__ gathered,
                   __half* __restrict__ out, int64_t N, int64_t S, int64_t CB) {
  int64_t t = (int64_t)blockIdx.x * kBlock + threadIdx.x;
  int64_t e = t * kPerThread;
  if (e >= N) return;
  int64_t k = e / S;
  float v[kPerThread];
  dequant_load(v, gathered + k * CB, S, e - k * S);
  H8 h;
#pragma unroll
  for (int i = 0; i < 4; i++)
    h.h[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<H8*>(out + e) = h;
}

inline int64_t grid_for(int64_t elems) {
  return (elems / kPerThread + kBlock - 1) / kBlock;
}

}  // namespace int8ar

// INT6 with error feedback. A chunk is S * 3 / 4 bytes of packed 6-bit codes
// followed by S / 32 fp16 scales. The scale is the signed absmax / -32, so the
// largest value of a group lands exactly on -32. Each thread packs 16 values
// into 12 bytes; two threads form a group of 32.
namespace int6ar {

constexpr int kGroup = 32;
constexpr int kPerThread = 16;
constexpr int kBlock = 256;
constexpr int64_t kChunkAlign = 256;

__host__ __device__ inline int64_t chunk_bytes(int64_t S) {
  int64_t b = S * 3 / 4 + (S / kGroup) * 2;
  return (b + kChunkAlign - 1) / kChunkAlign * kChunkAlign;
}

__device__ inline void load16(float (&v)[kPerThread], const __half* src) {
  const uint4* p = reinterpret_cast<const uint4*>(src);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    uint4 u = p[j];
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = __half22float2(h[i]);
      v[8 * j + 2 * i] = f.x;
      v[8 * j + 2 * i + 1] = f.y;
    }
  }
}

__device__ inline void store16(__half* dst, const float (&v)[kPerThread]) {
  uint4* p = reinterpret_cast<uint4*>(dst);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    uint4 u;
    __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; i++)
      h[i] = __floats2half2_rn(v[8 * j + 2 * i], v[8 * j + 2 * i + 1]);
    p[j] = u;
  }
}

// Quantize v in place to its dequantized value; writes codes and scale.
// Both lanes of a group must call it (shuffle).
__device__ inline void quant_store(float (&v)[kPerThread], bool active,
                                   uint8_t* chunk, int64_t S, int64_t g,
                                   int lane) {
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < kPerThread; i++)
    if (fabsf(v[i]) > fabsf(m)) m = v[i];
  float o = __shfl_xor(m, 1);
  // first maximum in group order wins, as argmax does
  if (lane == 0 ? fabsf(o) > fabsf(m) : fabsf(o) >= fabsf(m)) m = o;
  __half dec_h = __float2half(m / -32.f);
  float dec = __half2float(dec_h);
  uint32_t w[3] = {0u, 0u, 0u};
#pragma unroll
  for (int i = 0; i < kPerThread; i++) {
    int q = 0;
    if (dec != 0.f) q = max(-32, min(31, __float2int_rn(v[i] / dec)));
    v[i] = (float)q * dec;
    uint32_t c = (uint32_t)(q & 63);
    int bit = 6 * i;
    w[bit / 32] |= c << (bit % 32);
    if (bit % 32 > 26) w[bit / 32 + 1] |= c >> (32 - bit % 32);
  }
  if (!active) return;
  uint32_t* dst = reinterpret_cast<uint32_t*>(chunk + g * 3 / 4);
  dst[0] = w[0];
  dst[1] = w[1];
  dst[2] = w[2];
  if (lane == 0)
    reinterpret_cast<__half*>(chunk + S * 3 / 4)[g / kGroup] = dec_h;
}

__device__ inline void dequant_load(float (&v)[kPerThread],
                                    const uint8_t* chunk, int64_t S,
                                    int64_t g) {
  const uint32_t* src = reinterpret_cast<const uint32_t*>(chunk + g * 3 / 4);
  uint32_t w[3] = {src[0], src[1], src[2]};
  float dec = __half2float(
      reinterpret_cast<const __half*>(chunk + S * 3 / 4)[g / kGroup]);
#pragma unroll
  for (int i = 0; i < kPerThread; i++) {
    int bit = 6 * i;
    uint32_t c = w[bit / 32] >> (bit % 32);
    if (bit % 32 > 26) c |= w[bit / 32 + 1] << (32 - bit % 32);
    int q = (int)(c << 26) >> 26;
    v[i] = (float)q * dec;
  }
}

// x[N] (+ carry) -> send[W chunks]; the own segment is not sent.
__global__ void __launch_bounds__(kBlock)
    quant_kernel(const __half* __restrict__ x, uint8_t* __restrict__ send,
                 __half* __restrict__ carry, int read_carry, int64_t N,
                 int64_t S, int64_t CB, int rank) {
  int64_t t = (int64_t)blockIdx.x * kBlock + threadIdx.x;
  int64_t e = t * kPerThread;
  int64_t k = e < N ? e / S : rank;
  bool active = e < N && k != rank;  // uniform per group: S % 32 == 0
  float v[kPerThread] = {};
  if (active) {
    load16(v, x + e);
    if (read_carry) {
      float c[kPerThread];
      load16(c, carry + e);
#pragma unroll
      for (int i = 0; i < kPerThread; i++) v[i] += c[i];
    }
  }
  float d[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; i++) d[i] = v[i];
  quant_store(d, active, send + k * CB, S, e - k * S, threadIdx.x & 1);
  if (active) {
#pragma unroll
    for (int i = 0; i < kPerThread; i++) d[i] = v[i] - d[i];
    store16(carry + e, d);
  }
}

// Owner: own fp16 segment + W-1 dequantized chunks (+ carry) -> requantized.
__global__ void __launch_bounds__(kBlock)
    reduce_kernel(const __half* __restrict__ x,
                  const uint8_t* __restrict__ recv, uint8_t* __restrict__ seg,
                  __half* __restrict__ carry, int read_carry, int64_t S,
                  int64_t CB, int rank, int W) {
  int64_t t = (int64_t)blockIdx.x * kBlock + threadIdx.x;
  int64_t g = t * kPerThread;
  bool active = g < S;
  float acc[kPerThread] = {};
  if (active) {
    load16(acc, x + (int64_t)rank * S + g);
    for (int p = 0; p < W; p++) {
      if (p == rank) continue;
      float v[kPerThread];
      dequant_load(v, recv + p * CB, S, g);
#pragma unroll
      for (int i = 0; i < kPerThread; i++) acc[i] += v[i];
    }
    if (read_carry) {
      float c[kPerThread];
      load16(c, carry + g);
#pragma unroll
      for (int i = 0; i < kPerThread; i++) acc[i] += c[i];
    }
  }
  float d[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; i++) d[i] = acc[i];
  quant_store(d, active, seg, S, g, threadIdx.x & 1);
  if (active) {
#pragma unroll
    for (int i = 0; i < kPerThread; i++) d[i] = acc[i] - d[i];
    store16(carry + g, d);
  }
}

__global__ void __launch_bounds__(kBlock)
    dequant_kernel(const uint8_t* __restrict__ gathered,
                   __half* __restrict__ out, int64_t N, int64_t S, int64_t CB) {
  int64_t t = (int64_t)blockIdx.x * kBlock + threadIdx.x;
  int64_t e = t * kPerThread;
  if (e >= N) return;
  int64_t k = e / S;
  float v[kPerThread];
  dequant_load(v, gathered + k * CB, S, e - k * S);
  store16(out + e, v);
}

inline int64_t grid_for(int64_t elems) {
  return (elems / kPerThread + kBlock - 1) / kBlock;
}

}  // namespace int6ar

int64_t int8_chunk_bytes(int64_t S) { return int8ar::chunk_bytes(S); }

void int8_quant(torch::Tensor x, torch::Tensor send, int64_t world_size) {
  const c10::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
  int64_t N = x.numel(), S = N / world_size, CB = int8ar::chunk_bytes(S);
  TORCH_CHECK(x.scalar_type() == at::kHalf && x.is_contiguous());
  TORCH_CHECK(S % int8ar::kGroup == 0 && S * world_size == N);
  TORCH_CHECK(send.numel() >= world_size * CB);
  auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  hipLaunchKernelGGL(int8ar::quant_kernel, dim3(int8ar::grid_for(N)),
                     dim3(int8ar::kBlock), 0, stream,
                     reinterpret_cast<const __half*>(x.data_ptr()),
                     send.data_ptr<uint8_t>(), N, S, CB);
}

void int8_reduce(torch::Tensor x, torch::Tensor recv, torch::Tensor seg,
                 int64_t rank, int64_t world_size) {
  const c10::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
  int64_t N = x.numel(), S = N / world_size, CB = int8ar::chunk_bytes(S);
  TORCH_CHECK(recv.numel() >= world_size * CB && seg.numel() >= CB);
  auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  hipLaunchKernelGGL(int8ar::reduce_kernel, dim3(int8ar::grid_for(S)),
                     dim3(int8ar::kBlock), 0, stream,
                     reinterpret_cast<const __half*>(x.data_ptr()),
                     recv.data_ptr<uint8_t>(), seg.data_ptr<uint8_t>(), S, CB,
                     (int)rank, (int)world_size);
}

void int8_dequant(torch::Tensor gathered, torch::Tensor out,
                  int64_t world_size) {
  const c10::hip::OptionalHIPGuardMasqueradingAsCUDA guard(out.device());
  int64_t N = out.numel(), S = N / world_size, CB = int8ar::chunk_bytes(S);
  TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous());
  TORCH_CHECK(gathered.numel() >= world_size * CB);
  auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  hipLaunchKernelGGL(int8ar::dequant_kernel, dim3(int8ar::grid_for(N)),
                     dim3(int8ar::kBlock), 0, stream,
                     gathered.data_ptr<uint8_t>(),
                     reinterpret_cast<__half*>(out.data_ptr()), N, S, CB);
}

int64_t int6_chunk_bytes(int64_t S) { return int6ar::chunk_bytes(S); }

void int6_quant(torch::Tensor x, torch::Tensor send, torch::Tensor carry,
                bool read_carry, int64_t rank, int64_t world_size) {
  const c10::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
  int64_t N = x.numel(), S = N / world_size, CB = int6ar::chunk_bytes(S);
  TORCH_CHECK(x.scalar_type() == at::kHalf && x.is_contiguous());
  TORCH_CHECK(carry.scalar_type() == at::kHalf && carry.numel() >= N);
  TORCH_CHECK(S % int6ar::kGroup == 0 && S * world_size == N);
  TORCH_CHECK(send.numel() >= world_size * CB);
  auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  hipLaunchKernelGGL(
      int6ar::quant_kernel, dim3(int6ar::grid_for(N)), dim3(int6ar::kBlock), 0,
      stream, reinterpret_cast<const __half*>(x.data_ptr()),
      send.data_ptr<uint8_t>(), reinterpret_cast<__half*>(carry.data_ptr()),
      (int)read_carry, N, S, CB, (int)rank);
}

void int6_reduce(torch::Tensor x, torch::Tensor recv, torch::Tensor seg,
                 torch::Tensor carry, bool read_carry, int64_t rank,
                 int64_t world_size) {
  const c10::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
  int64_t N = x.numel(), S = N / world_size, CB = int6ar::chunk_bytes(S);
  TORCH_CHECK(recv.numel() >= world_size * CB && seg.numel() >= CB);
  TORCH_CHECK(carry.scalar_type() == at::kHalf && carry.numel() >= S);
  auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  hipLaunchKernelGGL(int6ar::reduce_kernel, dim3(int6ar::grid_for(S)),
                     dim3(int6ar::kBlock), 0, stream,
                     reinterpret_cast<const __half*>(x.data_ptr()),
                     recv.data_ptr<uint8_t>(), seg.data_ptr<uint8_t>(),
                     reinterpret_cast<__half*>(carry.data_ptr()),
                     (int)read_carry, S, CB, (int)rank, (int)world_size);
}

void int6_dequant(torch::Tensor gathered, torch::Tensor out,
                  int64_t world_size) {
  const c10::hip::OptionalHIPGuardMasqueradingAsCUDA guard(out.device());
  int64_t N = out.numel(), S = N / world_size, CB = int6ar::chunk_bytes(S);
  TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous());
  TORCH_CHECK(gathered.numel() >= world_size * CB);
  auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  hipLaunchKernelGGL(int6ar::dequant_kernel, dim3(int6ar::grid_for(N)),
                     dim3(int6ar::kBlock), 0, stream,
                     gathered.data_ptr<uint8_t>(),
                     reinterpret_cast<__half*>(out.data_ptr()), N, S, CB);
}

TORCH_LIBRARY(_rocm_rccl_quant_ar, m) {
  m.def("int8_chunk_bytes", &int8_chunk_bytes);
  m.def("int8_quant(Tensor x, Tensor(a!) send, int world_size) -> ()");
  m.impl("int8_quant", torch::kCUDA, &int8_quant);
  m.def(
      "int8_reduce(Tensor x, Tensor recv, Tensor(a!) seg, int rank, int "
      "world_size) "
      "-> ()");
  m.impl("int8_reduce", torch::kCUDA, &int8_reduce);
  m.def("int8_dequant(Tensor gathered, Tensor(a!) out, int world_size) -> ()");
  m.impl("int8_dequant", torch::kCUDA, &int8_dequant);
  m.def("int6_chunk_bytes", &int6_chunk_bytes);
  m.def(
      "int6_quant(Tensor x, Tensor(a!) send, Tensor(b!) carry, bool "
      "read_carry, "
      "int rank, "
      "int world_size) -> ()");
  m.impl("int6_quant", torch::kCUDA, &int6_quant);
  m.def(
      "int6_reduce(Tensor x, Tensor recv, Tensor(a!) seg, Tensor(b!) carry, "
      "bool "
      "read_carry, "
      "int rank, int world_size) -> ()");
  m.impl("int6_reduce", torch::kCUDA, &int6_reduce);
  m.def("int6_dequant(Tensor gathered, Tensor(a!) out, int world_size) -> ()");
  m.impl("int6_dequant", torch::kCUDA, &int6_dequant);
}
