// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Target and draft vocabulary on gfx950. Preserve the native 80-column
// ownership, K stagger, MFMA order, BF16 conversion and READY/DONE protocol.
// The packed panel is step-major: step i of every (workgroup, wave) slice is
// one contiguous 3.75 MiB window, so all workgroups stream the same window.
// Each wave keeps two steps in flight (deeper rings over-subscribe the CU's
// memory queue), decodes step i+1 under the MFMAs of step i, and stages x
// and the escape table with direct-to-LDS loads. In the target, alternate
// workgroups keep three steps in flight: they take a larger share of HBM,
// finish first, and their xGMI stores drain while the others still compute.
// The others go to three steps once the first half is nearly done.
#include <hip/hip_runtime.h>
namespace {
using V = unsigned __attribute__((ext_vector_type(4)));
using F = float __attribute__((ext_vector_type(4)));
using B = __bf16 __attribute__((ext_vector_type(8)));
constexpr int K = 7168, N = 20480, P = 56, NT = 320, E = 512, S = 2;
// x lines staged before the loop. The rest are issued at step 2 and become
// visible at the barrier before step XH.
constexpr int XH = 48;
// Target ring depths: early workgroups FAST, late ones S, then FAST from LATE.
constexpr int FAST = 3, LATE = 32;
using U = unsigned;
#define DI __device__ __forceinline__
DI int row(int b, int w) {
  return w == 4 ? 16384 + (b % 8 * 32 + b / 8) * 16 : b * 64 + w * 16;
}
DI int kidx(int b, int i, int l) { return (3 * b + i) % P * 16 + (l >> 4); }
DI U perm(U a, U b, U c) { return __builtin_amdgcn_perm(a, b, c); }
// An eight-word fragment stores eight literal low bytes. Each high byte
// contributes three bits of unsigned offset plus the sign. The bit masks
// 0x87 and rotl(0x87,4) in every byte are disjoint. Zero in the packed
// high plane reserves an index into the tile's original BF16 fragments.
DI V decode(U z, U lo, U hi, U db) {
  U p = (z & 0x87878787u) + db;
  U q = (((z >> 4) | (z << 28)) & 0x87878787u) + db;
  return V{perm(p, lo, 0x05010400), perm(p, lo, 0x07030602),
           perm(q, hi, 0x05010400), perm(q, hi, 0x07030602)};
}
// Step i of (workgroup b, wave w) holds three 1 KiB planes (z, lo, hi).
constexpr long STEP = 256L * 5 * 3 * 64;  // V per step
constexpr long PLANE = 64;                // V per plane
DI long wave_base(int b, int w) { return ((long)b * 5 + w) * 3 * 64; }
DI long offset(int b, int t, int i) {
  return wave_base(b, t >> 6) + i * STEP + (t & 63);
}
__global__ void encode(const V* x, V* nf, V* ex, U* counts, U base) {
  int b = blockIdx.x, i = blockIdx.y, t = threadIdx.x;
  int r = row(b, t / 64) + t % 16;
  V m, a, c;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    V y = x[r * (K / 8) + kidx(b, i, t % 64) + 4 * j];
    U s = 0, lo = 0, hi = 0;
    bool ok = true;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      U val = (y[k / 2] >> ((k % 2) * 16)) & 65535;
      U h = ((val >> 8) & 127u) - base;
      ok &= h <= 7;
      U code = (h & 7) | ((val >> 8) & 128);
      U d = ((k % 4) * 8 + (k / 4) * 4);
      s |= __builtin_rotateleft32(code, d);
      if (k < 4)
        lo |= (val & 255) << (k * 8);
      else
        hi |= (val & 255) << ((k - 4) * 8);
    }
    if (!ok || !s) {
      U idx = atomicAdd(&counts[b], 1);
      if (idx < E) ex[b * E + idx] = y;
      s = hi = 0;
      lo = idx;
    }
    m[j] = s;
    a[j] = lo;
    c[j] = hi;
  }
  long out = offset(b, t, i);
  nf[out] = m;
  nf[out + PLANE] = a;
  nf[out + 2 * PLANE] = c;
}
__global__ void verify(const V* x, const V* nf, const V* ex, U* mismatches,
                       U base) {
  int b = blockIdx.x, t = threadIdx.x, i = blockIdx.y;
  int r = row(b, t / 64) + t % 16;
  long n = offset(b, t, i);
  V z = nf[n], lo = nf[n + PLANE], hi = nf[n + 2 * PLANE];
  for (int j = 0; j < 4; j++) {
    V y = x[r * (K / 8) + kidx(b, i, t % 64) + 4 * j];
    V v = z[j] ? decode(z[j], lo[j], hi[j], base * 0x01010101u)
               : ex[b * E + (lo[j] & (E - 1))];
    if (__builtin_reduce_or(v ^ y)) atomicAdd(mismatches, 1u);
  }
}

// Four consecutive K fragments for one 16-column output panel.
struct Batch {
  V w[3];
};
// This wave's 56 steps. The step offset is scalar; nt loads.
struct Stream {
  __amdgpu_buffer_rsrc_t rsrc;
  int lane16;
  DI Batch fetch(int i) const {
    Batch p;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      auto r = __builtin_amdgcn_raw_buffer_load_b128(
          rsrc, lane16 + j * (int)(PLANE * 16), (int)(i * STEP * 16), 2);
      p.w[j] = V{r[0], r[1], r[2], r[3]};
    }
    return p;
  }
};

typedef __attribute__((address_space(3))) void* LdsPtr;
typedef __attribute__((address_space(1))) void* GlobPtr;
// Each lane's 16 bytes land at the wave's LDS base + 16 * lane.
DI void dma16(const void* src, void* lds_wave_base) {
  __builtin_amdgcn_global_load_lds((GlobPtr)src, (LdsPtr)lds_wave_base, 16, 0,
                                   0);
}
template <int n>
DI void wait_vm() {
  static_assert(n >= 0 && n < 64);
  __builtin_amdgcn_s_waitcnt((n & 15) | (7 << 4) | (15 << 8) |
                             ((n >> 4) << 14));
}

using H4 = __bf16 __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
DI U poll(const U* a) {
  U v;
  asm volatile("global_load_dword %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=v"(v)
               : "v"(a)
               : "memory");
  return v;
}
// The compiler cannot see a multi-dword VMEM store inside inline asm.
// Hold the payload registers for two cycles. Immediate reuse of v[6:7]
// corrupted odd destinations with the gfx950 compiler used for this path.
DI void send(U* a, V v) {
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(a),
               "v"(v)
               : "memory");
}
DI void send(U* a, U v) {
  asm volatile("global_store_dword %0, %1, off sc0 sc1" ::"v"(a), "v"(v)
               : "memory");
}
DI void drain() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
DI void wait_all(U* a, U goal) {
#pragma unroll 1
  for (U i = 0; i <= (1 << 20); i++) {
    if (__all(poll(a) == goal)) return;
    __builtin_amdgcn_s_sleep(1);
  }
  __builtin_trap();
}
// Escapes at LDS 0 (one-VALU escape address), x after, publish tiles last.
DI V* lds_all() {
  __shared__ V lds[E + K + 8 * 11 + 20];
  return lds;
}
DI U load_sys(const U* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
// Each of the first four waves writes two independent destinations.
// The stream has already published this rank's READY epoch (own0, loaded at
// launch). A peer's READY epoch cannot pass it before this rank's DONE, so a
// launch-time match needs no poll. No workgroup waits on DONE until its
// sending waves have published their own results; the DONE stores complete
// with the kernel.
DI void publish(U** peers, U* flags, int rank, F c, U own0, U peer0) {
  constexpr int DONE = 64, DATA = 4352;
  const int t = threadIdx.x, w = t / 64, l = t % 64, b = blockIdx.x;
  V* tiles = lds_all() + E + K;
  U *a = peers[(2 * w) % 8], *b1 = peers[(2 * w + 1) % 8];
  U goal = __builtin_amdgcn_readfirstlane(own0);
  if (l % 16 < 8) {
    H4 f = __builtin_convertvector(c, H4);
    auto dst = reinterpret_cast<U2*>(tiles);
    dst[(l % 16) * 22 + w * 4 + l / 16] = (U2)f;
  }
  __syncthreads();
  if (w < 4) {
    int row = l / 8, off = l % 8;
    auto data0 = tiles[row * 11 + off];
    auto data1 = reinterpret_cast<U*>(tiles + row * 11 + 8)[off];
    if (!__all(peer0 == goal))
      wait_all(flags + 2 * w + (l & 1), goal);
    int at = DATA + row * (N / 2 * 8) + rank * (N / 2);
    int pos0 = at + b * 32 + 4 * off;
    int pos1 = at + 8192 + (b % 8 * 32 + b / 8) * 8 + off;
    send(a + pos0, data0);
    send(a + pos1, data1);
    send(b1 + pos0, data0);
    send(b1 + pos1, data1);
    drain();
    if (l == 0) {
      send(a + DONE + rank * 256 + b, goal);
      send(b1 + DONE + rank * 256 + b, goal);
    }
  }
  if (b < 16 && w < 2) wait_all(flags + DONE + 128 * b + t, goal);
}

// x lines [l0, l1) of this workgroup's K order (line l holds K chunk
// (l + rot) % P) in the MFMA B layout line * 128 + group * 8 + row. Waves
// 0-3 issue one half line (1 KiB) per instruction; the fifth wave shares a
// SIMD with one of them.
template <bool Draft>
DI void x_lines(const V* __restrict__ x, V* xs, int rot, int wave, int lane,
                int l0, int l1) {
  const int c0 = l0 * 2, c1 = l1 * 2;
  if (wave >= 4) return;
  int r = lane & 7;
  // A seven-row draft never stores MFMA column 7: feed it row 0.
  if (Draft && r == 7) r = 0;
  const int lo0 = r * (K / 8) + (lane >> 3);
  const int wv = __builtin_amdgcn_readfirstlane(wave);
#pragma unroll
  for (int k = 0; k < 28; k++) {
    const int chunk = c0 + wv + 4 * k;
    if (chunk < c1) {
      int l2 = (chunk >> 1) + rot;
      l2 = l2 >= P ? l2 - P : l2;
      const V* src = x + l2 * 16 + (chunk & 1) * 8;
      dma16(src + lo0, xs + chunk * 64);
    }
  }
}

// SS steps in flight, SS2 from step KSW on. Step j lives in ring slot j % R.
template <bool Draft, int SS = S, int KSW = P, int SS2 = SS>
DI F project(const V* __restrict__ x, const V* __restrict__ w,
             const V* __restrict__ ex, U d) {
  constexpr int R = SS2 > SS ? SS2 : SS;
  const int b = blockIdx.x, t = threadIdx.x, wave = t / 64, lane = t % 64;
  V* const local = lds_all();
  V* const xs = local + E;
  const int rot = (b * 3) % P;
  Stream st;
  {
    const V* wb = w + wave_base(b, __builtin_amdgcn_readfirstlane(wave));
    st.rsrc = __builtin_amdgcn_make_buffer_rsrc((void*)wb, 0, 0x7fffffff,
                                                0x00020000);
    st.lane16 = lane * 16;
  }
  Batch p[R];
  x_lines<Draft>(x, xs, rot, wave, lane, 0, XH);
  if (wave < 4) {
    dma16(ex + b * E + wave * 64 + lane, local + wave * 64);
    dma16(ex + b * E + (wave + 4) * 64 + lane, local + (wave + 4) * 64);
  }
#pragma unroll
  for (int i = 0; i < SS; i++) p[i % R] = st.fetch(i);
  // Loads complete in order: only the weight steps may still be in flight.
  wait_vm<3 * SS>();
  __syncthreads();
  F c = {};
  const int xo = (lane % 8) + ((lane >> 4) & 3) * 8;
  // stage(i): x fragments, decode and (exec-masked, in place) escape reads of
  // step i, then reuse its registers for step i + S. The x lines issued at
  // step 2 completed before step 2 + S was decoded.
  auto stage = [&](V* aa, V* vv, int i) {
    Batch& q = p[i % R];
    if (i == XH) __syncthreads();
    // The fifth wave shares a SIMD; keep it within 14 steps of the others.
    if (i % 14 == 0 && i > 0 && i != XH) __builtin_amdgcn_s_barrier();
#pragma unroll
    for (int j = 0; j < 4; j++) aa[j] = xs[(i * 4 + j) * 32 + xo];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vv[j] = decode(q.w[0][j], q.w[1][j], q.w[2][j], d);
      // The pack admits at most E escapes per workgroup.
      if (q.w[0][j] == 0) vv[j] = local[q.w[1][j]];
    }
    if (i == 2) x_lines<Draft>(x, xs, rot, wave, lane, XH, P);
    if (i == KSW && SS2 > SS) {
      // Deepen: steps i + SS .. i + SS2 go to slots of decoded steps.
#pragma unroll
      for (int k = SS; k <= SS2; k++)
        if (i + k < P) p[(i + k) % R] = st.fetch(i + k);
    } else if (i < KSW) {
      if (i + SS < P) p[(i + SS) % R] = st.fetch(i + SS);
    } else {
      if (i + SS2 < P) p[(i + SS2) % R] = st.fetch(i + SS2);
    }
  };
  V a[4], v[4];
  stage(a, v, 0);
  if constexpr (KSW < P) {
    auto iter = [&](int i) {
      V an[4], vn[4];
      if (i + 1 < P) stage(an, vn, i + 1);
#pragma unroll
      for (int j = 0; j < 4; j++)
        c = __builtin_amdgcn_mfma_f32_16x16x32_bf16((B)v[j], (B)a[j], c, 0, 0,
                                                    0);
      if (i + 1 < P) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          a[j] = an[j];
          v[j] = vn[j];
        }
      }
    };
    // Two loops keep each under the full-unroll threshold.
#pragma unroll
    for (int i = 0; i < KSW - 1; i++) iter(i);
#pragma unroll
    for (int i = KSW - 1; i < P; i++) iter(i);
  } else {
#pragma unroll
    for (int i = 0; i < P; i++) {
      V an[4], vn[4];
      if (i + 1 < P) stage(an, vn, i + 1);
#pragma unroll
      for (int j = 0; j < 4; j++)
        c = __builtin_amdgcn_mfma_f32_16x16x32_bf16((B)v[j], (B)a[j], c, 0, 0,
                                                    0);
      if (i + 1 < P) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          a[j] = an[j];
          v[j] = vn[j];
        }
      }
    }
  }
  asm volatile("" : "+v"(c));
  return c;
}

__global__ __launch_bounds__(320) void k3_nf12_head_s8_fan(
    const V* x, const V* w, const V* ex, U** peers, U* flags, int rank, U d) {
  U own0 = 0, peer0 = 0;
  {
    const int wv = threadIdx.x / 64;
    own0 = load_sys(flags + rank);
    if (wv < 4) peer0 = load_sys(flags + 2 * wv + (threadIdx.x & 1));
  }
  // Alternate workgroups of each XCD (b % 8) finish first.
  F c = blockIdx.x / 8 % 2 == 0 ? project<false, FAST>(x, w, ex, d)
                                : project<false, S, LATE, FAST>(x, w, ex, d);
  publish(peers, flags, rank, c, own0, peer0);
}

// K31_HEAD_LOCAL: no cross-rank traffic. Wave 0 writes this rank's own 80-column tile into its own
// (peer-region) buffer with plain stores; the consumer (verify on the rank's own shard) runs after the
// launch. No READY epoch, no DONE words, no polling.
DI void publish_local(U* own, int rank, F c, float* stat) {
  constexpr int DATA = 4352;
  const int t = threadIdx.x, w = t / 64, l = t % 64, b = blockIdx.x;
  V* tiles = lds_all() + E + K;
  float* sm = reinterpret_cast<float*>(tiles + 8 * 11);  // [5 waves][8 tokens][2] (after the 88 tile words)
  H4 f = __builtin_convertvector(c, H4);
  if (l % 16 < 8) {
    auto dst = reinterpret_cast<U2*>(tiles);
    dst[(l % 16) * 22 + w * 4 + l / 16] = (U2)f;
  }
  if (stat != nullptr) {
    // this lane's 4 BF16-rounded logits of token l % 16 (tokens 8..15 are MFMA padding)
    float x0 = (float)f[0], x1 = (float)f[1], x2 = (float)f[2], x3 = (float)f[3];
    float m = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
    float s = __expf(x0 - m) + __expf(x1 - m) + __expf(x2 - m) + __expf(x3 - m);
    if ((l & 15) >= 8) { m = -INFINITY; s = 0.f; }
#pragma unroll
    for (int d = 16; d <= 32; d <<= 1) {
      float m2 = __shfl_xor(m, d, 64), s2 = __shfl_xor(s, d, 64);
      float mm = fmaxf(m, m2);
      s = (m > -INFINITY ? s * __expf(m - mm) : 0.f) + (m2 > -INFINITY ? s2 * __expf(m2 - mm) : 0.f);
      m = mm;
    }
    if (l < 8) {
      sm[(w * 8 + l) * 2] = m;
      sm[(w * 8 + l) * 2 + 1] = s;
    }
  }
  __syncthreads();
  if (w == 0) {
    int row = l / 8, off = l % 8;
    auto data0 = tiles[row * 11 + off];
    auto data1 = reinterpret_cast<U*>(tiles + row * 11 + 8)[off];
    int at = DATA + row * (N / 2 * 8) + rank * (N / 2);
    int pos0 = at + b * 32 + 4 * off;
    int pos1 = at + 8192 + (b % 8 * 32 + b / 8) * 8 + off;
    *reinterpret_cast<V*>(own + pos0) = data0;
    own[pos1] = data1;
  }
  if (stat != nullptr && w == 1 && l < 8) {
    // merge the 5 waves' (max, sum exp) of token l
    float m = -INFINITY, s = 0.f;
#pragma unroll
    for (int k = 0; k < 5; k++) {
      float mk = sm[(k * 8 + l) * 2], sk = sm[(k * 8 + l) * 2 + 1];
      float mm = fmaxf(m, mk);
      s = (m > -INFINITY ? s * __expf(m - mm) : 0.f) + (mk > -INFINITY ? sk * __expf(mk - mm) : 0.f);
      m = mm;
    }
    stat[(b * 8 + l) * 2] = m;
    stat[(b * 8 + l) * 2 + 1] = s;
  }
}

__global__ __launch_bounds__(320) void k3_nf12_head_s8_local(
    const V* x, const V* w, const V* ex, U** peers, int rank, U d, float* stat) {
  F c = project<false>(x, w, ex, d);
  publish_local(peers[rank], rank, c, stat);
}

__global__ __launch_bounds__(320) void k3_nf12_draft_s7(const V* x, const V* w,
                                                        const V* ex, U2* output,
                                                        U d) {
  F c = project<true>(x, w, ex, d);
  // The Markov sampler consumes only this rank's seven local rows.
  int t = threadIdx.x, lane = t % 64, b = blockIdx.x;
  if (lane % 16 < 7) {
    H4 f = __builtin_convertvector(c, H4);
    output[(lane % 16) * (N / 4) + row(b, t / 64) / 4 + lane / 16] = (U2)f;
  }
}
}  // namespace

extern "C" int k31_nf12_pack(const V* x, V* nf, V* ex, U* counts, U* bad,
                             U base, hipStream_t s) {
  encode<<<dim3(256, P), 320, 0, s>>>(x, nf, ex, counts, base);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  verify<<<dim3(256, P), 320, 0, s>>>(x, nf, ex, bad, base);
  return hipGetLastError();
}

extern "C" int k31_nf12_project(const V* x, const V* nf, const V* ex, U** peers,
                                U* flags, int rank, U base, hipStream_t s) {
  k3_nf12_head_s8_fan<<<256, 320, 0, s>>>(x, nf, ex, peers, flags, rank,
                                          base * 0x01010101u);
  return hipGetLastError();
}

extern "C" int k31_nf12_project_local(const V* x, const V* nf, const V* ex, U** peers, int rank,
                                      U base, hipStream_t s) {
  k3_nf12_head_s8_local<<<256, 320, 0, s>>>(x, nf, ex, peers, rank, base * 0x01010101u, nullptr);
  return hipGetLastError();
}

// With the per-CTA statistics: stat[(cta * 8 + token) * 2] = max, [+ 1] = sum exp(x - max) of the
// CTA's 80 BF16-rounded logits of that token.
extern "C" int k31_nf12_project_local_stats(const V* x, const V* nf, const V* ex, U** peers, int rank,
                                            U base, float* stat, hipStream_t s) {
  k3_nf12_head_s8_local<<<256, 320, 0, s>>>(x, nf, ex, peers, rank, base * 0x01010101u, stat);
  return hipGetLastError();
}

extern "C" int k31_nf12_draft(const V* x, const V* nf, const V* ex, U2* output,
                              U base, hipStream_t s) {
  k3_nf12_draft_s7<<<256, 320, 0, s>>>(x, nf, ex, output, base * 0x01010101u);
  return hipGetLastError();
}
