// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// One persistent two-CTA cluster per list pair. Masked tails stay on this grid.
// Warp group 0 stages operands and scales; groups 1 and 2 alternate tiles.
using U = unsigned;
using L = unsigned long long;
using H = unsigned short;
#define D __device__ __forceinline__
constexpr int K = DOWN ? 704 : 2816, N = DOWN ? 2816 : 1408;
constexpr int STEP = DOWN ? 64 : 128, NK = K / STEP;
struct __align__(64) Map {
  L data[16];
};
struct Maps {
  Map x32, x64, x128, x192, w, whalf;
};
struct Tile {
  int row, wc, col, v, mc, first, last, visit;
};
struct List {
  int start, size, pad[2];
};
#if DOWN
// Preserve the global record ABI and the 3584-byte shared allocation.
// Only row and wc can exceed 16 bits. Each CTA owns at most 224 turns.
struct Compact {
  int row, wc;
  H col, visit;
  unsigned char v, mc, first, last;
  D void operator=(Tile t) {
    row = t.row;
    wc = t.wc;
    col = t.col;
    visit = t.visit;
    v = t.v;
    mc = t.mc;
    first = t.first;
    last = t.last;
  }
  D operator Tile() const { return {row, wc, col, v, mc, first, last, visit}; }
};
static_assert(DOWN && sizeof(Compact) == 16 && HEIGHT <= 255, "long list ABI");
#endif
struct Shared {
  unsigned char x[S][HEIGHT * STEP], w[S][WIDTH * STEP];
  float sc[2][HEIGHT + WIDTH];
#if DOWN
  Compact ts[224];
#else
  Tile ts[112];
#endif
  L wf[S], we[S];
#if DOWN
  L xf[NK], xe[NK];
#endif
  L turn[2], sf[2], se[2];
};
static_assert(sizeof(Tile) == 32 && sizeof(Map) == 128 && sizeof(Maps) == 768,
              "map ABI");
static_assert(sizeof(Shared) == SHARED_BYTES && SHARED_BYTES <= 227 * 1024,
              "shared storage");
D U addr(const void* p) { return (U)__cvta_generic_to_shared(p); }
D L descriptor(const void* p) {
  return (L(DOWN ? 2 : 1) << 62) | (L(STEP / 2) << 32) | (L(1) << 16) |
         ((addr(p) & 0x3ffffu) >> 4);
}
D void init(L& b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr(&b)), "r"(n)
               : "memory");
}
D void arrive(L& b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr(&b))
               : "memory");
}
template <bool All = false>
D void wait(L& b, int phase) {
  U ok;
  do {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
        " selp.u32 %0, 1, 0, p; }"
        : "=r"(ok)
        : "r"(addr(&b)), "r"(phase & 1)
        : "memory");
    if constexpr (All) ok = __all_sync(0xffffffffu, ok);
  } while (!ok);
}
D void expect(L& b, int bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr(&b)),
      "r"(bytes)
      : "memory");
}
D void request(const Map* map, U dst, int k, int row, L& b, bool mc) {
  if (mc) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::"
        "bytes.multicast::cluster"
        " [%0], [%1, {%2,%3}], [%4], %5;" ::"r"(dst),
        "l"(map), "r"(k), "r"(row), "r"(addr(&b)), "h"(H(3))
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::"
        "bytes"
        " [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),
        "l"(map), "r"(k), "r"(row), "r"(addr(&b))
        : "memory");
  }
}
D void activation(const Maps& maps, Tile t, U dst, int j, L& b, bool mc) {
  int box = ((t.v + 63) / 64 * 64) >> int(mc);
  int offset = mc ? (blockIdx.x & 1) * box : 0;
  const Map* map = box == 32    ? &maps.x32
                   : box == 64  ? &maps.x64
                   : box == 128 ? &maps.x128
                                : &maps.x192;
  request(map, dst + offset * STEP, j * STEP, t.row + offset, b, mc);
}
D void load_w(Shared& s, const Maps& maps, int count) {
  const int rank = blockIdx.x & 1;
  for (int i = 0; i < count; ++i) {
    Tile t = s.ts[i];
#pragma unroll 1
    for (int j = 0; j < NK; ++j) {
#if DOWN
      int slot = j;
      if (i) wait(s.we[j], i - 1);
#else
      int pos = i * NK + j, slot = pos % S;
      if (pos >= S) wait(s.we[slot], pos / S - 1);
#endif
      L& b = s.wf[slot];
      expect(b, STEP * (WIDTH + (DOWN ? 0 : (t.v + 63) / 64 * 64)));
      // Both ranks must have observed empty before either can
      // retire another slot, including private W on an odd row.
      asm volatile(
          "{ .reg .b32 p; mapa.shared::cluster.u32 p, %0, %1;"
          " mbarrier.arrive.shared::cluster.b64 _, [p]; }" ::"r"(addr(&b)),
          "r"(rank ^ 1)
          : "memory");
      bool mc = t.mc == 2;
      int delta = mc ? rank * (WIDTH / 2) : 0;
      request(mc ? &maps.whalf : &maps.w, addr(s.w[slot]) + delta * STEP,
              j * STEP, t.wc + delta, b, mc);
      if (!DOWN) activation(maps, t, addr(s.x[slot]), j, b, t.mc == 1);
    }
  }
}
#if DOWN
D void load_x(Shared& s, const Maps& maps, int count) {
  for (int i = 0; i < count; ++i) {
    Tile t = s.ts[i];
    if (!t.first) continue;
  #pragma unroll 1
    for (int j = 0; j < NK; ++j) {
      if (t.visit) wait(s.xe[j], t.visit - 1);
      expect(s.xf[j], STEP * ((t.v + 63) / 64 * 64));
      activation(maps, t, addr(s.x[j]), j, s.xf[j], false);
    }
  }
}
#endif
D void scales(Shared& s, const float* xs, const float* ws, int count, int g) {
  int lane = threadIdx.x & 31;
  for (int i = g; i < count; i += 2) {
    Tile t = s.ts[i];
    if (i >= 2) wait<true>(s.se[g], i / 2 - 1);
#pragma unroll
    for (int j = 0; j < HEIGHT; j += 32)
      s.sc[g][j + lane] = j + lane < t.v ? xs[t.row + j + lane] : 0.f;
#pragma unroll
    for (int j = 0; j < WIDTH; j += 32)
      if (j + lane < WIDTH) s.sc[g][HEIGHT + j + lane] = ws[t.wc + j + lane];
    __syncwarp();
    if (!lane) arrive(s.sf[g]);
  }
}

// @WGMMA@

D U bf16(float a, float b) {
  U v;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(v) : "f"(a), "f"(b));
  return v;
}
template <int M>
D void write_y(Shared& s, Tile t, int g, H* y, const float* a) {
  const int lane = threadIdx.x % 128, l = lane % 4;
  const int r0 = 16 * (lane / 32) + (lane % 32) / 4;
#if DOWN
  // Instead of exchanging pairs after the multiply, put the adjacent
  // logical columns in one lane's accumulator registers via W. No
  // change in scale order or rounding. Never form an invalid Y pointer.
  static_assert(DOWN && WIDTH == 128, "permuted W layout");
  constexpr int V = 8;
  const L base = (L)y + 2u * U((t.row + r0) * N + t.col + V * l);
  const int remaining = t.v - r0;
  const volatile float* sc = s.sc[g];
  float sx[M / 32];
  #pragma unroll
  for (int j = 0; j < M / 32; ++j) sx[j] = sc[r0 + 64 * (j / 2) + 8 * (j & 1)];
  #pragma unroll
  for (int q = 0; q < WIDTH / (4 * V); ++q) {
    float w[V];
    U p = addr(&s.sc[g][HEIGHT + 4 * V * q + V * l]);
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3])
                 : "r"(p)
                 : "memory");
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+16];"
                 : "=f"(w[4]), "=f"(w[5]), "=f"(w[6]), "=f"(w[7])
                 : "r"(p)
                 : "memory");
  #pragma unroll
    for (int j = 0; j < M / 32; ++j) {
      int delta = 64 * (j / 2) + 8 * (j & 1);
      U v[V / 2];
  #pragma unroll
      for (int b = 0; b < V / 2; ++b) {
        int pos = (j / 2) * (WIDTH / 2) + 2 * (j & 1) + (16 * q + 4 * b);
        v[b] = bf16((a[pos] * w[2 * b]) * sx[j],
                    (a[pos + 1] * w[2 * b + 1]) * sx[j]);
      }
      L dst = base + 2u * (delta * N + 4 * V * q);
      asm volatile(
          "{ .reg .pred valid; setp.lt.s32 valid, %1, %2;"
          " @valid st.global.v4.b32 [%0], {%3,%4,%5,%6}; }" ::"l"(dst),
          "r"(delta), "r"(remaining), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
          : "memory");
    }
  }
#else
  // Two adjacent lanes swap one BF16 pair. The four lanes of this
  // row then cover exactly one 32-byte sector, with no Y scratch.
  const int c0 = (l & 1) * 8 + (l & 2) * 2;
  const volatile float* sc = s.sc[g];
  // Hoist row/column arithmetic out of every predicated STG. Keep
  // integer addresses for masked lanes beyond the end of the allocation.
  const L base = (L)y + 2u * U((t.row + r0) * N + t.col + c0);
  const int remaining = t.v - r0;
  float sx[M / 32];
  #pragma unroll
  for (int j = 0; j < M / 32; ++j) sx[j] = sc[r0 + 64 * (j / 2) + 8 * (j & 1)];
  #pragma unroll
  for (int q = 0; q < WIDTH / 16; ++q) {
    // Both addresses are naturally 8-byte aligned. Limit live scale
    // registers to one 16-column slice alongside up to 192 accumulators.
    U p = addr(&s.sc[g][HEIGHT + 16 * q + 2 * l]);
    float u, v, w, x;
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];"
                 : "=f"(u), "=f"(v)
                 : "r"(p)
                 : "memory");
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2+32];"
                 : "=f"(w), "=f"(x)
                 : "r"(p)
                 : "memory");
  #pragma unroll
    for (int j = 0; j < M / 32; ++j) {
      int b = (j / 2) * (WIDTH / 2) + 8 * q + 2 * (j & 1);
      U lo = bf16((a[b] * u) * sx[j], (a[b + 1] * v) * sx[j]);
      U hi = bf16((a[b + 4] * w) * sx[j], (a[b + 5] * x) * sx[j]);
      U peer = __shfl_xor_sync(0xffffffffu, (l & 1) ? lo : hi, 1);
      U first = (l & 1) ? peer : lo, second = (l & 1) ? hi : peer;
      int delta = 64 * (j / 2) + 8 * (j & 1);
      asm volatile(
          "{ .reg .pred valid; setp.lt.s32 valid, %1, %2;"
          " @valid st.global.v2.b32 [%0], {%3,%4}; }" ::"l"(
              base + 2u * (delta * N + 16 * q)),
          "r"(delta), "r"(remaining), "r"(first), "r"(second)
          : "memory");
    }
  }
#endif
}
template <int M>
D void compute(Shared& s, Tile t, int i, int g, H* y) {
  float a[M * WIDTH / 128];
  multiply<M>(s, t, i, g, a);
  wait<true>(s.sf[g], i / 2);
  write_y<M>(s, t, g, y, a);
  __syncwarp();
  if (!(threadIdx.x & 31)) arrive(s.se[g]);
}
D void consume(Shared& s, int count, H* y) {
  int g = threadIdx.x / 128 - 1;
#if DOWN
  int prior_visit = -1;
#endif
#pragma unroll 1
  for (int i = g; i < count; i += 2) {
    Tile t = s.ts[i];
#if DOWN
    // Consumer-local only: both A and B acquire X on their first
    // turn in this visit, even for odd lengths or a two-turn split.
    // Neither can lose X before both four-warp drops on t.last.
    t.first = t.visit != prior_visit;
    prior_visit = t.visit;
#endif
    if (i) wait<true>(s.turn[g ^ 1], (i - 1) / 2);
    // Entire warp group follows the same path. No shape branches
    // between the first issue and the last wait_group 0.
    int v = __shfl_sync(0xffffffffu, t.v, 0);
    if (v <= 64) compute<64>(s, t, i, g, y);
#if DOWN
    else if (v > 128)
      compute<192>(s, t, i, g, y);
#endif
    else
      compute<128>(s, t, i, g, y);
  }
}
extern "C" __global__ void __launch_bounds__(384, 1) __cluster_dims__(2, 1, 1)
    expert(const __grid_constant__ Maps maps, const List* lists,
           const Tile* tiles, const float* xs, const float* ws, H* y) {
  extern __shared__ __align__(1024) unsigned char raw[];
  Shared& s = *(Shared*)raw;
  int id = blockIdx.x, tid = threadIdx.x;
  List l = lists[id];
  if (tid < l.size) s.ts[tid] = tiles[l.start + tid];
  if (tid < S) {
    init(s.wf[tid], 2);
    init(s.we[tid], 8);
#if DOWN
    init(s.xf[tid], 1);
    init(s.xe[tid], 8);
#endif
  }
  if (tid < 2) {
    init(s.turn[tid], 4);
    init(s.sf[tid], 1);
    init(s.se[tid], 4);
  }
  asm volatile(
      "fence.proxy.async.shared::cta; fence.mbarrier_init.release.cluster;" ::
          : "memory");
  __syncthreads();
  asm volatile(
      "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
          : "memory");
  if (tid < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (!tid) load_w(s, maps, l.size);
#if DOWN
    if (tid == 32) load_x(s, maps, l.size);
#endif
    if (tid >= 64) scales(s, xs, ws, l.size, tid / 32 - 2);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    consume(s, l.size, y);
  }
  __syncthreads();
  asm volatile(
      "barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::
          : "memory");
}
