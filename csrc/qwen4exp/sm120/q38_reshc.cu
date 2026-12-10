// Register-resident BF16 hyper-connection and router GEMVs on SM120 for M <= 8.
//
// hcdown: out[M, N] = x[M, K] @ W[N, K]^T (N = rank + hc + pad = 336, K = 10240), then the mHC epilogue of vLLM's
//         hc_down_silu: the fp32 sum is rounded to bf16; columns < rank get SiLU(v / hc), the rest pass through.
// hcup:   out[M, D] = (1 / hc) * sum_i sigmoid(bf16(lowrank[M, R] . W[i * D + d, R])) * xn[M, i * D + d]
//         R = 320, D = 2560, hc = 4.
//
// Weights are loaded into registers before griddepcontrol.wait so weight reads can overlap the producer.
// When enabled by the launch flags, HC down triggers the dependent kernel at entry.
// Other successors can rely on the implicit trigger at grid exit. The launch requests a 32 KB carveout.
//
// Weight fragments (bf16, mma.m16n8k16): lane (g = lane/4, t = lane%4) holds rows {g, g+8} of a 16-row tile and, in
// every 32-column pair of k16 steps, the 8 physical columns [8t, 8t+8) (one 16-byte load per row). In step h of the
// pair, its logical columns {2t, 2t+1, 2t+8, 2t+9} are physical 8t + 4h + {0, 1, 2, 3}; the activation fragment
// uses the same mapping.
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

DEVI uint4 ldg_w16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEVI void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI void cp16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)),
               "l"(gmem) : "memory");
}

DEVI void cp_wait() { asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory"); }

// all loaded words feed a predicate on the wait: keeps every weight load ahead of griddepcontrol.wait (ptxas would
// otherwise hoist the wait and sink the loads into the MMA loop)
template <int NP>
DEVI void pinned_wait(const uint4 (&w)[2][NP]) {
  uint32_t dep = 0;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int p = 0; p < NP; ++p) dep ^= w[h][p].x ^ w[h][p].y ^ w[h][p].z ^ w[h][p].w;
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0x5bd1e995;\n\t@p griddepcontrol.wait;\n\t"
               "@!p griddepcontrol.wait;\n\t}" ::"r"(dep) : "memory");
}

// NP pairs of k16 steps over a 16-row tile; xrow = this lane's activation row in smem at column 8t of the warp range
template <int NP>
DEVI void mma_tile(float* acc, const uint4 (&w)[2][NP], const __nv_bfloat16* xrow, bool tok) {
#pragma unroll
  for (int p = 0; p < NP; ++p)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t b0 = 0, b1 = 0;
      if (tok) {
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + 32 * p + 4 * h);
        b0 = xv.x;
        b1 = xv.y;
      }
      const uint32_t a0 = h ? w[0][p].z : w[0][p].x, a2 = h ? w[0][p].w : w[0][p].y;
      const uint32_t a1 = h ? w[1][p].z : w[1][p].x, a3 = h ? w[1][p].w : w[1][p].y;
      mma_bf16(acc, a0, a1, a2, a3, b0, b1);
    }
}

#include "q38_reshc_common.cuh"

#define INST_BIG(MT)                                                                                          \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_hcdown_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, __nv_bfloat16* y,     \
                       int ldy, int rank, float inv_hc, int flags) {                                         \
    hcdown_rs<MT, 10>(x, ldx, w, ldw, y, ldy, rank, inv_hc, flags);                                          \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_hcup_m##MT(const __nv_bfloat16* lr, int ldl, const __nv_bfloat16* w, const __nv_bfloat16* xn,       \
                     int ldxn, __nv_bfloat16* y, int ldy, int D, int flags) {                                \
    hcup<MT, 10>(lr, ldl, w, xn, ldxn, y, ldy, D, flags);                                                    \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_router_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, float* y, int ldy) {  \
    rgemv_f32_rs<MT, 5, 4>(x, ldx, w, ldw, y, ldy);                                                          \
  }
INST_BIG(5)
INST_BIG(6)
INST_BIG(7)
INST_BIG(8)
