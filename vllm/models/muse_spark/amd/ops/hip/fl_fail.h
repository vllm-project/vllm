// The fused layer's fail-stop protocol (mono/kernels/fused_layer/comm.py) for
// the HIP kernels. Global failure word = dword 0 of every rank's fused-layer
// peer buffer (MuseSparkFusedLayers.pws). A wait is bounded (2 s, comm.py
// TIMEOUT_TICKS), re-reads the own word every round and leaves at once when it
// is set. A timeout writes a record (code, 1, src, aidx, bid,
// wave, time, rank) into the own record slot `slot` and broadcasts code << 8 |
// rank + 1 into every rank's word (system scope), so every live rank stops
// within one poll round. hw[] null: no global word (the waits stay bounded; the
// host refuses to engage the kernels without it).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

static constexpr uint64_t FL_TIMEOUT_TICKS =
    200000000ULL;                       // 2 s at 100 MHz (wall_clock64)
static constexpr int FL_HLT_REC0 = 64;  // comm.py HLT_REC0 (first record dword)
static constexpr int FL_NREC = 2040;    // comm.py NREC (record slots)

struct FlFail {
  int32_t* hw[8];  // dword 0 of each rank's fused-layer peer buffer
                   // (IPC-mapped); null = none
  int32_t rank;
  int32_t tp;
};

__device__ __forceinline__ int32_t fl_word(const FlFail& f) {
  return f.hw[0] ? __hip_atomic_load(f.hw[f.rank], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM)
                 : 0;
}

__device__ __noinline__ void fl_fail(const FlFail& f, int32_t code,
                                     int32_t slot, int32_t src, int32_t aidx) {
  if (!f.hw[0]) return;
  int32_t* rec = f.hw[f.rank] + FL_HLT_REC0 + slot * 8;
  const int32_t v[8] = {code,
                        1,
                        src,
                        aidx,
                        (int32_t)blockIdx.x,
                        (int32_t)(threadIdx.x >> 6),
                        (int32_t)(wall_clock64() & 0x7FFFFFFF),
                        f.rank};
  for (int i = 0; i < 8; ++i)
    __hip_atomic_store(rec + i, v[i], __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  const int32_t w = code * 256 + f.rank + 1;
  for (int r = 0; r < f.tp; ++r)
    __hip_atomic_store(f.hw[r], w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Spin until ready() is true. 0 = ready, 1 = timed out (recorded + broadcast),
// 2 = the global word was set.
template <typename Ready>
__device__ __forceinline__ int fl_wait(const FlFail& f, Ready ready,
                                       int32_t code, int32_t slot, int32_t src,
                                       int32_t aidx, bool sleep) {
  if (ready()) return 0;
  const uint64_t t0 = wall_clock64();
  while (true) {
    if (sleep) __builtin_amdgcn_s_sleep(1);
    if (ready()) return 0;
    if (fl_word(f) != 0) return 2;
    if (wall_clock64() - t0 > FL_TIMEOUT_TICKS) {
      fl_fail(f, code, slot, src, aidx);
      return 1;
    }
  }
}

// Record slots of the HIP kernels (the monokernels use slot min(CTA, NREC - 1);
// CTA ids stay below 2036 here)
static constexpr int FL_SLOT_VERIFY = FL_NREC - 2;  // codes 40
static constexpr int FL_SLOT_MARKOV =
    FL_NREC - 3;  // codes 41 CTA atoms, 42 peer atoms, 43 winner
static constexpr int FL_SLOT_BND =
    FL_NREC - 4;  // codes 44 local split-K / owner done, 45 peer ready (L0 /
                  // L61 pre), 46 local epi, 47 peer ready (epi)
