// Kimi-K3: FlashKDA csrc/smxx/fwd_kernel2.cuh @ vllm-project/FlashKDA
// 17a037d98da5 (MIT, see LICENSE.FlashKDA). FlashKDA stages the fp32 initial /
// final / checkpoint state through the bf16 state_acc tile, so every fp32 state
// that crosses its kernel boundary is round-to-nearest-even bf16 (the register
// state in between is fp32). That staging is kept by default (ExactState =
// false): the narrow V-split prefill (mode 3) reads and writes the cache state
// bit-for-bit like stock _flashkda_C. Kimi-K3 adds ExactState
// (StateFP32 only, `mode` bit 2), used only for the segment-parallel prefill's
// internal fp32 partials (kda_segscan.py: segment transitions M_p, offsets C_p,
// segment initial states X_p and the per-segment end states), which stock holds
// in fp32 registers inside one launch: there the fp32 state crosses the kernel
// boundary exactly, split bitwise into its high and low 16 bits in two
// bf16-layout tiles (state_acc, state_lo) that reuse FlashKDA's own LDSM / STSM
// state moves, so the register-resident main loop is unchanged. kda_segscan.py
// rounds the states it hands back to the cache as stock does.
// Kimi-K3 also adds launch-bound / NoOut / ZeroV template parameters (V-split
// only, see the kernel); the state arithmetic is unchanged by all of them.
#pragma once

#include <type_traits>

#include "utils.cuh"

#include "cutlass/arch/reg_reconfig.h"

// On sm_12x ptxas drops setmaxnreg with a performance warning, because the
// bulk copies become extern calls. K2's ~98 KB of smem only fits one block
// per SM there anyway, so launch one block and skip the reallocation.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  #define FLASHKDA_K2_REG_REALLOC 0
#else
  #define FLASHKDA_K2_REG_REALLOC 1
#endif

// sm_10x ptxas branches around the in-loop state spill, so spill after the
// loop.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ / 100 == 10
  #define FLASHKDA_K2_SPILL_AFTER_UPDATE 1
#else
  #define FLASHKDA_K2_SPILL_AFTER_UPDATE 0
#endif

template <int NumThreads>
constexpr int k2_min_blocks_per_sm() {
  return (NumThreads == 256 && !FLASHKDA_K2_REG_REALLOC) ? 1 : 2;
}

template <int D, int CHUNK = 16, int VD = D>
struct K2Layouts {
  using MMALayout =
      decltype(tile_to_shape(GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
                             make_shape(Int<CHUNK>{}, Int<D>{}), LayoutLeft{}));
  using TransposedMMALayout = decltype(tile_to_shape(
      GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
      make_shape(Int<D>{}, Int<CHUNK>{}), LayoutRight{}));
  using VOLayout = decltype(tile_to_shape(
      GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
      make_shape(Int<CHUNK>{}, Int<VD>{}), LayoutLeft{}));
  using BetaSmemLayout = Layout<Shape<Int<32>>, Stride<Int<1>>>;
  using StateSmemLayout =
      decltype(tile_to_shape(GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
                             make_shape(Int<VD>{}, Int<D>{}), LayoutLeft{}));
  using TransposedStateSmemLayout =
      decltype(tile_to_shape(GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
                             make_shape(Int<D>{}, Int<VD>{}), LayoutRight{}));
  using GTotalLayout = Layout<Shape<Int<D>>, Stride<Int<1>>>;
  using LMLayout = decltype(tile_to_shape(
      GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
      make_shape(Int<CHUNK>{}, Int<CHUNK>{}), LayoutLeft{}));

  using TMABetaSmemLayout = BetaSmemLayout;  // 1D TMA, no dummy dim
  using TMAVOLayout =
      decltype(composition(VOLayout{}.layout_a(), VOLayout{}.offset(),
                           prepend(VOLayout{}.layout_b())));
  using TMAStateSmemLayout = decltype(composition(
      StateSmemLayout{}.layout_a(), StateSmemLayout{}.offset(),
      prepend(StateSmemLayout{}.layout_b())));

  // FP32 state layout (K_SW32 atom, same 8x8 atom structure as K_INTER bf16)
  using FP32StateSmemLayout =
      decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<float>{},
                             make_shape(Int<VD>{}, Int<D>{}), LayoutLeft{}));
  using TMAFP32StateSmemLayout = decltype(composition(
      FP32StateSmemLayout{}.layout_a(), FP32StateSmemLayout{}.offset(),
      prepend(FP32StateSmemLayout{}.layout_b())));
};

template <class Layouts, int InputStages, int OutputStages,
          bool ExactState = true>
struct SharedStorageK2 {
  using BF16 = cutlass::bfloat16_t;
  using VOLayout = typename Layouts::VOLayout;
  using BetaSmemLayout = typename Layouts::BetaSmemLayout;
  using StateSmemLayout = typename Layouts::StateSmemLayout;
  using GTotalLayout = typename Layouts::GTotalLayout;
  using LMLayout = typename Layouts::LMLayout;
  using MMALayout = typename Layouts::MMALayout;

  alignas(
      128) cute::ArrayEngine<BF16, cute::cosize_v<StateSmemLayout>> state_acc;
  // Kimi-K3: low 16 bits of the fp32 state (ExactState I/O), state_acc then
  // holds the high 16 bits. Without ExactState it is a stub, so the
  // full-width K2 keeps FlashKDA's shared-memory footprint (two blocks per SM).
  alignas(128) cute::ArrayEngine<
      BF16, ExactState ? cute::cosize_v<StateSmemLayout> : 64> state_lo;

  struct InputStorage {
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> v;
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<BetaSmemLayout>> beta;
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_decayed;
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> q_decayed;
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_restored;
    alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total;
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> INV;
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> Mqk;
  };

  struct OutputStorage {
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> out;
  };

  // Anonymous union: pipeline buffers share space with fp32 state conversion
  // buffer. FP32 state load/store happens before/after the pipeline loop, so no
  // overlap.
  union {
    struct {
      InputStorage input[InputStages];
      OutputStorage output[OutputStages];
    };
    alignas(128) char state_fp32_buf[cute::cosize_v<StateSmemLayout> *
                                     sizeof(float)];
  };

  typename cutlass::PipelineTmaAsync<InputStages>::SharedStorage load_pipeline;
  typename cutlass::PipelineAsync<OutputStages>::SharedStorage store_pipeline;
  alignas(16) cutlass::arch::ClusterTransactionBarrier state_acc_tma_barrier;
};

template <class CFragment, class BFragment>
CUTLASS_DEVICE void movm_transpose_c_to_b_16x16(CFragment const& source,
                                                BFragment& destination) {
  static_assert(sizeof(CFragment) == 4 * sizeof(uint32_t));
  static_assert(sizeof(BFragment) == 4 * sizeof(uint32_t));

  auto const* source_regs = reinterpret_cast<uint32_t const*>(&source(0));
  auto* destination_regs = reinterpret_cast<uint32_t*>(&destination(0));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    SM75_U32x1_MOVM_T::copy(source_regs[i], destination_regs[i]);
  }
}

struct ToBF16 {
  CUTLASS_DEVICE cutlass::bfloat16_t operator()(float x) const {
    return cutlass::bfloat16_t(x);
  }
};

struct ToF32 {
  CUTLASS_DEVICE float operator()(cutlass::bfloat16_t x) const {
    return bf16_to_f32(x);
  }
};

// Makes a bf16 copy of a state fragment. The state itself stays fp32. The
// tensor-core B operand and the shared-memory tile take bf16.
template <class BF16Fragment, class AccFragment>
CUTLASS_DEVICE BF16Fragment narrow_state(AccFragment const& acc) {
  BF16Fragment narrowed;
  cute::transform(acc, narrowed, ToBF16{});
  return narrowed;
}

// Kimi-K3: exact fp32 state <-> (high 16 bits, low 16 bits) as two bf16 bit
// patterns.
template <class BF16Fragment, class AccFragment>
CUTLASS_DEVICE void split_state(AccFragment const& acc, BF16Fragment& hi,
                                BF16Fragment& lo) {
#pragma unroll
  for (int i = 0; i < size(acc); ++i) {
    uint32_t u = __float_as_uint(acc(i));
    hi(i) = cutlass::bfloat16_t::bitcast(uint16_t(u >> 16));
    lo(i) = cutlass::bfloat16_t::bitcast(uint16_t(u & 0xffffu));
  }
}

template <class BF16Fragment, class AccFragment>
CUTLASS_DEVICE void join_state(BF16Fragment const& hi, BF16Fragment const& lo,
                               AccFragment& acc) {
#pragma unroll
  for (int i = 0; i < size(acc); ++i) {
    acc(i) =
        __uint_as_float((uint32_t(hi(i).raw()) << 16) | uint32_t(lo(i).raw()));
  }
}

CUTLASS_DEVICE float join_bits(cutlass::bfloat16_t hi, cutlass::bfloat16_t lo) {
  return __uint_as_float((uint32_t(hi.raw()) << 16) | uint32_t(lo.raw()));
}

// Kimi-K3: smem_cvt_fp32_to_bf16 / smem_cvt_bf16_to_fp32 (utils.cuh) with the
// exact bit split.
template <class FP32Layout, class BF16Layout, int Rows, int Cols,
          int NumThreads>
__device__ void smem_split_fp32(float* __restrict__ fp32_smem,
                                cutlass::bfloat16_t* __restrict__ hi_smem,
                                cutlass::bfloat16_t* __restrict__ lo_smem,
                                int tid) {
  constexpr int kBlock = 8;
  constexpr int kColBlocks = Cols / kBlock;
  constexpr int kTotalBlocks = (Rows / kBlock) * kColBlocks;
  auto f = make_tensor(make_smem_ptr(fp32_smem), FP32Layout{});
  auto hi = make_tensor(make_smem_ptr(hi_smem), BF16Layout{});
  auto lo = make_tensor(make_smem_ptr(lo_smem), BF16Layout{});
  for (int blk = tid / 32; blk < kTotalBlocks; blk += NumThreads / 32) {
    int br = (blk / kColBlocks) * kBlock, bc = (blk % kColBlocks) * kBlock;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      int el = (tid % 32) * 2 + e;
      int r = br + el / kBlock, c = bc + el % kBlock;
      uint32_t u = __float_as_uint(f(r, c));
      hi(r, c) = cutlass::bfloat16_t::bitcast(uint16_t(u >> 16));
      lo(r, c) = cutlass::bfloat16_t::bitcast(uint16_t(u & 0xffffu));
    }
  }
}

template <class BF16Layout, class FP32Layout, int Rows, int Cols,
          int NumThreads>
__device__ void smem_join_fp32(cutlass::bfloat16_t* __restrict__ hi_smem,
                               cutlass::bfloat16_t* __restrict__ lo_smem,
                               float* __restrict__ fp32_smem, int tid) {
  constexpr int kBlock = 8;
  constexpr int kColBlocks = Cols / kBlock;
  constexpr int kTotalBlocks = (Rows / kBlock) * kColBlocks;
  auto f = make_tensor(make_smem_ptr(fp32_smem), FP32Layout{});
  auto hi = make_tensor(make_smem_ptr(hi_smem), BF16Layout{});
  auto lo = make_tensor(make_smem_ptr(lo_smem), BF16Layout{});
  for (int blk = tid / 32; blk < kTotalBlocks; blk += NumThreads / 32) {
    int br = (blk / kColBlocks) * kBlock, bc = (blk % kColBlocks) * kBlock;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      int el = (tid % 32) * 2 + e;
      int r = br + el / kBlock, c = bc + el % kBlock;
      f(r, c) = join_bits(hi(r, c), lo(r, c));
    }
  }
}

// ==================== Kernel 2: Recurrence ====================
template <class TmaLoadV, class TmaLoadBeta, class TmaLoadState,
          class TmaStoreState, class TmaStoreOut, int CHUNK, int D,
          int InputStages, int OutputStages, int NumThreads,
          bool HasStateIn = true, bool HasStateOut = true,
          bool StateFP32 = false, bool HasCheckpoint = false,
          bool IsVarlen = true, typename SeqlenT = int64_t, int VD = D,
          bool ExactState = false, int MinBlocks = 0, bool NoOut = false,
          bool ZeroV = false, bool Dual = false>
__global__ void __launch_bounds__(
    NumThreads, MinBlocks ? MinBlocks : k2_min_blocks_per_sm<NumThreads>())
    _flash_kda_fwd_recurrence(
        CUTE_GRID_CONSTANT TmaLoadV const tma_load_v,
        CUTE_GRID_CONSTANT TmaLoadBeta const tma_load_beta,
        CUTE_GRID_CONSTANT TmaLoadState const tma_load_initial_state,
        CUTE_GRID_CONSTANT TmaStoreState const tma_store_final_state,
        CUTE_GRID_CONSTANT TmaStoreOut const tma_store_out,
        cutlass::bfloat16_t* out_raw_ptr, void* checkpoint_state_raw,
        SeqlenT const* checkpoint_offsets, int T_total, int H, int N,
        SeqlenT const* cu_seqlens, int total_tiles,
        cutlass::bfloat16_t const* ws_kd, cutlass::bfloat16_t const* ws_qd,
        cutlass::bfloat16_t const* ws_kr, float const* ws_gt,
        cutlass::bfloat16_t const* ws_inv, cutlass::bfloat16_t const* ws_mqk,
        unsigned const* tile_flags) {
  using BF16 = cutlass::bfloat16_t;
  using StateT = std::conditional_t<StateFP32, float, BF16>;
  // Kimi-K3: fp32 state I/O without the bf16 staging (segment partials only).
  constexpr bool kExactState = StateFP32 && ExactState;
  auto* checkpoint_state_ptr = static_cast<StateT*>(checkpoint_state_raw);
  static_assert(D % VD == 0, "VD must divide D");
  static_assert(VD == D || VD == 64 || VD == 32 || VD == 16,
                "K2 supports the full V tile or a V slice of 64, 32 or 16");
  // Kimi-K3: NoOut runs the state recurrence only (no q@s, Mqk@U or output
  // tile: the segment-parallel prefill's transition passes discard them);
  // ZeroV takes v = 0 without loading it (the identity-state pass). Neither
  // changes the state arithmetic. Their states are fp32 partials, so they
  // always use the exact state I/O.
  static_assert(!(NoOut || ZeroV) || (VD < D && HasStateOut && StateFP32 &&
                                      kExactState && !HasCheckpoint),
                "NoOut / ZeroV are V-split exact fp32 state-transition passes");
  // Kimi-K3 (PFCP7): Dual runs both transition passes of a segment in one
  // grid of 2N rows: blockIdx.y < N is the M pass (v = 0, initial state from
  // memory: the identity), blockIdx.y >= N the C pass (real v, zero initial
  // state). Final states: rows [0, N) M, rows [N, 2N) C. Each block runs the
  // per-column instruction sequence of the separate pass it stands for.
  static_assert(!Dual || (NoOut && !ZeroV && HasStateIn && kExactState),
                "Dual is the fused M + C transition pass");
  using Layouts = K2Layouts<D, CHUNK, VD>;
  using MMALayout = typename Layouts::MMALayout;
  using TransposedMMALayout = typename Layouts::TransposedMMALayout;
  using VOLayout = typename Layouts::VOLayout;
  using BetaSmemLayout = typename Layouts::BetaSmemLayout;
  using StateSmemLayout = typename Layouts::StateSmemLayout;
  using TransposedStateSmemLayout = typename Layouts::TransposedStateSmemLayout;
  using GTotalLayout = typename Layouts::GTotalLayout;
  using LMLayout = typename Layouts::LMLayout;
  using TMAVOLayout = typename Layouts::TMAVOLayout;
  using TMABetaSmemLayout = typename Layouts::TMABetaSmemLayout;
  using TMAStateSmemLayout = typename Layouts::TMAStateSmemLayout;
  using SharedStorageT =
      SharedStorageK2<Layouts, InputStages, OutputStages, kExactState>;

  // --- shared memory
  extern __shared__ __align__(128) unsigned char shared_mem[];
  SharedStorageT& shared_storage =
      *reinterpret_cast<SharedStorageT*>(shared_mem);

  constexpr int kWarpSize = 32;
  // Each math warp owns 16-column value blocks of the [K, V] state. The full
  // tile and the 64-column slice run four math warps; narrower slices run one
  // warp per 16 columns, so every warp performs the identical per-block
  // instruction sequence whatever the slice width.
  constexpr int kComputeThreads = VD >= 64 ? 128 : (VD / 16) * kWarpSize;
  constexpr int kVSlices = D / VD;
  // The full-width fp32 state needs more than 168 registers, so that path
  // runs 256 threads and warpgroup 1 (load/store) hands registers to
  // warpgroup 0 (math) via setmaxnreg. The V-split path keeps 192.
  constexpr bool kFullWidthThreads = VD == D;
  static_assert(!kFullWidthThreads || NumThreads == 2 * kComputeThreads,
                "the full-width K2 runs two warpgroups");
  constexpr bool kRegRealloc = kFullWidthThreads && FLASHKDA_K2_REG_REALLOC;
  static_assert(
      kFullWidthThreads || NumThreads == kComputeThreads + 2 * kWarpSize,
      "K2 runs one math warpgroup plus load/store warps");
  constexpr bool kSpillAfterUpdate = FLASHKDA_K2_SPILL_AFTER_UPDATE;
  constexpr uint32_t kProducerRegs = kSpillAfterUpdate ? 32 : 40;
  constexpr uint32_t kMathRegs = kSpillAfterUpdate ? 224 : 216;
  static_assert(kComputeThreads * (kProducerRegs + kMathRegs) <=
                    2 * kComputeThreads * 128,
                "reallocation must fit the launch register budget");
#if defined(__CUDA_ARCH__) && FLASHKDA_K2_REG_REALLOC && \
    !defined(CUDA_CTA_RECONFIG_ACTIVATED)
  #error "K2 needs setmaxnreg: without it the fp32 state spills"
#endif

  // Transaction bytes: v + beta + k_decayed + q_decayed + k_restored + g_total
  // + INV + Mqk
  constexpr uint32_t kTmaTransactionBytesV =
      uint32_t(cute::cosize_v<VOLayout>) * uint32_t(sizeof(BF16));
  constexpr uint32_t kTmaTransactionBytesNoV =
      uint32_t(32) * uint32_t(sizeof(BF16)) +  // beta (bf16, sigmoid fused)
      uint32_t(cute::cosize_v<MMALayout>) * uint32_t(sizeof(BF16)) *
          (NoOut ? 2 : 3) +
      uint32_t(cute::cosize_v<GTotalLayout>) * uint32_t(sizeof(float)) +
      uint32_t(cute::cosize_v<LMLayout>) * uint32_t(sizeof(BF16)) *
          (NoOut ? 1 : 2);
  // Dual: the M half (blockIdx.y < N) is a ZeroV pass.
  const bool pass_m = Dual && int(blockIdx.y) < N;
  const bool zv = ZeroV || pass_m;
  const bool load_state = HasStateIn && (!Dual || pass_m);
  const uint32_t kTmaTransactionBytes =
      kTmaTransactionBytesNoV + (zv ? 0u : kTmaTransactionBytesV);

  // --- warp specialization
  int warp_id = cutlass::canonical_warp_idx_sync();
  bool lane_predicate = cute::elect_one_sync();
  WarpRole warp_role = WarpRole::NonParticipant;
  if (warp_id < kComputeThreads / kWarpSize) {
    warp_role = WarpRole::MMA;
  } else if (warp_id < kComputeThreads / kWarpSize + 1) {
    warp_role = WarpRole::LOAD_QKG;
  } else if (warp_id < kComputeThreads / kWarpSize + 2) {
    warp_role = WarpRole::STORE;
  }

  if constexpr (HasStateIn) {
    if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
      shared_storage.state_acc_tma_barrier.init(1);
      cutlass::arch::fence_barrier_init();
    }
  }

  using LoadPipelineState = cutlass::PipelineState<InputStages>;
  using LoadPipeline = cutlass::PipelineTmaAsync<InputStages>;
  LoadPipeline load_pipeline = make_load_pipeline<InputStages>(
      shared_storage.load_pipeline, kTmaTransactionBytes, warp_role, 1,
      kComputeThreads);
  using StorePipelineState = cutlass::PipelineState<OutputStages>;
  using StorePipeline = cutlass::PipelineAsync<OutputStages>;
  StorePipeline store_pipeline = make_store_pipeline<OutputStages>(
      shared_storage.store_pipeline, warp_role, kComputeThreads, 1);
  // Both pipeline constructors initialize shared barriers. One collective
  // wait covers them and the optional state-load barrier above.
  cutlass::pipeline_init_wait(1);

  // --- per-block sequence info
  int v_idx = int(blockIdx.x) % kVSlices;
  int head_idx = int(blockIdx.x) / kVSlices;
  int seq_idx = int(blockIdx.y);
  if constexpr (Dual) {
    if (!pass_m) seq_idx -= N;
  }
  // Final-state row (Dual: C half after the M half).
  const int out_row_base = (Dual && !pass_m) ? N * H : 0;
  constexpr int kOutRowsMul = Dual ? 2 : 1;
  if constexpr (IsVarlen) {
    // vLLM orders decodes before prefills. Reverse that order so the
    // long-running prefill CTAs are issued first.
    seq_idx = N - 1 - seq_idx;
  }
  int64_t bos, eos;
  int tile_base;

  if constexpr (IsVarlen) {
    bos = cu_seqlens[seq_idx];
    eos = cu_seqlens[seq_idx + 1];
    // Compute tile_base via linear scan (no host-precomputed table)
    tile_base = 0;
    for (int i = 0; i < seq_idx; i++) {
      tile_base += (int(cu_seqlens[i + 1] - cu_seqlens[i]) + CHUNK - 1) / CHUNK;
    }
  } else {
    int T_seq = T_total / N;
    bos = seq_idx * T_seq;
    eos = bos + T_seq;
    tile_base = seq_idx * ((T_seq + CHUNK - 1) / CHUNK);
  }
  int seq_len = int(eos - bos);
  int t_tiles = (seq_len + CHUNK - 1) / CHUNK;

  // --- Load initial state
  if constexpr (HasStateIn && !StateFP32) {
    // BF16 state: TMA load directly into state_acc
    if (warp_role == WarpRole::LOAD_QKG) {
      using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
      constexpr uint32_t kStateTransactionBytes =
          cute::cosize_v<StateSmemLayout> * sizeof(BF16);

      Tensor g_init =
          tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
      auto init_off = g_init.layout()(seq_idx * H + head_idx, v_idx * VD, 0);
      Tensor g_init_tile =
          make_tensor(g_init.data() + init_off,
                      make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}),
                                  stride(g_init.layout())));
      Tensor s_state =
          make_tensor(make_smem_ptr(shared_storage.state_acc.begin()),
                      TMAStateSmemLayout{});

      auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
      if (cute::elect_one_sync()) {
        shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(
            kStateTransactionBytes);
        cute::copy(tma_load_initial_state.with(reinterpret_cast<BarrierType&>(
                       shared_storage.state_acc_tma_barrier)),
                   cta_tma_load_state.partition_S(g_init_tile),
                   cta_tma_load_state.partition_D(s_state));
      }
      shared_storage.state_acc_tma_barrier.wait(0);
    }
    __syncthreads();
    cutlass::arch::fence_view_async_shared();
  } else if constexpr (HasStateIn && StateFP32) {
   if (!load_state) {
    // Dual C half: zero initial state (hi and lo bits), as the no-state path.
    {
      BF16* buf = shared_storage.state_acc.begin();
      BF16* lo = shared_storage.state_lo.begin();
      constexpr int kTotal = cute::cosize_v<StateSmemLayout>;
      for (int i = threadIdx.x; i < kTotal; i += NumThreads) {
        buf[i] = BF16(0);
        if constexpr (kExactState) lo[i] = BF16(0);
      }
    }
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
   } else {
    // FP32 state: TMA load fp32 into pipeline buffer, then convert to bf16 in
    // state_acc
    using FP32StateSmemLayout = typename Layouts::FP32StateSmemLayout;
    using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

    if (warp_role == WarpRole::LOAD_QKG) {
      using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
      constexpr uint32_t kFP32StateTransactionBytes =
          cute::cosize_v<StateSmemLayout> * sizeof(float);

      Tensor g_init =
          tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
      auto init_off = g_init.layout()(seq_idx * H + head_idx, v_idx * VD, 0);
      Tensor g_init_tile =
          make_tensor(g_init.data() + init_off,
                      make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}),
                                  stride(g_init.layout())));
      Tensor s_fp32 = make_tensor(make_smem_ptr(reinterpret_cast<float*>(
                                      shared_storage.state_fp32_buf)),
                                  TMAFP32StateSmemLayout{});

      auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
      if (cute::elect_one_sync()) {
        shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(
            kFP32StateTransactionBytes);
        cute::copy(tma_load_initial_state.with(reinterpret_cast<BarrierType&>(
                       shared_storage.state_acc_tma_barrier)),
                   cta_tma_load_state.partition_S(g_init_tile),
                   cta_tma_load_state.partition_D(s_fp32));
      }
      shared_storage.state_acc_tma_barrier.wait(0);
    }
    __syncthreads();
    cutlass::arch::fence_view_async_shared();

    if constexpr (kExactState) {
      // Kimi-K3: all threads split fp32 into its exact high / low 16 bits
      smem_split_fp32<FP32StateSmemLayout, StateSmemLayout, VD, D, NumThreads>(
          reinterpret_cast<float*>(shared_storage.state_fp32_buf),
          shared_storage.state_acc.begin(), shared_storage.state_lo.begin(),
          threadIdx.x);
    } else {
      // All threads: convert fp32 -> bf16 (round to nearest even), as FlashKDA
      smem_cvt_fp32_to_bf16<FP32StateSmemLayout, StateSmemLayout, VD, D,
                            NumThreads>(
          reinterpret_cast<float*>(shared_storage.state_fp32_buf),
          shared_storage.state_acc.begin(), threadIdx.x);
    }
    __syncthreads();
   }
  } else {
    // No state in: zero-initialize state_acc
    {
      BF16* buf = shared_storage.state_acc.begin();
      constexpr int kTotal = cute::cosize_v<StateSmemLayout>;
      for (int i = threadIdx.x; i < kTotal; i += NumThreads) {
        buf[i] = BF16(0);
      }
    }
    // generic writes -> visible to async proxy (TMA state store covers
    // t_tiles==0)
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
  }

  // Every warp of a warpgroup must run setmaxnreg, idle warps included.
  // The idle warps stay alive for the fp32 final-state conversion below.
  if constexpr (kRegRealloc) {
    if (warp_id >= kComputeThreads / kWarpSize) {
      cutlass::arch::warpgroup_reg_dealloc<kProducerRegs>();
    }
  }

  // --- LOAD warp: issue TMA loads for v, beta, and workspace intermediates
  if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
    Tensor g_v = tma_load_v.get_tma_tensor(make_shape(H, T_total, D));
    Tensor g_beta = tma_load_beta.get_tma_tensor(make_shape(H * T_total));

    LoadPipelineState load_write =
        cutlass::make_producer_start_state<LoadPipeline>();
    auto cta_tma_load_v = tma_load_v.get_slice(Int<0>{});
    auto cta_tma_load_beta = tma_load_beta.get_slice(Int<0>{});
    for (int t = 0; t < t_tiles; ++t) {
      load_pipeline.producer_acquire(load_write);
      using LoadBarrierType = typename LoadPipeline::ProducerBarrierType;
      LoadBarrierType* tma_barrier =
          load_pipeline.producer_get_barrier(load_write);
      int stage = load_write.index();
      int ws_idx = head_idx * total_tiles + tile_base + t;
      if (tile_flags != nullptr) k3_acquire_tile(tile_flags + ws_idx);

      // TMA load v
      if (!zv) {
        auto v_off = g_v.layout()(head_idx, int(bos) + t * CHUNK, v_idx * VD);
        Tensor g_v_tile = make_tensor(
            g_v.data() + v_off,
            make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<VD>{}),
                        stride(g_v.layout())));
        Tensor s_v_tile = make_tensor(
            make_smem_ptr(shared_storage.input[stage].v.begin()), TMAVOLayout{});
        cute::copy(tma_load_v.with(*tma_barrier),
                   cta_tma_load_v.partition_S(g_v_tile),
                   cta_tma_load_v.partition_D(s_v_tile));
      }

      // TMA load beta (1D)
      int beta_linear = head_idx * T_total + (int(bos) + t * CHUNK);
      int beta_aligned = beta_linear & ~7;
      auto beta_off = g_beta.layout()(beta_aligned);
      Tensor g_beta_tile =
          make_tensor(g_beta.data() + beta_off, BetaSmemLayout{});
      Tensor s_beta_tile =
          make_tensor(make_smem_ptr(shared_storage.input[stage].beta.begin()),
                      TMABetaSmemLayout{});
      cute::copy(tma_load_beta.with(*tma_barrier),
                 cta_tma_load_beta.partition_S(g_beta_tile),
                 cta_tma_load_beta.partition_D(s_beta_tile));

      // K1 stores byte images of its swizzled shared-memory tensors.
      // K2 uses the same layouts, so raw bulk copies restore them
      // directly without tensor-map coordinate work or repacking.
      cute::SM90_BULK_COPY_G2S::copy(
          ws_kd + int64_t(ws_idx) * (CHUNK * D),
          reinterpret_cast<uint64_t*>(tma_barrier),
          shared_storage.input[stage].k_decayed.begin(),
          int32_t(CHUNK * D * sizeof(BF16)));
      if constexpr (!NoOut) {
        cute::SM90_BULK_COPY_G2S::copy(
            ws_qd + int64_t(ws_idx) * (CHUNK * D),
            reinterpret_cast<uint64_t*>(tma_barrier),
            shared_storage.input[stage].q_decayed.begin(),
            int32_t(CHUNK * D * sizeof(BF16)));
      }
      cute::SM90_BULK_COPY_G2S::copy(
          ws_kr + int64_t(ws_idx) * (CHUNK * D),
          reinterpret_cast<uint64_t*>(tma_barrier),
          shared_storage.input[stage].k_restored.begin(),
          int32_t(CHUNK * D * sizeof(BF16)));
      cute::SM90_BULK_COPY_G2S::copy(
          ws_gt + int64_t(ws_idx) * D, reinterpret_cast<uint64_t*>(tma_barrier),
          shared_storage.input[stage].g_total.begin(),
          int32_t(D * sizeof(float)));
      cute::SM90_BULK_COPY_G2S::copy(ws_inv + int64_t(ws_idx) * (CHUNK * CHUNK),
                                     reinterpret_cast<uint64_t*>(tma_barrier),
                                     shared_storage.input[stage].INV.begin(),
                                     int32_t(CHUNK * CHUNK * sizeof(BF16)));
      if constexpr (!NoOut) {
        cute::SM90_BULK_COPY_G2S::copy(
            ws_mqk + int64_t(ws_idx) * (CHUNK * CHUNK),
            reinterpret_cast<uint64_t*>(tma_barrier),
            shared_storage.input[stage].Mqk.begin(),
            int32_t(CHUNK * CHUNK * sizeof(BF16)));
      }

      ++load_write;
    }
    load_pipeline.producer_tail(load_write);
  }

  // --- MMA warps
  if (warp_role == WarpRole::MMA) {
    // Inside the branch so that ptxas allocates the math loop against
    // kMathRegs.
    if constexpr (kRegRealloc) {
      cutlass::arch::warpgroup_reg_alloc<kMathRegs>();
    }
    LoadPipelineState load_read;
    StorePipelineState out_write =
        cutlass::make_producer_start_state<StorePipeline>();
    int compute_tid = threadIdx.x;

    constexpr int kValueBlocksPerWarp =
        VD / ((kComputeThreads / kWarpSize) * 16);
    static_assert(kValueBlocksPerWarp == 1 || kValueBlocksPerWarp == 2);

    // Keep this warp's value columns of the recurrent [K,V] state in
    // BF16 C fragments for the entire chunk loop. Phase 1 transposes each
    // fragment into an MMA-B operand with MOVM_T; Phase 6 updates the C
    // fragment in place. Shared memory is touched only at entry and, when
    // requested, once more before the final-state TMA store.
    Tensor resident_s_acc_T =
        make_tensor(make_smem_ptr(shared_storage.state_acc.begin()),
                    TransposedStateSmemLayout{});
    auto resident_mma =
        make_tiled_mma(MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
                       Layout<Shape<_1, _1>>{}, Tile<_16, _16, _16>{});
    const int resident_warp_id = compute_tid / kWarpSize;
    const int resident_lane_id = compute_tid % kWarpSize;
    auto resident_thr_mma = resident_mma.get_slice(resident_lane_id);
    auto resident_load_c =
        make_tiled_copy_C(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, resident_mma);
    auto resident_thr_load_c = resident_load_c.get_slice(resident_lane_id);
    Tensor resident_state_ref =
        local_tile(resident_s_acc_T, make_shape(Int<16>{}, Int<16>{}),
                   make_coord(0, resident_warp_id * kValueBlocksPerWarp));
    auto resident_c_ref = resident_thr_mma.partition_C(resident_state_ref);
    using ResidentStateFragment = decltype(make_fragment_like<BF16>(
        resident_thr_mma.make_fragment_C(resident_c_ref)));
    // The state accumulates in fp32. Rounding the state to bf16 after every
    // 16-token tile adds a fresh 0.2% relative error each time, and a
    // 16k-token chunk has a thousand tiles.
    using ResidentStateAcc =
        decltype(resident_thr_mma.make_fragment_C(resident_c_ref));
    constexpr int kResidentStateRowBlocks = D / 16;
    ResidentStateAcc resident_state[kValueBlocksPerWarp]
                                   [kResidentStateRowBlocks];
    SeqlenT checkpoint_offset = 0;
    if constexpr (HasCheckpoint) {
      checkpoint_offset = checkpoint_offsets[seq_idx];
    }

#pragma unroll
    for (int m = 0; m < kResidentStateRowBlocks; ++m) {
#pragma unroll
      for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
        Tensor state_block = local_tile(
            resident_s_acc_T, make_shape(Int<16>{}, Int<16>{}),
            make_coord(m, resident_warp_id * kValueBlocksPerWarp + bi));
        ResidentStateFragment state_bf16;
        copy(resident_load_c, resident_thr_load_c.partition_S(state_block),
             resident_thr_load_c.retile_D(state_bf16));
        if constexpr (HasStateIn && kExactState) {
          Tensor lo_block = local_tile(
              make_tensor(make_smem_ptr(shared_storage.state_lo.begin()),
                          TransposedStateSmemLayout{}),
              make_shape(Int<16>{}, Int<16>{}),
              make_coord(m, resident_warp_id * kValueBlocksPerWarp + bi));
          ResidentStateFragment state_lo_bits;
          copy(resident_load_c, resident_thr_load_c.partition_S(lo_block),
               resident_thr_load_c.retile_D(state_lo_bits));
          join_state(state_bf16, state_lo_bits, resident_state[bi][m]);
        } else {
          cute::transform(state_bf16, resident_state[bi][m], ToF32{});
        }
      }
    }

    for (int t = 0; t < t_tiles; ++t) {
      load_pipeline.consumer_wait(load_read);
      int load_stage = load_read.index();
      int out_stage = out_write.index();

      Tensor v_tile =
          make_tensor(make_smem_ptr(shared_storage.input[load_stage].v.begin()),
                      VOLayout{});
      Tensor beta_tile = make_tensor(
          make_smem_ptr(shared_storage.input[load_stage].beta.begin()),
          BetaSmemLayout{});
      int beta_smem_offset = (head_idx * T_total + int(bos) + t * CHUNK) & 7;
      Tensor out_tile = make_tensor(
          make_smem_ptr(shared_storage.output[out_stage].out.begin()),
          VOLayout{});

      Tensor k_decayed = make_tensor(
          make_smem_ptr(shared_storage.input[load_stage].k_decayed.begin()),
          MMALayout{});
      Tensor q_decayed = make_tensor(
          make_smem_ptr(shared_storage.input[load_stage].q_decayed.begin()),
          MMALayout{});
      Tensor g_total = make_tensor(
          make_smem_ptr(shared_storage.input[load_stage].g_total.begin()),
          GTotalLayout{});
      Tensor INV = make_tensor(
          make_smem_ptr(shared_storage.input[load_stage].INV.begin()),
          LMLayout{});
      Tensor Mqk = make_tensor(
          make_smem_ptr(shared_storage.input[load_stage].Mqk.begin()),
          LMLayout{});

      Tensor s_acc = make_tensor(
          make_smem_ptr(shared_storage.state_acc.begin()), StateSmemLayout{});
      Tensor s_acc_T =
          make_tensor(make_smem_ptr(shared_storage.state_acc.begin()),
                      TransposedStateSmemLayout{});
      bool export_checkpoint = false;
      if constexpr (HasCheckpoint) {
        export_checkpoint = checkpoint_offset == (t + 1) * CHUNK;
      }

      // Fused MMA: v_sub, v_beta, U=INV@v, out=q@s, out+=Mqk@U, s_acc_update
      // Each warp handles VD / 4 value columns in 16-column blocks.
      // U stays in registers via SM75_U32x1_MOVM_T (no smem round-trip)
      {
        Tensor k_restored_t = make_tensor(
            make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()),
            TransposedMMALayout{});

        auto mma =
            make_tiled_mma(MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
                           Layout<Shape<_1, _1>>{}, Tile<_16, _16, _16>{});

        const int warp_id = compute_tid / 32;
        const int lane_id = compute_tid % 32;
        const int group_id = (lane_id / 4) % 8;

        ThrMMA thr_mma = mma.get_slice(lane_id);

        // A copy: K_INTER → LDSM_N (for k_decayed, q_decayed, INV, Mqk)
        auto smem_tiled_copy_A =
            make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(lane_id);

        // A copy: MN_INTER → LDSM_T (for k_restored_t in Phase 7)
        auto smem_tiled_copy_A_T =
            make_tiled_copy_A(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, mma);
        auto smem_thr_copy_A_T = smem_tiled_copy_A_T.get_thread_slice(lane_id);

        // C load/store
        auto smem_tiled_load_C =
            make_tiled_copy_C(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
        auto smem_thr_load_C = smem_tiled_load_C.get_slice(lane_id);
        auto smem_tiled_store_C =
            make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, BF16>{}, mma);
        auto smem_thr_store_C = smem_tiled_store_C.get_slice(lane_id);

        // C load/store transposed (for Phase 6 state access via s_acc_T)
        auto smem_tiled_store_C_T =
            make_tiled_copy_C(Copy_Atom<SM90_U16x8_STSM_T, BF16>{}, mma);
        auto smem_thr_store_C_T = smem_tiled_store_C_T.get_slice(lane_id);

        // State spill to shared memory: bf16 (FlashKDA), or for ExactState the
        // exact high / low 16 bits into state_acc / state_lo (Kimi-K3).
        auto spill = [&](auto const& fragment, auto& s_block, int m_blk,
                         int v_blk) {
          if constexpr (kExactState) {
            ResidentStateFragment hi_bits, lo_bits;
            split_state(fragment, hi_bits, lo_bits);
            copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(hi_bits),
                 smem_thr_store_C_T.partition_D(s_block));
            Tensor lo_block = local_tile(
                make_tensor(make_smem_ptr(shared_storage.state_lo.begin()),
                            TransposedStateSmemLayout{}),
                make_shape(Int<16>{}, Int<16>{}), make_coord(m_blk, v_blk));
            copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(lo_bits),
                 smem_thr_store_C_T.partition_D(lo_block));
          } else {
            auto state_bf16 = narrow_state<ResidentStateFragment>(fragment);
            copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(state_bf16),
                 smem_thr_store_C_T.partition_D(s_block));
          }
        };

        Tensor A_ref = local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}),
                                  make_coord(0, 0));
        Tensor B_ref = local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}),
                                  make_coord(0, 0));
        Tensor C_ref = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}),
                                  make_coord(0, 0));

        Tensor tCrAi_k =
            make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
        auto tCrAi_k_view = smem_thr_copy_A.retile_D(tCrAi_k);
        auto tCrA_k = thr_mma.partition_fragment_A(A_ref);

        Tensor tCrAi_q =
            make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
        auto tCrAi_q_view = smem_thr_copy_A.retile_D(tCrAi_q);
        auto tCrA_q = thr_mma.partition_fragment_A(A_ref);

        auto tCrB = thr_mma.partition_fragment_B(B_ref);

        auto tCrC_ref = thr_mma.partition_C(C_ref);

        using AccFragT = decltype(thr_mma.make_fragment_C(tCrC_ref));
        using SFragT = decltype(make_fragment_like<BF16>(
            thr_mma.make_fragment_C(tCrC_ref)));
        using AFragT = decltype(thr_mma.partition_fragment_A(A_ref));
        using BFragT_u = decltype(thr_mma.partition_fragment_B(B_ref));

        AccFragT u_acc[kValueBlocksPerWarp], out_acc[kValueBlocksPerWarp];
#pragma unroll
        for (int i = 0; i < kValueBlocksPerWarp; ++i) {
          u_acc[i] = thr_mma.make_fragment_C(tCrC_ref);
          clear(u_acc[i]);
        }
#pragma unroll
        for (int i = 0; i < kValueBlocksPerWarp; ++i) {
          out_acc[i] = thr_mma.make_fragment_C(tCrC_ref);
          clear(out_acc[i]);
        }

        // ======== Phase 1: Dual GEMM k@s and q@s ========
        constexpr int K_BLOCKS = decltype(cute::size<1>(k_decayed))::value / 16;

        {
          copy(smem_tiled_copy_A,
               smem_thr_copy_A.partition_S(
                   local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}),
                              make_coord(0, 0))),
               tCrAi_k_view);
          if constexpr (!NoOut) {
            copy(smem_tiled_copy_A,
                 smem_thr_copy_A.partition_S(
                     local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}),
                                make_coord(0, 0))),
                 tCrAi_q_view);
          }

#pragma unroll
          for (int k = 0; k < K_BLOCKS; ++k) {
            cute::transform(tCrAi_k, tCrA_k, cute::identity{});
            if constexpr (!NoOut) {
              cute::transform(tCrAi_q, tCrA_q, cute::identity{});
            }
            movm_transpose_c_to_b_16x16(
                narrow_state<ResidentStateFragment>(resident_state[0][k]),
                tCrB);
            gemm(thr_mma, tCrA_k(_, _, Int<0>{}), tCrB(_, _, Int<0>{}),
                 u_acc[0]);
            if constexpr (!NoOut) {
              gemm(thr_mma, tCrA_q(_, _, Int<0>{}), tCrB(_, _, Int<0>{}),
                   out_acc[0]);
            }

            if constexpr (kValueBlocksPerWarp == 2) {
              movm_transpose_c_to_b_16x16(
                  narrow_state<ResidentStateFragment>(resident_state[1][k]),
                  tCrB);
            }

            if (k + 1 < K_BLOCKS) {
              copy(smem_tiled_copy_A,
                   smem_thr_copy_A.partition_S(
                       local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}),
                                  make_coord(0, k + 1))),
                   tCrAi_k_view);
              if constexpr (!NoOut) {
                copy(smem_tiled_copy_A,
                     smem_thr_copy_A.partition_S(local_tile(
                         q_decayed, make_shape(Int<16>{}, Int<16>{}),
                         make_coord(0, k + 1))),
                     tCrAi_q_view);
              }
            }

            if constexpr (kValueBlocksPerWarp == 2) {
              gemm(thr_mma, tCrA_k(_, _, Int<0>{}), tCrB(_, _, Int<0>{}),
                   u_acc[1]);
              if constexpr (!NoOut) {
                gemm(thr_mma, tCrA_q(_, _, Int<0>{}), tCrB(_, _, Int<0>{}),
                     out_acc[1]);
              }
            }
          }
        }

        // ======== Phase 2: Cast out (keep in regs), load v/INV/beta ========
        SFragT out_bf16[kValueBlocksPerWarp];
        if constexpr (!NoOut) {
#pragma unroll
          for (int i = 0; i < kValueBlocksPerWarp; ++i)
            cute::transform(out_acc[i], out_bf16[i],
                            [] __device__(float x) { return BF16(x); });
        }

        SFragT v_bf16[kValueBlocksPerWarp];
#pragma unroll
        for (int i = 0; i < kValueBlocksPerWarp; ++i) {
          if (zv) {
            cute::fill(v_bf16[i], BF16(0.0f));
          } else {
            Tensor v_block =
                local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}),
                           make_coord(0, warp_id * kValueBlocksPerWarp + i));
            copy(smem_tiled_load_C, smem_thr_load_C.partition_S(v_block),
                 smem_thr_load_C.retile_D(v_bf16[i]));
          }
        }

        copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(INV), tCrAi_k_view);
        cute::transform(tCrAi_k, tCrA_k, cute::identity{});

        BF16 beta0 = BF16(sigmoid_tanh_approx_f32(
            float(beta_tile(beta_smem_offset + group_id))));
        BF16 beta1 = BF16(sigmoid_tanh_approx_f32(
            float(beta_tile(beta_smem_offset + group_id + 8))));

        // ======== Phase 3: u = (v - u) * beta; u = INV @ u (per block)
        // ========
        SFragT u_bf16[kValueBlocksPerWarp];
        uint32_t u_b_regs[4];

#pragma unroll
        for (int i = 0; i < kValueBlocksPerWarp; ++i) {
          cute::transform(u_acc[i], u_bf16[i],
                          [] __device__(float x) { return BF16(x); });

#pragma unroll
          for (int a = 0; a < 2; ++a) {
#pragma unroll
            for (int d = 0; d < 2; ++d) {
              auto c0 = make_coord(make_coord(a, 0), 0, d);
              auto c1 = make_coord(make_coord(a, 1), 0, d);
              u_bf16[i](c0) = (v_bf16[i](c0) - u_bf16[i](c0)) * beta0;
              u_bf16[i](c1) = (v_bf16[i](c1) - u_bf16[i](c1)) * beta1;
            }
          }

          uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16[i](0));
          SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
          SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
          SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
          SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

          auto tCrB_u_tmp = thr_mma.partition_fragment_B(B_ref);
          uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_tmp(0));
          b_dst[0] = u_b_regs[0];
          b_dst[1] = u_b_regs[1];
          b_dst[2] = u_b_regs[2];
          b_dst[3] = u_b_regs[3];

          clear(u_acc[i]);
          gemm(thr_mma, tCrA_k(_, _, Int<0>{}), tCrB_u_tmp(_, _, Int<0>{}),
               u_acc[i]);

          cute::transform(u_acc[i], u_bf16[i],
                          [] __device__(float x) { return BF16(x); });
        }

        // ======== Phase 4: Load Mqk, MOVM_T → tCrB_u_arr, Mqk@U + add out
        // ========
        if constexpr (!NoOut) {
          copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(Mqk),
               tCrAi_k_view);
          cute::transform(tCrAi_k, tCrA_k, cute::identity{});
        }

        BFragT_u tCrB_u_arr[kValueBlocksPerWarp];

#pragma unroll
        for (int i = 0; i < kValueBlocksPerWarp; ++i) {
          uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16[i](0));
          SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
          SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
          SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
          SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

          tCrB_u_arr[i] = thr_mma.partition_fragment_B(B_ref);
          uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_arr[i](0));
          b_dst[0] = u_b_regs[0];
          b_dst[1] = u_b_regs[1];
          b_dst[2] = u_b_regs[2];
          b_dst[3] = u_b_regs[3];

          if constexpr (!NoOut) {
            clear(out_acc[i]);
            gemm(thr_mma, tCrA_k(_, _, Int<0>{}),
                 tCrB_u_arr[i](_, _, Int<0>{}), out_acc[i]);

            SFragT gemm_bf16;
            cute::transform(out_acc[i], gemm_bf16,
                            [] __device__(float x) { return BF16(x); });
            cute::transform(out_bf16[i], gemm_bf16, out_bf16[i],
                            [] __device__(BF16 c, BF16 a) { return c + a; });
          }
        }

        if constexpr (!NoOut) {
          // Late output-acquire (cycle trim): first out-stage write is in
          // phase 5, so ownership is needed only now; the wait typically
          // finds the stage already released.
          store_pipeline.producer_acquire(out_write);
// ======== Phase 5: Store final out ========
#pragma unroll
          for (int i = 0; i < kValueBlocksPerWarp; ++i) {
            Tensor out_block =
                local_tile(out_tile, make_shape(Int<16>{}, Int<16>{}),
                           make_coord(0, warp_id * kValueBlocksPerWarp + i));
            copy(smem_tiled_store_C, smem_thr_store_C.retile_S(out_bf16[i]),
                 smem_thr_store_C.partition_D(out_block));
          }
        }

        // ======== Phase 6: s_acc update ========
        // s_acc[D, VD] = s_acc * g_total +
        //                 k_restored_t[D, 16] @ U[16, VD]
        // Each warp updates its VD/4 value columns.
        // U is already in tCrB_u_arr[0..1] as B operands (from Phase 4 MOVM_T)
        constexpr int PREFETCH = 1;
        constexpr int S_M_BLOCKS =
            decltype(cute::size<0>(k_restored_t))::value / 16;

        Tensor tCrAi_kr =
            make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
        auto tCrAi_kr_view = smem_thr_copy_A_T.retile_D(tCrAi_kr);

        AFragT ring_A_kr[PREFETCH];
        float ring_g0[PREFETCH], ring_g1[PREFETCH];

#pragma unroll
        for (int i = 0; i < PREFETCH; ++i) {
          Tensor kr_block = local_tile(
              k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(i, 0));
          copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_block),
               tCrAi_kr_view);
          cute::transform(tCrAi_kr, ring_A_kr[i], cute::identity{});

          ring_g0[i] = g_total(i * 16 + group_id);
          ring_g1[i] = g_total(i * 16 + group_id + 8);
        }

#pragma unroll
        for (int m = 0; m < S_M_BLOCKS; ++m) {
          const int slot = m % PREFETCH;

          float g0 = ring_g0[slot];
          float g1 = ring_g1[slot];

#pragma unroll
          for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
            clear(u_acc[bi]);
            gemm(thr_mma, ring_A_kr[slot](_, _, Int<0>{}),
                 tCrB_u_arr[bi](_, _, Int<0>{}), u_acc[bi]);
          }

          if (m + PREFETCH < S_M_BLOCKS) {
            Tensor kr_next =
                local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}),
                           make_coord(m + PREFETCH, 0));
            copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_next),
                 tCrAi_kr_view);
            cute::transform(tCrAi_kr, ring_A_kr[slot], cute::identity{});

            ring_g0[slot] = g_total((m + PREFETCH) * 16 + group_id);
            ring_g1[slot] = g_total((m + PREFETCH) * 16 + group_id + 8);
          }

#pragma unroll
          for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
            auto& state_fragment = resident_state[bi][m];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
#pragma unroll
              for (int d = 0; d < 2; ++d) {
                auto c0 = make_coord(make_coord(a, 0), 0, d);
                auto c1 = make_coord(make_coord(a, 1), 0, d);
                state_fragment(c0) =
                    fmaf(state_fragment(c0), g0, u_acc[bi](c0));
                state_fragment(c1) =
                    fmaf(state_fragment(c1), g1, u_acc[bi](c1));
              }
            }

            // The store warp observes the last output-stage commit only
            // after these writes and the following shared-memory fence.
            if constexpr (HasStateOut && !kSpillAfterUpdate) {
              if (t + 1 == t_tiles || export_checkpoint) {
                Tensor s_block = local_tile(
                    s_acc_T, make_shape(Int<16>{}, Int<16>{}),
                    make_coord(m, warp_id * kValueBlocksPerWarp + bi));
                spill(state_fragment, s_block, m,
                      warp_id * kValueBlocksPerWarp + bi);
              }
            } else if (export_checkpoint && !kSpillAfterUpdate) {
              Tensor s_block =
                  local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}),
                             make_coord(m, warp_id * kValueBlocksPerWarp + bi));
              spill(state_fragment, s_block, m,
                    warp_id * kValueBlocksPerWarp + bi);
            }
          }
        }
        // Kimi-K3: the StateFP32 final state is spilled after the tile loop
        // (below), which keeps it out of the main loop's register budget
        // (measured on sm_107, C256 2 x 8192 x 12 heads, VD=16: in-loop bf16
        // spill 220 us, after the loop 211.5 us). The values are the same: the
        // resident state after the last tile.
        if (kSpillAfterUpdate &&
            ((HasStateOut && !StateFP32 && t + 1 == t_tiles) ||
             export_checkpoint)) {
#pragma unroll
          for (int m = 0; m < S_M_BLOCKS; ++m) {
#pragma unroll
            for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
              Tensor s_block =
                  local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}),
                             make_coord(m, warp_id * kValueBlocksPerWarp + bi));
              spill(resident_state[bi][m], s_block, m,
                    warp_id * kValueBlocksPerWarp + bi);
            }
          }
        }
      }
      if constexpr (HasCheckpoint) {
        if (export_checkpoint) {
          cutlass::arch::NamedBarrier checkpoint_barrier(kComputeThreads, 0);
          checkpoint_barrier.arrive_and_wait();
          const int64_t checkpoint_base =
              (int64_t(seq_idx * H + head_idx) * D + v_idx * VD) * D;
          for (int state_idx = compute_tid; state_idx < VD * D;
               state_idx += kComputeThreads) {
            const int row = state_idx / D;
            const int col = state_idx % D;
            if constexpr (kExactState) {
              Tensor s_lo =
                  make_tensor(make_smem_ptr(shared_storage.state_lo.begin()),
                              StateSmemLayout{});
              checkpoint_state_ptr[checkpoint_base + state_idx] =
                  join_bits(s_acc(row, col), s_lo(row, col));
            } else {
              checkpoint_state_ptr[checkpoint_base + state_idx] =
                  StateT(s_acc(row, col));
            }
          }
          checkpoint_barrier.arrive_and_wait();
        }
      }
      // The collective commit releases this input stage and publishes
      // both the output tile and an optional final-state spill.
      cutlass::arch::fence_view_async_shared();
      if constexpr (!NoOut) {
        store_pipeline.producer_commit(out_write);
      }
      load_pipeline.consumer_release(load_read);
      ++load_read;
      ++out_write;
    }
    if constexpr (HasStateOut && StateFP32) {
      // Kimi-K3: the fp32 final state -> state_acc after the loop, rounded to
      // bf16 as FlashKDA's spill, or for ExactState its exact high / low 16
      // bits -> (state_acc, state_lo).
      const int warp_id = compute_tid / 32;
      const int lane_id = compute_tid % 32;
      auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
                                Layout<Shape<_1, _1>>{}, Tile<_16, _16, _16>{});
      auto store_C_T =
          make_tiled_copy_C(Copy_Atom<SM90_U16x8_STSM_T, BF16>{}, mma);
      auto thr_store_C_T = store_C_T.get_slice(lane_id);
      Tensor hi_T = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()),
                                TransposedStateSmemLayout{});
      Tensor lo_T = make_tensor(make_smem_ptr(shared_storage.state_lo.begin()),
                                TransposedStateSmemLayout{});
#pragma unroll
      for (int m = 0; m < kResidentStateRowBlocks; ++m) {
#pragma unroll
        for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
          auto coord = make_coord(m, warp_id * kValueBlocksPerWarp + bi);
          Tensor hb = local_tile(hi_T, make_shape(Int<16>{}, Int<16>{}), coord);
          if constexpr (kExactState) {
            ResidentStateFragment hi_bits, lo_bits;
            split_state(resident_state[bi][m], hi_bits, lo_bits);
            Tensor lb =
                local_tile(lo_T, make_shape(Int<16>{}, Int<16>{}), coord);
            copy(store_C_T, thr_store_C_T.retile_S(hi_bits),
                 thr_store_C_T.partition_D(hb));
            copy(store_C_T, thr_store_C_T.retile_S(lo_bits),
                 thr_store_C_T.partition_D(lb));
          } else {
            auto state_bf16 =
                narrow_state<ResidentStateFragment>(resident_state[bi][m]);
            copy(store_C_T, thr_store_C_T.retile_S(state_bf16),
                 thr_store_C_T.partition_D(hb));
          }
        }
      }
    }
  }

  if (warp_role == WarpRole::STORE && lane_predicate && !NoOut) {
    Tensor g_out = tma_store_out.get_tma_tensor(make_shape(H, T_total, D));
    auto cta_tma_store = tma_store_out.get_slice(Int<0>{});
    StorePipelineState out_read;
    for (int t = 0; t < t_tiles; ++t) {
      store_pipeline.consumer_wait(out_read);
      int stage = out_read.index();
      int actual_len = min(CHUNK, seq_len - t * CHUNK);

      BF16* out_stage_ptr = shared_storage.output[stage].out.begin();

      if (actual_len < CHUNK) {
        // Manual store for tail tile to avoid overwriting next sequence
        // Only one thread runs here, so loop over this V slice.
        Tensor s_out = make_tensor(make_smem_ptr(out_stage_ptr), VOLayout{});
        for (int row = 0; row < actual_len; ++row) {
          int64_t global_base =
              (bos + t * CHUNK + row) * H * D + head_idx * D + v_idx * VD;
          for (int col = 0; col < VD; ++col) {
            out_raw_ptr[global_base + col] = s_out(row, col);
          }
        }
      } else {
        // TMA store for full tiles
        auto out_off =
            g_out.layout()(head_idx, int(bos) + t * CHUNK, v_idx * VD);
        Tensor g_out_tile = make_tensor(
            g_out.data() + out_off,
            make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<VD>{}),
                        stride(g_out.layout())));
        Tensor s_out_tile =
            make_tensor(make_smem_ptr(out_stage_ptr), TMAVOLayout{});
        cute::copy(tma_store_out, cta_tma_store.partition_S(s_out_tile),
                   cta_tma_store.partition_D(g_out_tile));
        tma_store_arrive();
      }

      tma_store_wait<0>();
      store_pipeline.consumer_release(out_read);
      ++out_read;
    }

    if constexpr (HasStateOut && !StateFP32) {
      // BF16 state: TMA store directly from state_acc
      Tensor g_final =
          tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
      auto state_off = g_final.layout()(seq_idx * H + head_idx, v_idx * VD, 0);
      Tensor g_final_tile =
          make_tensor(g_final.data() + state_off,
                      make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}),
                                  stride(g_final.layout())));
      Tensor s_state =
          make_tensor(make_smem_ptr(shared_storage.state_acc.begin()),
                      TMAStateSmemLayout{});

      auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
      cute::copy(tma_store_final_state,
                 cta_tma_store_state.partition_S(s_state),
                 cta_tma_store_state.partition_D(g_final_tile));
      tma_store_arrive();
      tma_store_wait<0>();
    }
  }

  if constexpr (HasStateOut && StateFP32) {
    // FP32 state: all threads sync, convert bf16->fp32, then STORE warp does
    // TMA
    using FP32StateSmemLayout = typename Layouts::FP32StateSmemLayout;
    using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

    __syncthreads();  // all warps sync — pipeline smem now free

    if constexpr (kExactState) {
      // Kimi-K3: exact fp32 from the high / low 16 bits
      smem_join_fp32<StateSmemLayout, FP32StateSmemLayout, VD, D, NumThreads>(
          shared_storage.state_acc.begin(), shared_storage.state_lo.begin(),
          reinterpret_cast<float*>(shared_storage.state_fp32_buf), threadIdx.x);
    } else {
      // The bf16-rounded state, widened to fp32, as FlashKDA
      smem_cvt_bf16_to_fp32<StateSmemLayout, FP32StateSmemLayout, VD, D,
                            NumThreads>(
          shared_storage.state_acc.begin(),
          reinterpret_cast<float*>(shared_storage.state_fp32_buf), threadIdx.x);
    }
    cutlass::arch::fence_view_async_shared();  // generic-proxy writes ->
                                               // visible to async proxy (TMA)
    __syncthreads();                           // conversion complete

    if (warp_role == WarpRole::STORE && lane_predicate) {
      Tensor g_final = tma_store_final_state.get_tma_tensor(
          make_shape(kOutRowsMul * N * H, D, D));
      auto state_off = g_final.layout()(out_row_base + seq_idx * H + head_idx,
                                        v_idx * VD, 0);
      Tensor g_final_tile =
          make_tensor(g_final.data() + state_off,
                      make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}),
                                  stride(g_final.layout())));
      Tensor s_fp32 = make_tensor(make_smem_ptr(reinterpret_cast<float*>(
                                      shared_storage.state_fp32_buf)),
                                  TMAFP32StateSmemLayout{});

      auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
      cute::copy(tma_store_final_state, cta_tma_store_state.partition_S(s_fp32),
                 cta_tma_store_state.partition_D(g_final_tile));
      tma_store_arrive();
      tma_store_wait<0>();
    }
  }
}
