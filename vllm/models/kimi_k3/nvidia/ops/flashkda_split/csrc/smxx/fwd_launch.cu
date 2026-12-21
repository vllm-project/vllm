// Kimi-K3: FlashKDA fwd_launch.cu @ vllm-project/FlashKDA 17a037d (MIT, see
// LICENSE.FlashKDA), changed only to take `mode` (bit 0: run K1 prepare, bit 1:
// run K2 recurrence, bit 2: exact fp32 state I/O for the segment-parallel
// prefill's partials, fwd_kernel2.cuh ExactState, bit 3: K2 without outputs,
// bit 4: K2 with v = 0) and to instantiate varlen int32 only. Kimi-K3: K2
// picks a V slicing (16, 32, 64 columns or the full tile) per launch shape,
// see the policy below.
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "fwd.h"
#include "fwd_kernel1.cuh"
#include "fwd_kernel2.cuh"
#include "k2_tc.cuh"
K31SG_DEFINE_SET_RANK(fwd_launch)  // rank of the timeout line (binding: set_spin_rank)

// ==================== launch_fwd ====================
template <int D, bool HasStateIn, bool HasStateOut, bool StateFP32,
          bool HasCheckpoint, bool IsVarlen, typename SeqlenT>
void launch_fwd(
    cutlass::bfloat16_t const* q_ptr, cutlass::bfloat16_t const* k_ptr,
    cutlass::bfloat16_t const* v_ptr, cutlass::bfloat16_t const* g_bf16_ptr,
    cutlass::bfloat16_t const* beta_ptr, void const* initial_state_ptr,
    float scale, void* final_state_ptr, void* checkpoint_state_ptr,
    SeqlenT const* checkpoint_offsets_ptr, cutlass::bfloat16_t* out_ptr,
    void* workspace_ptr, int total_tiles, int T_total, int H, int N,
    SeqlenT const* cu_seqlens_ptr, float const* A_log_ptr,
    float const* dt_bias_ptr, float gate_scale, int num_sms,
    cudaStream_t stream, int mode) {
  using BF16 = cutlass::bfloat16_t;
  constexpr int kInputStages = 3;
  constexpr int kOutputStages = 2;
  constexpr int CHUNK = 16;

  using K1L = K1Layouts<D, CHUNK>;
  using K2L = K2Layouts<D, CHUNK>;
  using WS = WorkspaceSizes<CHUNK, D>;

  // Raw bulk copies make the swizzled shared-memory layout a private ABI
  // between K1 and K2. Fail at compile time if either side changes alone.
  static_assert(
      std::is_same_v<typename K1L::MMALayout, typename K2L::MMALayout>);
  static_assert(
      std::is_same_v<typename K1L::GTotalLayout, typename K2L::GTotalLayout>);
  static_assert(std::is_same_v<typename K1L::LMLayout, typename K2L::LMLayout>);

  // TMA layouts for Kernel 1
  using TMAQKLayout = typename K1L::TMAQKLayout;
  using TMAGLayout = typename K1L::TMAGLayout;
  using TMABetaSmemLayout = typename K1L::TMABetaSmemLayout;
  using TMAGTotalSmemLayout = typename K1L::TMAGTotalSmemLayout;

  // TMA layouts for Kernel 2
  using TMAVOLayout = typename K2L::TMAVOLayout;
  using TMAStateSmemLayout = typename K2L::TMAStateSmemLayout;
  using TMAFP32StateSmemLayout = typename K2L::TMAFP32StateSmemLayout;

  // --- gmem layouts for original tensors
  auto gmem_layout =
      make_layout(make_shape(H, T_total, D), make_stride(D, D * H, 1));
  // 1D beta layout: [H*T] contiguous
  auto beta_gmem_layout = make_layout(make_shape(H * T_total));
  auto state_gmem_layout = make_layout(make_shape(N * H, D, D), LayoutRight{});
  // Kimi-K3 (PFCP7): mode bit 7 = Dual transition pass (M and C of every
  // sequence in one K2 grid); its final state holds 2N rows (M, then C).
  const bool dual = (mode & 128) != 0;
  auto final_gmem_layout = make_layout(
      make_shape((dual ? 2 : 1) * N * H, D, D), LayoutRight{});

  Tensor m_q = make_tensor(make_gmem_ptr(q_ptr), gmem_layout);
  Tensor m_k = make_tensor(make_gmem_ptr(k_ptr), gmem_layout);
  Tensor m_v = make_tensor(make_gmem_ptr(v_ptr), gmem_layout);
  Tensor m_out = make_tensor(make_gmem_ptr(out_ptr), gmem_layout);
  Tensor m_beta = make_tensor(make_gmem_ptr<BF16>(beta_ptr), beta_gmem_layout);

  // --- Workspace gmem layouts (separated arrays)
  int64_t n_ht = int64_t(H) * total_tiles;
  char* ws = reinterpret_cast<char*>(workspace_ptr);
  BF16* ws_kd = reinterpret_cast<BF16*>(ws);
  BF16* ws_qd = reinterpret_cast<BF16*>(ws + n_ht * WS::kKDecayed);
  BF16* ws_kr =
      reinterpret_cast<BF16*>(ws + n_ht * (WS::kKDecayed + WS::kQDecayed));
  float* ws_gt = reinterpret_cast<float*>(
      ws + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored));
  BF16* ws_inv =
      reinterpret_cast<BF16*>(ws + n_ht * (WS::kKDecayed + WS::kQDecayed +
                                           WS::kKRestored + WS::kGTotal));
  BF16* ws_mqk = reinterpret_cast<BF16*>(
      ws + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored +
                   WS::kGTotal + WS::kINV));

  unsigned* tile_flags =
      (mode & 512) && (mode & 3) == 3
          ? reinterpret_cast<unsigned*>(
                ws + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored +
                             WS::kGTotal + WS::kINV + WS::kMqk))
          : nullptr;
  const int k1_max_chunks =
      tile_flags ? std::max(1, std::min(total_tiles, mode >> 16)) : 0;

  // --- TMA descriptors for Kernel 1 inputs
  auto tma_load_q = make_tma_copy(SM90_TMA_LOAD{}, m_q, TMAQKLayout{});
  auto tma_load_k = make_tma_copy(SM90_TMA_LOAD{}, m_k, TMAQKLayout{});
  auto tma_load_beta =
      make_tma_copy(SM90_TMA_LOAD{}, m_beta, TMABetaSmemLayout{});

  Tensor m_g = make_tensor(make_gmem_ptr(g_bf16_ptr), gmem_layout);
  auto tma_load_g = make_tma_copy(SM90_TMA_LOAD{}, m_g, TMAQKLayout{});

  auto dt_bias_gmem_layout = make_layout(make_shape(H, D), LayoutRight{});
  Tensor m_dt_bias =
      make_tensor(make_gmem_ptr(dt_bias_ptr), dt_bias_gmem_layout);
  auto tma_load_dt_bias =
      make_tma_copy(SM90_TMA_LOAD{}, m_dt_bias, TMAGTotalSmemLayout{});

  // --- TMA descriptors for Kernel 2 inputs and outputs. Workspace payloads
  // use the raw bulk-copy pointers above rather than tensor maps.
  auto tma_load_v = make_tma_copy(SM90_TMA_LOAD{}, m_v, TMAVOLayout{});
  auto tma_load_beta2 =
      make_tma_copy(SM90_TMA_LOAD{}, m_beta, TMABetaSmemLayout{});
  auto tma_store_out = make_tma_copy(SM90_TMA_STORE{}, m_out, TMAVOLayout{});

  // --- State TMA descriptors (conditional on HasStateIn/HasStateOut and
  // StateFP32)
  auto make_state_tma = [&](auto state_smem_layout,
                            auto fp32_state_smem_layout) {
    if constexpr (StateFP32) {
      // FP32 state TMA descriptors
      auto m_initial_fp32 = make_tensor(
          make_gmem_ptr(static_cast<float const*>(initial_state_ptr)),
          state_gmem_layout);
      auto m_final_fp32 =
          make_tensor(make_gmem_ptr(static_cast<float*>(final_state_ptr)),
                      final_gmem_layout);
      auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, m_initial_fp32,
                                    fp32_state_smem_layout);
      auto tma_store =
          make_tma_copy(SM90_TMA_STORE{}, m_final_fp32, fp32_state_smem_layout);
      return cute::make_tuple(tma_load, tma_store);
    } else {
      // BF16 state TMA descriptors (or dummy for no-state)
      auto state_ptr_load =
          HasStateIn
              ? static_cast<BF16 const*>(initial_state_ptr)
              : reinterpret_cast<BF16 const*>(out_ptr);  // dummy, never used
      auto state_ptr_store =
          HasStateOut ? static_cast<BF16*>(final_state_ptr)
                      : reinterpret_cast<BF16*>(out_ptr);  // dummy, never used
      auto m_init =
          make_tensor(make_gmem_ptr(state_ptr_load), state_gmem_layout);
      auto m_final =
          make_tensor(make_gmem_ptr(state_ptr_store), state_gmem_layout);
      auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, m_init, state_smem_layout);
      auto tma_store =
          make_tma_copy(SM90_TMA_STORE{}, m_final, state_smem_layout);
      return cute::make_tuple(tma_load, tma_store);
    }
  };
  auto [tma_load_initial_state, tma_store_final_state] =
      make_state_tma(TMAStateSmemLayout{}, TMAFP32StateSmemLayout{});
  // ===== Launch Kernel 1 (prepare) =====
#if BLOCK_LEVEL_K1 >= 0
  auto launch_k1 = [&](cudaStream_t k1_stream) {
    constexpr int kK1Threads = 128;
    using SharedStorageK1T = SharedStorageK1<K1L>;
    int smem_size_k1 = sizeof(SharedStorageK1T);

    auto kernel1 =
        _flash_kda_fwd_prepare<decltype(tma_load_q), decltype(tma_load_k),
                               decltype(tma_load_beta), decltype(tma_load_g),
                               decltype(tma_load_dt_bias), CHUNK, D, kK1Threads,
                               IsVarlen, SeqlenT>;

    cudaFuncSetAttribute(kernel1, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         smem_size_k1);

    dim3 grid_k1 = k1_max_chunks > 0 ? dim3(k1_max_chunks * N * H, 1)
                                     : dim3(total_tiles, H);
    dim3 block_k1(kK1Threads);

    kernel1<<<grid_k1, block_k1, smem_size_k1, k1_stream>>>(
        tma_load_q, tma_load_k, tma_load_beta, tma_load_g, tma_load_dt_bias,
        scale, T_total, H, N, cu_seqlens_ptr, total_tiles, A_log_ptr,
        gate_scale, ws_kd, ws_qd, ws_kr, ws_gt, ws_inv, ws_mqk, k1_max_chunks,
        tile_flags);
  };
  // Kimi-K3: bit 9 overlaps K1 with K2: K2 runs on a high-priority side
  // stream and takes each tile when K1 publishes it (per-(head, tile) flags
  // after the workspace; K1 in chunk-major order, max chunks per sequence in
  // mode bits 16-31).
  const bool overlap = (mode & 512) && (mode & 3) == 3;
  struct Tail {
    std::function<void()> f;
    ~Tail() {
      if (f) f();
    }
  } tail;
  cudaStream_t k2_stream = stream;
  if (overlap) {
    static cudaStream_t side = [] {
      int lo, hi;
      cudaDeviceGetStreamPriorityRange(&lo, &hi);
      cudaStream_t st;
      cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, hi);
      return st;
    }();
    static cudaEvent_t ev_fork = [] {
      cudaEvent_t e;
      cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
      return e;
    }();
    static cudaEvent_t ev_join = [] {
      cudaEvent_t e;
      cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
      return e;
    }();
    cudaMemsetAsync(tile_flags, 0, size_t(n_ht) * sizeof(unsigned), stream);
    cudaEventRecord(ev_fork, stream);
    cudaStreamWaitEvent(side, ev_fork, 0);
    k2_stream = side;
    tail.f = [&, side_stream = side] {
      launch_k1(stream);
      cudaEventRecord(ev_join, side_stream);
      cudaStreamWaitEvent(stream, ev_join, 0);
    };
  } else if (mode & 1) {
    launch_k1(stream);
  }
#endif

  // The overlapped K2 spins on K1's flags, so its whole grid must be
  // resident at once (a high-priority K2 block waiting for a slot would
  // starve K1).
  auto require_resident = [&](auto kernel, int threads, int smem, int blocks) {
    if (!overlap) return;
    int per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem);
    if (per_sm * num_sms < blocks) {
      throw std::runtime_error(
          "k3_flashkda_split: overlapped K1 / K2 needs the K2 grid resident (" +
          std::to_string(blocks) + " blocks, " + std::to_string(per_sm) +
          " per SM)");
    }
  };
  // ===== Launch Kernel 2 (recurrence) =====
#if BLOCK_LEVEL_K2 >= 0
  if (mode & 2) {
    // Kimi-K3: bit 5 runs the recurrence on the tcgen05 tensor cores
    // (k2_tc.cuh; fp32 state, varlen, no checkpoint). Bit 8 dumps dev clock
    // stamps over CTA (0, 0)'s final state.
    if (mode & 32) {
      if constexpr (StateFP32 && !HasCheckpoint && IsVarlen &&
                    std::is_same_v<SeqlenT, int32_t>) {
        auto launch = [&](auto kernel, int threads) {
          cudaFuncSetAttribute(kernel,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               k2tc::kSmemBytes);
          require_resident(kernel, threads, k2tc::kSmemBytes, H * N);
          kernel<<<dim3(H, N), dim3(threads), k2tc::kSmemBytes, k2_stream>>>(
              v_ptr, beta_ptr, static_cast<float const*>(initial_state_ptr),
              static_cast<float*>(final_state_ptr), out_ptr, T_total, H, N,
              cu_seqlens_ptr, total_tiles, ws_kd, ws_qd, ws_kr, ws_gt, ws_inv,
              ws_mqk, int((mode >> 8) & 1), tile_flags);
        };
        launch(k2tc::k2_tc_kernel<HasStateIn, HasStateOut>, k2tc::kThreads);
        return;
      } else {
        throw std::runtime_error(
            "k3_flashkda_split: the tcgen05 recurrence needs an fp32 state, "
            "varlen int32 and no checkpoint");
      }
    }
    // Full width: one math warpgroup plus one load/store warpgroup, for
    // register reallocation. V-split: one math warp per 16 value columns
    // (four for VD=64) plus load/store warps. The gated delta rule updates
    // every value column of the state independently, and each math warp runs
    // the same instruction sequence on its 16 columns whatever the slice
    // width, so all slicings give bitwise-identical outputs and states.
    constexpr int kK2Threads = 128 + 128;
    dim3 block_k2(kK2Threads);

    // ExactState only changes fp32 state I/O; without bit 2 the fp32 state is
    // staged through bf16 exactly as FlashKDA.
    const bool exact_state = StateFP32 && (mode & 4);

    // V-split launch: one block per (sequence, head, VD value columns); each
    // math warp owns 16 columns, so every slicing runs the same per-column
    // instruction sequence and all slicings give bitwise-identical outputs
    // and states. kMinBlocks is the launch-bounds residency the build is
    // compiled for (it caps registers); the launch happens only when the
    // whole grid is resident at once (the measured occupancy), since a second
    // wave would double the serial chunk chain.
    auto launch_vsplit = [&](auto vd_tag, auto stages_tag, auto min_blocks_tag,
                             auto exact_tag, auto no_out_tag, auto zero_v_tag,
                             auto dual_tag, int max_blocks_per_sm) -> bool {
      constexpr int kVD = decltype(vd_tag)::value;
      constexpr int kStages = decltype(stages_tag)::value;
      constexpr int kMinBlocks = decltype(min_blocks_tag)::value;
      constexpr bool kExact = decltype(exact_tag)::value;
      constexpr bool kNoOut = decltype(no_out_tag)::value;
      constexpr bool kZeroV = decltype(zero_v_tag)::value;
      constexpr bool kDual = decltype(dual_tag)::value;
      constexpr int kRowsMul = kDual ? 2 : 1;
      constexpr int kThreads = (kVD >= 64 ? 128 : (kVD / 16) * 32) + 2 * 32;
      using L = K2Layouts<D, CHUNK, kVD>;
      using SharedStorageK2T = SharedStorageK2<L, kStages, kOutputStages,
                                               StateFP32 && kExact>;
      const int smem_size_k2 = int(sizeof(SharedStorageK2T));
      auto tma_load_v_vsplit =
          make_tma_copy(SM90_TMA_LOAD{}, m_v, typename L::TMAVOLayout{});
      auto tma_store_out_vsplit =
          make_tma_copy(SM90_TMA_STORE{}, m_out, typename L::TMAVOLayout{});
      auto [tma_load_initial_state_vsplit, tma_store_final_state_vsplit] =
          make_state_tma(typename L::TMAStateSmemLayout{},
                         typename L::TMAFP32StateSmemLayout{});
      auto kernel2 = _flash_kda_fwd_recurrence<
          decltype(tma_load_v_vsplit), decltype(tma_load_beta2),
          decltype(tma_load_initial_state_vsplit),
          decltype(tma_store_final_state_vsplit),
          decltype(tma_store_out_vsplit), CHUNK, D, kStages, kOutputStages,
          kThreads, HasStateIn, HasStateOut, StateFP32, HasCheckpoint,
          IsVarlen, SeqlenT, kVD, kExact, kMinBlocks, kNoOut, kZeroV, kDual>;
      // Resident blocks per SM of this build (registers, shared memory),
      // queried once per instantiation.
      cudaFuncSetAttribute(kernel2, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_size_k2);
      static const int resident = [&] {
        int blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, kernel2, kThreads, smem_size_k2) != cudaSuccess) {
          blocks = 0;
        }
        return blocks;
      }();
      const int blocks = H * (D / kVD) * N * kRowsMul;
      if (blocks > std::min(resident, max_blocks_per_sm) * num_sms) {
        return false;
      }
      dim3 grid_k2(H * (D / kVD), N * kRowsMul);
      kernel2<<<grid_k2, dim3(kThreads), smem_size_k2, k2_stream>>>(
          tma_load_v_vsplit, tma_load_beta2, tma_load_initial_state_vsplit,
          tma_store_final_state_vsplit, tma_store_out_vsplit, out_ptr,
          checkpoint_state_ptr, checkpoint_offsets_ptr, T_total, H, N,
          cu_seqlens_ptr, total_tiles, ws_kd, ws_qd, ws_kr, ws_gt, ws_inv,
          ws_mqk, tile_flags);
      return true;
    };
    using I16 = std::integral_constant<int, 16>;
    using I32 = std::integral_constant<int, 32>;
    using I64 = std::integral_constant<int, 64>;
    using S3 = std::integral_constant<int, 3>;
    using S4 = std::integral_constant<int, 4>;
    using B1 = std::integral_constant<int, 0>;  // default launch bounds
    using B3 = std::integral_constant<int, 3>;
    using No = std::false_type;
    using Yes = std::true_type;

    // Per-shape policy (measured on sm_107, 212 SMs; us per layer):
    //  - 16 columns, one block per SM, 4 input stages: shortest chunk step
    //    (one math warp per SM; 4 stages hide the workspace load: H=12 2x8192
    //    217 -> 205, 2x2752 76 -> 73).
    //  - 32 columns, up to 3 blocks per SM (6 math warps): when the 16-column
    //    grid exceeds the SMs. H=24 5x3480 165 -> 147, 6x5461 251 -> 226 vs the
    //    full-width kernel (one 8-block warpgroup per (sequence, head)).
    //  - 64 columns, one block per SM; else the full-width kernel.
    // NoOut / ZeroV (segment-parallel transition passes, always ExactState:
    // their states are fp32 partials) use the same slicing rule and otherwise
    // skip only the output work.
    const bool no_out = (mode & 8) != 0;
    const bool zero_v = (mode & 16) != 0;
    if constexpr (HasStateOut && StateFP32 && !HasCheckpoint) {
      if (dual) {
        if constexpr (HasStateIn) {
          // One wave of 2N rows: the widest slicing that fits.
          if (launch_vsplit(I16{}, S4{}, B1{}, Yes{}, Yes{}, No{}, Yes{}, 1)) return;
          if (launch_vsplit(I32{}, S3{}, B3{}, Yes{}, Yes{}, No{}, Yes{}, 3)) return;
          if (launch_vsplit(I64{}, S3{}, B1{}, Yes{}, Yes{}, No{}, Yes{}, 2)) return;
          // Does not fit one wave: the two separate passes (same result).
          const int k2_mode = (mode & ~(128 | 512 | 1));
          float* fin = static_cast<float*>(final_state_ptr);
          launch_fwd<D, true, HasStateOut, StateFP32, HasCheckpoint, IsVarlen,
                     SeqlenT>(
              q_ptr, k_ptr, v_ptr, g_bf16_ptr, beta_ptr, initial_state_ptr,
              scale, fin, checkpoint_state_ptr, checkpoint_offsets_ptr,
              out_ptr, workspace_ptr, total_tiles, T_total, H, N,
              cu_seqlens_ptr, A_log_ptr, dt_bias_ptr, gate_scale, num_sms,
              stream, k2_mode | 16);
          launch_fwd<D, false, HasStateOut, StateFP32, HasCheckpoint, IsVarlen,
                     SeqlenT>(
              q_ptr, k_ptr, v_ptr, g_bf16_ptr, beta_ptr, nullptr, scale,
              fin + int64_t(N) * H * D * D, checkpoint_state_ptr,
              checkpoint_offsets_ptr, out_ptr, workspace_ptr, total_tiles,
              T_total, H, N, cu_seqlens_ptr, A_log_ptr, dt_bias_ptr,
              gate_scale, num_sms, stream, k2_mode);
          return;
        }
        throw std::runtime_error(
            "k3_flashkda_split: the dual transition pass needs the M pass's "
            "initial state (identity)");
      }
      if (no_out && exact_state) {
        if (zero_v) {
          if (launch_vsplit(I16{}, S4{}, B1{}, Yes{}, Yes{}, Yes{}, No{}, 1)) return;
          if (launch_vsplit(I32{}, S3{}, B3{}, Yes{}, Yes{}, Yes{}, No{}, 3)) return;
        } else {
          if (launch_vsplit(I16{}, S4{}, B1{}, Yes{}, Yes{}, No{}, No{}, 1)) return;
          if (launch_vsplit(I32{}, S3{}, B3{}, Yes{}, Yes{}, No{}, No{}, 3)) return;
        }
        throw std::runtime_error(
            "k3_flashkda_split: K2 transition pass grid does not fit one wave "
            "(H=" + std::to_string(H) + ", sequences=" + std::to_string(N) +
            ")");
      }
    }
    if (no_out || zero_v) {
      throw std::runtime_error(
          "k3_flashkda_split: K2 NoOut / ZeroV need exact fp32 state I/O, an "
          "fp32 final state and no checkpoint");
    }
    auto launch_k2 = [&](auto exact_tag) {
      if (launch_vsplit(I16{}, S4{}, B1{}, exact_tag, No{}, No{}, No{}, 1)) return;
      if (launch_vsplit(I32{}, S3{}, B3{}, exact_tag, No{}, No{}, No{}, 3)) return;
      if (launch_vsplit(I64{}, S3{}, B1{}, exact_tag, No{}, No{}, No{}, 1)) return;

      using SharedStorageK2T =
          SharedStorageK2<K2L, kInputStages, kOutputStages,
                          StateFP32 && decltype(exact_tag)::value>;
      int smem_size_k2 = sizeof(SharedStorageK2T);

      auto kernel2 = _flash_kda_fwd_recurrence<
          decltype(tma_load_v), decltype(tma_load_beta2),
          decltype(tma_load_initial_state), decltype(tma_store_final_state),
          decltype(tma_store_out), CHUNK, D, kInputStages, kOutputStages,
          kK2Threads, HasStateIn, HasStateOut, StateFP32, HasCheckpoint,
          IsVarlen, SeqlenT, D, decltype(exact_tag)::value>;

      cudaFuncSetAttribute(kernel2,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_size_k2);

      // K2 maps x to head so all heads of a sequence launch together.
      // Varlen reverses y in-kernel to process vLLM's trailing prefills first.
      dim3 grid_k2(H, N);
      require_resident(kernel2, kK2Threads, smem_size_k2, H * N);

      kernel2<<<grid_k2, block_k2, smem_size_k2, k2_stream>>>(
          tma_load_v, tma_load_beta2, tma_load_initial_state,
          tma_store_final_state, tma_store_out, out_ptr, checkpoint_state_ptr,
          checkpoint_offsets_ptr, T_total, H, N, cu_seqlens_ptr, total_tiles,
          ws_kd, ws_qd, ws_kr, ws_gt, ws_inv, ws_mqk, tile_flags);
    };
    if constexpr (StateFP32) {
      if (exact_state) {
        launch_k2(std::true_type{});
        return;
      }
    }
    launch_k2(std::false_type{});
  }
#endif
}

// Explicit instantiations
#define INSTANTIATE_LAUNCH_FWD(D, HI, HO, FP32, CKPT, VL, SEQLEN_T)          \
  template void launch_fwd<D, HI, HO, FP32, CKPT, VL, SEQLEN_T>(             \
      cutlass::bfloat16_t const*, cutlass::bfloat16_t const*,                \
      cutlass::bfloat16_t const*, cutlass::bfloat16_t const*,                \
      cutlass::bfloat16_t const*, void const*, float, void*, void*,          \
      SEQLEN_T const*, cutlass::bfloat16_t*, void*, int, int, int, int,      \
      SEQLEN_T const*, float const*, float const*, float, int, cudaStream_t, \
      int);

#define INSTANTIATE_CHECKPOINT_VARIANTS(HI, HO, FP32, VL, SEQLEN_T) \
  INSTANTIATE_LAUNCH_FWD(128, HI, HO, FP32, false, VL, SEQLEN_T)    \
  INSTANTIATE_LAUNCH_FWD(128, HI, HO, FP32, true, VL, SEQLEN_T)

#define INSTANTIATE_STATE_VARIANTS(VL, SEQLEN_T)                     \
  INSTANTIATE_CHECKPOINT_VARIANTS(true, true, false, VL, SEQLEN_T)   \
  INSTANTIATE_CHECKPOINT_VARIANTS(true, true, true, VL, SEQLEN_T)    \
  INSTANTIATE_CHECKPOINT_VARIANTS(false, false, false, VL, SEQLEN_T) \
  INSTANTIATE_CHECKPOINT_VARIANTS(false, false, true, VL, SEQLEN_T)  \
  INSTANTIATE_CHECKPOINT_VARIANTS(false, true, false, VL, SEQLEN_T)  \
  INSTANTIATE_CHECKPOINT_VARIANTS(true, false, false, VL, SEQLEN_T)  \
  INSTANTIATE_CHECKPOINT_VARIANTS(false, true, true, VL, SEQLEN_T)   \
  INSTANTIATE_CHECKPOINT_VARIANTS(true, false, true, VL, SEQLEN_T)

INSTANTIATE_STATE_VARIANTS(true, int32_t)
