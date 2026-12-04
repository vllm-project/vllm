// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <omp.h>
#include <torch/library.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
  #include <sched.h>
  #include <sys/mman.h>
  #include <sys/syscall.h>
  #include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
#endif

#include "cpu/utils.hpp"
#if VLLM_HAVE_SGL_MOE
  #include "gemm.h"
#endif

// Declarations from csrc/cpu/cpu_fused_moe.cpp
void prepack_moe_weight(const torch::Tensor& weight,
                        torch::Tensor& packed_weight, const std::string& isa);
void cpu_fused_moe(torch::Tensor& output, const torch::Tensor& input,
                   const torch::Tensor& w13, const torch::Tensor& w2,
                   const std::optional<torch::Tensor>& w13_bias,
                   const std::optional<torch::Tensor>& w2_bias,
                   const torch::Tensor& topk_weights,
                   const torch::Tensor& topk_id, const bool skip_weighted,
                   const std::string& act, const std::string& isa);

#if VLLM_HAVE_SGL_MOE
// Declaration from csrc/cpu/sgl-kernels/moe.cpp
void fused_experts_cpu(at::Tensor& out, at::Tensor& hidden_states,
                       at::Tensor& w1, at::Tensor& w2, at::Tensor& topk_weights,
                       at::Tensor& topk_ids, int64_t moe_comp_method,
                       const std::optional<at::Tensor>& w1_scale,
                       const std::optional<at::Tensor>& w2_scale,
                       const std::optional<at::Tensor>& w1_zero,
                       const std::optional<at::Tensor>& w2_zero,
                       const std::optional<at::Tensor>& a1_scale,
                       const std::optional<std::vector<int64_t>> block_size,
                       const std::optional<at::Tensor>& w1_bias,
                       const std::optional<at::Tensor>& w2_bias,
                       const std::optional<double>& alpha,
                       const std::optional<double>& limit, bool is_vnni,
                       int64_t act_method);
#endif

// Minimal NUMA-free out-of-line definitions for cpu/utils.hpp so we never pull
// csrc/cpu/utils.cpp (<numa.h> / libnuma.so) into GPU wheels.
namespace cpu_utils {

__attribute__((weak)) ScratchPadManager::ScratchPadManager()
    : size_(0), ptr_(nullptr) {
  this->realloc(allocation_unit * 128);
}

__attribute__((weak)) void ScratchPadManager::realloc(size_t new_size) {
  new_size = round(new_size);
  if (new_size > size_) {
    void* new_ptr = std::aligned_alloc(64, new_size);
    TORCH_CHECK(new_ptr != nullptr,
                "ScratchPadManager: aligned_alloc failed for size ", new_size);
    if (ptr_ != nullptr) {
      std::free(ptr_);
    }
    ptr_ = new_ptr;
    size_ = new_size;
  }
}

__attribute__((weak)) ScratchPadManager*
ScratchPadManager::get_scratchpad_manager() {
  static thread_local ScratchPadManager instance;
  return &instance;
}

}  // namespace cpu_utils

namespace vllm::hybrid_moe {
namespace {

inline void cpu_spin_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

enum class CpuMoEBackend : int64_t {
  CPU_FUSED_BF16 = 0,  // csrc/cpu/cpu_fused_moe.cpp (vec / amx / neon / vsx)
  SGL_MXFP4 = 1,       // sgl-kernels fused_experts_cpu (CPUQuantMethod::MXFP4)
  SGL_FP8_W8A16 =
      2,  // sgl-kernels fused_experts_cpu (CPUQuantMethod::FP8_W8A16)
  SGL_INT8_W8A8 =
      3,  // sgl-kernels fused_experts_cpu (CPUQuantMethod::INT8_W8A8)
  SGL_INT4_W4A8 =
      4,  // sgl-kernels fused_experts_cpu (CPUQuantMethod::INT4_W4A8)
};

#if VLLM_HAVE_SGL_MOE
int64_t to_sgl_quant_method(CpuMoEBackend b) {
  switch (b) {
    case CpuMoEBackend::SGL_INT8_W8A8:
      return 1;  // CPUQuantMethod::INT8_W8A8
    case CpuMoEBackend::SGL_FP8_W8A16:
      return 2;  // CPUQuantMethod::FP8_W8A16
    case CpuMoEBackend::SGL_INT4_W4A8:
      return 3;  // CPUQuantMethod::INT4_W4A8
    case CpuMoEBackend::SGL_MXFP4:
      return 4;  // CPUQuantMethod::MXFP4
    default:
      TORCH_CHECK(false,
                  "Invalid sgl-kernels MoE backend: ", static_cast<int64_t>(b));
  }
}

int64_t to_sgl_act_method(const std::string& act) {
  if (act == "silu") return 0;       // silu_and_mul
  if (act == "gelu") return 1;       // gelu_and_mul
  if (act == "gelu_tanh") return 2;  // gelu_tanh_and_mul
  if (act == "swigluoai") return 3;  // swiglu
  TORCH_CHECK(false, "Unsupported activation for sgl-kernels MoE: ", act);
}
#endif

struct LayerEntry {
  CpuMoEBackend backend = CpuMoEBackend::CPU_FUSED_BF16;
  at::Tensor w13;
  at::Tensor w2;
  std::optional<at::Tensor> w13_scale;
  std::optional<at::Tensor> w2_scale;
  std::optional<at::Tensor> w13_bias;
  std::optional<at::Tensor> w2_bias;
  std::vector<int64_t> block_size;
  std::vector<int32_t> cpu_expert_map;  // global_id -> local_cpu_id or -1
  std::string act = "silu";
  std::string isa = "vec";
  int64_t ram_expert_cutoff = INT64_MAX;  // local_id >= cutoff => disk mmap
  size_t w13_expert_bytes = 0;
  size_t w2_expert_bytes = 0;
};

struct DeviceTransferState {
  std::optional<c10::Stream> xfer_stream;
  std::unique_ptr<c10::Event> compute_ready_evt;
  std::unique_ptr<c10::Event> d2h_done_evt;
};

struct PinnedWorkspace {
  int64_t cap_tokens = 0;
  int64_t hidden_size = 0;
  int64_t topk = 0;
  at::ScalarType dtype = at::kBFloat16;
  at::Tensor x_pin;
  at::Tensor ids_pin;
  at::Tensor w_pin;
  at::Tensor out_pin;

  void ensure_capacity(
      int64_t M, int64_t K, int64_t k_top, at::ScalarType dt, bool pin,
      const std::unordered_map<int, DeviceTransferState>& dev_states) {
    if (M <= cap_tokens && K == hidden_size && k_top == topk && dt == dtype) {
      return;
    }
    // Drain any in-flight async H2D copies from previous out_pin before
    // CachingHostAllocator can recycle the old pinned buffer.
    if (cap_tokens > 0) {
      for (const auto& kv : dev_states) {
        const c10::Device dev = kv.second.xfer_stream->device();
        c10::impl::VirtualGuardImpl guard(dev.type());
        guard.getStream(dev).synchronize();
        kv.second.xfer_stream->synchronize();
      }
    }
    int64_t new_cap = std::max<int64_t>(64, cap_tokens);
    while (new_cap < M) new_cap *= 2;
    auto base_opts = at::TensorOptions().device(at::kCPU).pinned_memory(pin);
    x_pin = at::empty({new_cap, K}, base_opts.dtype(dt));
    ids_pin = at::empty({new_cap, k_top}, base_opts.dtype(at::kInt));
    w_pin = at::empty({new_cap, k_top}, base_opts.dtype(at::kFloat));
    out_pin = at::empty({new_cap, K}, base_opts.dtype(dt));
    cap_tokens = new_cap;
    hidden_size = K;
    topk = k_top;
    dtype = dt;
  }
};

class HybridMoEEngine {
 public:
  static HybridMoEEngine& instance() {
    // Keyed by pid_t: after POSIX fork(), the child gets a fresh instance
    // and intentionally leaks the parent's copied struct (std::thread / CUDA
    // handles) without touching dead pthread_t or unmapped CUDA context state.
    static std::mutex inst_mu;
    static pid_t owner_pid = 0;
    static HybridMoEEngine* eng = nullptr;
    const pid_t cur_pid = getpid();
    std::lock_guard<std::mutex> lk(inst_mu);
    if (eng == nullptr || owner_pid != cur_pid) {
      eng = new HybridMoEEngine();
      owner_pid = cur_pid;
    }
    return *eng;
  }

  ~HybridMoEEngine() {
    shutdown();
    // Intentionally leak CUDA Stream/Event handles at process exit so static
    // destruction after libcudart teardown cannot trigger
    // cudaErrorCudartUnloading.
    for (auto& kv : dev_states_) {
      kv.second.compute_ready_evt.release();
      kv.second.d2h_done_evt.release();
    }
  }

  void configure(int64_t num_threads, const std::vector<int64_t>& core_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    configured_threads_ = num_threads;
    configured_cores_ = core_ids;
    config_generation_.fetch_add(1, std::memory_order_release);
  }

  int64_t register_layer(int64_t backend_code, const at::Tensor& w13,
                         const at::Tensor& w2,
                         const std::optional<at::Tensor>& w13_scale,
                         const std::optional<at::Tensor>& w2_scale,
                         const std::optional<at::Tensor>& w13_bias,
                         const std::optional<at::Tensor>& w2_bias,
                         const std::vector<int64_t>& block_size,
                         const at::Tensor& cpu_expert_map_tensor,
                         const std::string& act, const std::string& isa,
                         int64_t ram_expert_cutoff) {
    TORCH_CHECK(cpu_expert_map_tensor.is_cpu() &&
                    cpu_expert_map_tensor.scalar_type() == at::kInt &&
                    cpu_expert_map_tensor.is_contiguous(),
                "cpu_expert_map must be contiguous CPU int32 tensor");
    LayerEntry entry;
    entry.backend = static_cast<CpuMoEBackend>(backend_code);
    entry.w13 = w13;
    entry.w2 = w2;
    entry.w13_scale = w13_scale;
    entry.w2_scale = w2_scale;
    entry.w13_bias = w13_bias;
    entry.w2_bias = w2_bias;
    entry.block_size = block_size;
    const auto* map_ptr = cpu_expert_map_tensor.data_ptr<int32_t>();
    entry.cpu_expert_map.assign(map_ptr,
                                map_ptr + cpu_expert_map_tensor.numel());
    entry.act = act;
    entry.isa = isa;
    entry.ram_expert_cutoff = ram_expert_cutoff;
    if (w13.dim() >= 1 && w13.size(0) > 0) {
      entry.w13_expert_bytes = w13.nbytes() / static_cast<size_t>(w13.size(0));
    }
    if (w2.dim() >= 1 && w2.size(0) > 0) {
      entry.w2_expert_bytes = w2.nbytes() / static_cast<size_t>(w2.size(0));
    }

    std::lock_guard<std::mutex> lk(mu_);
    ensure_worker_started_locked();
    const int64_t id = next_layer_id_++;
    layers_.emplace(id, std::make_shared<LayerEntry>(std::move(entry)));
    return id;
  }

  void unregister_layer(int64_t layer_id) {
    drain_in_flight();
    std::lock_guard<std::mutex> lk(mu_);
    layers_.erase(layer_id);
  }

  void reset_layers() {
    drain_in_flight();
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& kv : dev_states_) {
      const c10::Device dev = kv.second.xfer_stream->device();
      c10::impl::VirtualGuardImpl guard(dev.type());
      guard.getStream(dev).synchronize();
      kv.second.xfer_stream->synchronize();
    }
    layers_.clear();
  }

  at::Tensor submit(const at::Tensor& x_in, const at::Tensor& topk_ids_in,
                    const at::Tensor& topk_weights_in, int64_t layer_id) {
    drain_in_flight();  // MUST run outside mu_
    TORCH_CHECK(
        x_in.dim() == 2 && topk_ids_in.dim() == 2 && topk_weights_in.dim() == 2,
        "Expected 2D x, topk_ids, topk_weights");
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = layers_.find(layer_id);
      TORCH_CHECK(it != layers_.end(),
                  "Unknown hybrid MoE layer_id: ", layer_id);
      ensure_worker_started_locked();
      active_layer_ = it->second;
    }

    const int64_t M = x_in.size(0);
    const int64_t K = x_in.size(1);
    const int64_t k_top = topk_ids_in.size(1);
    auto tok = at::empty(
        {0}, at::TensorOptions().device(x_in.device()).dtype(at::kFloat));

    if (M == 0) {
      active_M_ = 0;
      active_zero_m_ = true;
      active_layer_id_ = layer_id;
      last_completed_layer_id_ = layer_id;
      last_completed_M_ = 0;
      has_completed_ = true;
      in_flight_ = true;
      return tok;
    }
    active_zero_m_ = false;

    at::Tensor x = x_in.contiguous();
    at::Tensor ids = (topk_ids_in.scalar_type() == at::kInt)
                         ? topk_ids_in.contiguous()
                         : topk_ids_in.to(at::kInt).contiguous();
    at::Tensor w = (topk_weights_in.scalar_type() == at::kFloat)
                       ? topk_weights_in.contiguous()
                       : topk_weights_in.to(at::kFloat).contiguous();

    const bool is_cpu_input = x.is_cpu();
    if (!is_cpu_input) {
      c10::impl::VirtualGuardImpl guard(x.device().type());
      guard.setDevice(x.device());
    }
    ws_.ensure_capacity(M, K, k_top, x.scalar_type(), /*pin=*/!is_cpu_input,
                        dev_states_);

    // Hold source TensorImpls alive until sync_add() returns on main thread
    x_hold_ = x;
    ids_hold_ = ids;
    w_hold_ = w;
    active_M_ = M;
    active_K_ = K;
    active_topk_ = k_top;
    active_layer_id_ = layer_id;
    active_is_cpu_ = is_cpu_input;
    active_device_ = x.device();
    job_error_ = nullptr;

    auto x_dst = ws_.x_pin.slice(0, 0, M);
    auto ids_dst = ws_.ids_pin.slice(0, 0, M);
    auto w_dst = ws_.w_pin.slice(0, 0, M);

    if (is_cpu_input) {
      x_dst.copy_(x);
      ids_dst.copy_(ids);
      w_dst.copy_(w);
      active_d2h_evt_ = nullptr;
    } else {
      c10::impl::VirtualGuardImpl guard(x.device().type());
      auto& dev_state = get_device_state(x.device(), guard);
      c10::Stream compute_stream = guard.getStream(x.device());
      c10::Stream xfer_stream = *dev_state.xfer_stream;

      // Protect input blocks in caching allocator across stream boundary
      guard.recordDataPtrOnStream(x.storage().data_ptr(), xfer_stream);
      guard.recordDataPtrOnStream(ids.storage().data_ptr(), xfer_stream);
      guard.recordDataPtrOnStream(w.storage().data_ptr(), xfer_stream);

      dev_state.compute_ready_evt->record(compute_stream);
      dev_state.compute_ready_evt->block(xfer_stream);

      {
        c10::StreamGuard sg(xfer_stream);
        x_dst.copy_(x, /*non_blocking=*/true);
        ids_dst.copy_(ids, /*non_blocking=*/true);
        w_dst.copy_(w, /*non_blocking=*/true);
      }
      dev_state.d2h_done_evt->record(xfer_stream);
      active_d2h_evt_ = dev_state.d2h_done_evt.get();
    }

    in_flight_ = true;
    const uint64_t seq = submit_seq_ + 1;
    submit_seq_ = seq;
    job_seq_.store(seq, std::memory_order_seq_cst);
    if (worker_parked_.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lk(cv_mu_);
      cv_submit_.notify_one();
    }
    return tok;
  }

  void sync_add(const at::Tensor& /*token*/, at::Tensor gpu_routed_out,
                at::Tensor cpu_staging, int64_t layer_id) {
    const int64_t M = gpu_routed_out.size(0);
    if (in_flight_) {
      TORCH_CHECK(layer_id == active_layer_id_ && M == active_M_,
                  "HybridMoEEngine: submit/sync_add mismatch");
      if (active_zero_m_) {
        active_zero_m_ = false;
        active_layer_.reset();
        in_flight_ = false;
        return;
      }
      const uint64_t target = submit_seq_;
      for (int spin = 0; spin < 2000; ++spin) {
        if (done_seq_.load(std::memory_order_acquire) >= target) break;
        cpu_spin_pause();
      }
      if (done_seq_.load(std::memory_order_acquire) < target) {
        std::unique_lock<std::mutex> lk(cv_mu_);
        cv_done_.wait(lk, [&] {
          return done_seq_.load(std::memory_order_acquire) >= target;
        });
      }

      // Release input refs on the main thread (zero cross-thread allocator
      // lock)
      x_hold_.reset();
      ids_hold_.reset();
      w_hold_.reset();
      active_layer_.reset();
      in_flight_ = false;
      has_completed_ = true;
      last_completed_layer_id_ = layer_id;
      last_completed_M_ = M;

      if (job_error_) {
        std::exception_ptr err = job_error_;
        job_error_ = nullptr;
        std::rethrow_exception(err);
      }
    } else {
      // Allow opcheck multi-call replay against the just-completed buffer
      TORCH_CHECK(has_completed_ && layer_id == last_completed_layer_id_ &&
                      M == last_completed_M_,
                  "HybridMoEEngine: sync_add called without matching submit");
    }

    if (M == 0) return;

    auto out_cpu_slice = ws_.out_pin.slice(0, 0, M);
    if (gpu_routed_out.is_cpu()) {
      gpu_routed_out.add_(out_cpu_slice);
      return;
    }
    // Copy into static graph-pool cpu_staging and add in-place so submod_{k+1}
    // always sees the exact same device pointer across piecewise replays.
    cpu_staging.copy_(out_cpu_slice, /*non_blocking=*/true);
    gpu_routed_out.add_(cpu_staging);
  }

  void abort_pending() {
    if (!in_flight_) return;
    const uint64_t target = submit_seq_;
    if (done_seq_.load(std::memory_order_acquire) < target) {
      std::unique_lock<std::mutex> lk(cv_mu_);
      cv_done_.wait(lk, [&] {
        return done_seq_.load(std::memory_order_acquire) >= target;
      });
    }
    x_hold_.reset();
    ids_hold_.reset();
    w_hold_.reset();
    in_flight_ = false;
    job_error_ = nullptr;
  }

 private:
  HybridMoEEngine()
      : empty_token_(at::empty({0}, at::TensorOptions().device(at::kCPU))) {}

  void ensure_worker_started_locked() {
    if (!worker_started_) {
      stop_.store(false, std::memory_order_relaxed);
      worker_ = std::thread([this] { worker_loop(); });
      worker_started_ = true;
    }
  }

  void drain_in_flight() {
    if (!in_flight_) return;
    if (active_zero_m_) {
      active_zero_m_ = false;
      active_layer_.reset();
      in_flight_ = false;
      return;
    }
    const uint64_t target = submit_seq_;
    for (int spin = 0; spin < 2000; ++spin) {
      if (done_seq_.load(std::memory_order_acquire) >= target) break;
      cpu_spin_pause();
    }
    if (done_seq_.load(std::memory_order_acquire) < target) {
      std::unique_lock<std::mutex> lk(cv_mu_);
      cv_done_.wait(lk, [&] {
        return done_seq_.load(std::memory_order_acquire) >= target;
      });
    }
    x_hold_.reset();
    ids_hold_.reset();
    w_hold_.reset();
    active_layer_.reset();
    in_flight_ = false;
    job_error_ = nullptr;
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!worker_started_) return;
      stop_.store(true, std::memory_order_release);
    }
    {
      std::lock_guard<std::mutex> lk(cv_mu_);
      cv_submit_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
    worker_started_ = false;
  }

  DeviceTransferState& get_device_state(
      const c10::Device& dev, const c10::impl::VirtualGuardImpl& guard) {
    const int key = (static_cast<int>(dev.type()) << 16) |
                    (dev.has_index() ? static_cast<int>(dev.index()) : 0);
    auto it = dev_states_.find(key);
    if (it != dev_states_.end()) return it->second;
    DeviceTransferState st;
    st.xfer_stream = guard.getNewStream(dev, /*priority=*/0);
    st.compute_ready_evt = std::make_unique<c10::Event>(dev.type());
    st.d2h_done_evt = std::make_unique<c10::Event>(dev.type());
    return dev_states_.emplace(key, std::move(st)).first->second;
  }

  void apply_worker_thread_config(uint64_t& applied_gen) {
    const uint64_t cur_gen = config_generation_.load(std::memory_order_acquire);
    if (cur_gen == applied_gen) return;
    int64_t n_threads = 0;
    std::vector<int64_t> cores;
    {
      std::lock_guard<std::mutex> lk(mu_);
      n_threads = configured_threads_;
      cores = configured_cores_;
    }
    if (n_threads > 0) {
      at::set_num_threads(static_cast<int>(n_threads));
      omp_set_num_threads(static_cast<int>(n_threads));
    }
#if defined(__linux__)
    if (!cores.empty()) {
      cpu_set_t mask;
      CPU_ZERO(&mask);
      for (int64_t c : cores) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(static_cast<int>(c), &mask);
      }
      sched_setaffinity(0, sizeof(mask), &mask);
  #pragma omp parallel
      {
        sched_setaffinity(0, sizeof(mask), &mask);
      }
    }
#endif
    applied_gen = cur_gen;
  }

  void execute_job(uint64_t /*seq*/) {
    at::NoGradGuard no_grad;
    if (!active_is_cpu_ && active_d2h_evt_ != nullptr) {
      c10::impl::VirtualGuardImpl guard(active_device_.type());
      guard.setDevice(active_device_);
      active_d2h_evt_->synchronize();
    }

    TORCH_CHECK(active_layer_ != nullptr,
                "HybridMoEEngine: active_layer_ is null");
    const LayerEntry& L = *active_layer_;

    const int64_t M = active_M_;
    const int64_t k_top = active_topk_;
    const int64_t total_slots = M * k_top;
    int32_t* __restrict__ ids_ptr = ws_.ids_pin.data_ptr<int32_t>();
    const int32_t map_size = static_cast<int32_t>(L.cpu_expert_map.size());
    const int32_t* __restrict__ emap = L.cpu_expert_map.data();

    int64_t valid_hits = 0;
    for (int64_t i = 0; i < total_slots; ++i) {
      const int32_t gid = ids_ptr[i];
      const int32_t lid = (gid >= 0 && gid < map_size) ? emap[gid] : -1;
      ids_ptr[i] = lid;
      if (lid >= 0) {
        ++valid_hits;
#if defined(__linux__)
        // Tier-3 NVMe async prefetch hook when Model > Host RAM
        if (lid >= L.ram_expert_cutoff) {
          static const size_t page_size =
              static_cast<size_t>(sysconf(_SC_PAGESIZE));
          auto madvise_aligned = [&](const uint8_t* ptr, size_t len) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t aligned = addr & ~(page_size - 1);
            madvise(reinterpret_cast<void*>(aligned), len + (addr - aligned),
                    MADV_WILLNEED);
          };
          const auto* w1_base = static_cast<const uint8_t*>(L.w13.data_ptr());
          const auto* w2_base = static_cast<const uint8_t*>(L.w2.data_ptr());
          madvise_aligned(w1_base + lid * L.w13_expert_bytes,
                          L.w13_expert_bytes);
          madvise_aligned(w2_base + lid * L.w2_expert_bytes, L.w2_expert_bytes);
        }
#endif
      }
    }

    if (valid_hits == 0) {
      ws_.out_pin.slice(0, 0, M).zero_();
      return;
    }

    constexpr int64_t kMaxChunk = 512;
    for (int64_t start = 0; start < M; start += kMaxChunk) {
      const int64_t end = std::min(start + kMaxChunk, M);
      auto x_slice = ws_.x_pin.slice(0, start, end);
      auto ids_slice = ws_.ids_pin.slice(0, start, end);
      auto w_slice = ws_.w_pin.slice(0, start, end);
      auto out_slice = ws_.out_pin.slice(0, start, end);

      switch (L.backend) {
        case CpuMoEBackend::CPU_FUSED_BF16: {
          cpu_fused_moe(out_slice, x_slice, L.w13, L.w2, L.w13_bias, L.w2_bias,
                        w_slice, ids_slice, /*skip_weighted=*/false, L.act,
                        L.isa);
          break;
        }
#if VLLM_HAVE_SGL_MOE
        case CpuMoEBackend::SGL_MXFP4:
        case CpuMoEBackend::SGL_FP8_W8A16:
        case CpuMoEBackend::SGL_INT8_W8A8:
        case CpuMoEBackend::SGL_INT4_W4A8: {
          std::optional<std::vector<int64_t>> blk =
              L.block_size.empty() ? std::nullopt
                                   : std::make_optional(L.block_size);
          at::Tensor w1 = L.w13;
          at::Tensor w2 = L.w2;
          const bool is_swiglu = (L.act == "swigluoai");
          std::optional<double> alpha =
              is_swiglu ? std::make_optional(1.702) : std::nullopt;
          std::optional<double> limit =
              is_swiglu ? std::make_optional(7.0) : std::nullopt;
          fused_experts_cpu(out_slice, x_slice, w1, w2, w_slice, ids_slice,
                            to_sgl_quant_method(L.backend), L.w13_scale,
                            L.w2_scale,
                            /*w1_zero=*/std::nullopt, /*w2_zero=*/std::nullopt,
                            /*a1_scale=*/std::nullopt, blk, L.w13_bias,
                            L.w2_bias, alpha, limit,
                            /*is_vnni=*/true, to_sgl_act_method(L.act));
          break;
        }
#endif
        default:
          TORCH_CHECK(false, "Unsupported CpuMoEBackend on this host ISA: ",
                      static_cast<int64_t>(L.backend));
      }
    }
  }

  void worker_loop() {
    at::init_num_threads();
    uint64_t applied_gen = 0;
    uint64_t last_seq = 0;

    while (!stop_.load(std::memory_order_acquire)) {
      uint64_t cur = job_seq_.load(std::memory_order_acquire);
      if (cur == last_seq) {
        for (int spin = 0; spin < 2000; ++spin) {
          cur = job_seq_.load(std::memory_order_acquire);
          if (cur != last_seq || stop_.load(std::memory_order_relaxed)) break;
          cpu_spin_pause();
        }
        if (cur == last_seq && !stop_.load(std::memory_order_relaxed)) {
          worker_parked_.store(true, std::memory_order_seq_cst);
          if (job_seq_.load(std::memory_order_seq_cst) == last_seq &&
              !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            cv_submit_.wait(lk, [&] {
              return job_seq_.load(std::memory_order_seq_cst) != last_seq ||
                     stop_.load(std::memory_order_acquire);
            });
          }
          worker_parked_.store(false, std::memory_order_seq_cst);
          cur = job_seq_.load(std::memory_order_seq_cst);
        }
      }
      if (stop_.load(std::memory_order_acquire)) break;

      apply_worker_thread_config(applied_gen);
      try {
        execute_job(cur);
      } catch (...) {
        job_error_ = std::current_exception();
      }
      last_seq = cur;
      done_seq_.store(cur, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(cv_mu_);
        cv_done_.notify_one();
      }
    }
  }

  std::mutex mu_;
  std::unordered_map<int64_t, std::shared_ptr<LayerEntry>> layers_;
  std::shared_ptr<LayerEntry> active_layer_;
  int64_t next_layer_id_ = 0;
  int64_t last_completed_layer_id_ = -1;
  int64_t last_completed_M_ = -1;

  int64_t configured_threads_ = 0;
  std::vector<int64_t> configured_cores_;
  std::atomic<uint64_t> config_generation_{0};

  std::unordered_map<int, DeviceTransferState> dev_states_;
  PinnedWorkspace ws_;
  at::Tensor empty_token_;

  bool worker_started_ = false;
  std::thread worker_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> worker_parked_{false};

  std::mutex cv_mu_;
  std::condition_variable cv_submit_;
  std::condition_variable cv_done_;

  bool in_flight_ = false;
  bool active_zero_m_ = false;
  bool has_completed_ = false;
  uint64_t submit_seq_ = 0;
  std::atomic<uint64_t> job_seq_{0};
  std::atomic<uint64_t> done_seq_{0};

  at::Tensor x_hold_;
  at::Tensor ids_hold_;
  at::Tensor w_hold_;
  int64_t active_M_ = 0;
  int64_t active_K_ = 0;
  int64_t active_topk_ = 0;
  int64_t active_layer_id_ = -1;
  bool active_is_cpu_ = false;
  c10::Device active_device_{c10::kCPU};
  c10::Event* active_d2h_evt_ = nullptr;
  std::exception_ptr job_error_;
};

// First-touch NUMA interleave policy via raw syscall (zero libnuma /
// CAP_SYS_NICE)
void numa_interleave_tensor(const at::Tensor& t) {
#if defined(__linux__) && defined(SYS_mbind)
  if (!t.is_cpu() || t.nbytes() == 0) return;
  static const std::vector<unsigned long> nodemask = []() {
    std::vector<unsigned long> mask(16, 0);
    std::ifstream f("/sys/devices/system/node/online");
    std::string spec;
    if (!(f >> spec)) return std::vector<unsigned long>{};
    int node_cnt = 0;
    size_t pos = 0;
    while (pos < spec.size()) {
      size_t comma = spec.find(',', pos);
      std::string part = spec.substr(pos, comma - pos);
      size_t dash = part.find('-');
      int lo = std::stoi(part.substr(0, dash));
      int hi =
          (dash == std::string::npos) ? lo : std::stoi(part.substr(dash + 1));
      for (int n = lo; n <= hi; ++n) {
        mask[n / (8 * sizeof(unsigned long))] |=
            (1UL << (n % (8 * sizeof(unsigned long))));
        ++node_cnt;
      }
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    return (node_cnt > 1) ? mask : std::vector<unsigned long>{};
  }();
  if (nodemask.empty()) return;

  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const uintptr_t raw = reinterpret_cast<uintptr_t>(t.data_ptr());
  const uintptr_t aligned = raw & ~(page - 1);
  const size_t len = ((raw + t.nbytes() - aligned + page - 1) & ~(page - 1));
  constexpr int MPOL_INTERLEAVE_VAL = 3;
  // flags=0 sets policy for subsequent page faults (works inside unprivileged
  // Docker)
  (void)syscall(SYS_mbind, reinterpret_cast<void*>(aligned), len,
                MPOL_INTERLEAVE_VAL, nodemask.data(),
                nodemask.size() * 8 * sizeof(unsigned long), 0);
#else
  (void)t;
#endif
}

bool has_sgl_moe_kernels() {
#if VLLM_HAVE_SGL_MOE
  return true;
#else
  return false;
#endif
}

}  // namespace
}  // namespace vllm::hybrid_moe

TORCH_LIBRARY(_C_cpu_moe, m) {
  m.def("has_sgl_moe_kernels() -> bool");
  m.def("configure_worker(int num_threads, int[] core_ids) -> ()");
  m.def("numa_interleave(Tensor t) -> ()");
  m.def(
      "register_layer(int backend, Tensor w13, Tensor w2, "
      "Tensor? w13_scale, Tensor? w2_scale, Tensor? w13_bias, "
      "Tensor? w2_bias, int[] block_size, Tensor cpu_expert_map, "
      "str act, str isa, int ram_expert_cutoff) -> int");
  m.def("unregister_layer(int layer_id) -> ()");
  m.def("reset_layers() -> ()");
  m.def(
      "submit(Tensor x, Tensor topk_ids, Tensor topk_weights, "
      "int layer_id) -> Tensor");
  m.def(
      "sync_add(Tensor token, Tensor(a!) gpu_routed_out, "
      "Tensor(b!) cpu_staging, int layer_id) -> ()");
  m.def("abort_pending() -> ()");

  // Expose CPU prepack + direct MoE ops on CUDA builds where torch.ops._C lacks
  // them
  m.def(
      "cpu_prepack_moe_weight(Tensor weight, Tensor(a!) packed_weight, str "
      "isa) -> ()");
  m.def(
      "cpu_fused_moe(Tensor(a!) output, Tensor input, Tensor w13, Tensor w2, "
      "Tensor? w13_bias, Tensor? w2_bias, Tensor topk_weights, Tensor topk_id, "
      "bool skip_weighted, str act, str isa) -> ()");
#if VLLM_HAVE_SGL_MOE
  m.def("convert_weight_packed(Tensor weight) -> Tensor");
  m.def("convert_scale_packed(Tensor scale) -> Tensor");
#endif
}

TORCH_LIBRARY_IMPL(_C_cpu_moe, CompositeExplicitAutograd, m) {
  using vllm::hybrid_moe::HybridMoEEngine;
  m.impl("has_sgl_moe_kernels", &vllm::hybrid_moe::has_sgl_moe_kernels);
  m.impl("configure_worker", [](int64_t n, std::vector<int64_t> cores) {
    HybridMoEEngine::instance().configure(n, cores);
  });
  m.impl("numa_interleave", &vllm::hybrid_moe::numa_interleave_tensor);
  m.impl("register_layer",
         [](int64_t backend, const at::Tensor& w13, const at::Tensor& w2,
            const std::optional<at::Tensor>& w13_s,
            const std::optional<at::Tensor>& w2_s,
            const std::optional<at::Tensor>& w13_b,
            const std::optional<at::Tensor>& w2_b, std::vector<int64_t> blk,
            const at::Tensor& emap, std::string act, std::string isa,
            int64_t cutoff) {
           return HybridMoEEngine::instance().register_layer(
               backend, w13, w2, w13_s, w2_s, w13_b, w2_b, blk, emap, act, isa,
               cutoff);
         });
  m.impl("unregister_layer",
         [](int64_t id) { HybridMoEEngine::instance().unregister_layer(id); });
  m.impl("reset_layers", []() { HybridMoEEngine::instance().reset_layers(); });
  m.impl("abort_pending",
         []() { HybridMoEEngine::instance().abort_pending(); });
  m.impl("cpu_prepack_moe_weight", &prepack_moe_weight);
  m.impl("cpu_fused_moe", &cpu_fused_moe);
#if VLLM_HAVE_SGL_MOE
  m.impl("convert_weight_packed", &convert_weight_packed);
  m.impl("convert_scale_packed", &convert_scale_packed);
#endif
}

namespace {
at::Tensor submit_op(const at::Tensor& x, const at::Tensor& ids,
                     const at::Tensor& w, int64_t layer_id) {
  return vllm::hybrid_moe::HybridMoEEngine::instance().submit(x, ids, w,
                                                              layer_id);
}
void sync_add_op(const at::Tensor& tok, at::Tensor gpu_out, at::Tensor staging,
                 int64_t layer_id) {
  vllm::hybrid_moe::HybridMoEEngine::instance().sync_add(tok, gpu_out, staging,
                                                         layer_id);
}
at::Tensor submit_meta(const at::Tensor& x, const at::Tensor& /*ids*/,
                       const at::Tensor& /*w*/, int64_t /*layer_id*/) {
  return at::empty({0},
                   at::TensorOptions().device(x.device()).dtype(at::kFloat));
}
void sync_add_meta(const at::Tensor& /*tok*/, at::Tensor /*gpu_out*/,
                   at::Tensor /*staging*/, int64_t /*layer_id*/) {}
}  // namespace

#define REGISTER_HYBRID_DISPATCH(KEY)      \
  TORCH_LIBRARY_IMPL(_C_cpu_moe, KEY, m) { \
    m.impl("submit", &submit_op);          \
    m.impl("sync_add", &sync_add_op);      \
  }
REGISTER_HYBRID_DISPATCH(CPU)
REGISTER_HYBRID_DISPATCH(CUDA)
REGISTER_HYBRID_DISPATCH(HIP)
REGISTER_HYBRID_DISPATCH(XPU)

TORCH_LIBRARY_IMPL(_C_cpu_moe, Meta, m) {
  m.impl("submit", &submit_meta);
  m.impl("sync_add", &sync_add_meta);
}
