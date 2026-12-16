// Torch ops over the RDNA attention kernels built into _C_stable_libtorch.
// rdna_*_configs list a table's entries and
// rdna_{decode,prefill}_attn launch a build by its index, both in the tables
// of the current device's GPU family (rdna_attn_types.h).
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "rdna_attn_launch.h"
#include "rdna_decode_batch_configs.h"
#include "rdna_decode_configs.h"
#include "rdna_prefill_batch_configs.h"
#include "rdna_prefill_configs.h"
#include "torch_utils.h"

rdna::LaunchFn* rdna::decode_launchers(Arch arch) {
  static LaunchFn gfx1151[std::size(kGfx1151DecodeConfigs)] = {};
  static LaunchFn gfx1150[std::size(kGfx1150DecodeConfigs)] = {};
  static LaunchFn gfx1201[std::size(kGfx1201DecodeConfigs)] = {};
  switch (arch) {
    case Arch::kGfx1151:
      return gfx1151;
    case Arch::kGfx1150:
      return gfx1150;
    case Arch::kGfx1201:
      return gfx1201;
  }
  return nullptr;
}

rdna::LaunchFn* rdna::decode_batch_launchers(Arch arch) {
  static LaunchFn gfx1151[std::size(kGfx1151DecodeBatchConfigs)] = {};
  static LaunchFn gfx1150[std::size(kGfx1150DecodeBatchConfigs)] = {};
  static LaunchFn gfx1201[std::size(kGfx1201DecodeBatchConfigs)] = {};
  switch (arch) {
    case Arch::kGfx1151:
      return gfx1151;
    case Arch::kGfx1150:
      return gfx1150;
    case Arch::kGfx1201:
      return gfx1201;
  }
  return nullptr;
}

rdna::PrefillFn* rdna::prefill_launchers(Arch arch) {
  static PrefillFn gfx1151[std::size(kGfx1151PrefillConfigs)] = {};
  static PrefillFn gfx1150[std::size(kGfx1150PrefillConfigs)] = {};
  static PrefillFn gfx1201[std::size(kGfx1201PrefillConfigs)] = {};
  switch (arch) {
    case Arch::kGfx1151:
      return gfx1151;
    case Arch::kGfx1150:
      return gfx1150;
    case Arch::kGfx1201:
      return gfx1201;
  }
  return nullptr;
}

namespace {

using rdna::Arch;
using rdna::DecodeConfig;
using rdna::LaunchFn;
using rdna::PrefillBatchConfig;
using rdna::PrefillConfig;
using rdna::PrefillFn;

// A GPU family's tables and their launch functions.
struct Table {
  const DecodeConfig* decode = nullptr;
  int64_t num_decode = 0;
  LaunchFn* decode_launchers = nullptr;
  const DecodeConfig* decode_batch = nullptr;
  int64_t num_decode_batch = 0;
  LaunchFn* decode_batch_launchers = nullptr;
  const PrefillConfig* prefill = nullptr;
  int64_t num_prefill = 0;
  PrefillFn* prefill_launchers = nullptr;
  const PrefillBatchConfig* prefill_batch = nullptr;
  int64_t num_prefill_batch = 0;
};

Table table_of(Arch arch) {
  const int a = static_cast<int>(arch);
  const auto decode = rdna::kDecodeConfigs[a];
  const auto decode_batch = rdna::kDecodeBatchConfigs[a];
  const auto prefill = rdna::kPrefillConfigs[a];
  const auto prefill_batch = rdna::kPrefillBatchConfigs[a];
  return {decode.data(),
          static_cast<int64_t>(decode.size()),
          rdna::decode_launchers(arch),
          decode_batch.data(),
          static_cast<int64_t>(decode_batch.size()),
          rdna::decode_batch_launchers(arch),
          prefill.data(),
          static_cast<int64_t>(prefill.size()),
          rdna::prefill_launchers(arch),
          prefill_batch.data(),
          static_cast<int64_t>(prefill_batch.size())};
}

// The tables of the current device's GPU family; empty if this build carries
// no code for it.
Table device_table() {
  const std::string name = get_device_prop()->gcnArchName;
  const auto is = [&](const char* arch) {
    return name.find(arch) != std::string::npos;
  };
#ifdef VLLM_RDNA_ATTN_GFX1150
  if (is("gfx1150")) return table_of(Arch::kGfx1150);
#endif
#ifdef VLLM_RDNA_ATTN_GFX1151
  if (is("gfx1151")) return table_of(Arch::kGfx1151);
#endif
#ifdef VLLM_RDNA_ATTN_GFX1152
  if (is("gfx1152")) return table_of(Arch::kGfx1150);
#endif
#ifdef VLLM_RDNA_ATTN_GFX1153
  if (is("gfx1153")) return table_of(Arch::kGfx1150);
#endif
#ifdef VLLM_RDNA_ATTN_GFX1200
  if (is("gfx1200")) return table_of(Arch::kGfx1201);
#endif
#ifdef VLLM_RDNA_ATTN_GFX1201
  if (is("gfx1201")) return table_of(Arch::kGfx1201);
#endif
  (void)is;
  return {};
}

// The kernels expect (num_pages, NUM_KV_HEADS, PAGE_SIZE, 2 * HEAD_DIM).
void check_kv_cache(const torch::stable::Tensor& kv_cache, int num_kv_heads,
                    int page_size, int head_dim) {
  const int64_t row = 2 * head_dim;
  STD_TORCH_CHECK(
      kv_cache.dim() == 4 && kv_cache.size(1) == num_kv_heads &&
          kv_cache.size(2) == page_size && kv_cache.size(3) == row &&
          kv_cache.stride(3) == 1 && kv_cache.stride(2) == row &&
          kv_cache.stride(1) == page_size * row &&
          kv_cache.stride(0) == num_kv_heads * page_size * row,
      "kv_cache must be packed HND (pages, ", num_kv_heads, ", ", page_size,
      ", ", row, "), got sizes ", dims_str(kv_cache.sizes()), " strides ",
      dims_str(kv_cache.strides()));
}

void check_device(const torch::stable::Tensor& q,
                  std::initializer_list<const torch::stable::Tensor*> others) {
  for (const torch::stable::Tensor* t : others)
    STD_TORCH_CHECK(t->device() == q.device(), "every tensor must be on ",
                    device_str(q.device()), ", got one on ",
                    device_str(t->device()));
}

// A split-KV build's scratch holds its partials: as
// PrefillVariant.scratch_rows.
void check_prefill_scratch(const rdna::PrefillConfig& c,
                           const torch::stable::Tensor& partial_o,
                           const torch::stable::Tensor& partial_ml,
                           const torch::stable::Tensor& counters) {
  if (c.max_segments <= 1) return;
  const int64_t d = static_cast<int>(c.head_dim);
  const int64_t target = 4 * get_device_prop()->multiProcessorCount;
  const int64_t block_rows =
      c.waves / (c.head_dim_split * c.key_waves) * 16 * c.row_tiles;
  const int64_t rows = 2 * target * block_rows;
  STD_TORCH_CHECK(partial_o.numel() >= rows * d &&
                      partial_ml.numel() >= 2 * rows &&
                      counters.numel() >= target,
                  "scratch too small for this build: needs ", rows * d, ", ",
                  2 * rows, ", ", target, " elements");
}

}  // namespace

// Every build of a decode table, its DecodeConfig fields in order; none on
// other devices. Raises if a build has no instantiation unit.
std::vector<int64_t> decode_configs(const rdna::DecodeConfig* configs,
                                    int64_t n, rdna::LaunchFn* launchers,
                                    const char* kernel) {
  std::vector<int64_t> fields;
  for (int64_t i = 0; i < n; ++i) {
    const rdna::DecodeConfig& c = configs[i];
    STD_TORCH_CHECK(launchers[i], kernel, " build ", i, " (head dim ",
                    static_cast<int>(c.head_dim), ", bf16 ",
                    c.dtype == rdna::Dtype::kBf16,
                    ") has no unit in cmake/rocm_rdna_attn.cmake");
    fields.insert(
        fields.end(),
        {static_cast<int>(c.head_dim), c.num_q_heads, c.num_kv_heads, c.window,
         c.max_query_len, static_cast<int>(c.dtype), c.page_size,
         c.max_segments, c.row_groups, c.min_segment_blocks, c.waves,
         c.head_dim_split, c.prefetch, c.v_in_lds, c.dot_product});
  }
  return fields;
}

std::vector<int64_t> rdna_decode_configs() {
  const Table t = device_table();
  return decode_configs(t.decode, t.num_decode, t.decode_launchers, "decode");
}

std::vector<int64_t> rdna_decode_batch_configs() {
  const Table t = device_table();
  return decode_configs(t.decode_batch, t.num_decode_batch,
                        t.decode_batch_launchers, "batched decode");
}

// Every prefill build of the device's table set, its PrefillConfig fields in
// order; none on other devices. Raises if a build has no instantiation unit.
std::vector<int64_t> rdna_prefill_configs() {
  std::vector<int64_t> fields;
  const Table t = device_table();
  for (int64_t i = 0; i < t.num_prefill; ++i) {
    const rdna::PrefillConfig& c = t.prefill[i];
    STD_TORCH_CHECK(t.prefill_launchers[i], "prefill build ", i, " (head dim ",
                    static_cast<int>(c.head_dim), ", bf16 ",
                    c.dtype == rdna::Dtype::kBf16,
                    ") has no unit in cmake/rocm_rdna_attn.cmake");
    fields.insert(
        fields.end(),
        {static_cast<int>(c.head_dim), c.num_q_heads, c.num_kv_heads, c.window,
         static_cast<int>(c.dtype), c.page_size, c.min_query_len, c.waves,
         c.key_tile, c.head_dim_split, c.v_t, c.double_buffer, c.key_waves,
         c.max_segments, c.head_group, c.causal, c.row_tiles});
  }
  return fields;
}

// Every prefill batch cell of the device's table set, its fields in order;
// none on other devices. Raises if a cell names no prefill build.
std::vector<int64_t> rdna_prefill_batch_configs() {
  using namespace rdna;
  std::vector<int64_t> fields;
  const Table t = device_table();
  for (int64_t i = 0; i < t.num_prefill_batch; ++i) {
    const PrefillBatchConfig& b = t.prefill_batch[i];
    for (Dtype dtype : {Dtype::kFp16, Dtype::kBf16}) {
      const bool built = std::any_of(
          t.prefill, t.prefill + t.num_prefill, [&](const PrefillConfig& c) {
            return c.head_dim == b.head_dim && c.num_q_heads == b.num_q_heads &&
                   c.num_kv_heads == b.num_kv_heads && c.window == b.window &&
                   c.page_size == b.page_size && c.dtype == dtype &&
                   c.min_query_len == b.min_query_len && c.causal == b.causal;
          });
      STD_TORCH_CHECK(built, "prefill batch cell of ", b.num_q_heads, "/",
                      b.num_kv_heads, "/", static_cast<int>(b.head_dim),
                      " window ", b.window, " page ", b.page_size,
                      " names no prefill build with min_query_len ",
                      b.min_query_len, ", bf16 ", dtype == Dtype::kBf16);
    }
    fields.insert(fields.end(),
                  {static_cast<int>(b.head_dim), b.num_q_heads, b.num_kv_heads,
                   b.window, b.page_size, b.min_mean_m, b.min_keys,
                   b.min_query_len, b.head_group, b.causal});
  }
  return fields;
}

// The caller allocates the scratch: this runs under CUDA-graph capture.
void rdna_decode_attn(int64_t config, torch::stable::Tensor& q,
                      torch::stable::Tensor& kv_cache,
                      torch::stable::Tensor& block_table,
                      torch::stable::Tensor& out, torch::stable::Tensor& acc,
                      torch::stable::Tensor& m, torch::stable::Tensor& l,
                      torch::stable::Tensor& cnt,
                      torch::stable::Tensor& seq_lens, double scale,
                      const std::optional<torch::stable::Tensor>& mm_ranges,
                      bool batched) {
  using namespace rdna;
  using torch::headeronly::ScalarType;
  const Table t = device_table();
  LaunchFn* launchers = batched ? t.decode_batch_launchers : t.decode_launchers;
  STD_TORCH_CHECK(config >= 0 &&
                      config < (batched ? t.num_decode_batch : t.num_decode) &&
                      launchers[config],
                  "no ", batched ? "batched " : "", "decode build ", config);
  const DecodeConfig& c = batched ? t.decode_batch[config] : t.decode[config];
  const int maxm = c.max_query_len;
  STD_TORCH_CHECK(q.is_contiguous() && out.is_contiguous(),
                  "q and out must be contiguous");
  STD_TORCH_CHECK(block_table.scalar_type() == ScalarType::Int &&
                      (block_table.dim() == 1 || block_table.dim() == 2) &&
                      block_table.stride(-1) == 1,
                  "block table must be int32 rows, contiguous within a row");
  STD_TORCH_CHECK(
      seq_lens.scalar_type() == ScalarType::Int && seq_lens.numel() >= 1,
      "seq_lens must be an int32 tensor holding the sequence length");
  // nseq sequences; sequence s reads row s of the block table and scratch.
  STD_TORCH_CHECK(q.size(0) % maxm == 0 && q.size(0) > 0, "q has ", q.size(0),
                  " tokens, not a multiple of max_query_len=", maxm);
  const int nseq = q.size(0) / maxm;
  STD_TORCH_CHECK(batched || nseq == 1, "one-sequence build launched for ",
                  nseq, " sequences");
  STD_TORCH_CHECK(seq_lens.numel() >= nseq, "seq_lens has ", seq_lens.numel(),
                  " entries for ", nseq, " sequences");
  STD_TORCH_CHECK(
      block_table.dim() == 2 ? block_table.size(0) >= nseq : nseq == 1,
      "block table has too few rows for ", nseq, " sequences");
  STD_TORCH_CHECK(
      !batched || (acc.dim() == 3 && acc.size(0) >= nseq && m.size(0) >= nseq &&
                   l.size(0) >= nseq && cnt.dim() == 2 && cnt.size(0) >= nseq),
      "scratch holds fewer sequences than the ", nseq, " launched");
  STD_TORCH_CHECK(
      q.size(1) == c.num_q_heads && q.size(2) == static_cast<int>(c.head_dim),
      "q shape does not match the build");
  const auto dtype =
      c.dtype == Dtype::kBf16 ? ScalarType::BFloat16 : ScalarType::Half;
  STD_TORCH_CHECK(q.scalar_type() == dtype && kv_cache.scalar_type() == dtype &&
                      out.scalar_type() == dtype,
                  "kernel built for ", dtype, ", got q=", q.scalar_type(),
                  " kv_cache=", kv_cache.scalar_type(),
                  " out=", out.scalar_type());
  STD_TORCH_CHECK(out.numel() == q.numel(), "out must hold q's ", q.numel(),
                  " elements, got ", out.numel());
  const int hq = c.num_q_heads, hkv = c.num_kv_heads,
            d = static_cast<int>(c.head_dim);
  check_kv_cache(kv_cache, hkv, c.page_size, d);
  check_device(q,
               {&kv_cache, &block_table, &out, &acc, &m, &l, &cnt, &seq_lens});
  // As KernelVariant.scratch_shapes.
  const int segments = c.max_segments;
  int64_t rows, counters;
  if (c.dot_product) {
    rows = (int64_t)hq * segments * maxm;
    counters = hq;
  } else {
    const int groups = c.row_groups;
    const int64_t padded = ((hq / hkv) * maxm / groups + 15) / 16 * 16;
    rows = (int64_t)hkv * groups * segments * padded;
    counters = 4 * hkv * groups;
  }
  STD_TORCH_CHECK(acc.scalar_type() == ScalarType::Float &&
                      m.scalar_type() == ScalarType::Float &&
                      l.scalar_type() == ScalarType::Float &&
                      cnt.scalar_type() == ScalarType::Int,
                  "scratch must be float32 partials and int32 counters");
  const int64_t seqs = batched ? acc.size(0) : 1;
  STD_TORCH_CHECK(acc.numel() / seqs >= rows * d && m.numel() / seqs >= rows &&
                      l.numel() / seqs >= rows &&
                      cnt.numel() / seqs >= counters,
                  "scratch too small for this build: needs ", rows * d, ", ",
                  rows, ", ", rows, ", ", counters, " elements");
  // Per sequence, [count, start0, end0, ...] in device memory: CUDA graphs
  // read the counts at replay. One row, or a row per sequence.
  const int* ranges = nullptr;
  int capacity = 0, mm_stride = 0;
  if (mm_ranges.has_value()) {
    const bool rows = mm_ranges->dim() == 2;
    STD_TORCH_CHECK(
        mm_ranges->scalar_type() == ScalarType::Int &&
            mm_ranges->is_contiguous() && (mm_ranges->dim() == 1 || rows) &&
            mm_ranges->size(-1) % 2 == 1 &&
            (rows ? mm_ranges->size(0) >= nseq : nseq == 1) &&
            mm_ranges->device() == q.device(),
        "mm_ranges must be a contiguous int32 [count, start0, end0, "
        "...], or one such row per sequence, on ",
        device_str(q.device()), ", got ", mm_ranges->scalar_type(), " ",
        dims_str(mm_ranges->sizes()), " on ", device_str(mm_ranges->device()),
        " for ", nseq, " sequences");
    ranges = mm_ranges->const_data_ptr<int>();
    capacity = static_cast<int>(mm_ranges->size(-1) / 2);
    mm_stride = batched && rows ? static_cast<int>(mm_ranges->stride(0)) : 0;
  }
  const torch::stable::accelerator::DeviceGuard device_guard(
      q.get_device_index());
  launchers[config]({q.const_data_ptr(),
                     kv_cache.const_data_ptr(),
                     block_table.const_data_ptr<int>(),
                     acc.mutable_data_ptr<float>(),
                     m.mutable_data_ptr<float>(),
                     l.mutable_data_ptr<float>(),
                     cnt.mutable_data_ptr<int>(),
                     out.mutable_data_ptr(),
                     seq_lens.const_data_ptr<int>(),
                     (int)block_table.size(-1),
                     (float)scale,
                     get_current_cuda_stream(q.get_device_index()),
                     ranges,
                     capacity,
                     nseq,
                     block_table.dim() == 2 ? (int)block_table.stride(0) : 0,
                     batched ? (int)acc.stride(0) : 0,
                     batched ? (int)m.stride(0) : 0,
                     batched ? (int)cnt.stride(0) : 0,
                     mm_stride});
}

// One sequence, or a batch with a plan; runs outside CUDA graphs, so
// max_seq_len may size the split.
void rdna_prefill_attn(
    int64_t config, torch::stable::Tensor& q, torch::stable::Tensor& kv_cache,
    torch::stable::Tensor& block_table, torch::stable::Tensor& out,
    torch::stable::Tensor& partial_o, torch::stable::Tensor& partial_ml,
    torch::stable::Tensor& counters, torch::stable::Tensor& seq_lens,
    int64_t max_seq_len, double scale,
    const std::optional<torch::stable::Tensor>& mm_ranges,
    const std::optional<torch::stable::Tensor>& plan,
    const std::optional<torch::stable::Tensor>& query_start_loc,
    int64_t head_group) {
  using namespace rdna;
  using torch::headeronly::ScalarType;
  const Table t = device_table();
  STD_TORCH_CHECK(
      config >= 0 && config < t.num_prefill && t.prefill_launchers[config],
      "no prefill build ", config);
  const PrefillConfig& c = t.prefill[config];
  STD_TORCH_CHECK(c.causal,
                  "a non-causal build runs through rdna_encoder_attn");
  STD_TORCH_CHECK(q.is_contiguous() && out.is_contiguous(),
                  "q and out must be contiguous");
  STD_TORCH_CHECK(block_table.scalar_type() == ScalarType::Int &&
                      block_table.stride(-1) == 1,
                  "block table must be an int32 row, contiguous");
  STD_TORCH_CHECK(
      seq_lens.scalar_type() == ScalarType::Int && seq_lens.numel() >= 1,
      "seq_lens must be an int32 tensor holding the sequence length");
  STD_TORCH_CHECK(plan.has_value() == query_start_loc.has_value(),
                  "a batch takes both a plan and query_start_loc");
  if (plan) {
    STD_TORCH_CHECK(
        plan->scalar_type() == ScalarType::Int && plan->dim() == 2 &&
            plan->size(1) == 4 && plan->is_contiguous(),
        "plan must be plan_prefill's contiguous int32 [entries, 4]");
    STD_TORCH_CHECK(
        query_start_loc->scalar_type() == ScalarType::Int &&
            query_start_loc->numel() >= 2,
        "query_start_loc must be int32, one entry per sequence and one");
    const int64_t nseq = query_start_loc->numel() - 1;
    STD_TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= nseq &&
                        seq_lens.numel() >= nseq,
                    "block_table and seq_lens need a row per sequence");
    STD_TORCH_CHECK(head_group >= 0 &&
                        (head_group == 0 || c.num_kv_heads % head_group == 0),
                    "head_group must divide the kv heads");
  } else {
    STD_TORCH_CHECK(q.size(0) > 0 && max_seq_len >= q.size(0),
                    "max_seq_len must cover the query tokens");
  }
  STD_TORCH_CHECK(
      q.size(1) == c.num_q_heads && q.size(2) == static_cast<int>(c.head_dim),
      "q shape does not match the build");
  STD_TORCH_CHECK(partial_o.scalar_type() == ScalarType::Float &&
                      partial_ml.scalar_type() == ScalarType::Float &&
                      counters.scalar_type() == ScalarType::Int,
                  "scratch must be float32 partials and int32 counters");
  const auto dtype =
      c.dtype == Dtype::kBf16 ? ScalarType::BFloat16 : ScalarType::Half;
  STD_TORCH_CHECK(q.scalar_type() == dtype && kv_cache.scalar_type() == dtype &&
                      out.scalar_type() == dtype,
                  "kernel built for ", dtype, ", got q=", q.scalar_type(),
                  " kv_cache=", kv_cache.scalar_type(),
                  " out=", out.scalar_type());
  STD_TORCH_CHECK(out.numel() == q.numel(), "out must hold q's ", q.numel(),
                  " elements, got ", out.numel());
  const int d = static_cast<int>(c.head_dim);
  check_kv_cache(kv_cache, c.num_kv_heads, c.page_size, d);
  check_device(q, {&kv_cache, &block_table, &out, &partial_o, &partial_ml,
                   &counters, &seq_lens});
  const int* ranges = nullptr;
  int num_ranges = 0;
  if (mm_ranges.has_value()) {
    // One sequence's (ranges, 2), or with a plan the batch's
    // (sequences, ranges, 2).
    const int64_t dim = plan ? 3 : 2;
    STD_TORCH_CHECK(
        mm_ranges->scalar_type() == ScalarType::Int &&
            mm_ranges->is_contiguous() && mm_ranges->dim() == dim &&
            mm_ranges->size(-1) == 2 && mm_ranges->device() == q.device() &&
            (!plan || mm_ranges->size(0) >= query_start_loc->numel() - 1),
        "mm_ranges must be contiguous int32 ", plan ? "(sequences, " : "(",
        "ranges, 2) on ", device_str(q.device()), ", got ",
        mm_ranges->scalar_type(), " ", dims_str(mm_ranges->sizes()), " on ",
        device_str(mm_ranges->device()));
    ranges = mm_ranges->const_data_ptr<int>();
    num_ranges = static_cast<int>(mm_ranges->size(-2));
  }
  const torch::stable::accelerator::DeviceGuard device_guard(
      q.get_device_index());
  check_prefill_scratch(c, partial_o, partial_ml, counters);
  t.prefill_launchers[config](
      {q.const_data_ptr(), kv_cache.const_data_ptr(),
       block_table.const_data_ptr<int>(), out.mutable_data_ptr(),
       seq_lens.const_data_ptr<int>(), partial_o.mutable_data_ptr<float>(),
       partial_ml.mutable_data_ptr<float>(), counters.mutable_data_ptr<int>(),
       (int)q.size(0), (int)max_seq_len, (float)scale,
       get_current_cuda_stream(q.get_device_index()), ranges, num_ranges,
       plan ? plan->const_data_ptr<int>() : nullptr,
       plan ? query_start_loc->const_data_ptr<int>() : nullptr,
       plan ? (int)plan->size(0) : 0,
       block_table.dim() == 2 ? (int)block_table.stride(0) : 0,
       (int)head_group});
}

// The non-causal builds, on an encoder's Q, K and V in place: one sequence,
// or a batch with a plan; runs outside CUDA graphs.
void rdna_encoder_attn(
    int64_t config, torch::stable::Tensor& q, torch::stable::Tensor& k,
    torch::stable::Tensor& v, torch::stable::Tensor& out,
    torch::stable::Tensor& partial_o, torch::stable::Tensor& partial_ml,
    torch::stable::Tensor& counters, torch::stable::Tensor& seq_lens,
    int64_t max_seq_len, double scale,
    const std::optional<torch::stable::Tensor>& plan,
    const std::optional<torch::stable::Tensor>& query_start_loc,
    int64_t head_group) {
  using namespace rdna;
  using torch::headeronly::ScalarType;
  const Table t = device_table();
  STD_TORCH_CHECK(
      config >= 0 && config < t.num_prefill && t.prefill_launchers[config],
      "no prefill build ", config);
  const PrefillConfig& c = t.prefill[config];
  STD_TORCH_CHECK(!c.causal, "a causal build runs through rdna_prefill_attn");
  const int d = static_cast<int>(c.head_dim);
  // (tokens, heads, D), each token's heads contiguous; any token stride.
  auto check = [&](const torch::stable::Tensor& x, int heads,
                   const char* name) {
    STD_TORCH_CHECK(x.dim() == 3 && x.size(0) == q.size(0) &&
                        x.size(1) == heads && x.size(2) == d &&
                        x.stride(2) == 1 && x.stride(1) == d,
                    name, " must be (", q.size(0), ", ", heads, ", ", d,
                    ") with each token's heads contiguous, got ",
                    dims_str(x.sizes()), " strides ", dims_str(x.strides()));
  };
  check(q, c.num_q_heads, "q");
  check(k, c.num_kv_heads, "k");
  check(v, c.num_kv_heads, "v");
  STD_TORCH_CHECK(out.is_contiguous() && out.dim() == 3 &&
                      out.size(0) == q.size(0) && out.size(1) == q.size(1) &&
                      out.size(2) == q.size(2),
                  "out must be contiguous and shaped as q");
  const auto dtype =
      c.dtype == Dtype::kBf16 ? ScalarType::BFloat16 : ScalarType::Half;
  STD_TORCH_CHECK(q.scalar_type() == dtype && k.scalar_type() == dtype &&
                      v.scalar_type() == dtype && out.scalar_type() == dtype,
                  "kernel built for ", dtype);
  STD_TORCH_CHECK(
      seq_lens.scalar_type() == ScalarType::Int && seq_lens.numel() >= 1,
      "seq_lens must be int32, a length per sequence");
  STD_TORCH_CHECK(plan.has_value() == query_start_loc.has_value(),
                  "a batch takes both a plan and query_start_loc");
  if (plan) {
    STD_TORCH_CHECK(
        plan->scalar_type() == ScalarType::Int && plan->dim() == 2 &&
            plan->size(1) == 4 && plan->is_contiguous(),
        "plan must be plan_prefill's contiguous int32 [entries, 4]");
    STD_TORCH_CHECK(query_start_loc->scalar_type() == ScalarType::Int &&
                        query_start_loc->numel() >= 2 &&
                        seq_lens.numel() >= query_start_loc->numel() - 1,
                    "query_start_loc must be int32, one entry per sequence "
                    "and one, with a length per sequence");
    STD_TORCH_CHECK(head_group >= 0 &&
                        (head_group == 0 || c.num_kv_heads % head_group == 0),
                    "head_group must divide the kv heads");
  } else {
    STD_TORCH_CHECK(q.size(0) > 0 && max_seq_len == q.size(0),
                    "one sequence: max_seq_len is its tokens");
  }
  STD_TORCH_CHECK(partial_o.scalar_type() == ScalarType::Float &&
                      partial_ml.scalar_type() == ScalarType::Float &&
                      counters.scalar_type() == ScalarType::Int,
                  "scratch must be float32 partials and int32 counters");
  check_device(q,
               {&k, &v, &out, &partial_o, &partial_ml, &counters, &seq_lens});
  if (plan) check_device(q, {&*plan, &*query_start_loc});
  const torch::stable::accelerator::DeviceGuard device_guard(
      q.get_device_index());
  check_prefill_scratch(c, partial_o, partial_ml, counters);
  PrefillArgs args{};
  args.q = q.const_data_ptr();
  args.kv = k.const_data_ptr();
  args.out = out.mutable_data_ptr();
  args.seq_lens = seq_lens.const_data_ptr<int>();
  args.partial_o = partial_o.mutable_data_ptr<float>();
  args.partial_ml = partial_ml.mutable_data_ptr<float>();
  args.counters = counters.mutable_data_ptr<int>();
  args.num_tokens = (int)q.size(0);
  args.max_seq_len = (int)max_seq_len;
  args.scale = (float)scale;
  args.stream = get_current_cuda_stream(q.get_device_index());
  args.plan = plan ? plan->const_data_ptr<int>() : nullptr;
  args.query_start = plan ? query_start_loc->const_data_ptr<int>() : nullptr;
  args.num_entries = plan ? (int)plan->size(0) : 0;
  args.head_group = (int)head_group;
  args.v = v.const_data_ptr();
  args.q_stride = (int)q.stride(0);
  args.k_stride = (int)k.stride(0);
  args.v_stride = (int)v.stride(0);
  t.prefill_launchers[config](args);
}
