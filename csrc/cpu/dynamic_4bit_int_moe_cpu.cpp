#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/all.h>

#include <vector>

// _dyn_quant_matmul_4bit is only available on AArch64.
#if defined(__aarch64__)
  #include <ATen/ops/_dyn_quant_matmul_4bit.h>
#endif

inline torch::Tensor mm(const torch::Tensor& a, const torch::Tensor& packed_w,
                        int64_t group_size_eff, int64_t in_features,
                        int64_t out_features) {
#if defined(__aarch64__)
  return at::_ops::_dyn_quant_matmul_4bit::call(a, packed_w, group_size_eff,
                                                in_features, out_features);
#else
  TORCH_CHECK(false,
              "dynamic 4-bit int MoE path requires AArch64 (ARM64); "
              "_dyn_quant_matmul_4bit is unavailable on this architecture");
  return {};
#endif
}

enum ActivationKind : int64_t {
  SwiGLU_Gu = 0,  // act = SiLU(g) * u
  SwiGLUOAI = 1,  // act = SiLU(u) * g
  SiLU = 2,       // SiLU
  GELU_TANH = 3,  // Gelu_Tanh
};

torch::Tensor dynamic_4bit_int_moe_cpu(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor w13_packed, torch::Tensor w2_packed, int64_t hidden_size,
    int64_t intermediate_size, int64_t group_size,
    bool apply_router_weight_on_input, int64_t activation_kind) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.dim() == 2,
              "topk tensors must be [T, K]");
  TORCH_CHECK(
      w13_packed.size(0) == w2_packed.size(0),
      "w13_packed and w2_packed must have same number of experts in dim 0");

  const int64_t T = x.size(0);
  const int64_t K = topk_ids.size(1);
  const int64_t E = w13_packed.size(0);
  const int64_t N = T * K;
  const int64_t w13_out_features = 2 * intermediate_size;

  auto x_c = x.contiguous();
  // _dyn_quant_matmul_4bit kernel natively supports these pre-quant activation
  // dtypes:
  // - fp32: with channelwise and groupwise
  // - bf16: with channelwise -> upcast to fp32 for groupwise
  // - fp16: not supported -> upcast to fp32 for groupwise & channelwise
  const auto output_dtype = x_c.scalar_type();
  const bool should_cast_input =
      ((group_size != -1) && output_dtype == at::kBFloat16) ||
      output_dtype == at::kHalf;
  if (should_cast_input) {
    x_c = x_c.to(at::kFloat);
  }
  auto ids_c = topk_ids.contiguous();
  auto gates_c = topk_weights.to(x_c.scalar_type()).contiguous();

  // bucketing tokens -> experts
  c10::SmallVector<int64_t, 64> counts(
      E, 0);  // Small vector uses stack allocation
  {
    const auto* ids_ptr = ids_c.data_ptr<int64_t>();
    for (int64_t i = 0; i < N; ++i) {
      const int64_t e_id = ids_ptr[i];
      TORCH_CHECK(0 <= e_id && e_id < E, "expert id out of range");
      counts[e_id]++;
    }
  }
  c10::SmallVector<int64_t, 65> offsets(E + 1, 0);  // ( E +1 )
  for (int64_t e = 0; e < E; ++e) offsets[e + 1] = offsets[e] + counts[e];

  // expert_tokens = [tokens indices for expert 0, ...]
  // expert_gates = [router weights for tokens assigned to expert 0, ...]
  auto expert_tokens = at::empty({offsets[E]}, ids_c.options());
  // pos[t * K + k] = row of Y_all holding token t's k-th expert output.
  // Y_all is grouped by expert, so this mapping is only known here; keeping
  // it lets the combine gather each token's rows directly.
  std::vector<int64_t> pos(N);
  auto expert_gates = at::empty({offsets[E]}, gates_c.options());
  {
    c10::SmallVector<int64_t, 64> cursor(E, 0);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::BFloat16, at::ScalarType::Half, gates_c.scalar_type(),
        "bucket_expert_tokens_and_gates", [&] {
          const auto* ids_ptr = ids_c.data_ptr<int64_t>();
          const auto* gts_ptr = gates_c.data_ptr<scalar_t>();
          auto* tok_ptr = expert_tokens.data_ptr<int64_t>();
          auto* gate_ptr = expert_gates.data_ptr<scalar_t>();

          for (int64_t t = 0; t < T; ++t) {
            const int64_t base = t * K;
            for (int64_t k = 0; k < K; ++k) {
              const int64_t idx = base + k;
              const int64_t e = ids_ptr[idx];
              const int64_t p = offsets[e] + (cursor[e]++);
              tok_ptr[p] = t;
              gate_ptr[p] = gts_ptr[idx];
              pos[idx] = p;
            }
          }
        });
  }

  const int64_t g_eff_13 = (group_size != -1) ? group_size : hidden_size;
  const int64_t g_eff_2 = (group_size != -1) ? group_size : intermediate_size;

  // X_all [num_tokens * K, hidden_size]
  auto X_all = x_c.index_select(/*dim=*/0, expert_tokens);
  if (apply_router_weight_on_input) {
    X_all = X_all.mul(expert_gates.unsqueeze(1));
  }
  auto Y_all = at::empty({offsets[E], hidden_size}, x_c.options());

  at::parallel_for(0, offsets[E], 0, [&](int64_t idx_begin, int64_t idx_end) {
    c10::InferenceMode guard;
    for (int64_t e = 0; e < E; ++e) {
      int64_t start = std::max(offsets[e], idx_begin);
      int64_t end = std::min(offsets[e + 1], idx_end);
      int64_t te = end - start;
      if (te <= 0) {
        continue;
      }

      auto x_e = X_all.narrow(/*dim=*/0, /*start=*/start, /*length=*/te);

      auto w13_e = w13_packed.select(/*dim=*/0, e);
      auto w2_e = w2_packed.select(/*dim=*/0, e);

      // W13
      auto y13 = mm(x_e, w13_e, g_eff_13, /*in_features=*/hidden_size,
                    /*out_features=*/w13_out_features);

      auto g_part =
          y13.narrow(/*dim=*/1, /*start=*/0, /*length=*/intermediate_size);
      auto u_part = y13.narrow(/*dim=*/1, /*start=*/intermediate_size,
                               /*length=*/intermediate_size);

      torch::Tensor act;
      if (activation_kind == ActivationKind::SwiGLUOAI) {  // SwiGLUOAI
        constexpr double kAlpha = 1.702;                   // GPT-OSS default
        constexpr double kLimit = 7.0;                     // GPT-OSS default
        auto gate_c = at::clamp_max(g_part, kLimit);
        auto up_c = at::clamp(u_part, -kLimit, kLimit);
        auto glu = gate_c.mul(at::sigmoid(gate_c.mul(kAlpha)));
        act = up_c.add(1.0).mul(glu);
      } else if (activation_kind == ActivationKind::GELU_TANH) {
        act = at::gelu(g_part, "tanh").mul(u_part);
      } else {  // SiLU , SwiGLU_GU, vLLM maps silu to SiluAndMul()
        act = at::silu(g_part).mul(u_part);
      }

      // W2
      auto y = mm(act, w2_e, g_eff_2, /*in_features=*/intermediate_size,
                  /*out_features=*/hidden_size);

      // Store per-expert result
      Y_all.narrow(/*dim=*/0, /*start=*/start, /*length=*/te).copy_(y);
    }
  });

  // out[t] = sum_k gate[t,k] * Y_all[pos[t,k]]. Summing straight into out
  // avoids a gated copy of Y_all, a zero-filled output and index_add's
  // generic scatter. The sum is kept in fp32 and rounded to the output dtype
  // once, instead of after the gate multiply and after every partial sum.
  auto out = at::empty({T, hidden_size}, x.options());
  // Hidden is split into blocks so the fp32 accumulator fits on the stack and
  // small batches still yield several work items.
  constexpr int64_t kBlk = 512;
  const int64_t nblk = (hidden_size + kBlk - 1) / kBlk;
  const bool apply_gate = !apply_router_weight_on_input;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::BFloat16, at::ScalarType::Half, Y_all.scalar_type(),
      "moe_combine_src", [&] {
        using src_t = scalar_t;
        const auto* y_ptr = Y_all.data_ptr<src_t>();
        const auto* g_ptr = gates_c.data_ptr<src_t>();
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::BFloat16, at::ScalarType::Half, output_dtype,
            "moe_combine_dst", [&] {
              auto* o_ptr = out.data_ptr<scalar_t>();
              // Each item writes a disjoint slice of out and only reads shared
              // inputs; the fixed k order makes results independent of the
              // thread count. An item is only K * kBlk FMAs, so a grain of 4
              // runs tiny batches inline and gives each thread several items.
              at::parallel_for(0, T * nblk, 4, [&](int64_t b0, int64_t b1) {
                float acc[kBlk];
                for (int64_t b = b0; b < b1; ++b) {
                  const int64_t t = b / nblk;
                  const int64_t h0 = (b % nblk) * kBlk;
                  const int64_t hn = std::min(kBlk, hidden_size - h0);
                  for (int64_t h = 0; h < hn; ++h) acc[h] = 0.f;
                  for (int64_t k = 0; k < K; ++k) {
                    const int64_t idx = t * K + k;
                    const float g =
                        apply_gate ? static_cast<float>(g_ptr[idx]) : 1.f;
                    const src_t* yr = y_ptr + pos[idx] * hidden_size + h0;
                    for (int64_t h = 0; h < hn; ++h)
                      acc[h] += g * static_cast<float>(yr[h]);
                  }
                  scalar_t* orow = o_ptr + t * hidden_size + h0;
                  for (int64_t h = 0; h < hn; ++h)
                    orow[h] = static_cast<scalar_t>(acc[h]);
                }
              });
            });
      });

  return out;
}