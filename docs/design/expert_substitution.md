# Expert substitution (MoNE)

[Mixture of Novices and Experts (MoNE)](https://arxiv.org/abs/2507.00390)
replaces low-importance MoE experts with "novices" that return constant vectors.
vLLM stores only retained expert MLPs and novice vectors, and combines their
outputs using the model's router weights.

## Loading a MoNE checkpoint

Load a compatible llmcompressor `MoNePruningModifier` export normally, such as
[Qwen3.6-35B-A3B-MoNe-20](https://huggingface.co/inference-optimization/Qwen3.6-35B-A3B-MoNe-20):

```python
from vllm import LLM

llm = LLM(model="inference-optimization/Qwen3.6-35B-A3B-MoNe-20")
```

The same checkpoint works with `vllm serve`. Metadata enables MoNE
automatically; unpruned layers use their normal implementation.

Request TRT-LLM with `kernel_config={"moe_backend": "flashinfer_trtllm"}`
in `LLM`, or `--kernel-config '{"moe_backend": "flashinfer_trtllm"}'` when
serving. MXFP4 requires explicit selection; INT4 also requires
`VLLM_USE_FLASHINFER_MOE_INT4=1`. Automatic selection can fall back to a
compatible decomposed backend.

## Supported formats and limitations

Both decomposed and TRT-LLM monolithic execution support unquantized experts
and compressed-tensors FP8 (per-tensor or block-scaled), NVFP4, MXFP4, and
symmetric group-32 INT4. Other quantization formats are not enabled for MoNE.

MoNE's monolithic path reconstructs novice weights only for ungrouped,
renormalized softmax routing (`Renormalize` or `RenormalizeNaive`). Other routing
methods need a compatible decomposed backend.

Tensor parallelism is supported. Loading handles pipeline-stage and MTP
ownership; full distributed generation is not validated. Models must use
`FusedMoEFactory` with default `RoutedExperts`, one substituted MoE per decoder
layer, and exactly one layer index in its prefix. Paths bypassing the factory,
such as native MegaMoE, are not supported.

Expert, data, prefill context, and sequence parallelism, EPLB, MoE LoRA, fused
shared experts, router weighting on expert inputs, custom `RoutedExperts`
classes, and routed input/output transforms are rejected at initialization.
Deferred MoE finalize and layerwise weight reloads are also unsupported.

Grouped-routing exports must preserve expert groups. Globally moving retained
experts before novices can change routing when `n_group > 1` and
`topk_group < n_group`. Affected exports need correction in llm-compressor;
vLLM does not detect or repair this. Single-group routing is unaffected.

## Checkpoint format

Let `E` be the original expert count, including novices, and `R` the retained
count.

Keep the original architecture and declare retained counts in
`quantization_config.moe_sparsity_config`:

```json
{
  "architectures": ["Qwen3MoeForCausalLM"],
  "num_experts": 128,
  "quantization_config": {
    "config_groups": {},
    "format": "fakequant",
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
    "moe_sparsity_config": {
      "method": "novice",
      "num_experts": [109, 109, null, 109]
    }
  }
}
```

Index the list by decoder layer, including dense layers. Use `null` or `E` for
unpruned layers; other counts must satisfy `1 <= R < E`. Keep the architecture's
expert count at `E`. VLM metadata may be on the text or outer model config.

In each pruned layer:

* Router rows `[0, R)` name retained experts; rows `[R, E)` name novices.
* Compact expert tensors contain only the `R` retained MLPs, in router order.
* A floating-point `mlp.experts.novices` tensor has shape `[E - R, hidden_size]`,
  with row `j - R` holding the constant for logical expert `j`.

The first layer above uses these unquantized stacked tensors:

```text
model.layers.0.mlp.gate.weight            # [128, hidden]
model.layers.0.mlp.experts.gate_up_proj   # [109, 2 * intermediate, hidden]
model.layers.0.mlp.experts.down_proj      # [109, hidden, intermediate]
model.layers.0.mlp.experts.novices        # [19, hidden]
```

Keep the model's existing layout and projection names. Per-expert exports use
IDs `0` through `R - 1`, for example `mlp.experts.0.gate_proj.weight`.
DeepSeek V3.2 NVIDIA and GLM-5-Next require this per-expert layout.

Loading fails if a local novice tensor is missing, has the wrong shape, or
contains NaNs. Direct `load_weights` calls can update individual novice tensors.

Metadata alone cannot convert a checkpoint: router rows, retained weights, and
novices must agree. Legacy `approximate_experts` / `.approx_value` and
transform-based substitution formats are not supported.

Quantized weights and per-expert scales retain their format with leading
dimension `R`; novices remain floating point. Unlike the unquantized example,
`config_groups` must describe the quantized projections, including stacked
targets such as `mlp.experts.gate_up_proj`.

## Semantics and execution

A novice contributes its constant vector times its routing weight, retaining
the model's top-k, normalization, and scaling rules. Novice weights are not
redistributed to retained experts. For example:

```text
0.25 * expert_0(x) + 0.75 * novice_3
```

Both paths store only `R` MLPs and add novice output once, on TP rank 0 before
scaling and reduction.

* **Decomposed execution** changes novice selections into zero-weight routes
  to retained expert 0. The backend still receives `top_k` slots per token,
  so those selections can schedule redundant expert GEMMs. Novice calculation
  uses dense weights in the vectors' dtype even when no novices are selected,
  with temporary memory proportional to `num_tokens * (E - R)`.
* **Monolithic execution** routes over all `E` experts but executes only
  `[0, R)`, capturing selected IDs through the existing `routing_sink` to
  reconstruct novice weights. Novice selections require no expert GEMMs or
  dummy MLP weights.

Ordinary checkpoints request no internal MoNE routing capture and run no
novice accumulation.

Fewer stored weights do not guarantee lower latency; measure the backend and
token counts relevant to the workload.
