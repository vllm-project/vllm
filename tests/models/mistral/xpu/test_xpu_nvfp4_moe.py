# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NVFP4 W4A16 expert GEMM of Mistral Large 4 on XPU
(`mistral/xpu/ops/nvfp4_moe.py`) and the routed experts built on it
(`mistral/xpu/nvfp4.py`), at the ML4 expert shapes (hidden 6144,
expert_hidden 6144, top-4; 8 experts to bound the memory), against torch on
the dequantized weights."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_xpu():
    pytest.skip("XPU-only kernels", allow_module_level=True)

from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.config.quantization import resolve_quantization_config  # noqa: E402
from vllm.model_executor.layers.fused_moe import (  # noqa: E402
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import (  # noqa: E402
    ExpertMapManager,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (  # noqa: E402
    NvFp4MoeBackend,
    make_nvfp4_moe_kernel,
)
from vllm.model_executor.layers.quantization.modelopt import (  # noqa: E402
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.online.base import (  # noqa: E402
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.mxfp4 import (  # noqa: E402
    Mxfp4OnlineMoEMethod,
)
from vllm.models.mistral.xpu import nvfp4  # noqa: E402
from vllm.models.mistral.xpu.ops import nvfp4_moe  # noqa: E402

DEVICE = "xpu"
HIDDEN = 6144
EXPERT_HIDDEN = 6144
TOPK = 4
EXPERTS = 8
# e2m1 values of the 16 FP4 codes.
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def dequant_nvfp4(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 `[..., K]` of packed e2m1 `values` `[..., K / 2]` (low nibble
    first) times their e4m3 block `scales` `[..., K / 16]`."""
    lut = torch.tensor(E2M1, device=values.device)
    v = torch.stack([lut[(values & 0xF).long()], lut[(values >> 4).long()]], -1)
    return v.flatten(-2) * scales.float().repeat_interleave(16, -1)


def random_nvfp4(experts: int, n: int, k: int):
    """Packed e2m1 values `[E, N, K / 2]`, e4m3 block scales `[E, N, K / 16]`
    and per-expert fp32 global scales `[E]` (ModelOpt's `weight_scale_2`),
    for a GEMM output of about unit size on unit-variance activations."""
    values = torch.randint(
        0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEVICE
    )
    scales = torch.rand(experts, n, k // 16, device=DEVICE) + 0.5
    global_scale = (torch.rand(experts, device=DEVICE) + 0.5) / (3 * k**0.5)
    return values, scales.to(torch.float8_e4m3fn), global_scale


def _check_rows(out, ref, split):
    if split:
        # Exact bf16 weights: only the fp32 summation order differs.
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=2**-8)
    else:
        # Weights times the global scale, rounded to bf16 (2^-9 relative per
        # weight): the absolute error grows with the column's weights, so the
        # bound scales with each column's max |ref|.
        column = ref.abs().amax(0, keepdim=True).clamp_min(1.0)
        err = (out.float() - ref).abs()
        assert (err <= 1e-2 * column + 2e-2 * ref.abs()).all(), err.max()


# (N, K, rows of A per routed slot): the w13 (one A row per token) and w2 (one
# per slot) GEMMs of a TP1 rank.
ML4_GEMMS = [
    (2 * EXPERT_HIDDEN, HIDDEN, TOPK),
    (HIDDEN, EXPERT_HIDDEN, 1),
]


def _gemm_problem(n, k, tokens, a_div, experts=EXPERTS):
    torch.manual_seed(0)
    values, scales, global_scale = random_nvfp4(experts, n, k)
    ids = torch.randint(0, experts - 2, (tokens, TOPK), dtype=torch.int32)
    ids[0, 0] = experts - 1  # one expert with a single row
    ids = ids.to(DEVICE)
    a = torch.randn(tokens * TOPK // a_div, k, device=DEVICE).bfloat16()
    return a, (values, scales, global_scale), ids


def _run_gemm(a, weights, ids, a_div, tokens, use_td=None):
    values, block_scale, global_scale = weights
    n, experts = values.shape[1], values.shape[0]
    config, split = nvfp4_moe.nvfp4_moe_config(
        tokens, TOPK, experts, experts, a.shape[1], nvfp4_moe.use_nvfp4_moe_td(values)
    )
    alignment = moe_align_block_size(ids, config["BLOCK_SIZE_M"], experts)[:3]
    out = torch.full(
        (a.shape[0], a_div, n), float("nan"), dtype=torch.bfloat16, device=DEVICE
    )
    sorted_token_ids, expert_ids, num_tokens_post_padded = alignment
    nvfp4_moe.nvfp4_moe_w4a16(
        a,
        values,
        block_scale,
        global_scale,
        out,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        a_div,
        config,
        split,
        use_td=use_td,
    )
    return out.view(-1, n), split


@pytest.mark.parametrize("tokens", [1, 4, 64, 512])
@pytest.mark.parametrize("n,k,a_div", ML4_GEMMS)
def test_expert_gemm_matches_dequantized_matmul(n, k, a_div, tokens):
    """The served launch (path and config from `nvfp4_moe_config`, autotuned
    tiles, pointer loads by default) over 8 experts: up to 64 tokens (32 rows
    per expert, below the hidden-6144 bound of 64) take the split-dots path,
    512 (256 rows per expert) the default path."""
    a, weights, ids = _gemm_problem(n, k, tokens, a_div)
    out, split = _run_gemm(a, weights, ids, a_div, tokens)
    assert split == (tokens <= 64)
    flat = ids.flatten()
    for expert in flat.unique().tolist():
        (rows,) = (flat == expert).nonzero(as_tuple=True)
        w = dequant_nvfp4(weights[0][expert], weights[1][expert]) * weights[2][expert]
        _check_rows(out[rows], a[rows // a_div].float() @ w.T, split)


@pytest.mark.parametrize("tokens", [4, 512])
@pytest.mark.parametrize("n,k,a_div", ML4_GEMMS)
def test_descriptor_loads_match_pointer_loads_bitwise(n, k, a_div, tokens):
    """The tensor-descriptor weight loads give the pointer loads' bits at the
    same tile, on both paths: an explicit `use_td` launches the config of
    `nvfp4_moe_config` as given, without autotuning."""
    a, weights, ids = _gemm_problem(n, k, tokens, a_div)
    assert nvfp4_moe.use_nvfp4_moe_td(weights[0], True)
    td, _ = _run_gemm(a, weights, ids, a_div, tokens, use_td=True)
    ptr, _ = _run_gemm(a, weights, ids, a_div, tokens, use_td=False)
    assert torch.equal(td.isnan(), ptr.isnan())
    assert torch.equal(td.nan_to_num(), ptr.nan_to_num())


def _moe_config(experts, inter, moe_backend="auto", hidden=HIDDEN) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=experts,
        experts_per_token=TOPK,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=experts,
        num_logical_experts=experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=DEVICE,
        routing_method=RoutingMethodType.Renormalize,
        moe_backend=moe_backend,
    )


def _routed_experts(quant, prefix, moe_backend="auto") -> RoutedExperts:
    """The routed experts `prefix` of `quant`, built by their constructor (it
    resolves the quant method and creates its weights), at small sizes: the
    method choice does not depend on them."""
    config = _moe_config(EXPERTS, 256, moe_backend, hidden=256)
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=16,
        top_k=TOPK,
        global_num_experts=EXPERTS,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=config.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )
    return RoutedExperts(
        prefix,
        torch.bfloat16,
        config,
        quant,
        expert_map_manager=expert_map_manager,
    )


def _ml4_quant() -> ModelOptMixedPrecisionConfig:
    """A ModelOpt `MIXED_PRECISION` config with the checkpoint names of the
    ML4 params.json, mapped as the ML4 model maps them: the NVFP4 experts of
    layer 1 become `model.layers.1.mlp.experts`."""
    from vllm.models.mistral.mistral_large4.xpu.model import _map_quant_config_layers

    quant = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "group_size": 16,
            "quantized_layers": {
                "layers.0.feed_forward.w1": {"quant_algo": "FP8_PB_WO"},
                "layers.1.attention.wq": {"quant_algo": "FP8_PB_WO"},
                "layers.1.shared_experts.w1": {"quant_algo": "FP8_PB_WO"},
                "layers.1.experts": {"quant_algo": "NVFP4", "group_size": 16},
            },
        }
    )
    assert isinstance(quant, ModelOptMixedPrecisionConfig)
    _map_quant_config_layers(quant, "")
    return quant


def _fp8_and_nvfp4_quant() -> ModelOptMixedPrecisionConfig:
    """A generic ModelOpt `MIXED_PRECISION` config with NVFP4 (layer 1), FP8
    (layer 2) and block-FP8 (layer 3) routed experts."""
    quant = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "group_size": 16,
            "quantized_layers": {
                "model.layers.1.mlp.experts": {"quant_algo": "NVFP4"},
                "model.layers.2.mlp.experts": {"quant_algo": "FP8"},
                "model.layers.3.mlp.experts": {
                    "quant_algo": "FP8_PB_WO",
                    "group_size": 128,
                },
            },
        }
    )
    assert isinstance(quant, ModelOptMixedPrecisionConfig)
    return quant


NVFP4_EXPERTS = "model.layers.1.mlp.experts"


def test_quant_config_wrapper_retypes_only_modelopt_mixed_precision():
    """`mistral_nvfp4_quant_config` gives a `MistralXpuModelOptMixedPrecisionConfig`
    copy of a ModelOpt mixed-precision config, leaves the original as it is,
    and passes `None` through."""
    quant = _ml4_quant()
    wrapped = nvfp4.mistral_nvfp4_quant_config(quant)
    assert type(wrapped) is nvfp4.MistralXpuModelOptMixedPrecisionConfig
    assert type(quant) is ModelOptMixedPrecisionConfig
    assert nvfp4.mistral_nvfp4_quant_config(None) is None


@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_auto_backend_gives_ml4_nvfp4_experts_the_xpu_method():
    """Under `--moe-backend auto`, the mapped ML4 NVFP4 experts get
    `MistralXpuModelOptNvFp4FusedMoE`: the NVFP4 sub-config, the emulation
    weight handling and `MistralXpuNvfp4Experts`, with the layer's own
    (`auto`) MoE config."""
    quant = _ml4_quant()
    layer = _routed_experts(nvfp4.mistral_nvfp4_quant_config(quant), NVFP4_EXPERTS)
    method = layer.quant_method
    assert isinstance(method, nvfp4.MistralXpuModelOptNvFp4FusedMoE)
    # RoutedExperts.weight_loader keys the ModelOpt scale loading on it.
    assert "ModelOpt" in type(method).__name__
    assert method.quant_config is quant.nvfp4_config
    assert method.nvfp4_backend == NvFp4MoeBackend.EMULATION
    assert method.experts_cls is nvfp4.MistralXpuNvfp4Experts
    assert method.moe.moe_backend == "auto"


@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_ml4_experts_not_in_the_config_stay_unquantized():
    quant = nvfp4.mistral_nvfp4_quant_config(_ml4_quant())
    layer = _routed_experts(quant, "model.layers.2.mlp.experts")
    assert type(layer.quant_method) is UnquantizedFusedMoEMethod


@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_explicit_moe_backend_overrides_the_ml4_method():
    """An explicit `--moe-backend` is respected in the ML4 package too: the
    shared method with the chosen backend, not the ML4 experts."""
    quant = nvfp4.mistral_nvfp4_quant_config(_ml4_quant())
    method = _routed_experts(quant, NVFP4_EXPERTS, "emulation").quant_method
    assert type(method) is ModelOptNvFp4FusedMoE
    assert method.nvfp4_backend == NvFp4MoeBackend.EMULATION


@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_ml4_nvfp4_experts_requantize_to_online_mxfp4():
    """`--quantization-config '{"moe": {"weight": "mxfp4"}}'` requantizes the
    ML4 NVFP4 experts at load: the shared ModelOpt NVFP4 method only
    dequantizes them for the online MXFP4 method, so the ML4 experts, which
    need a compute backend, are not built."""
    quant = nvfp4.mistral_nvfp4_quant_config(_ml4_quant())
    quant.online_quantization_config = OnlineQuantizationConfig(
        resolve_quantization_config(None, {"moe": {"weight": "mxfp4"}})
    )
    method = _routed_experts(quant, NVFP4_EXPERTS).quant_method
    assert type(method) is Mxfp4OnlineMoEMethod
    assert type(method.requantization_source) is ModelOptNvFp4FusedMoE


@pytest.mark.parametrize("make_quant", [_ml4_quant, _fp8_and_nvfp4_quant])
@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_shared_config_has_no_auto_nvfp4_moe_backend_on_xpu(make_quant):
    """Outside the ML4 package, `auto` rejects NVFP4 experts on XPU, naming the
    opt-in and that checkpoints with FP8 experts too are unsupported."""
    with pytest.raises(
        NotImplementedError,
        match="--moe-backend emulation.*not supported on XPU yet",
    ):
        _routed_experts(make_quant(), NVFP4_EXPERTS)


@pytest.mark.parametrize("make_quant", [_ml4_quant, _fp8_and_nvfp4_quant])
@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_shared_config_builds_nvfp4_experts_under_emulation(make_quant):
    method = _routed_experts(make_quant(), NVFP4_EXPERTS, "emulation").quant_method
    assert type(method) is ModelOptNvFp4FusedMoE


@pytest.mark.parametrize(
    "prefix", ["model.layers.2.mlp.experts", "model.layers.3.mlp.experts"]
)
@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_fp8_experts_reject_the_emulation_backend(prefix):
    """`--moe-backend` applies to every MoE layer and FP8 MoE has no
    `emulation`, so a checkpoint with FP8 and NVFP4 experts has no working
    backend on XPU."""
    with pytest.raises(ValueError, match="not supported for FP8 MoE"):
        _routed_experts(_fp8_and_nvfp4_quant(), prefix, "emulation")


@pytest.mark.parametrize("tokens", [1, 3, 200])
@pytest.mark.usefixtures("workspace_init")
def test_routed_experts_match_reference(tokens):
    """`MistralXpuNvfp4Experts` in the modular kernel the ModelOpt method
    builds (`make_nvfp4_moe_kernel`, emulation weight handling): every token's
    routing-weighted sum of SiLU(w1 x) * (w3 x) through its softmax top-4 of 8
    experts."""
    torch.manual_seed(0)
    w13, w13_scale, w13_gs = random_nvfp4(EXPERTS, 2 * EXPERT_HIDDEN, HIDDEN)
    w2, w2_scale, w2_gs = random_nvfp4(EXPERTS, HIDDEN, EXPERT_HIDDEN)
    x = torch.randn(tokens, HIDDEN, device=DEVICE).bfloat16()
    logits = torch.randn(tokens, EXPERTS, device=DEVICE)
    topk_weights, topk_ids = logits.softmax(-1).topk(TOPK, -1)
    topk_ids = topk_ids.to(torch.int32)
    ones = torch.ones((), device=DEVICE)
    quant = nvfp4_moe_quant_config(
        g1_alphas=w13_gs,
        g2_alphas=w2_gs,
        a1_gscale=ones,
        a2_gscale=ones,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
    )
    with set_current_vllm_config(VllmConfig()):
        kernel = make_nvfp4_moe_kernel(
            moe_quant_config=quant,
            moe_config=_moe_config(EXPERTS, EXPERT_HIDDEN),
            experts_cls=nvfp4.MistralXpuNvfp4Experts,
            backend=NvFp4MoeBackend.EMULATION,
        )
        out = kernel.apply(
            hidden_states=x,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=EXPERTS,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
    # Per expert, its slots: bf16 GEMM outputs and SiLU * up, as the kernel
    # rounds them, then the routing-weighted fp32 sum per token.
    ref = torch.zeros(tokens, HIDDEN, device=DEVICE)
    flat_ids = topk_ids.flatten()
    for e in flat_ids.unique().tolist():
        (slots,) = (flat_ids == e).nonzero(as_tuple=True)
        rows = slots // TOPK
        w1 = dequant_nvfp4(w13[e], w13_scale[e]) * w13_gs[e]
        gate, up = (x[rows].float() @ w1.T).bfloat16().float().chunk(2, -1)
        h = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        w = dequant_nvfp4(w2[e], w2_scale[e]) * w2_gs[e]
        down = (h @ w.T) * topk_weights.flatten()[slots, None]
        ref.index_add_(0, rows, down)
    assert isinstance(out, torch.Tensor)
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 1e-2, rel
