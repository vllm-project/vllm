# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NVFP4 W4A16 expert GEMM of Beam on XPU (`beam/xpu/nvfp4_moe.py`) and
the routed experts built on it (`beam/xpu/nvfp4.py`), at Beam's expert shapes
(hidden 5120, moe_intermediate 2560 per TP1 rank / 1280 per TP2 rank, 256
experts, top-8), against torch on the dequantized weights."""

import gc
import sys

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.platforms import current_platform
from vllm.triton_utils import force_first_config

pytestmark = pytest.mark.skipif(not current_platform.is_xpu(), reason="Beam XPU")

DEVICE = "xpu"
HIDDEN = 5120
TOPK = 8


@pytest.fixture(autouse=True)
def release_failed_case():
    """A failed case's traceback keeps its tensors alive; drop it, or the next
    cases run out of device memory."""
    yield
    sys.last_type = sys.last_value = sys.last_traceback = None
    if sys.version_info >= (3, 12):
        sys.last_exc = None
    gc.collect()
    torch.accelerator.empty_cache()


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
# per slot) GEMMs of a TP1 and a TP2 rank.
BEAM_GEMMS = [
    (2 * 2560, HIDDEN, TOPK),
    (HIDDEN, 2560, 1),
    (2 * 1280, HIDDEN, TOPK),
    (HIDDEN, 1280, 1),
]


def _gemm_problem(n, k, tokens, a_div, experts=32):
    torch.manual_seed(0)
    values, scales, global_scale = random_nvfp4(experts, n, k)
    ids = torch.randint(0, experts - 2, (tokens, TOPK), dtype=torch.int32)
    ids[0, 0] = experts - 1  # one expert with a single row
    ids = ids.to(DEVICE)
    a = torch.randn(tokens * TOPK // a_div, k, device=DEVICE).bfloat16()
    return a, (values, scales, global_scale), ids


def _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens, use_td=None, expert_map=None):
    values = weights[0]
    n, experts = values.shape[1], values.shape[0]
    global_experts = experts if expert_map is None else expert_map.numel()
    # The model's hidden size picks the path for both GEMMs, as in
    # `BeamXpuNvfp4Experts.apply`.
    config, split = nvfp4_moe.nvfp4_moe_config(
        tokens,
        TOPK,
        global_experts,
        experts,
        HIDDEN,
        nvfp4_moe.use_nvfp4_moe_td(values, split_dots=True),
    )
    alignment = moe_align_block_size(
        ids, config["BLOCK_SIZE_M"], global_experts, expert_map
    )[:3]
    out = torch.full(
        (a.shape[0], a_div, n), float("nan"), dtype=torch.bfloat16, device=DEVICE
    )
    nvfp4_moe.nvfp4_moe_w4a16(
        a, *weights, out, *alignment, a_div, config, split, use_td=use_td
    )
    return out.view(-1, n), split


@pytest.mark.parametrize("tokens", [1, 4, 64, 512])
@pytest.mark.parametrize("n,k,a_div", BEAM_GEMMS)
def test_expert_gemm_matches_dequantized_matmul(n, k, a_div, tokens):
    """The served launch (path and config from `nvfp4_moe_config`, autotuned
    tiles, descriptor loads where enabled) over 32 experts: up to 64 tokens
    (16 rows per expert) take the split-dots path, 512 (128 rows per expert)
    the default path."""
    from vllm.models.beam.xpu import nvfp4_moe

    a, weights, ids = _gemm_problem(n, k, tokens, a_div)
    out, split = _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens)
    assert split == (tokens <= 64)
    flat = ids.flatten()
    for expert in flat.unique().tolist():
        (rows,) = (flat == expert).nonzero(as_tuple=True)
        w = dequant_nvfp4(weights[0][expert], weights[1][expert]) * weights[2][expert]
        _check_rows(out[rows], a[rows // a_div].float() @ w.T, split)


@pytest.mark.parametrize("tokens", [4, 512])
def test_expert_gemm_zeroes_rows_of_remote_experts(tokens):
    """With expert parallelism (`expert_map`), the rows routed to experts of
    other ranks are zeroed and the local experts' rows are unchanged."""
    from vllm.models.beam.xpu import nvfp4_moe

    n, k, a_div = BEAM_GEMMS[1]
    a, weights, ids = _gemm_problem(n, k, tokens, a_div)
    local = tuple(w[::2].contiguous() for w in weights)
    expert_map = torch.full((32,), -1, dtype=torch.int32, device=DEVICE)
    expert_map[::2] = torch.arange(16, dtype=torch.int32, device=DEVICE)
    out, _ = _run_gemm(nvfp4_moe, a, local, ids, a_div, tokens, expert_map=expert_map)
    full, _ = _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens)
    remote = ids.flatten() % 2 == 1
    assert remote.any() and (~remote).any()
    assert (out[remote] == 0).all()
    torch.testing.assert_close(out[~remote], full[~remote], rtol=0, atol=0)


@pytest.mark.skipif(
    not force_first_config.is_installed(),
    reason="compares two paths at one tile: needs VLLM_TRITON_FORCE_FIRST_CONFIG=1",
)
@pytest.mark.parametrize("tokens", [4, 512])
@pytest.mark.parametrize("n,k,a_div", BEAM_GEMMS[:2])
def test_descriptor_loads_match_pointer_loads_bitwise(n, k, a_div, tokens):
    """The tensor-descriptor weight loads give the pointer loads' bits at the
    same tile, on both paths."""
    from vllm.models.beam.xpu import nvfp4_moe

    a, weights, ids = _gemm_problem(n, k, tokens, a_div)
    assert nvfp4_moe.use_nvfp4_moe_td(weights[0], False, use_td=True)
    td, _ = _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens, use_td=True)
    ptr, _ = _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens, use_td=False)
    assert torch.equal(td.isnan(), ptr.isnan())
    assert torch.equal(td.nan_to_num(), ptr.nan_to_num())


def _modelopt_nvfp4_config(quant_method: str = "NVFP4") -> ModelOptNvFp4Config:
    return ModelOptNvFp4Config(
        quant_method=quant_method,
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
    )


def _moe_layer(quant_config, experts: int, inter: int, vllm_config=None):
    """A routed-experts layer as a model builds it, on `quant_config`."""
    vllm_config = vllm_config or VllmConfig()
    vllm_config.compilation_config.static_forward_context = {}
    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        return FusedMoEFactory(
            num_experts=experts,
            top_k=TOPK,
            hidden_size=HIDDEN,
            intermediate_size=inter,
            params_dtype=torch.bfloat16,
            prefix="model.layers.3.mlp.experts",
            renormalize=True,
            quant_config=quant_config,
        ).to(DEVICE)


def _expert_checkpoint(w13, w13_scale, w13_gs, w2, w2_scale, w2_gs):
    """The ModelOpt NVFP4 checkpoint tensors of the experts, named as in
    Beam's checkpoint (`<expert>.{gate,up,down}_proj.*`, per-tensor scales as
    0-d tensors) relative to the experts layer, with static activation scales
    (not 1, to show they are unused)."""
    inter = w13.shape[1] // 2
    ckpt = {}
    for e in range(w13.shape[0]):
        for proj, rows in (
            ("gate_proj", slice(0, inter)),
            ("up_proj", slice(inter, None)),
        ):
            ckpt[f"{e}.{proj}.weight"] = w13[e, rows]
            ckpt[f"{e}.{proj}.weight_scale"] = w13_scale[e, rows]
            # One global scale for gate and up: the shared ModelOpt loader keeps
            # only the first (with a warning), on every platform.
            ckpt[f"{e}.{proj}.weight_scale_2"] = w13_gs[e]
        ckpt[f"{e}.down_proj.weight"] = w2[e]
        ckpt[f"{e}.down_proj.weight_scale"] = w2_scale[e]
        ckpt[f"{e}.down_proj.weight_scale_2"] = w2_gs[e]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            ckpt[f"{e}.{proj}.input_scale"] = torch.tensor(0.37, device=DEVICE)
    return ckpt


# 2048 tokens: 64 rows per expert, the default path; fewer: split dots.
@pytest.mark.parametrize("tokens", [1, 3, 200, 2048])
@pytest.mark.parametrize("inter", [2560, 1280])
@pytest.mark.usefixtures("dist_init", "workspace_init")
@torch.inference_mode()
def test_beam_nvfp4_experts_match_reference(inter, tokens):
    """A ModelOpt NVFP4 experts layer through Beam's XPU quantization config:
    `BeamXpuModelOptNvFp4FusedMoE` loads the checkpoint tensors through the
    layer's weight loader, builds `BeamXpuNvfp4Experts`, and every token gets
    the routing-weighted sum of SiLU(gate) * up through its top-8 of 256
    experts."""
    from vllm.models.beam.xpu.nvfp4 import (
        BeamXpuModelOptNvFp4FusedMoE,
        BeamXpuNvfp4Experts,
        beam_nvfp4_quant_config,
    )
    from vllm.models.beam.xpu.nvfp4_moe import use_split_dots

    torch.manual_seed(0)
    experts = 256
    layer = _moe_layer(
        beam_nvfp4_quant_config(_modelopt_nvfp4_config()), experts, inter
    )
    method, routed = layer._quant_method, layer.routed_experts
    assert isinstance(method, BeamXpuModelOptNvFp4FusedMoE)
    w13, w13_scale, w13_gs = random_nvfp4(experts, 2 * inter, HIDDEN)
    w2, w2_scale, w2_gs = random_nvfp4(experts, HIDDEN, inter)
    ckpt = _expert_checkpoint(w13, w13_scale, w13_gs, w2, w2_scale, w2_gs)
    # One parameter name per checkpoint tensor the loader took.
    loaded = list(routed.load_weights(ckpt.items()))
    assert len(loaded) == len(ckpt)
    # The w1 / w3 halves of the w13 input scale (ModelOpt shard handling).
    assert (routed.w13_input_scale == 0.37).all()
    assert (routed.w2_input_scale == 0.37).all()
    method.process_weights_after_loading(routed)
    assert method.moe_kernel is not None
    assert isinstance(method.moe_kernel.fused_experts, BeamXpuNvfp4Experts)

    x = torch.randn(tokens, HIDDEN, device=DEVICE).bfloat16()
    topk_ids = torch.stack(
        [torch.randperm(experts, device=DEVICE)[:TOPK] for _ in range(tokens)]
    ).to(torch.int32)
    topk_weights = torch.rand(tokens, TOPK, device=DEVICE).softmax(-1) * 2.5
    out = method.apply(
        layer=routed,
        x=x,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_experts=None,
        shared_experts_input=None,
    )
    assert isinstance(out, torch.Tensor)
    # Per expert, its slots: bf16 GEMM outputs, SiLU * up and routing-weighted
    # down outputs, as the kernel rounds them, then the fp32 sum per token.
    # The default path also rounds the scaled weights to bf16 before its dot.
    split_dots = use_split_dots(tokens, TOPK, experts, HIDDEN)

    def weight(values, scales, global_scale):
        w = dequant_nvfp4(values, scales) * global_scale
        return w if split_dots else w.bfloat16().float()

    ref = torch.zeros(tokens, HIDDEN, device=DEVICE)
    flat_ids = topk_ids.flatten()
    for e in flat_ids.unique().tolist():
        (slots,) = (flat_ids == e).nonzero(as_tuple=True)
        rows = slots // TOPK
        w1 = weight(w13[e], w13_scale[e], w13_gs[e])
        gate, up = (x[rows].float() @ w1.T).bfloat16().float().chunk(2, -1)
        h = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        w = weight(w2[e], w2_scale[e], w2_gs[e])
        down = (h @ w.T) * topk_weights.flatten()[slots, None]
        ref.index_add_(0, rows, down.bfloat16().float())
    # About one bf16 ulp in the rounded intermediates, where the SiLU-mul op
    # and torch round differently.
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 5e-3, rel


@pytest.mark.usefixtures("dist_init")
def test_non_beam_modelopt_nvfp4_experts_fail_loud():
    """A `modelopt_fp4` experts layer outside Beam has no automatic XPU
    backend: building it raises, naming the opt-in."""
    with pytest.raises(NotImplementedError, match="--moe-backend emulation"):
        _moe_layer(_modelopt_nvfp4_config(), 16, 2560)


@pytest.mark.usefixtures("dist_init")
def test_beam_nvfp4_experts_reject_w4a16_checkpoint():
    """The XPU experts take the W4A4 ModelOpt NVFP4 checkpoint; a W4A16_NVFP4
    one raises instead of loading without its expected scales."""
    from vllm.models.beam.xpu.nvfp4 import beam_nvfp4_quant_config

    config = beam_nvfp4_quant_config(_modelopt_nvfp4_config("W4A16_NVFP4"))
    with pytest.raises(NotImplementedError, match="W4A16_NVFP4 is not supported"):
        _moe_layer(config, 16, 2560)


@pytest.mark.usefixtures("dist_init")
def test_beam_nvfp4_experts_strict_quant_scheme_forbids_bf16_activations(
    monkeypatch,
):
    """The experts run the checkpoint's NVFP4 activations in bf16, an
    activation-quantization fallback that `VLLM_STRICT_QUANT_SCHEME=1`
    forbids."""
    from vllm.models.beam.xpu.nvfp4 import beam_nvfp4_quant_config

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    config = beam_nvfp4_quant_config(_modelopt_nvfp4_config())
    with pytest.raises(NotImplementedError, match="VLLM_STRICT_QUANT_SCHEME=1"):
        _moe_layer(config, 16, 2560)


@pytest.mark.usefixtures("dist_init")
def test_beam_nvfp4_experts_reject_moe_backend():
    """Beam's XPU experts run their own kernel: a `--moe-backend` other than
    `auto` raises instead of being ignored."""
    from vllm.models.beam.xpu.nvfp4 import beam_nvfp4_quant_config

    vllm_config = VllmConfig()
    vllm_config.kernel_config.moe_backend = "emulation"
    with pytest.raises(NotImplementedError, match="--moe-backend=emulation"):
        _moe_layer(
            beam_nvfp4_quant_config(_modelopt_nvfp4_config()), 16, 2560, vllm_config
        )


@pytest.mark.usefixtures("dist_init")
def test_modelopt_nvfp4_linear_fails_loud():
    """XPU has no NVFP4 linear kernel: a quantized `modelopt_fp4` linear layer
    raises at construction, an excluded one builds unquantized."""
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )

    config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=["model.layers.3.self_attn*"],
    )
    with set_current_vllm_config(VllmConfig()):
        with pytest.raises(
            NotImplementedError, match="linear layers have no kernel on XPU"
        ):
            ReplicatedLinear(
                256, 256, quant_config=config, prefix="model.layers.3.mlp.proj"
            )
        excluded = ReplicatedLinear(
            256, 256, quant_config=config, prefix="model.layers.3.self_attn.o_proj"
        )
    assert isinstance(excluded.quant_method, UnquantizedLinearMethod)
