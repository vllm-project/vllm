# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the FlashInfer CuTe-DSL FP8 MoE on SM90 (per-token activation and
per-channel weight scales, SiLU or GeGLU-tanh)."""

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_fp8_moe import (  # noqa: E501
    FlashInferCuteDSLSm90Fp8Experts,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    convert_to_fp8_moe_kernel_format,
    make_fp8_moe_kernel,
    make_fp8_moe_quant_config,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_cutedsl_moe_fp8_sm90
from vllm.utils.torch_utils import set_random_seed

if not has_flashinfer_cutedsl_moe_fp8_sm90() or not (
    current_platform.is_device_capability_family(90)
):
    pytest.skip(
        "Requires FlashInfer CuTe-DSL FP8 MoE on SM90",
        allow_module_level=True,
    )

pytestmark = pytest.mark.usefixtures("vllm_config", "workspace_init")

BACKEND = Fp8MoeBackend.FLASHINFER_CUTEDSL
GELU_TANH = MoEActivation.GELU_TANH
SILU = MoEActivation.SILU
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
# The kernel's lower bound on the per-row scale of the activated intermediate.
SCALE_FLOOR = 1.0 / (FP8_MAX * 512.0)
# FP8 accumulation and the per-row FP8 requantization of the intermediate move single
# outputs by several percent, as in vLLM's Triton FP8 experts, so the checks bound the
# mean error and each token's error rather than every element. Measured on H100 over
# these shapes (three seeds): mean error at most 0.016 and token error at most 0.041
# (Triton FP8 experts on the same inputs: 0.022 and 0.045).
MAX_MEAN_REL_ERR = 3e-2
MAX_TOKEN_REL_L2 = 8e-2


@pytest.fixture
def vllm_config():
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        yield


@pytest.fixture(autouse=True)
def _exact_fp32_matmul():
    """FP32 references without TF32."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _make_moe_config(
    e: int,
    topk: int,
    k: int,
    n: int,
    activation: MoEActivation = GELU_TANH,
    dtype: torch.dtype = torch.bfloat16,
    moe_backend: str = "flashinfer_cutedsl",
    use_ep: bool = False,
    sequence_parallel: bool = False,
    num_local_experts: int | None = None,
    n_unpadded: int | None = None,
    swiglu_limit: float | None = None,
) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig.make_no_parallel()
    if use_ep:
        parallel.use_ep = True
        parallel.ep_size = 2
    if sequence_parallel:
        parallel.sp_size = 2
    return FusedMoEConfig(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=e if num_local_experts is None else num_local_experts,
        num_logical_experts=e,
        activation=activation,
        device="cuda",
        moe_parallel_config=parallel,
        in_dtype=dtype,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=64,
        moe_backend=moe_backend,
        intermediate_size_per_partition_unpadded=n_unpadded,
        swiglu_limit=swiglu_limit,
    )


def _random_tokens(
    m: int, k: int, e: int, topk: int, renormalize: bool = True, skew: bool = False
):
    """`(hidden_states, topk_weights, topk_ids)`. With `skew`, experts 0-3 take
    a route of every token and the last expert none."""
    hidden_states = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    score = torch.randn((m, e), device="cuda", dtype=torch.bfloat16)
    if skew:
        score[:, :4] += 8
        score[:, -1] -= 100
    topk_weights, topk_ids, _ = fused_topk(
        hidden_states, score, topk, renormalize=renormalize
    )
    return hidden_states, topk_weights, topk_ids


def _random_fp8_weights(n: int, k: int, e: int):
    """Per-output-channel FP8 weights in the checkpoint layout (`[gate; up]`
    w13), as the online `fp8_per_channel` method makes them:
    `(w13, w2, w13_scale [E, 2N, 1], w2_scale [E, K, 1])`. Both GEMMs keep
    unit output variance."""

    def quantize(w: torch.Tensor):
        codes = torch.empty_like(w, dtype=FP8)
        scales = torch.empty(w.shape[:2] + (1,), dtype=torch.float32, device="cuda")
        for expert in range(w.shape[0]):
            codes[expert], scales[expert] = ops.scaled_fp8_quant(
                w[expert], scale=None, use_per_token_if_dynamic=True
            )
        return codes, scales

    w13 = torch.randn((e, 2 * n, k), device="cuda", dtype=torch.bfloat16) / k**0.5
    w2 = torch.randn((e, k, n), device="cuda", dtype=torch.bfloat16) / n**0.5
    w13, w13_scale = quantize(w13)
    w2, w2_scale = quantize(w2)
    return w13, w2, w13_scale, w2_scale


def _reference(
    a, w13, w2, w13_scale, w2_scale, topk_weights, topk_ids, activation=GELU_TANH
):
    """FP32 MoE on the FP8 weight codes with the kernels' quantization steps:
    vLLM's per-token FP8 input, the activation on `[gate; up]`, and a per-row
    FP8 requantization of the BF16-rounded intermediate."""
    m, k = a.shape
    n = w2.shape[2]
    a8, a_scale = ops.scaled_fp8_quant(a, use_per_token_if_dynamic=True)
    x = a8.float() * a_scale
    out = torch.zeros(m, k, dtype=torch.float32, device=a.device)
    for expert in torch.unique(topk_ids).tolist():
        token, slot = (topk_ids == expert).nonzero(as_tuple=True)
        gate_up = x[token] @ (w13[expert].float() * w13_scale[expert]).T
        gate, up = gate_up[:, :n], gate_up[:, n:]
        if activation == SILU:
            h = F.silu(gate) * up
        else:
            h = F.gelu(gate, approximate="tanh") * up
        h = h.to(torch.bfloat16).float()
        h_scale = (h.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp_min(SCALE_FLOOR)
        h = (h / h_scale).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * h_scale
        contribution = h @ (w2[expert].float() * w2_scale[expert]).T
        out.index_add_(0, token, topk_weights[token, slot, None].float() * contribution)
    return out


def _assert_matches_reference(output: torch.Tensor, reference: torch.Tensor):
    """Mean absolute error relative to the mean magnitude of the reference (as
    in test_triton_moe_ptpc_fp8.py), and every token's relative L2 error."""
    error = output.float() - reference
    mean_rel_err = (error.abs().mean() / reference.abs().mean()).item()
    token_rel_l2 = error.norm(dim=1) / reference.norm(dim=1)
    worst = int(token_rel_l2.argmax())
    assert mean_rel_err <= MAX_MEAN_REL_ERR, f"mean relative error {mean_rel_err}"
    assert token_rel_l2[worst] <= MAX_TOKEN_REL_L2, (
        f"token {worst}: relative L2 error {token_rel_l2[worst].item()}"
    )


def _make_kernel(moe_config, w13, w2, w13_scale, w2_scale):
    """The oracle's load path: convert the weights, build the quant config
    from the converted scales, then the modular kernel."""
    w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
        FlashInferCuteDSLSm90Fp8Experts,
        None,
        w13.clone(),
        w2.clone(),
        w13_scale.clone(),
        w2_scale.clone(),
        None,
        None,
    )
    quant_config = make_fp8_moe_quant_config(
        BACKEND,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        a1_scale=None,
        a2_scale=None,
        per_act_token_quant=True,
        per_out_ch_quant=True,
    )
    kernel = make_fp8_moe_kernel(
        quant_config, moe_config, FlashInferCuteDSLSm90Fp8Experts, BACKEND
    )

    def run(a, topk_weights, topk_ids, apply_router_weight_on_input=False):
        output = kernel.apply(
            hidden_states=a,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=moe_config.activation,
            global_num_experts=moe_config.num_experts,
            expert_map=None,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
        assert isinstance(output, torch.Tensor)
        return output

    return run


@pytest.mark.parametrize(
    "m,n,k,e,topk,skew,activation",
    [
        # Gemma 4 26B-A4B TP2 shard, decode
        (1, 352, 2816, 128, 8, False, GELU_TANH),
        (37, 352, 2816, 128, 8, False, GELU_TANH),
        (1500, 352, 2816, 128, 8, False, GELU_TANH),
        # 3 tiles for 4 experts, 1 expert empty
        (300, 352, 2816, 128, 8, True, GELU_TANH),
        # TP1 shard: GEMM2 streams the weights
        (130, 704, 2816, 128, 8, False, GELU_TANH),
        (64, 96, 2048, 16, 4, False, GELU_TANH),
        # Qwen3-30B-A3B TP4 shard, decode
        (1, 192, 2048, 128, 8, False, SILU),
        (1500, 192, 2048, 128, 8, False, SILU),
        (300, 192, 2048, 128, 8, True, SILU),
        # TP1 shard: GEMM2 streams the weights
        (130, 768, 2048, 128, 8, False, SILU),
    ],
)
@torch.inference_mode()
def test_flashinfer_cutedsl_sm90_fp8_moe(m, n, k, e, topk, skew, activation):
    set_random_seed(7)
    weights = _random_fp8_weights(n, k, e)
    a, topk_weights, topk_ids = _random_tokens(m, k, e, topk, skew=skew)
    if skew:
        rows_per_expert = torch.bincount(topk_ids.flatten(), minlength=e)
        assert (rows_per_expert[:4] == m).all() and rows_per_expert[-1] == 0
    run = _make_kernel(_make_moe_config(e, topk, k, n, activation), *weights)
    _assert_matches_reference(
        run(a, topk_weights, topk_ids).float(),
        _reference(a, *weights, topk_weights, topk_ids, activation),
    )


@torch.inference_mode()
def test_flashinfer_cutedsl_sm90_fp8_moe_router_weight_on_input():
    """With the router weights applied to the input (top-1), the kernel
    combines with unit scales. Without renormalization the top-1 weights are
    below one, so applying them twice or not at all fails."""
    set_random_seed(5)
    m, n, k, e, topk = 16, 352, 2816, 16, 1
    weights = _random_fp8_weights(n, k, e)
    a, topk_weights, topk_ids = _random_tokens(m, k, e, topk, renormalize=False)
    assert topk_weights.max() < 0.9
    run = _make_kernel(_make_moe_config(e, topk, k, n), *weights)
    output = run(a, topk_weights, topk_ids, apply_router_weight_on_input=True)
    weighted_a = a * topk_weights.to(a.dtype)
    ones = torch.ones_like(topk_weights)
    _assert_matches_reference(
        output.float(),
        _reference(weighted_a, *weights, ones, topk_ids),
    )


@pytest.mark.parametrize("activation", [GELU_TANH, SILU])
@torch.inference_mode()
def test_flashinfer_cutedsl_sm90_fp8_moe_cuda_graph_replay(activation):
    """A captured call reads the captured input buffers on every replay: new
    hidden states, router weights and expert ids give the new result."""
    set_random_seed(13)
    m, n, k, e, topk = 8, 352, 2816, 128, 8
    weights = _random_fp8_weights(n, k, e)
    run = _make_kernel(_make_moe_config(e, topk, k, n, activation), *weights)
    static_inputs = _random_tokens(m, k, e, topk)
    run(*static_inputs)  # compile and warm up outside the capture
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = run(*static_inputs)
    for seed in range(3):
        set_random_seed(100 + seed)
        new_inputs = _random_tokens(m, k, e, topk)
        for buffer, value in zip(static_inputs, new_inputs):
            buffer.copy_(value)
        graph.replay()
        _assert_matches_reference(
            static_output.float(),
            _reference(new_inputs[0], *weights, *new_inputs[1:], activation),
        )


def test_prepare_fp8_weights_interleaves_rows_and_scales():
    """w13 rows and their scales move together into the kernels'
    `[up 0:32 | gate 0:32 | up 32:64 | gate 32:64 | ...]` order; w2 and its
    scales are unchanged."""
    e, n, k = 2, 96, 64
    w13 = torch.randint(0, 120, (e, 2 * n, k), dtype=torch.uint8).view(FP8)
    w2 = torch.randint(0, 120, (e, k, n), dtype=torch.uint8).view(FP8)
    w13_scale = torch.arange(e * 2 * n, dtype=torch.float32).view(e, 2 * n, 1)
    w2_scale = torch.rand(e, k, 1)
    out_w13, out_w2, out_w13_scale, out_w2_scale = (
        FlashInferCuteDSLSm90Fp8Experts.prepare_fp8_weights(
            None, w13, w2, w13_scale, w2_scale, None, None
        )
    )
    source = []  # input row of each output row
    for group in range(n // 32):
        source += [n + 32 * group + i for i in range(32)]  # up rows
        source += [32 * group + i for i in range(32)]  # gate rows
    assert out_w13.dtype == FP8 and out_w13.shape == w13.shape
    assert out_w13_scale.shape == w13_scale.shape
    assert torch.equal(out_w13.view(torch.uint8), w13.view(torch.uint8)[:, source])
    assert torch.equal(out_w13_scale, w13_scale[:, source])
    assert torch.equal(out_w2.view(torch.uint8), w2.view(torch.uint8))
    assert torch.equal(out_w2_scale, w2_scale)


def test_selected_by_name_only():
    """`--moe-backend flashinfer_cutedsl` selects these experts for per-channel
    FP8; automatic selection does not pick them."""
    keys = (kFp8StaticChannelSym, kFp8DynamicTokenSym)
    backend, experts_cls = select_fp8_moe_backend(
        _make_moe_config(128, 8, 2816, 352), *keys, allow_vllm_cutlass=True
    )
    assert backend == BACKEND and experts_cls is FlashInferCuteDSLSm90Fp8Experts
    backend, _ = select_fp8_moe_backend(
        _make_moe_config(128, 8, 2816, 352, moe_backend="auto"),
        *keys,
        allow_vllm_cutlass=True,
    )
    assert backend != BACKEND


@pytest.mark.parametrize(
    "config_kwargs,keys",
    [
        pytest.param(
            {"activation": MoEActivation.SWIGLUOAI}, None, id="unsupported-activation"
        ),
        pytest.param(
            {"activation": SILU, "swiglu_limit": 7.0}, None, id="silu-with-clamp-limit"
        ),
        pytest.param({"dtype": torch.float16}, None, id="fp16-activations"),
        pytest.param({"n": 48}, None, id="intermediate-not-multiple-of-32"),
        pytest.param({"use_ep": True}, None, id="expert-parallel"),
        pytest.param({"sequence_parallel": True}, None, id="sequence-parallel"),
        pytest.param({"num_local_experts": 64}, None, id="experts-split-across-ranks"),
        pytest.param({"n_unpadded": 344}, None, id="padded-intermediate"),
        pytest.param(
            {}, (kFp8StaticTensorSym, kFp8StaticTensorSym), id="per-tensor-scales"
        ),
    ],
)
def test_explicit_backend_rejects_unsupported_configs(config_kwargs, keys):
    gemma_tp2 = {"e": 128, "topk": 8, "k": 2816, "n": 352}
    moe_config = _make_moe_config(**{**gemma_tp2, **config_kwargs})
    with pytest.raises(ValueError):
        select_fp8_moe_backend(
            moe_config,
            *(keys or (kFp8StaticChannelSym, kFp8DynamicTokenSym)),
            allow_vllm_cutlass=True,
        )


def test_rejects_gemm1_activation_modifiers():
    """The kernels compute plain SiLU or GeGLU-tanh, so alpha, beta or a clamp
    limit in the quant config is refused."""
    e, n, k = 8, 96, 256
    quant_config = make_fp8_moe_quant_config(
        BACKEND,
        w1_scale=torch.ones(e, 2 * n, 1, device="cuda"),
        w2_scale=torch.ones(e, k, 1, device="cuda"),
        a1_scale=None,
        a2_scale=None,
        per_act_token_quant=True,
        per_out_ch_quant=True,
        swiglu_limit=7.0,
    )
    with pytest.raises(ValueError, match="clamp limit"):
        FlashInferCuteDSLSm90Fp8Experts(_make_moe_config(e, 2, k, n), quant_config)


@torch.inference_mode()
def test_flashinfer_cutedsl_sm90_fp8_moe_strided_router_weights():
    """Router weights given as a strided FP32 view give the same result."""
    set_random_seed(9)
    m, n, k, e, topk = 64, 352, 2816, 16, 4
    weights = _random_fp8_weights(n, k, e)
    a, topk_weights, topk_ids = _random_tokens(m, k, e, topk)
    wide = torch.zeros(m, 2 * topk, dtype=torch.float32, device="cuda")
    wide[:, ::2] = topk_weights
    strided = wide[:, ::2]
    assert not strided.is_contiguous()
    run = _make_kernel(_make_moe_config(e, topk, k, n), *weights)
    _assert_matches_reference(
        run(a, strided, topk_ids).float(),
        _reference(a, *weights, topk_weights, topk_ids),
    )
