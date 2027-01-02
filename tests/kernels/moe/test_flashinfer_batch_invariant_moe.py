# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FlashInfer batch-invariant MoE experts on SM10x."""

import pytest
import torch

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_batch_invariant_moe import (  # noqa: E501
    FlashInferBatchInvariantExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    convert_to_unquantized_kernel_format,
    make_unquantized_moe_kernel,
    select_unquantized_moe_backend,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.utils.torch_utils import set_random_seed

if not FlashInferBatchInvariantExperts._supports_current_device():
    pytest.skip(
        "Requires FlashInfer batch-invariant MoE on SM10x", allow_module_level=True
    )

pytestmark = pytest.mark.usefixtures("vllm_config", "workspace_init")

# The GEMM1 output is O(0.5) at these tensor scales, so this limit clamps.
_SWIGLU_LIMIT = 0.3


@pytest.fixture
def vllm_config(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        yield


def _make_moe_config(
    e: int,
    topk: int,
    k: int,
    n: int,
    activation: MoEActivation = MoEActivation.SILU,
    swiglu_limit: float | None = None,
    moe_backend: str = "flashinfer_batch_invariant",
) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=e,
        num_logical_experts=e,
        activation=activation,
        device="cuda",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=512,
        swiglu_limit=swiglu_limit,
        moe_backend=moe_backend,
    )


def _random_moe_inputs(m, n, k, e, topk, activation):
    """`(hidden_states, w13, w2, topk_weights, topk_ids)`, weights in the
    checkpoint layout."""
    hidden_states = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) / 10
    hidden_states *= (512 / k) ** 0.5
    w13_rows = 2 * n if activation.is_gated else n
    w13 = torch.randn((e, w13_rows, k), device="cuda", dtype=torch.bfloat16) / 15
    w2 = torch.randn((e, k, n), device="cuda", dtype=torch.bfloat16) / 15
    score = torch.randn((m, e), device="cuda", dtype=torch.bfloat16)
    topk_weights, topk_ids, _ = fused_topk(hidden_states, score, topk, renormalize=True)
    return hidden_states, w13, w2, topk_weights, topk_ids


def _reference(moe_config, a, w13, w2, topk_weights, topk_ids):
    """fp32 MoE with vLLM's `apply_moe_activation` and a bf16 hand-off of the
    activated intermediate."""
    activation_config = ApplyMoEActivationConfig.from_configs(
        moe_config, FusedMoEQuantConfig.make()
    )
    m, topk = topk_ids.shape
    x = a.view(m, 1, -1).repeat(1, topk, 1).reshape(m * topk, -1)
    flat_ids = topk_ids.reshape(-1)
    out = torch.zeros(m * topk, w2.shape[1], dtype=torch.float32, device=a.device)
    for expert in range(w13.shape[0]):
        mask = flat_ids == expert
        if mask.any():
            gemm1 = x[mask].float() @ w13[expert].float().T
            h = gemm1.new_empty(gemm1.shape[0], w2.shape[2])
            apply_moe_activation(
                moe_config.activation, h, gemm1, activation_config=activation_config
            )
            out[mask] = h.to(a.dtype).float() @ w2[expert].float().T
    return (out.view(m, topk, -1) * topk_weights.view(m, topk, 1).float()).sum(dim=1)


class _Kernel:
    """The oracle-built kernel on converted copies of checkpoint weights."""

    def __init__(self, moe_config, w13, w2):
        backend = UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT
        self.moe_config = moe_config
        self.w13, self.w2 = convert_to_unquantized_kernel_format(
            backend, moe_config, w13.clone(), w2.clone()
        )
        self.kernel = make_unquantized_moe_kernel(
            FusedMoEQuantConfig.make(),
            moe_config,
            backend,
            FlashInferBatchInvariantExperts,
        )

    def __call__(self, a, topk_weights, topk_ids, apply_router_weight_on_input=False):
        output = self.kernel.apply(
            hidden_states=a,
            w1=self.w13,
            w2=self.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=self.moe_config.activation,
            global_num_experts=self.moe_config.num_experts,
            expert_map=None,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
        assert isinstance(output, torch.Tensor)
        return output


@pytest.mark.parametrize(
    "m,n,k,e,topk",
    [
        (16, 128, 512, 8, 2),
        (3, 768, 2048, 128, 8),  # Qwen3-30B-A3B, decode
        (300, 768, 2048, 128, 8),
        (16, 1792, 4096, 8, 2),  # Mixtral-8x7B TP8 shard
    ],
)
@pytest.mark.parametrize(
    "activation,limit",
    [
        (MoEActivation.SILU, None),
        (MoEActivation.SILU, _SWIGLU_LIMIT),
        (MoEActivation.RELU2_NO_MUL, None),
    ],
)
@torch.inference_mode()
def test_flashinfer_batch_invariant_moe(m, n, k, e, topk, activation, limit):
    set_random_seed(7)
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, activation
    )
    moe_config = _make_moe_config(e, topk, k, n, activation, swiglu_limit=limit)
    torch.testing.assert_close(
        _Kernel(moe_config, w13, w2)(a, topk_weights, topk_ids).float(),
        _reference(moe_config, a, w13, w2, topk_weights, topk_ids),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.parametrize(
    "activation,limit",
    [
        (MoEActivation.SILU, None),
        (MoEActivation.SILU, _SWIGLU_LIMIT),
        (MoEActivation.RELU2_NO_MUL, None),
    ],
)
@torch.inference_mode()
def test_flashinfer_batch_invariant_moe_is_batch_invariant(activation, limit):
    """A token's output row is bitwise the same whatever the batch it is in:
    alone, in prefixes and suffixes that cross the kernel's tile and record
    boundaries up to M=8192, and in a permuted batch."""
    set_random_seed(11)
    m, n, k, e, topk = 8192, 768, 2048, 128, 8
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, activation
    )
    kernel = _Kernel(
        _make_moe_config(e, topk, k, n, activation, swiglu_limit=limit), w13, w2
    )
    full = kernel(a, topk_weights, topk_ids)
    for rows in (1, 7, 16, 64, 65, 128, 257, 1024, 4097):
        assert torch.equal(
            kernel(a[:rows], topk_weights[:rows], topk_ids[:rows]), full[:rows]
        ), rows
    tail = m - 257
    assert torch.equal(
        kernel(a[tail:], topk_weights[tail:], topk_ids[tail:]), full[tail:]
    )
    perm = torch.randperm(m, device="cuda")
    assert torch.equal(kernel(a[perm], topk_weights[perm], topk_ids[perm]), full[perm])


@torch.inference_mode()
def test_flashinfer_batch_invariant_moe_cuda_graph_and_weight_update():
    """A captured call replays the eager result, and an in-place update of
    the weight storage (as a layerwise reload does) reaches both the eager
    path and the captured graph."""
    set_random_seed(13)
    m, n, k, e, topk = 32, 256, 1024, 16, 4
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SILU
    )
    moe_config = _make_moe_config(e, topk, k, n)
    kernel = _Kernel(moe_config, w13, w2)
    eager = kernel(a, topk_weights, topk_ids).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel(a, topk_weights, topk_ids)
    graph.replay()
    assert torch.equal(captured, eager)

    _, new_w13, new_w2, _, _ = _random_moe_inputs(m, n, k, e, topk, MoEActivation.SILU)
    fresh = _Kernel(moe_config, new_w13, new_w2)
    kernel.w13.copy_(fresh.w13)
    kernel.w2.copy_(fresh.w2)
    expected = fresh(a, topk_weights, topk_ids)
    assert torch.equal(kernel(a, topk_weights, topk_ids), expected)
    graph.replay()
    assert torch.equal(captured, expected)


@torch.inference_mode()
def test_flashinfer_batch_invariant_moe_router_weight_on_input():
    """With the router weights applied to the input (top-1, e.g. Llama 4),
    the kernel combines with unit scales."""
    set_random_seed(5)
    m, n, k, e, topk = 16, 128, 512, 8, 1
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SILU
    )
    moe_config = _make_moe_config(e, topk, k, n)
    output = _Kernel(moe_config, w13, w2)(
        a, topk_weights, topk_ids, apply_router_weight_on_input=True
    )
    weighted_a = (a * topk_weights).to(a.dtype)
    reference = _reference(
        moe_config, weighted_a, w13, w2, torch.ones_like(topk_weights), topk_ids
    )
    torch.testing.assert_close(output.float(), reference, atol=2e-2, rtol=2e-2)


def test_flashinfer_batch_invariant_backend_selection(monkeypatch):
    """The backend is opt-in: `auto` never picks it, and an explicit request
    needs `VLLM_BATCH_INVARIANT=1` and refuses what the kernel does not
    support."""
    moe_config = _make_moe_config(8, 2, 512, 128)
    backend, experts_cls = select_unquantized_moe_backend(moe_config)
    assert backend == UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT
    assert experts_cls is FlashInferBatchInvariantExperts

    auto = _make_moe_config(8, 2, 512, 128, moe_backend="auto")
    assert select_unquantized_moe_backend(auto)[0] != (
        UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT
    )

    biased = _make_moe_config(8, 2, 512, 128)
    biased.has_bias = True
    with pytest.raises(ValueError, match="expert bias"):
        select_unquantized_moe_backend(biased)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT"):
        select_unquantized_moe_backend(moe_config)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    assert not FlashInferBatchInvariantExperts._supports_current_device()


def _deinterleave_bi_fc1(w: torch.Tensor) -> torch.Tensor:
    """Convert FlashInfer BI 8-row `[up_0..7, gate_0..7]` to `[gate; up]`."""
    e, n2, x = w.shape
    v = w.view(e, n2 // 16, 2, 8, x)
    up = v[:, :, 0].reshape(e, n2 // 2, x)
    gate = v[:, :, 1].reshape(e, n2 // 2, x)
    return torch.cat([gate, up], dim=1).contiguous()


def _unswizzle_sf(
    flat: torch.Tensor, rows: int, k_dim: int, block: int
) -> torch.Tensor:
    from flashinfer.batch_invariant.quantization.layout import unswizzle_sf

    return torch.stack(
        [
            unswizzle_sf(flat[e].reshape(-1).cpu(), rows, k_dim, block, "128x4")
            for e in range(flat.shape[0])
        ]
    ).to(flat.device)


def _build_quant_kernel(
    scheme: str,
    moe_config: FusedMoEConfig,
    w13_bf16,
    w2_bf16,
    *,
    dirty_pad: bool = False,
):
    """Quantize `(w13_bf16, w2_bf16)` in checkpoint `[gate; up]` order and build
    the real oracle-selected `FusedMoEKernel` for `scheme`."""
    from flashinfer.fused_moe import (
        BatchInvariantFp4Config,
        BatchInvariantFp8BlockConfig,
        BatchInvariantFp8PerTensorConfig,
        QuantConfig,
        QuantFormat,
    )

    from vllm.model_executor.layers.fused_moe.experts.flashinfer_batch_invariant_moe import (  # noqa: E501
        flashinfer_bi_activation,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        Fp8MoeBackend,
        convert_to_fp8_moe_kernel_format,
        make_fp8_moe_kernel,
        make_fp8_moe_quant_config,
        select_fp8_moe_backend,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        convert_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
        make_mxfp4_moe_quant_config,
        select_mxfp4_moe_backend,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp8 import (
        select_mxfp8_moe_backend,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        NvFp4MoeBackend,
        convert_to_nvfp4_moe_kernel_format,
        make_nvfp4_moe_kernel,
        make_nvfp4_moe_quant_config,
        select_nvfp4_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kFp8Static128BlockSym,
        kFp8StaticTensorSym,
        kMxfp4Dynamic,
        kMxfp8Dynamic,
        kNvfp4Dynamic,
        kNvfp4DynamicToken,
        kNvfp4Static,
    )

    act_cfg = ApplyMoEActivationConfig.from_configs(
        moe_config, FusedMoEQuantConfig.make()
    )
    fi_act = flashinfer_bi_activation(moe_config.activation, act_cfg)
    gated = moe_config.activation.is_gated
    e, n1, h = w13_bf16.shape
    inter = w2_bf16.shape[2]
    is_oai_interleaved = moe_config.activation == MoEActivation.SWIGLUOAI
    if is_oai_interleaved:
        w13_up_gate = torch.cat(
            [w13_bf16[:, 1::2], w13_bf16[:, 0::2]], dim=1
        ).contiguous()
    elif gated:
        w13_up_gate = torch.cat(
            [w13_bf16[:, inter:], w13_bf16[:, :inter]], dim=1
        ).contiguous()
    else:
        w13_up_gate = w13_bf16

    def _maybe_oai_interleave(t: torch.Tensor) -> torch.Tensor:
        if not is_oai_interleaved:
            return t
        half = t.shape[1] // 2
        return torch.stack([t[:, :half], t[:, half:]], dim=2).flatten(1, 2).contiguous()

    def _maybe_dirty_pad(w13_c: torch.Tensor, w2_c: torch.Tensor) -> None:
        valid = moe_config.intermediate_size_per_partition_unpadded
        if not dirty_pad or valid is None or valid >= inter:
            return
        w13_c.view(torch.uint8)[:, 2 * valid :] = 0x22
        w2_cut = valid // 2 if w2_c.shape[2] * 2 == inter else valid
        w2_c.view(torch.uint8)[:, :, w2_cut:] = 0x22

    class _LayerStub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe_config = moe_config
            self.activation = moe_config.activation
            self.weight_block_size = None

    layer = _LayerStub()

    if scheme == "fp8_per_tensor":
        backend, experts_cls = select_fp8_moe_backend(
            moe_config, kFp8StaticTensorSym, kFp8StaticTensorSym
        )
        assert backend == Fp8MoeBackend.FLASHINFER_BATCH_INVARIANT
        assert experts_cls is FlashInferBatchInvariantExperts
        ref_view = BatchInvariantFp8PerTensorConfig.prepare_weights(
            w13_up_gate,
            w2_bf16,
            hidden_states_scale_global=8.0,
            intermediate_scale_global=8.0,
            activation=fi_act,
        )
        w13_ckpt = (
            _maybe_oai_interleave(
                _deinterleave_bi_fc1(ref_view["w1q"].view(torch.uint8)).view(
                    torch.float8_e4m3fn
                )
            )
            if gated
            else ref_view["w1q"].clone()
        )
        w2_ckpt = ref_view["w2q"].clone()
        s1, s2 = ref_view["s_w1"].clone(), ref_view["s_w2"].clone()
        sx, si = ref_view["s_x"].clone(), ref_view["s_inter"].clone()
        w13_k, w2_k, s1_k, s2_k = convert_to_fp8_moe_kernel_format(
            experts_cls, layer, w13_ckpt, w2_ckpt, s1, s2, sx, si
        )
        layer.register_parameter("w13_weight", torch.nn.Parameter(w13_k, False))
        layer.register_parameter("w2_weight", torch.nn.Parameter(w2_k, False))
        layer.register_parameter("w13_weight_scale", torch.nn.Parameter(s1_k, False))
        layer.register_parameter("w2_weight_scale", torch.nn.Parameter(s2_k, False))
        layer.register_parameter("w13_input_scale", torch.nn.Parameter(sx, False))
        layer.register_parameter("w2_input_scale", torch.nn.Parameter(si, False))
        qc = make_fp8_moe_quant_config(
            backend,
            s1_k,
            s2_k,
            sx,
            si,
            swiglu_limit=moe_config.swiglu_limit,
            layer=layer,
        )
        kernel = make_fp8_moe_kernel(qc, moe_config, experts_cls, backend)
        kernel.fused_experts.process_weights_after_loading(layer)
        return kernel, layer

    if scheme in ("deepseek_fp8", "mxfp8"):
        is_mx = scheme == "mxfp8"
        if is_mx:
            backend, experts_cls = select_mxfp8_moe_backend(moe_config)
            layer.weight_block_size = [1, 32]
            q = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
        else:
            backend, experts_cls = select_fp8_moe_backend(
                moe_config, kFp8Static128BlockSym, kFp8Dynamic128Sym
            )
            layer.weight_block_size = [128, 128]
            q = QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            )
        assert backend == Fp8MoeBackend.FLASHINFER_BATCH_INVARIANT
        assert experts_cls is FlashInferBatchInvariantExperts
        ref_view = BatchInvariantFp8BlockConfig.prepare_weights(
            w13_up_gate, w2_bf16, quant=q, activation=fi_act
        )
        w13_ckpt = (
            _maybe_oai_interleave(
                _deinterleave_bi_fc1(ref_view["w1"].view(torch.uint8)).view(
                    torch.float8_e4m3fn
                )
            )
            if gated
            else ref_view["w1"].clone()
        )
        w2_ckpt = ref_view["w2"].clone()
        if is_mx:
            s1 = _unswizzle_sf(ref_view["w1_sf"], n1, h, 32)
            if gated:
                s1 = _maybe_oai_interleave(_deinterleave_bi_fc1(s1))
            s2 = _unswizzle_sf(ref_view["w2_sf"], h, inter, 32)
        else:
            s1 = ref_view["w1_sf"].clone()
            if gated:
                half = s1.shape[1] // 2
                s1 = torch.cat([s1[:, half:], s1[:, :half]], dim=1).contiguous()
                s1 = _maybe_oai_interleave(s1)
            s2 = ref_view["w2_sf"].clone()
        _maybe_dirty_pad(w13_ckpt, w2_ckpt)
        w13_k, w2_k, s1_k, s2_k = convert_to_fp8_moe_kernel_format(
            experts_cls, layer, w13_ckpt, w2_ckpt, s1, s2, None, None
        )
        layer.register_parameter("w13_weight", torch.nn.Parameter(w13_k, False))
        layer.register_parameter("w2_weight", torch.nn.Parameter(w2_k, False))
        scale_attr = "w13_weight_scale" if is_mx else "w13_weight_scale_inv"
        scale2_attr = "w2_weight_scale" if is_mx else "w2_weight_scale_inv"
        layer.register_parameter(scale_attr, torch.nn.Parameter(s1_k, False))
        layer.register_parameter(scale2_attr, torch.nn.Parameter(s2_k, False))
        qc = make_fp8_moe_quant_config(
            backend,
            s1_k,
            s2_k,
            None,
            None,
            block_shape=layer.weight_block_size,
            swiglu_limit=moe_config.swiglu_limit,
            layer=layer,
        )
        kernel = make_fp8_moe_kernel(qc, moe_config, experts_cls, backend)
        kernel.fused_experts.process_weights_after_loading(layer)
        return kernel, layer

    if scheme in ("nvfp4_static", "nvfp4_per_token"):
        per_tok = scheme == "nvfp4_per_token"
        act_key = kNvfp4DynamicToken if per_tok else kNvfp4Dynamic
        backend, experts_cls = select_nvfp4_moe_backend(
            moe_config, kNvfp4Static, act_key
        )
        assert backend == NvFp4MoeBackend.FLASHINFER_BATCH_INVARIANT
        assert experts_cls is FlashInferBatchInvariantExperts
        ref_view = BatchInvariantFp4Config.prepare_weights(
            w13_up_gate,
            w2_bf16,
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            activation=fi_act,
        )
        w13_ckpt = (
            _maybe_oai_interleave(_deinterleave_bi_fc1(ref_view["gemm1_weights"]))
            if gated
            else ref_view["gemm1_weights"].clone()
        )
        w2_ckpt = ref_view["gemm2_weights"].clone()
        s1 = _unswizzle_sf(ref_view["gemm1_weights_scale"], n1, h, 16)
        if gated:
            s1 = _maybe_oai_interleave(_deinterleave_bi_fc1(s1))
        s2 = _unswizzle_sf(ref_view["gemm2_weights_scale"], h, inter, 16)
        g1 = ref_view["gemm1_alpha"].clone()
        g2 = ref_view["gemm2_alpha"].clone()
        a13_s = torch.full((1,), 1e-3, dtype=torch.float32, device="cuda")
        a2_s = torch.full((1,), 1e-3, dtype=torch.float32, device="cuda")
        _maybe_dirty_pad(w13_ckpt, w2_ckpt)
        (
            w13_k,
            s1_k,
            g1_k,
            a13_k,
            w2_k,
            s2_k,
            g2_k,
            a2_k,
        ) = convert_to_nvfp4_moe_kernel_format(
            backend,
            layer,
            w13_ckpt,
            s1.view(torch.float8_e4m3fn),
            g1,
            a13_s,
            w2_ckpt,
            s2.view(torch.float8_e4m3fn),
            g2,
            a2_s,
            is_act_and_mul=gated,
        )
        layer.register_parameter("w13_weight", torch.nn.Parameter(w13_k, False))
        layer.register_parameter("w13_weight_scale", torch.nn.Parameter(s1_k, False))
        layer.register_parameter("w13_weight_scale_2", torch.nn.Parameter(g1_k, False))
        layer.register_parameter("w2_weight", torch.nn.Parameter(w2_k, False))
        layer.register_parameter("w2_weight_scale", torch.nn.Parameter(s2_k, False))
        layer.register_parameter("w2_weight_scale_2", torch.nn.Parameter(g2_k, False))
        layer.register_parameter("w13_input_scale", torch.nn.Parameter(a13_k, False))
        layer.register_parameter("w2_input_scale", torch.nn.Parameter(a2_k, False))
        qc = make_nvfp4_moe_quant_config(
            backend,
            s1_k,
            s2_k,
            g1_k,
            g2_k,
            a13_k,
            a2_k,
            swiglu_limit=moe_config.swiglu_limit,
            layer=layer,
        )
        kernel = make_nvfp4_moe_kernel(
            qc, moe_config, experts_cls, backend, per_token_activation=per_tok
        )
        kernel.fused_experts.process_weights_after_loading(layer)
        return kernel, layer

    assert scheme in ("mxfp4_mxfp8", "mxfp4"), scheme
    act_key_map = {
        "mxfp4_mxfp8": kMxfp8Dynamic,
        "mxfp4": kMxfp4Dynamic,
    }
    act_key = act_key_map[scheme]
    backend, experts_cls = select_mxfp4_moe_backend(moe_config, activation_key=act_key)
    ref_view = BatchInvariantFp4Config.prepare_weights(
        w13_up_gate,
        w2_bf16,
        quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4),
        activation=fi_act,
    )
    w13_ckpt = (
        _maybe_oai_interleave(_deinterleave_bi_fc1(ref_view["gemm1_weights"]))
        if gated
        else ref_view["gemm1_weights"].clone()
    )
    w2_ckpt = ref_view["gemm2_weights"].clone()
    s1 = _unswizzle_sf(ref_view["gemm1_weights_scale"], n1, h, 32)
    if gated:
        s1 = _maybe_oai_interleave(_deinterleave_bi_fc1(s1))
    s2 = _unswizzle_sf(ref_view["gemm2_weights_scale"], h, inter, 32)
    _maybe_dirty_pad(w13_ckpt, w2_ckpt)
    w13_k, w2_k, s1_k, s2_k, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        backend, experts_cls, layer, w13_ckpt, w2_ckpt, s1, s2, None, None, act_key
    )
    layer.register_parameter("w13_weight", torch.nn.Parameter(w13_k, False))
    layer.register_parameter("w2_weight", torch.nn.Parameter(w2_k, False))
    layer.register_parameter("w13_weight_scale", torch.nn.Parameter(s1_k, False))
    layer.register_parameter("w2_weight_scale", torch.nn.Parameter(s2_k, False))
    qc = make_mxfp4_moe_quant_config(
        backend,
        s1_k,
        s2_k,
        swiglu_limit=moe_config.swiglu_limit,
        layer=layer,
        moe_config=moe_config,
        activation_key=act_key,
    )
    assert qc is not None
    kernel = make_mxfp4_moe_kernel(qc, moe_config, experts_cls, backend)
    kernel.fused_experts.process_weights_after_loading(layer)
    return kernel, layer


def _run_kernel(kernel, layer, a, topk_weights, topk_ids):
    out = kernel.apply(
        hidden_states=a,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=layer.moe_config.activation,
        global_num_experts=layer.moe_config.num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert isinstance(out, torch.Tensor)
    return out


@pytest.mark.parametrize(
    "scheme,rtol,atol",
    [
        ("fp8_per_tensor", 8e-2, 8e-2),
        ("deepseek_fp8", 8e-2, 8e-2),
        ("mxfp8", 8e-2, 8e-2),
        ("nvfp4_static", 2e-1, 2e-1),
        ("nvfp4_per_token", 2e-1, 2e-1),
        ("mxfp4_mxfp8", 2e-1, 2e-1),
        ("mxfp4", 2.5e-1, 2.5e-1),
    ],
)
@torch.inference_mode()
def test_flashinfer_batch_invariant_quantized_schemes_and_cuda_graph(
    scheme: str, rtol: float, atol: float
):
    """Every quantized scheme matches the fp32 reference, preserves row-wise
    bitwise batch invariance across prefix/permutation splits, runs with zero
    host-device syncs, and reflects in-place weight + scale reloads inside a
    captured CUDA graph."""
    set_random_seed(29)
    m, n, k, e, topk = 130, 256, 512, 8, 2
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SILU
    )
    moe_config = _make_moe_config(e, topk, k, n)
    kernel, layer = _build_quant_kernel(scheme, moe_config, w13, w2)

    ref = _reference(moe_config, a, w13, w2, topk_weights, topk_ids)
    # Warm up once (populates one-time JIT / constant caches, matching vLLM's
    # profile_run before steady-state VLLM_GPU_SYNC_CHECK=error).
    _ = _run_kernel(kernel, layer, a[:2], topk_weights[:2], topk_ids[:2])
    perm = torch.randperm(m, device="cuda")
    perm_a = a[perm]
    perm_tw = topk_weights[perm]
    perm_ti = topk_ids[perm]
    torch.accelerator.synchronize()

    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        full = _run_kernel(kernel, layer, a, topk_weights, topk_ids)
        subs = {
            rows: _run_kernel(
                kernel, layer, a[:rows], topk_weights[:rows], topk_ids[:rows]
            )
            for rows in (1, 7, 64, 65)
        }
        perm_out = _run_kernel(kernel, layer, perm_a, perm_tw, perm_ti)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)

    for rows, sub in subs.items():
        assert torch.equal(sub, full[:rows]), (scheme, rows)
    assert torch.equal(perm_out, full[perm]), scheme

    torch.testing.assert_close(full.float(), ref, rtol=rtol, atol=atol)

    # CUDA graph capture + in-place weight and scale reload (preserving ptrs).
    graph_in = a[:16].clone()
    graph_tw = topk_weights[:16].clone()
    graph_ti = topk_ids[:16].clone()
    eager16 = _run_kernel(kernel, layer, graph_in, graph_tw, graph_ti).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = _run_kernel(kernel, layer, graph_in, graph_tw, graph_ti)
    g.replay()
    assert torch.equal(captured, eager16)

    _, new_w13, new_w2, _, _ = _random_moe_inputs(m, n, k, e, topk, MoEActivation.SILU)
    fresh_kernel, fresh_layer = _build_quant_kernel(
        scheme, moe_config, new_w13 * 1.5, new_w2 * 1.5
    )
    ptrs_before = {name: p.data_ptr() for name, p in layer.named_parameters()}
    with torch.no_grad():
        for name, p in layer.named_parameters():
            p.copy_(dict(fresh_layer.named_parameters())[name])
    kernel.fused_experts.process_weights_after_loading(layer)
    assert {name: p.data_ptr() for name, p in layer.named_parameters()} == ptrs_before

    expected = _run_kernel(fresh_kernel, fresh_layer, graph_in, graph_tw, graph_ti)
    assert torch.equal(
        _run_kernel(kernel, layer, graph_in, graph_tw, graph_ti), expected
    )
    g.replay()
    assert torch.equal(captured, expected)


@pytest.mark.parametrize("linear_beta", [None, 2.5])
@torch.inference_mode()
def test_flashinfer_batch_invariant_situ(linear_beta: float | None):
    """`MoEActivation.SITU` (with and without `linear_beta`, e.g. Kimi-K3)
    matches vLLM's `situ_and_mul` reference on BF16 and MXFP4 x MXFP8."""
    set_random_seed(41)
    m, n, k, e, topk = 65, 256, 512, 8, 2
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SITU
    )
    moe_config = _make_moe_config(e, topk, k, n, activation=MoEActivation.SITU)
    moe_config.activation_situ_beta = 1.8
    moe_config.activation_situ_linear_beta = linear_beta

    ref = _reference(moe_config, a, w13, w2, topk_weights, topk_ids)
    bf16_out = _Kernel(moe_config, w13, w2)(a, topk_weights, topk_ids)
    torch.testing.assert_close(bf16_out.float(), ref, atol=2e-2, rtol=2e-2)

    mxfp4_kernel, mxfp4_layer = _build_quant_kernel("mxfp4_mxfp8", moe_config, w13, w2)
    mxfp4_out = _run_kernel(mxfp4_kernel, mxfp4_layer, a, topk_weights, topk_ids)
    assert torch.equal(
        _run_kernel(mxfp4_kernel, mxfp4_layer, a[:7], topk_weights[:7], topk_ids[:7]),
        mxfp4_out[:7],
    )
    torch.testing.assert_close(mxfp4_out.float(), ref, atol=2e-1, rtol=2e-1)


@torch.inference_mode()
def test_flashinfer_batch_invariant_swigluoai_and_uint8_mxfp8_scales():
    """`SWIGLUOAI` (interleaved `[gate0, up0, ...]` checkpoint rows) and
    `SWIGLUOAI_UNINTERLEAVE` match vLLM's reference across BF16, FP8, NVFP4,
    and MXFP4; `prepare_fp8_weights` also detects MXFP8 from 3D `uint8` scales
    when `weight_block_size` is unset on the layer."""
    set_random_seed(53)
    m, n, k, e, topk = 33, 256, 512, 8, 2
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SWIGLUOAI
    )
    oai_cfg = _make_moe_config(e, topk, k, n, activation=MoEActivation.SWIGLUOAI)
    oai_ref = _reference(oai_cfg, a, w13, w2, topk_weights, topk_ids)
    torch.testing.assert_close(
        _Kernel(oai_cfg, w13, w2)(a, topk_weights, topk_ids).float(),
        oai_ref,
        atol=2e-2,
        rtol=2e-2,
    )
    for scheme, tol in (
        ("mxfp8", 1e-1),
        ("nvfp4_per_token", 2.5e-1),
        ("mxfp4_mxfp8", 2.5e-1),
    ):
        kern, lyr = _build_quant_kernel(scheme, oai_cfg, w13, w2)
        out = _run_kernel(kern, lyr, a, topk_weights, topk_ids)
        assert torch.equal(
            _run_kernel(kern, lyr, a[:5], topk_weights[:5], topk_ids[:5]), out[:5]
        )
        torch.testing.assert_close(out.float(), oai_ref, atol=tol, rtol=tol)

    # SWIGLUOAI_UNINTERLEAVE on packed [gate; up] rows with custom alpha/beta/limit.
    w13_packed = torch.cat([w13[:, 0::2], w13[:, 1::2]], dim=1).contiguous()
    uninter_cfg = _make_moe_config(
        e, topk, k, n, activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE, swiglu_limit=6.0
    )
    uninter_cfg.swiglu_alpha = 1.702
    uninter_cfg.swiglu_beta = 1.0
    uninter_ref = _reference(uninter_cfg, a, w13_packed, w2, topk_weights, topk_ids)
    torch.testing.assert_close(
        _Kernel(uninter_cfg, w13_packed, w2)(a, topk_weights, topk_ids).float(),
        uninter_ref,
        atol=2e-2,
        rtol=2e-2,
    )

    # Defensive MXFP8 detection when `layer.weight_block_size` is unset:
    class _BareLayer(torch.nn.Module):
        def __init__(self, cfg: FusedMoEConfig):
            super().__init__()
            self.moe_config = cfg

    bare = _BareLayer(_make_moe_config(e, topk, k, n))
    w13_fp8 = torch.zeros((e, 2 * n, k), dtype=torch.float8_e4m3fn, device="cuda")
    w2_fp8 = torch.zeros((e, k, n), dtype=torch.float8_e4m3fn, device="cuda")
    s1_u8 = torch.full((e, 2 * n, k // 32), 127, dtype=torch.uint8, device="cuda")
    s2_u8 = torch.full((e, k, n // 32), 127, dtype=torch.uint8, device="cuda")
    _, _, w1_sf, w2_sf = FlashInferBatchInvariantExperts.prepare_fp8_weights(
        bare, w13_fp8, w2_fp8, s1_u8, s2_u8, None, None
    )
    assert w1_sf.dtype == torch.uint8 and w2_sf.dtype == torch.uint8

    # SWIGLUOAI + TP intermediate padding (`valid < padded`): de-interleave must
    # run BEFORE `_zero_gated_padding` so valid rows `[valid : 2*valid]` are kept
    # while trailing `[2*valid : 2*padded]` garbage is zeroed.
    valid = 192
    pad_cfg = _make_moe_config(e, topk, k, n, activation=MoEActivation.SWIGLUOAI)
    pad_cfg.intermediate_size_per_partition_unpadded = valid
    w13_valid = w13[:, : 2 * valid, :].contiguous()
    w2_valid = w2[:, :, :valid].contiguous()
    valid_cfg = _make_moe_config(e, topk, k, valid, activation=MoEActivation.SWIGLUOAI)
    pad_ref = _reference(valid_cfg, a, w13_valid, w2_valid, topk_weights, topk_ids)
    w13_dirty = w13.clone()
    w2_dirty = w2.clone()
    w13_dirty[:, 2 * valid :] = 3.0
    w2_dirty[:, :, valid:] = 3.0
    torch.testing.assert_close(
        _Kernel(pad_cfg, w13_dirty, w2_dirty)(a, topk_weights, topk_ids).float(),
        pad_ref,
        atol=2e-2,
        rtol=2e-2,
    )
    for scheme, tol in (
        ("mxfp8", 1e-1),
        ("nvfp4_per_token", 2.5e-1),
        ("mxfp4_mxfp8", 2.5e-1),
    ):
        # Zero the reference padding first so quantization scales match `w13_valid`,
        # then inject non-zero bytes into the padded checkpoint rows `[2*valid:]`
        # before `convert_*` to prove `_zero_gated_padding` runs after de-interleave.
        w13_clean = w13.clone()
        w2_clean = w2.clone()
        w13_clean[:, 2 * valid :] = 0
        w2_clean[:, :, valid:] = 0
        kern_pad, lyr_pad = _build_quant_kernel(
            scheme, pad_cfg, w13_clean, w2_clean, dirty_pad=True
        )
        torch.testing.assert_close(
            _run_kernel(kern_pad, lyr_pad, a, topk_weights, topk_ids).float(),
            pad_ref,
            atol=tol,
            rtol=tol,
        )

    # SWIGLUOAI + 128x128 block-FP8 scales must be rejected cleanly.
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kFp8Static128BlockSym,
    )

    ok, reason = FlashInferBatchInvariantExperts.is_supported_config(
        FlashInferBatchInvariantExperts,
        oai_cfg,
        kFp8Static128BlockSym,
        kFp8Dynamic128Sym,
        FusedMoEActivationFormat.Standard,
    )
    assert not ok and reason is not None and "SWIGLUOAI" in reason
    bare_oai = _BareLayer(oai_cfg)
    s1_blk = torch.ones(
        (e, (2 * n) // 128, k // 128), dtype=torch.float32, device="cuda"
    )
    s2_blk = torch.ones((e, k // 128, n // 128), dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="SWIGLUOAI requires per-row FP8 scales"):
        FlashInferBatchInvariantExperts.prepare_fp8_weights(
            bare_oai, w13_fp8, w2_fp8, s1_blk, s2_blk, None, None
        )


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4"])
@torch.inference_mode()
def test_flashinfer_batch_invariant_weights_already_processed(kind: str, dist_init):
    """`weights_already_processed()` on `ModelOptNvFp4FusedMoE` and
    `Mxfp4MoEMethod` keeps already-converted weights/scales untouched while
    rebuilding a working `FLASHINFER_BATCH_INVARIANT` kernel."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    from vllm.model_executor.utils import weights_already_processed

    set_random_seed(61)
    m, n, k, e, topk = 17, 256, 512, 8, 2
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SILU
    )
    moe_config = _make_moe_config(e, topk, k, n)
    quant_config = (
        ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
        if kind == "nvfp4"
        else Mxfp4Config()
    )

    def _make_routed() -> RoutedExperts:
        mgr = ExpertMapManager(
            max_num_batched_tokens=moe_config.max_num_tokens,
            top_k=topk,
            global_num_experts=e,
            num_redundant_experts=0,
            num_expert_group=None,
            moe_parallel_config=moe_config.moe_parallel_config,
            placement_strategy="linear",
            enable_eplb=False,
        )
        return RoutedExperts(
            "model.layers.0.mlp.experts",
            torch.bfloat16,
            moe_config,
            quant_config,
            mgr,
        ).cuda()

    # Build reference kernel + post-processed tensors via `_build_quant_kernel`.
    scheme = "nvfp4_static" if kind == "nvfp4" else "mxfp4_mxfp8"
    ref_kernel, ref_stub = _build_quant_kernel(scheme, moe_config, w13, w2)
    expected = _run_kernel(ref_kernel, ref_stub, a, topk_weights, topk_ids)

    routed = _make_routed()
    stub_params = dict(ref_stub.named_parameters())
    with torch.no_grad():
        for name, param in routed.named_parameters():
            if name in stub_params:
                src = stub_params[name]
                if param.shape == src.shape:
                    param.view(torch.uint8).copy_(src.view(torch.uint8))
                else:
                    param.data = src.data.clone()

    snapshots = {
        name: p.view(torch.uint8).clone() for name, p in routed.named_parameters()
    }
    with weights_already_processed():
        routed.quant_method.process_weights_after_loading(routed)

    for name, p in routed.named_parameters():
        assert torch.equal(p.view(torch.uint8), snapshots[name]), name

    actual = _run_kernel(
        routed.quant_method.moe_kernel, routed, a, topk_weights, topk_ids
    )
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_flashinfer_batch_invariant_sm107_mxfp8_align_and_untied_nvfp4(
    monkeypatch, dist_init
):
    """Covers SM107 `mxfp4w8a_k64` admission across all supported schemes,
    32-aligned `MXFP8` (`I=192`, not a multiple of 128), and untied `[E, 2]`
    `w13_scale_2` rescaling in `prepare_nvfp4_moe_layer_for_flashinfer_bi`."""
    from flashinfer.batch_invariant.quantization.layout import unswizzle_sf
    from flashinfer.fused_moe import BatchInvariantFp4Config, QuantConfig, QuantFormat

    from vllm.model_executor.layers.fused_moe.experts.flashinfer_batch_invariant_moe import (  # noqa: E501
        _SUPPORTED_QUANT_SCHEMES,
        prepare_nvfp4_moe_layer_for_flashinfer_bi,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability

    # 1. Every supported quant scheme must pass `is_supported_config` on SM100/103/107.
    cfg = _make_moe_config(8, 2, 512, 256)
    with monkeypatch.context() as mp:
        for major, minor in ((10, 0), (10, 3), (10, 7)):
            mp.setattr(
                current_platform,
                "get_device_capability",
                lambda maj=major, min_=minor: DeviceCapability(major=maj, minor=min_),
            )
            for w_key, a_key in _SUPPORTED_QUANT_SCHEMES:
                ok, reason = FlashInferBatchInvariantExperts.is_supported_config(
                    FlashInferBatchInvariantExperts,
                    cfg,
                    w_key,
                    a_key,
                    FusedMoEActivationFormat.Standard,
                )
                assert ok, f"sm{major}{minor} ({w_key}, {a_key}) failed: {reason}"

    # 2. MXFP8 accepts 32-aligned `intermediate_size=192` (`192 % 128 != 0`).
    set_random_seed(89)
    m, n192, k, e, topk = 19, 192, 512, 8, 2
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n192, k, e, topk, MoEActivation.SILU
    )
    cfg_192 = _make_moe_config(e, topk, k, n192)
    ref_192 = _reference(cfg_192, a, w13, w2, topk_weights, topk_ids)
    kern_192, stub_192 = _build_quant_kernel("mxfp8", cfg_192, w13, w2)
    out_192 = _run_kernel(kern_192, stub_192, a, topk_weights, topk_ids)
    torch.testing.assert_close(out_192.float(), ref_192, atol=1e-1, rtol=1e-1)
    sub_192 = _run_kernel(
        kern_192, stub_192, a[:5].contiguous(), topk_weights[:5], topk_ids[:5]
    )
    assert torch.equal(out_192[:5], sub_192)

    # 3. Untied `[E, 2]` `w13_scale_2` is rescaled cleanly without flattening to `2*E`.
    n = 256
    a2, w13_2, w2_2, tw2, ti2 = _random_moe_inputs(m, n, k, e, topk, MoEActivation.SILU)
    w13_up_gate = torch.cat([w13_2[:, n:], w13_2[:, :n]], dim=1).contiguous()
    rv = BatchInvariantFp4Config.prepare_weights(
        w13_up_gate,
        w2_2,
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
    )

    def deinterleave(t: torch.Tensor) -> torch.Tensor:
        v = t.view(e, n // 8, 2, 8, -1)
        return torch.cat(
            [v[:, :, 1].reshape(e, n, -1), v[:, :, 0].reshape(e, n, -1)], dim=1
        ).contiguous()

    s1_lin = deinterleave(
        torch.stack(
            [
                unswizzle_sf(rv["gemm1_weights_scale"][i], 2 * n, k, 16, "128x4")
                for i in range(e)
            ]
        )
    )
    s2_lin = torch.stack(
        [
            unswizzle_sf(rv["gemm2_weights_scale"][i], k, n, 16, "128x4")
            for i in range(e)
        ]
    )
    # Halve gate block scales and double gate global scale (`2 * 0.5 == 1`).
    s1_untied = s1_lin.clone()
    s1_untied[:, :n] = (
        (s1_untied[:, :n].view(torch.float8_e4m3fn).float() * 0.5)
        .to(torch.float8_e4m3fn)
        .view(s1_untied.dtype)
    )
    g1_base = rv["gemm1_alpha"]
    g1_untied = torch.stack([g1_base * 2.0, g1_base], dim=1).contiguous()
    ref_u = _reference(cfg, a2, w13_2, w2_2, tw2, ti2)
    kern_u, lyr_u = _build_quant_kernel("nvfp4_per_token", cfg, w13_2, w2_2)
    w13_p, s1_p, g1_p, _, w2_p, s2_p, g2_p, _ = (
        prepare_nvfp4_moe_layer_for_flashinfer_bi(
            layer=lyr_u,
            w13=deinterleave(rv["gemm1_weights"]),
            w13_scale=s1_untied.view(torch.float8_e4m3fn),
            w13_scale_2=g1_untied,
            a13_scale=None,
            w2=rv["gemm2_weights"].clone(),
            w2_scale=s2_lin.view(torch.float8_e4m3fn),
            w2_scale_2=rv["gemm2_alpha"].clone(),
            a2_scale=None,
            is_act_and_mul=True,
        )
    )
    assert g1_p.shape == (e,) and g2_p.shape == (e,)
    assert not torch.equal(s1_untied, s1_lin)  # caller's tensor not mutated in-place
    lyr_u.w13_weight.data.view(torch.uint8).copy_(w13_p.view(torch.uint8))
    lyr_u.w13_weight_scale.data.copy_(s1_p)
    lyr_u.w13_weight_scale_2.data.copy_(g1_p)
    lyr_u.w2_weight.data.view(torch.uint8).copy_(w2_p.view(torch.uint8))
    lyr_u.w2_weight_scale.data.copy_(s2_p)
    lyr_u.w2_weight_scale_2.data.copy_(g2_p)
    torch.testing.assert_close(
        _run_kernel(kern_u, lyr_u, a2, tw2, ti2).float(),
        ref_u,
        atol=2.5e-1,
        rtol=2.5e-1,
    )


def test_flashinfer_batch_invariant_transient_offload_weights_released():
    """Transient GPU weight tensors (as `UVAOffloader` creates via
    `functional_call` when `VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1`) must not be
    retained by `_weights` after forward completes."""
    import gc
    import weakref

    from torch.func import functional_call

    set_random_seed(97)
    m, n, k, e, topk = 8, 128, 512, 8, 2
    cfg = _make_moe_config(e, topk, k, n)
    a, w13, w2, tw, ti = _random_moe_inputs(m, n, k, e, topk, MoEActivation.SILU)
    backend = UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT
    w13_k, w2_k = convert_to_unquantized_kernel_format(
        backend, cfg, w13.clone(), w2.clone()
    )
    kernel = make_unquantized_moe_kernel(
        FusedMoEQuantConfig.make(), cfg, backend, FlashInferBatchInvariantExperts
    )

    class _OffloadedLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w13_weight = torch.nn.Parameter(w13_k.cpu(), requires_grad=False)
            self.w2_weight = torch.nn.Parameter(w2_k.cpu(), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = kernel.apply(
                hidden_states=x,
                w1=self.w13_weight,
                w2=self.w2_weight,
                topk_weights=tw,
                topk_ids=ti,
                activation=cfg.activation,
                global_num_experts=cfg.num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            )
            assert isinstance(out, torch.Tensor)
            return out

    mod = _OffloadedLayer()
    device_state = {name: t.to("cuda") for name, t in mod.state_dict().items()}
    w1_ref = weakref.ref(device_state["w13_weight"])
    w2_ref = weakref.ref(device_state["w2_weight"])
    out = functional_call(mod, device_state, args=(a,), tie_weights=False)
    ref = _reference(cfg, a, w13, w2, tw, ti)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    del device_state
    gc.collect()
    assert w1_ref() is None and w2_ref() is None
