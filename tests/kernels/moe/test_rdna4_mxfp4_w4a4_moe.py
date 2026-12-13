# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`RDNA4Mxfp4W4A4Experts`, its `moe_mxfp4_decode_rdna4` decode kernel and its
FlyDSL prefill kernels against the OCP MX emulation experts they replace on
RDNA4.

Both GEMMs multiply E2M1 values under power-of-two scales, and the kernels
round where the emulation rounds; only the order of the fp32 additions
differs. Where the fp32 sums are exact, as with weight scales in [2^-7, 2^-4]
and these activations, the kernels must return the emulation's output bit for
bit. Where partial sums round, the order can change the result: the prefill
kernels are checked against an exact model of their order, and one test shows
an output that differs from the emulation's. The one-hot layers put single
products at extreme E8M0 scales and in MXFP4 groups whose scales are far
apart.
"""

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
    OCP_MXQuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    Mxfp4MoEKernelOracle,
    backend_to_kernel_cls,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E3M2Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_flydsl


def _on_rdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_rdna4

    return on_rdna4()


rdna4_only = pytest.mark.skipif(not _on_rdna4(), reason="Requires gfx1200/gfx1201")
flydsl_only = pytest.mark.skipif(not has_flydsl(), reason="Requires FlyDSL")


@pytest.mark.parametrize("activation_key", [kMxfp4Dynamic, None])
def test_emulation_lists_rdna4_experts_for_w4a4_on_rdna4_only(
    activation_key, default_vllm_config
):
    """The oracle puts the class ahead of the emulation experts for W4A4 MXFP4
    on RDNA4 only; the backend's own class list, which Quark takes as is for
    the OCP MX schemes the oracle does not select for, stays the emulation's."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )

    oracle = Mxfp4MoEKernelOracle(make_dummy_moe_config(), kMxfp4Static, activation_key)
    expected = [OCP_MXQuantizationEmulationTritonExperts]
    if _on_rdna4() and activation_key == kMxfp4Dynamic:
        expected.insert(0, RDNA4Mxfp4W4A4Experts)
    assert oracle.backend_to_kernel_cls(Mxfp4MoeBackend.EMULATION) == expected
    assert backend_to_kernel_cls(Mxfp4MoeBackend.EMULATION) == [
        OCP_MXQuantizationEmulationTritonExperts
    ]
    assert RDNA4Mxfp4W4A4Experts._supports_current_device() == _on_rdna4()


@rdna4_only
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_batch_invariant_mode_selects_the_emulation(
    batch_invariant, monkeypatch, default_vllm_config
):
    """The class switches kernels at 64 tokens, so its output depends on the
    batch size; VLLM_BATCH_INVARIANT=1 must select the emulation experts."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_mxfp4_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Dynamic,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    moe_config = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=128
    )
    _, experts_cls = select_mxfp4_moe_backend(moe_config, activation_key=kMxfp4Dynamic)
    if batch_invariant:
        assert experts_cls is OCP_MXQuantizationEmulationTritonExperts
    else:
        assert experts_cls is RDNA4Mxfp4W4A4Experts


@rdna4_only
def test_explicit_emulation_backend_runs_the_emulation(default_vllm_config):
    """--moe-backend emulation keeps the reference experts, W4A4 included."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_mxfp4_moe_backend,
    )

    moe_config = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=128
    )
    moe_config.moe_backend = "emulation"
    backend, experts_cls = select_mxfp4_moe_backend(
        moe_config, activation_key=kMxfp4Dynamic
    )
    assert backend == Mxfp4MoeBackend.EMULATION
    assert experts_cls is OCP_MXQuantizationEmulationTritonExperts


@rdna4_only
@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize("activation_key", [kMxfp4Dynamic, kMxfp6E3M2Dynamic])
def test_quark_ocp_mx_moe_uses_rdna4_experts_for_w4a4_only(
    activation_key, batch_invariant, monkeypatch, default_vllm_config
):
    """Quark's OCP MX MoE method on RDNA4 builds the class for W4A4 only. Its
    other schemes (W4A6 here) take the emulation backend's class as is, so it
    must be the emulation experts: under VLLM_BATCH_INVARIANT=1 the class
    would fail the experts' validation when the layer is built."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.config import ModelConfig
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.model_executor.layers.quantization.quark.quark_moe import (
        QuarkOCP_MX_MoEMethod,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    default_vllm_config.model_config = ModelConfig()
    method = QuarkOCP_MX_MoEMethod(
        moe=make_dummy_moe_config(
            num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=128
        ),
        weight_quant_key=kMxfp4Static,
        activation_quant_key=activation_key,
    )
    if activation_key == kMxfp4Dynamic and not batch_invariant:
        assert method.experts_cls is RDNA4Mxfp4W4A4Experts
    else:
        assert method.experts_cls is OCP_MXQuantizationEmulationTritonExperts


def _make_experts(s13, s2, top_k=2):
    """RDNA4Mxfp4W4A4Experts of W4A4 MXFP4 weights with these scales."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.config import ocp_mx_moe_quant_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )

    E, inter2, _ = s13.shape
    moe_config = make_dummy_moe_config(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=s2.size(1),
        intermediate_size=inter2 // 2,
    )
    quant_config = ocp_mx_moe_quant_config(
        "mxfp4", w1_scale=s13, w2_scale=s2, weight_dtype="mxfp4"
    )
    return RDNA4Mxfp4W4A4Experts(moe_config, quant_config)


def _unit_scales(E=8, H=256, inter=128):
    u8 = dict(dtype=torch.uint8, device="cuda")
    return (
        torch.full((E, 2 * inter, H // 32), 127, **u8),
        torch.full((E, H, inter // 32), 127, **u8),
    )


@rdna4_only
@pytest.mark.parametrize("arch", ["gfx1201", "gfx942:sramecc+:xnack-"])
def test_rdna4_experts_check_the_worker_gpu(arch, monkeypatch, default_vllm_config):
    """The oracle reads the first GPU's architecture. On a host that also has
    a CDNA GPU, a worker on it must keep the emulation."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName=arch)
    )
    experts = _make_experts(*_unit_scales())
    assert experts.decode_max_tokens == (64 if arch == "gfx1201" else 0)


@rdna4_only
@pytest.mark.parametrize("first,new", [(127, 253), (253, 127)])
def test_rdna4_experts_keep_their_first_kernel_through_reloads(
    first, new, default_vllm_config
):
    """A weight reload rebuilds the experts while captured CUDA graphs replay
    the first build's kernel: the rebuild keeps the first build's choice and
    refuses weights that kernel cannot take (a scale above 252 here)."""
    s13, s2 = _unit_scales()
    s2[0, 0, 0] = first
    layer = torch.nn.Module()
    _make_experts(s13, s2).keep_constants(layer)
    s2[0, 0, 0] = new
    reloaded = _make_experts(s13, s2)
    if new > 252:
        with pytest.raises(ValueError, match="restart vLLM"):
            reloaded.keep_constants(layer)
    else:
        reloaded.keep_constants(layer)
        assert reloaded.decode_max_tokens == 0


def _mxfp4_weights(E, rows, cols, gen):
    w = torch.randint(0, 256, (E, rows, cols // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(120, 124, (E, rows, cols // 32), dtype=torch.uint8, generator=gen)
    return w.cuda(), s.cuda()


def _make_kernel(experts_cls, w4a4, E, s13, s2, top_k, dims=None):
    """The modular kernel of `experts_cls` for these weight scales; `dims`
    (intermediate size, H) for scales flattened per expert."""
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
        ocp_mx_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        make_mxfp4_moe_kernel,
    )

    inter, H = dims or (s13.size(1) // 2, s2.size(1))
    moe_config = FusedMoEConfig(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=H,
        intermediate_size=inter,
        num_local_experts=s13.size(0),
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )
    # A fresh quant config per kernel: the experts null its weight scales.
    quant_config = (
        ocp_mx_moe_quant_config(
            "mxfp4", w1_scale=s13, w2_scale=s2, weight_dtype="mxfp4"
        )
        if w4a4
        else mxfp4_w4a16_moe_quant_config(w1_scale=s13, w2_scale=s2)
    )
    return make_mxfp4_moe_kernel(
        moe_quant_config=quant_config,
        moe_config=moe_config,
        mxfp4_backend=Mxfp4MoeBackend.EMULATION,
        experts_cls=experts_cls,
        routing_tables=None,
    )


def _apply(kernel, x, topk_w, topk_ids, w13, w2, expert_map, E):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return kernel.apply(
        hidden_states=x,
        w1=w13,
        w2=w2,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=E,
        expert_map=expert_map,
        apply_router_weight_on_input=False,
    )


def _run_moe(experts_cls, w4a4, x, topk_w, topk_ids, w13, s13, w2, s2, expert_map):
    from vllm.config import VllmConfig, set_current_vllm_config

    E = s13.size(0) if expert_map is None else expert_map.numel()
    with set_current_vllm_config(VllmConfig()):
        dims = w13.size(1) // 2, 2 * w13.size(2)
        kernel = _make_kernel(experts_cls, w4a4, E, s13, s2, topk_ids.size(1), dims)
        return _apply(kernel, x, topk_w, topk_ids, w13, w2, expert_map, E)


def _inputs(M, E, H, inter, top_k, routing, seed):
    gen = torch.Generator().manual_seed(seed)
    w13, s13 = _mxfp4_weights(E, 2 * inter, H, gen)
    w2, s2 = _mxfp4_weights(E, H, inter, gen)
    # Channels of different magnitudes, as in real activations.
    ch = torch.exp(0.5 * torch.randn(H, generator=gen))
    x = (torch.randn((M, H), generator=gen) * ch).to(torch.bfloat16).cuda()
    E_global = 2 * E if routing == "ep" else E
    logits = torch.randn((M, E_global), generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), top_k)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).cuda()
    topk_ids = topk_ids.cuda()
    expert_map = None
    if routing == "ep":
        expert_map = torch.full((E_global,), -1, dtype=torch.int32, device="cuda")
        expert_map[1::2] = torch.arange(E, dtype=torch.int32, device="cuda")
    if routing == "dup":
        # Every row names its first expert twice.
        topk_ids[:, 1] = topk_ids[:, 0]
    else:
        topk_ids = topk_ids.to(torch.int32)
    return x, topk_w, topk_ids, w13, s13, w2, s2, expert_map


def _one_hot_layer(M=1, H=256, inter=128, E=2):
    """M tokens routed to expert 0 with weight 1, x and every weight code zero
    and every E8M0 scale 127 (1.0), for a test to set single entries."""
    u8 = dict(dtype=torch.uint8, device="cuda")
    w13 = torch.zeros((E, 2 * inter, H // 2), **u8)
    s13 = torch.full((E, 2 * inter, H // 32), 127, **u8)
    w2 = torch.zeros((E, H, inter // 2), **u8)
    s2 = torch.full((E, H, inter // 32), 127, **u8)
    x = torch.zeros((M, H), dtype=torch.bfloat16, device="cuda")
    topk_w = torch.ones((M, 1), device="cuda")
    topk_ids = torch.zeros((M, 1), dtype=torch.int32, device="cuda")
    return x, topk_w, topk_ids, w13, s13, w2, s2, None


# E2M1 code of 1.0, in the low nibble: the weight of an even column.
ONE = 2


def _assert_bitwise_equal(out, ref):
    """The same bf16 bit patterns: equal values and equally signed zeros."""
    torch.testing.assert_close(
        out.view(torch.int16), ref.view(torch.int16), atol=0, rtol=0
    )


def _spy_kernel(monkeypatch):
    calls = []
    kernel_op = torch.ops._rocm_C.moe_mxfp4_decode_rdna4

    def spy(*args):
        calls.append(args[1].size(0))
        return kernel_op(*args)

    monkeypatch.setattr(torch.ops._rocm_C, "moe_mxfp4_decode_rdna4", spy)
    return calls


def _spy_prefill(monkeypatch):
    calls = []
    if not has_flydsl():
        return calls
    from vllm.model_executor.layers.fused_moe.experts import rdna4_mxfp4_w4a4_moe_flydsl

    moe = rdna4_mxfp4_w4a4_moe_flydsl.mxfp4_moe

    def spy(*args):
        calls.append(args[0].size(0))
        return moe(*args)

    monkeypatch.setattr(rdna4_mxfp4_w4a4_moe_flydsl, "mxfp4_moe", spy)
    return calls


@rdna4_only
@pytest.mark.parametrize(
    "E,H,inter,top_k,routing",
    [
        # Qwen4-35B-A3B experts at TP 2, fewer of them.
        (64, 2048, 256, 8, "topk"),
        # Two 64-value slices per lane in both kernels.
        (32, 4096, 512, 8, "topk"),
        # Half the experts on another rank.
        (32, 2048, 256, 8, "ep"),
        # One slice per top-k slot; int64 ids naming an expert twice per row.
        (16, 1024, 64, 4, "dup"),
        # The same, with the prefill kernels above 64 tokens.
        (16, 1024, 128, 4, "dup"),
        # 32 slices per top-k slot.
        (16, 1024, 2048, 2, "topk"),
    ],
)
@pytest.mark.parametrize("M", [1, 2, 7, 16, 17, 33, 64, 65, 72, 80, 2491])
@torch.inference_mode()
def test_rdna4_mxfp4_experts_match_emulation(
    M, E, H, inter, top_k, routing, monkeypatch
):
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(M, E, H, inter, top_k, routing, seed=M)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    # The decode kernel runs batches of 1 to 64 tokens; the prefill kernels,
    # which need FlyDSL, tile H by 256 and inter by 128 and run without EP,
    # larger ones.
    prefill = has_flydsl() and H % 256 == 0 and inter % 128 == 0 and routing != "ep"
    decode = M <= 64
    assert calls == ([M] if decode else [])
    assert prefill_calls == ([M] if prefill and not decode else [])
    assert out.abs().amax() > 0
    _assert_bitwise_equal(out, ref)


@rdna4_only
@pytest.mark.parametrize("M", [1, 64, 65, 300])
@torch.inference_mode()
def test_rdna4_mxfp4_experts_keep_w4a16_on_emulation(M, monkeypatch):
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(M, 64, 2048, 256, 8, "topk", seed=M)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, False, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, False, *args)

    assert calls == prefill_calls == []
    _assert_bitwise_equal(out, ref)


@rdna4_only
@pytest.mark.parametrize("projection", ["gate_up", "down"])
@torch.inference_mode()
def test_rdna4_mxfp4_decode_keeps_each_mxfp4_group_scale(projection, monkeypatch):
    """One 64-value slice of the gate_up input (x) or of the down input (h)
    holds two MXFP4 groups 2^40 apart, and the output is the small group's
    product: bf16(silu(1)) quantized to MXFP4, 0.75."""
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = x, _, _, w13, s13, w2, _, _ = _one_hot_layer()
    inter = w13.size(1) // 2
    if projection == "gate_up":
        # x[0] multiplies zero weights; gate and up of column 0 are x[32].
        x[0, 0], x[0, 32] = 2.0**40, 1.0
        w13[0, [0, inter], 16] = ONE
        w2[0, 0, 0] = ONE
    else:
        # h[0] = silu(2^20) * 2^20 multiplies a zero weight; out[0] is h[32].
        x[0, 0] = 1.0
        w13[0, [0, inter, 32, inter + 32], 0] = ONE
        s13[0, [0, inter], 0] = 127 + 20
        w2[0, 0, 16] = ONE
    calls = _spy_kernel(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    assert calls == [1]
    assert ref[0, 0].item() == 0.75
    _assert_bitwise_equal(out, ref)


EXTREME_SCALES = (
    [("gate_up", e, 1) for e in (1, 2, 64, 200, 240, 241, 242, 248, 250, 253)]
    + [("down", e, 1) for e in (241, 242, 252, 254)]
    + [("down", e, 2) for e in (252, 253, 254)]
    + [("down_h40", e, 1) for e in (0, 210)]
    + [("down_h124", 3, 1)]
)


@rdna4_only
@pytest.mark.parametrize(
    "M,projection,scale,code",
    [(1, "down", 0, 1)] + [(M, *case) for M in (1, 65) for case in EXTREME_SCALES],
)
@torch.inference_mode()
def test_rdna4_mxfp4_experts_extreme_e8m0_scales(
    M, projection, scale, code, monkeypatch
):
    """One product under the E8M0 scale 2^(scale - 127), on the gate and up
    weights (codes 1.0, x = 2^(127 - scale), up to 2^126, so gate = up = 1) or
    on the down weight (code 1.0 or 2.0), whose input is 0.75, 2^40 or 2^124.
    From scale 253 the emulation's bf16 down weight 2.0 x 2^126 overflows to
    infinity: those layers keep the emulation. The one subnormal output,
    0.75 x 2^-127, is checked on one token."""
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = x, _, _, w13, s13, w2, s2, _ = _one_hot_layer(M)
    inter = w13.size(1) // 2
    w13[0, [0, inter], 0] = ONE
    # E2M1 code 1.0 or 2.0 for the down weight.
    w2[0, 0, 0] = ONE if code == 1 else 4
    x[:, 0] = 1.0
    if projection == "gate_up":
        x[:, 0] = 2.0 ** (127 - scale)
        s13[0, [0, inter], 0] = scale
        expected = 0.75
    elif projection == "down":
        s2[0, 0, 0] = scale
        weight = code * 2.0 ** (scale - 127)
        expected = 0.75 * weight if weight < 2.0**128 else float("inf")
    else:
        # gate = up = 2^(h/2), h = silu(2^(h/2)) * 2^(h/2) = 2^h.
        h = int(projection.removeprefix("down_h"))
        s13[0, [0, inter], 0] = 127 + h // 2
        s2[0, 0, 0] = scale
        expected = 2.0 ** (h + scale - 127)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    # The decode kernel takes E8M0 weight scales up to 252, the prefill
    # kernels up to 248.
    assert calls == ([1] if M == 1 and scale <= 252 else [])
    assert prefill_calls == ([M] if M > 64 and has_flydsl() and scale <= 248 else [])
    assert (ref[:, 0] == expected).all()
    _assert_bitwise_equal(out, ref)


@rdna4_only
@pytest.mark.parametrize(
    "layout,M",
    [
        ("strided_experts", 4),
        ("misaligned_x", 4),
        ("flat_scales", 4),
        ("flat_scales", 65),
        ("strided_expert_map", 4),
        ("strided_topk_ids", 65),
    ],
)
@torch.inference_mode()
def test_rdna4_mxfp4_experts_other_layouts(layout, M, monkeypatch):
    """Layouts the emulation reads: experts each contiguous but strided in a
    larger tensor and a contiguous x off 16-byte alignment run the emulation;
    scales flattened per expert, a strided expert_map and strided top-k ids
    run the kernels."""
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    routing = "ep" if layout == "strided_expert_map" else "topk"
    args = _inputs(M, 16, 1024, 128, 4, routing, 0)
    x, topk_w, topk_ids, w13, s13, w2, s2, emap = args
    if layout == "strided_experts":
        w13 = torch.stack([w13, w13], 1).flatten(0, 1)[::2]
    elif layout == "misaligned_x":
        x = torch.cat([x.new_zeros(1), x.flatten()])[1:].view(x.shape)
    elif layout == "flat_scales":
        s13, s2 = s13.flatten(1), s2.flatten(1)
    elif layout == "strided_expert_map":
        emap = torch.stack([emap, emap], 1).flatten()[::2]
    else:
        topk_ids = torch.stack([topk_ids, topk_ids], -1).flatten(1)[:, ::2]
    args = x, topk_w, topk_ids, w13, s13, w2, s2, emap
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    # The emulation misreads a strided expert_map: compare with the same map
    # made contiguous.
    ref_args = *args[:-1], None if emap is None else emap.contiguous()
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *ref_args)

    native = layout in ("flat_scales", "strided_expert_map", "strided_topk_ids")
    assert calls == ([M] if native and M <= 64 else [])
    assert prefill_calls == ([M] if native and M > 64 and has_flydsl() else [])
    _assert_bitwise_equal(out, ref)


@rdna4_only
def test_rdna4_experts_without_intermediate_columns(default_vllm_config):
    """A rank with no intermediate columns keeps the emulation."""
    u8 = dict(dtype=torch.uint8, device="cuda")
    s13 = torch.zeros((8, 0, 8), **u8)
    s2 = torch.zeros((8, 256, 0), **u8)
    experts = _make_experts(s13, s2)
    assert experts.decode_max_tokens == experts.prefill_max_tokens == 0


@rdna4_only
@pytest.mark.parametrize("inter,w13_rows", [(128, 257), (0, 0)], ids=["odd", "I=0"])
def test_moe_mxfp4_decode_rdna4_rejects_malformed_shapes(inter, w13_rows):
    """w13 must hold exactly 2I rows of a positive I."""
    H, E = 256, 2
    u8 = dict(dtype=torch.uint8, device="cuda")
    x = torch.zeros((1, H), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="must have 2I rows"):
        torch.ops._rocm_C.moe_mxfp4_decode_rdna4(
            torch.empty_like(x),
            x,
            torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
            torch.ones((1, 1), device="cuda"),
            None,
            torch.empty(1 << 20, **u8),
            torch.zeros((E, w13_rows, H // 2), **u8),
            torch.zeros((E, 2 * inter, H // 32), **u8),
            torch.zeros((E, H, inter // 2), **u8),
            torch.zeros((E, H, inter // 32), **u8),
        )


@rdna4_only
@pytest.mark.skipif(torch.accelerator.device_count() < 2, reason="Requires two GPUs")
def test_moe_mxfp4_decode_rdna4_rejects_tensors_on_other_devices():
    """The kernel runs on x's device; a tensor on another one is an error."""
    x, topk_w, topk_ids, w13, s13, w2, s2 = (
        t.to("cuda:1") for t in _one_hot_layer()[:7]
    )
    with pytest.raises(RuntimeError, match="on x's device"):
        torch.ops._rocm_C.moe_mxfp4_decode_rdna4(
            torch.empty_like(x, device="cuda:0"),
            x,
            topk_ids,
            topk_w,
            None,
            torch.empty(1 << 20, dtype=torch.uint8, device="cuda:1"),
            w13,
            s13,
            w2,
            s2,
        )


@rdna4_only
@torch.inference_mode()
def test_rdna4_mxfp4_experts_without_flydsl_run_the_emulation(monkeypatch):
    """Without FlyDSL, batches of more than 64 tokens run the emulation."""
    from vllm.model_executor.layers.fused_moe.experts import rdna4_mxfp4_w4a4_moe
    from vllm.v1.worker.workspace import init_workspace_manager

    monkeypatch.setattr(rdna4_mxfp4_w4a4_moe, "has_flydsl", lambda: False)
    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(80, 16, 1024, 128, 4, "topk", seed=0)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(rdna4_mxfp4_w4a4_moe.RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    assert calls == prefill_calls == []
    _assert_bitwise_equal(out, ref)


@rdna4_only
@flydsl_only
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_in_cuda_graph_with_padding_rows(monkeypatch):
    """A 72-token batch padded to an 80-row CUDA graph, replayed with new
    inputs: the real rows equal the emulation's whatever the padding rows hold
    (NaN here), and no replay sees the previous one's top-k arrival counts."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    E, H, inter, top_k, M, real = 64, 2048, 256, 8, 80, 72
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(M, E, H, inter, top_k, "topk", 0)
    prefill_calls = _spy_prefill(monkeypatch)
    with set_current_vllm_config(VllmConfig()):
        kernel = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
        ref_kernel = _make_kernel(
            OCP_MXQuantizationEmulationTritonExperts, True, E, s13, s2, top_k
        )
        _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        for seed in (1, 2, 3):
            new = _inputs(M, E, H, inter, top_k, "topk", seed)
            for buf, val in zip((x, topk_w, topk_ids), new[:3]):
                buf.copy_(val)
            x[real:] = float("nan")
            graph.replay()
            ref = _apply(ref_kernel, x, topk_w, topk_ids, w13, w2, None, E)
            torch.testing.assert_close(out[:real], ref[:real], atol=0, rtol=0)
    assert prefill_calls == [M, M]


@rdna4_only
@flydsl_only
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_adds_in_another_order_than_the_emulation(monkeypatch):
    """Where fp32 partial sums round, the order of the additions shows. Gate
    column 0's 128-element chunks sum to [2^25, 1, 0, -2^25]. The emulation
    adds them in K order: 2^25 + 1 rounds to 2^25, gate is 0 and so is the
    output. gate_up starts expert 1 at chunk 7 % 4 = 3: gate is 1, and expert
    1's tokens get bf16(silu(1)) in MXFP4, 0.75. Expert 0 starts at chunk 0."""
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    M, H, inter = 65, 512, 128
    args = x, _, topk_ids, w13, s13, w2, _, _ = _one_hot_layer(M, H, inter)
    topk_ids[1::2] = 1
    x[:, [0, 128, 384]] = 1.0
    for e in (0, 1):
        # gate: 2^25 at k = 0, 1 at k = 128, -2^25 at k = 384; up: 1 at k = 128.
        w13[e, 0, [0, 64]] = ONE
        w13[e, 0, 192] = ONE | 8
        s13[e, 0, [0, 12]] = 127 + 25
        w13[e, inter, 64] = ONE
        w2[e, 0, 0] = ONE
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    assert prefill_calls == [M]
    assert (ref == 0).all()
    assert (out[0::2] == 0).all() and (out[1::2, 1:] == 0).all()
    assert (out[1::2, 0] == 0.75).all()


@rdna4_only
@flydsl_only
def test_rdna4_mxfp4_prefill_token_limit_covers_every_buffer(default_vllm_config):
    """The prefill kernels address the top-k slot rows (2H bytes each) and
    their MXFP4 SiLU-and-mul codes (I/2 bytes each) with 32-bit offsets: the
    token limit keeps both below 2^31 bytes, here where I/2 > 2H."""
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )

    E, H, inter, top_k = 8, 512, 16384, 4
    u8 = dict(dtype=torch.uint8, device="cuda")
    s13 = torch.full((E, 2 * inter, H // 32), 120, **u8)
    s2 = torch.full((E, H, inter // 32), 120, **u8)
    experts = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
    rows = experts.fused_experts.prefill_max_tokens * top_k
    assert rows * inter // 2 < 2**31 <= (rows + top_k) * inter // 2


@flydsl_only
def test_has_flydsl_needs_the_flydsl_apis(monkeypatch):
    """A FlyDSL installation without `flydsl.expr` counts as none, so the
    experts keep the emulation instead of failing to build."""
    import sys

    from vllm.utils import import_utils

    monkeypatch.setitem(sys.modules, "flydsl.expr", None)
    import_utils._has_module.cache_clear()
    try:
        assert not import_utils.has_flydsl()
    finally:
        import_utils._has_module.cache_clear()


def _span_scales(s, w_span):
    """Weight scales drawn from 120..123 spread over 124 - w_span .. 124, both
    ends in every fourth column."""
    t = ((s.to(torch.int32) - 120) * w_span // 3 + 124 - w_span).to(torch.uint8)
    t[:, ::4, 0], t[:, ::4, -1] = 124 - w_span, 124
    return t


@rdna4_only
@flydsl_only
@pytest.mark.parametrize("first_span,new_span", [(3, 12), (12, 3)])
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_weight_reload_under_cuda_graph(first_span, new_span):
    """A weight reload rebuilds the experts and refills their kept constants
    on the layer, while a captured CUDA graph replays the first build's
    kernels. W scales that only the unfolded kernels take (span 12) cannot
    follow folded ones (span 3): the rebuild fails. The other way, the replay
    equals the emulation on the new weights."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    E, H, inter, top_k, M = 16, 1024, 128, 4, 80
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(M, E, H, inter, top_k, "topk", 0)
    base = s13.clone(), s2.clone()
    for s, b in zip((s13, s2), base):
        s.copy_(_span_scales(b, first_span))
    layer = torch.nn.Module()
    with set_current_vllm_config(VllmConfig()):
        kernel = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
        kernel.fused_experts.keep_constants(layer)
        _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        # The reload writes the new scales in place and rebuilds the experts.
        for s, b in zip((s13, s2), base):
            s.copy_(_span_scales(b, new_span))
        reloaded = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
        if new_span > first_span:
            with pytest.raises(ValueError, match="restart vLLM"):
                reloaded.fused_experts.keep_constants(layer)
            return
        reloaded.fused_experts.keep_constants(layer)
        graph.replay()
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, x, topk_w, topk_ids,
                   w13, s13, w2, s2, None)  # fmt: skip
    _assert_bitwise_equal(out, ref)


@rdna4_only
@flydsl_only
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_stays_off_through_reloads(monkeypatch):
    """A first build that runs the emulation above 64 tokens (a weight scale
    above 248) sizes the workspace for it, which is then locked. A reload with
    weights the prefill kernels take keeps the emulation, which fits."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        lock_workspace,
        unlock_workspace,
    )

    init_workspace_manager(torch.accelerator.current_device_index())
    E, H, inter, top_k, M = 16, 1024, 128, 4, 80
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(M, E, H, inter, top_k, "topk", 0)
    s2[0, 0, 0] = 249
    layer = torch.nn.Module()
    with set_current_vllm_config(VllmConfig()):
        kernel = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
        kernel.fused_experts.keep_constants(layer)
        _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        lock_workspace()
        try:
            s2[0, 0, 0] = 127
            reloaded = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
            reloaded.fused_experts.keep_constants(layer)
            prefill_calls = _spy_prefill(monkeypatch)
            out = _apply(reloaded, x, topk_w, topk_ids, w13, w2, None, E)
        finally:
            unlock_workspace()
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, x, topk_w, topk_ids,
                   w13, s13, w2, s2, None)  # fmt: skip
    assert prefill_calls == []
    _assert_bitwise_equal(out, ref)


@rdna4_only
@flydsl_only
@pytest.mark.parametrize("folds", [True, False])
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_rdna4_mxfp4_kernel_format_reload(folds, default_vllm_config):
    """A kernel-format weight update copies the weights into place and skips
    the quant method that builds the experts. The layer's post-load hook
    rederives their kernels and fold references: down scales that still fold
    (all 128 after 127) give the emulation's output, ones that no longer fold
    (99 in some columns) are refused."""
    from vllm.config import ModelConfig
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.model_executor.layers.quantization.quark.quark_moe import (
        QuarkOCP_MX_MoEMethod,
    )
    from vllm.model_executor.model_loader.reload.inplace import (
        reload_weights_from_iterator,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    default_vllm_config.model_config = ModelConfig()
    E, H, inter, top_k, M = 16, 1024, 128, 4, 80
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(M, E, H, inter, top_k, "topk", 0)
    s2.fill_(127)
    model = torch.nn.Module()
    with torch.device("cuda"):
        model.moe = layer = FusedMoEFactory(
            num_experts=E,
            top_k=top_k,
            hidden_size=H,
            intermediate_size=inter,
            prefix="moe",
        ).routed_experts
        method = QuarkOCP_MX_MoEMethod(
            moe=layer.moe_config,
            weight_quant_key=kMxfp4Static,
            activation_quant_key=kMxfp4Dynamic,
        )
        # The factory's unquantized method is a submodule.
        del layer.quant_method
        layer.quant_method = method
        method.create_weights(
            layer=layer,
            num_experts=E,
            hidden_size=H,
            intermediate_size_per_partition=inter,
            params_dtype=torch.bfloat16,
        )
    layer.w13_weight.data.copy_(w13)
    layer.w13_weight_scale.data.copy_(s13)
    layer.w2_weight.data.copy_(w2)
    layer.w2_weight_scale.data.copy_(s2)
    method.process_weights_after_loading(layer)
    assert isinstance(method.moe_kernel.fused_experts, RDNA4Mxfp4W4A4Experts)

    new_s2 = torch.full_like(s2, 128)
    if not folds:
        new_s2[:, ::4, 0] = 99
    update = [("moe.w2_weight_scale", new_s2)]
    if not folds:
        with pytest.raises(ValueError, match="restart vLLM"):
            reload_weights_from_iterator(
                default_vllm_config, model, iter(update), is_checkpoint_format=False
            )
        return
    reload_weights_from_iterator(
        default_vllm_config, model, iter(update), is_checkpoint_format=False
    )
    out = _apply(method.moe_kernel, x, topk_w, topk_ids, layer.w13_weight,
                 layer.w2_weight, None, E)  # fmt: skip
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, x, topk_w, topk_ids,
                   w13, s13, w2, new_s2, None)  # fmt: skip
    _assert_bitwise_equal(out, ref)


E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _dequant(w, s):
    lut = torch.tensor(E2M1, device=w.device, dtype=torch.float64)
    v = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], -1).flatten(-2)
    v = v.view(*v.shape[:-1], -1, 32) * torch.exp2(s.double() - 127)[..., None]
    return v.flatten(-2)


def _block_order_gemm(a, w, rows_tok, topk_ids, rot=0, chained=None):
    """fp32 output of the FlyDSL grouped GEMM, modelled exactly: each
    32-element block sum is exact (fp64 here) and the blocks are added in K
    order in fp32, expert e's starting at 4-block chunk (e * rot) mod the
    chunk count and wrapping around. chained [rows, N, chunks] (bool): the
    chunks whose four block sums are added as one exact sum."""
    E, N, KB = w.shape[0], w.shape[1], w.shape[2] // 32
    out = torch.empty((rows_tok.numel(), N), dtype=torch.float32, device=a.device)
    for e in range(E):
        r = (topk_ids.reshape(-1) == e).nonzero().view(-1)
        xa = a[rows_tok[r]].view(r.numel(), KB, 32)
        bs = torch.einsum("rkj,nkj->rnk", xa, w[e].view(N, KB, 32))
        acc = torch.zeros((r.numel(), N), dtype=torch.float32, device=a.device)
        for j in range(KB // 4):
            c = (j + e * rot) % (KB // 4)
            seq = acc
            for kb in range(4 * c, 4 * c + 4):
                seq = (seq.double() + bs[:, :, kb]).float()
            if chained is not None:
                one = (acc.double() + bs[:, :, 4 * c : 4 * c + 4].sum(-1)).float()
                seq = torch.where(chained[r][:, :, c], one, seq)
            acc = seq
        out[r] = acc
    return out


def _gate_up_chained(a_scale, w_scale, topk_ids, numel, top_k, bm):
    """[numel, N, K/128] (bool): the 128-element K chunks gate_up adds as one
    chain. A workgroup chains a chunk when its rows' block exponents there
    (largest at least 7) span at most 9 together with its wave's 64 W columns
    (32 gate and the 32 matching up columns)."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    E, N, _ = w_scale.shape
    sorted_ids, expert_ids, _ = moe_align_block_size(topk_ids, bm, E)
    a4 = a_scale.to(torch.int32).view(a_scale.size(0), -1, 4)
    span = torch.where(a4.amax(-1) >= 7, a4.amax(-1) - a4.amin(-1), 99)
    sid = sorted_ids[: expert_ids.numel() * bm].view(-1, bm).long()
    blk_span = span[torch.where(sid < numel, sid // top_k, 0)].amax(1)
    w4 = w_scale.to(torch.int32).view(E, N, -1, 4)
    wspan = w4.amax(-1) - w4.amin(-1)
    grp = (torch.arange(N, device=w_scale.device) % (N // 2)) // 32
    wgrp = torch.stack([wspan[:, grp == g].amax(1) for g in range(N // 64)], 1)
    flat = sid.reshape(-1)
    ok = flat < numel
    pos = torch.empty(numel, dtype=torch.long, device=sid.device)
    pos[flat[ok]] = torch.arange(flat.numel(), device=sid.device)[ok]
    blk = pos // bm
    e = expert_ids.long()[blk]
    return (blk_span[blk][:, None, :] + wgrp[e][:, grp, :]) <= 9


@rdna4_only
@flydsl_only
@pytest.mark.parametrize("w_span", [3, 11, 12])
@pytest.mark.parametrize("spread", [0, 24])
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_matches_block_order_model(spread, w_span):
    """The prefill kernels compute exactly this: activations quantized as
    Quark's qdq_mxfp4, exact 32-element block sums added in K order in fp32
    (gate_up from a rotated start, chaining a chunk where its exponents
    allow), bf16 rounding of gate_up, silu_and_mul, MXFP4 quantization of its
    output, the router weight and bf16 rounding of each slot, and moe_sum's
    slot-order fp32 sum. `spread` scales one 32-channel block of the input by
    2^spread, so the fp32 sums round. The weight scales span w_span
    exponents: 3 chains chunks, 11 folds the W scales without chaining, 12
    is past what w_fold_ref folds."""
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_flydsl as fly,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        quant_dequant_mxfp4,
    )

    E, H, inter, top_k, M = 16, 2048, 256, 4, 300
    gen = torch.Generator().manual_seed(6)
    w13, s13 = _mxfp4_weights(E, 2 * inter, H, gen)
    w2, s2 = _mxfp4_weights(E, H, inter, gen)
    for s in (s13, s2):
        s.copy_(_span_scales(s, w_span))
    r13, r2 = fly.w_fold_ref(s13), fly.w_fold_ref(s2)
    assert (r13 is None) == (r2 is None) == (w_span > fly.WF_SPAN)
    ch = torch.exp(0.5 * torch.randn(H, generator=gen))
    ch[64:96] *= 2.0**spread
    x = (torch.randn((M, H), generator=gen) * ch).to(torch.bfloat16).cuda()
    logits = torch.randn((M, E), generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), top_k)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).cuda()
    topk_ids = topk_ids.to(torch.int32).cuda()

    out = torch.empty_like(x)
    nbytes = fly.workspace_bytes(M, top_k, H, inter)
    ws = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    fly.mxfp4_moe(x, w13, s13, w2, s2, topk_w, topk_ids, out, ws, r13, r2)

    rows = torch.arange(M * top_k, device="cuda")
    chained = None
    if r13 is not None:
        # E8M0 scales of x as Quark's "even" mode picks them: the block
        # maximum rounded to a power of two (up from a mantissa of 0.75) / 4.
        amax = x.view(M, -1, 32).abs().amax(-1).view(torch.int16).int() & 0xFFFF
        e = (((amax + 0x20) & 0x7F80) >> 7).clamp(min=2)
        a_scale = torch.where(e == 0xFF, 254, e - 2)
        chained = _gate_up_chained(a_scale, s13, topk_ids, M * top_k, top_k, fly.BM)
        assert chained.any() == (w_span == 3)
    gate_up = _block_order_gemm(
        quant_dequant_mxfp4(x).double(), _dequant(w13, s13), rows // top_k, topk_ids,
        rot=fly.GATE_UP_ROT, chained=chained,
    ).to(torch.bfloat16)  # fmt: skip
    h = torch.empty((M * top_k, inter), dtype=torch.bfloat16, device="cuda")
    torch.ops._C.silu_and_mul(h, gate_up)
    slots = _block_order_gemm(
        quant_dequant_mxfp4(h).double(), _dequant(w2, s2), rows, topk_ids
    )
    slots = (slots * topk_w.reshape(-1, 1)).to(torch.bfloat16)
    ref = torch.empty_like(x)
    ops.moe_sum(slots.view(M, top_k, H), ref)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
