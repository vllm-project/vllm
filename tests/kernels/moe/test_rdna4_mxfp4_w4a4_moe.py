# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`RDNA4Mxfp4W4A4Experts` and its `moe_mxfp4_decode_rdna4` kernel against the OCP
MX emulation experts they replace on RDNA4.

On W4A4 MXFP4 layers the kernel must return the emulation's output bit for bit.
Both GEMMs multiply E2M1 values under power-of-two scales; with weight scales in
[2^-7, 2^-4] and these activations their sums fit in fp32's 24-bit significand,
so the order of summation does not change them, and what remains are the bf16
and MXFP4 roundings the kernel reproduces. The one-hot layers below put single
products at extreme E8M0 scales and in MXFP4 groups whose scales are far apart.
"""

import pytest
import torch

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


def _on_rdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_rdna4

    return on_rdna4()


rdna4_only = pytest.mark.skipif(not _on_rdna4(), reason="Requires gfx1200/gfx1201")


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


def _run_moe(experts_cls, w4a4, x, topk_w, topk_ids, w13, s13, w2, s2, expert_map):
    from vllm.config import VllmConfig, set_current_vllm_config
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

    E_local, inter2, half_h = w13.shape
    E = E_local if expert_map is None else expert_map.numel()
    moe_config = FusedMoEConfig(
        num_experts=E,
        experts_per_token=topk_ids.size(1),
        hidden_dim=2 * half_h,
        intermediate_size=inter2 // 2,
        num_local_experts=E_local,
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
    with set_current_vllm_config(VllmConfig()):
        kernel = make_mxfp4_moe_kernel(
            moe_quant_config=quant_config,
            moe_config=moe_config,
            mxfp4_backend=Mxfp4MoeBackend.EMULATION,
            experts_cls=experts_cls,
            routing_tables=None,
        )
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


def _one_hot_layer(H=256, inter=128, E=2):
    """One token routed to expert 0 with weight 1, x and every weight code zero
    and every E8M0 scale 127 (1.0), for a test to set single entries."""
    u8 = dict(dtype=torch.uint8, device="cuda")
    w13 = torch.zeros((E, 2 * inter, H // 2), **u8)
    s13 = torch.full((E, 2 * inter, H // 32), 127, **u8)
    w2 = torch.zeros((E, H, inter // 2), **u8)
    s2 = torch.full((E, H, inter // 32), 127, **u8)
    x = torch.zeros((1, H), dtype=torch.bfloat16, device="cuda")
    topk_w = torch.ones((1, 1), device="cuda")
    topk_ids = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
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
        # 32 slices per top-k slot.
        (16, 1024, 2048, 2, "topk"),
    ],
)
@pytest.mark.parametrize("M", [1, 2, 7, 16, 17, 33, 64, 65])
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
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    # The kernel runs batches of 1 to 64 tokens.
    assert calls == ([M] if M <= 64 else [])
    assert out.abs().amax() > 0
    _assert_bitwise_equal(out, ref)


@rdna4_only
@pytest.mark.parametrize("M", [1, 64])
@torch.inference_mode()
def test_rdna4_mxfp4_experts_keep_w4a16_on_emulation(M, monkeypatch):
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(M, 64, 2048, 256, 8, "topk", seed=M)
    calls = _spy_kernel(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, False, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, False, *args)

    assert calls == []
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


@rdna4_only
@pytest.mark.parametrize(
    "projection,scale,code",
    [("gate_up", e, 1) for e in (1, 2, 64, 200, 240, 241, 242, 253)]
    + [("down", e, 1) for e in (0, 241, 242, 252, 254)]
    + [("down", e, 2) for e in (252, 253, 254)],
)
@torch.inference_mode()
def test_rdna4_mxfp4_decode_extreme_e8m0_scales(projection, scale, code, monkeypatch):
    """One product under the E8M0 scale 2^(scale - 127), on the gate and up
    weights (codes 1.0, x = 2^(127 - scale), so gate = up = 1) or on the down
    weight (code 1.0 or 2.0, input 0.75). From scale 253 the emulation's bf16
    down weight 2.0 x 2^126 overflows to infinity: those layers keep the
    emulation."""
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = x, _, _, w13, s13, w2, s2, _ = _one_hot_layer()
    inter = w13.size(1) // 2
    w13[0, [0, inter], 0] = ONE
    # E2M1 code 1.0 or 2.0 for the down weight.
    w2[0, 0, 0] = ONE if code == 1 else 4
    if projection == "gate_up":
        x[0, 0] = 2.0 ** (127 - scale)
        s13[0, [0, inter], 0] = scale
        expected = 0.75
    else:
        x[0, 0] = 1.0
        s2[0, 0, 0] = scale
        weight = code * 2.0 ** (scale - 127)
        expected = 0.75 * weight if weight < 2.0**128 else float("inf")
    calls = _spy_kernel(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    # The kernel takes E8M0 weight scales up to 252.
    assert calls == ([1] if scale <= 252 else [])
    assert ref[0, 0].item() == expected
    _assert_bitwise_equal(out, ref)


@rdna4_only
@pytest.mark.parametrize(
    "layout", ["strided_experts", "misaligned_x", "flat_scales", "strided_expert_map"]
)
@torch.inference_mode()
def test_rdna4_mxfp4_experts_other_layouts(layout, monkeypatch):
    """Layouts the emulation reads: experts each contiguous but strided in a
    larger tensor and a contiguous x off 16-byte alignment run the emulation;
    scales flattened per expert and a strided expert_map run the kernel."""
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    routing = "ep" if layout == "strided_expert_map" else "topk"
    args = _inputs(4, 16, 1024, 64, 4, routing, 0)
    x, topk_w, topk_ids, w13, s13, w2, s2, emap = args
    if layout == "strided_experts":
        w13 = torch.stack([w13, w13], 1).flatten(0, 1)[::2]
    elif layout == "misaligned_x":
        x = torch.cat([x.new_zeros(1), x.flatten()])[1:].view(x.shape)
    elif layout == "flat_scales":
        s13, s2 = s13.flatten(1), s2.flatten(1)
    else:
        emap = torch.stack([emap, emap], 1).flatten()[::2]
    args = x, topk_w, topk_ids, w13, s13, w2, s2, emap
    calls = _spy_kernel(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    # The emulation misreads a strided expert_map: compare with the same map
    # made contiguous.
    ref_args = *args[:-1], None if emap is None else emap.contiguous()
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *ref_args)

    native = layout in ("flat_scales", "strided_expert_map")
    assert calls == ([4] if native else [])
    _assert_bitwise_equal(out, ref)


@rdna4_only
def test_rdna4_experts_without_intermediate_columns(default_vllm_config):
    """A rank with no intermediate columns keeps the emulation."""
    u8 = dict(dtype=torch.uint8, device="cuda")
    s13 = torch.zeros((8, 0, 8), **u8)
    s2 = torch.zeros((8, 256, 0), **u8)
    assert _make_experts(s13, s2).decode_max_tokens == 0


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
