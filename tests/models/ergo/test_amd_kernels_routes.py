# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's amd_kernels routes on gfx950 with `amd_kernels`: the weights
`shared_ffn` computes on, the packed `wo` the projection route computes on,
and the activations the routed experts run on."""

import json
from types import SimpleNamespace

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import ModelConfig
from vllm.models.ergo.amd import akr_attention
from vllm.models.ergo.amd.ops import moe as ops_moe
from vllm.platforms import current_platform


def _relu2_mlp_ready() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    try:
        import amd_kernels.decoder.bf16_relu2_mlp_h8192  # noqa: F401
    except ImportError:
        return False
    return on_gfx950()


def _shared_expert(targets: dict[str, str] | None):
    """One rank's shared expert (8192 -> 1024 -> 8192) with random BF16
    weights, quantized as `targets` sets and post-processed by its linears."""
    from tests.quantization.utils import quant_config_args
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    quant_config = (
        None
        if targets is None
        else OnlineQuantizationConfig(quant_config_args(targets=targets))
    )
    gen = torch.Generator().manual_seed(0)
    linears = []
    for cls, k, n, name in (
        (ColumnParallelLinear, 8192, 1024, "shared_up_proj"),
        (RowParallelLinear, 1024, 8192, "shared_down_proj"),
    ):
        linear = cls(
            k,
            n,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=f"model.layers.1.feed_forward.{name}",
            disable_tp=True,
        )
        if linear.weight.is_meta:
            linear = linear.to_empty(device="cuda")
        linear = linear.cuda()
        w = torch.randn(n, k, generator=gen) * k**-0.5
        linear.weight.data.copy_(w.to(torch.bfloat16))
        linear.quant_method.process_weights_after_loading(linear)
        linears.append(linear)
    return linears


def _dense_weight(linear) -> torch.Tensor:
    """The weight `linear` computes on, in BF16."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import row_major_weight
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
    )

    if linear.weight.dtype == torch.bfloat16:
        return linear.weight.data
    scale = linear.weight_scale.data.view(torch.uint8)
    return dequant_mxfp8_to_bf16(row_major_weight(linear), scale)


@pytest.mark.skipif(not _relu2_mlp_ready(), reason="needs gfx950 and amd_kernels")
@pytest.mark.parametrize(
    "targets, fmt",
    [
        (None, "bf16"),
        ({"*shared_up_proj": "mxfp8", "*shared_down_proj": "mxfp8"}, "mxfp8"),
        ({"*shared_up_proj": "mxfp8"}, None),
    ],
)
@override_parallel_groups(SingleRankGroup())
def test_shared_ffn_follows_the_linears_quantization(default_vllm_config, targets, fmt):
    """`shared_ffn` packs the shared expert's own weights, BF16 or online
    MXFP8, and computes on exactly those (with BF16 activations); mixed formats
    keep the stock linears."""
    default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
    up, down = _shared_expert(targets)
    assert ops_moe.relu2_mlp_format(up, down) == fmt
    mlp = ops_moe.AkrRelu2Mlp.prepare("shared_ffn", up, down)
    if fmt is None:
        assert mlp is None
        return
    assert mlp is not None and mlp.ws.fp8 == (fmt == "mxfp8")
    w1, w2 = _dense_weight(up).double(), _dense_weight(down).double()
    for rows in (1, 16, 72):
        x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
        act = (x.double() @ w1.t()).bfloat16().float().relu().square().bfloat16()
        ref = (act.double() @ w2.t()).bfloat16().float()
        out = mlp(x).float()
        assert (out - ref).norm() <= 1e-3 * ref.norm(), rows


def _wo_packed_ready() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    try:
        import aiter.tuned_gemm  # noqa: F401
        import amd_kernels.gemm.bf16_skinny_common  # noqa: F401
    except ImportError:
        return False
    return on_gfx950()


@pytest.mark.skipif(not _wo_packed_ready(), reason="needs gfx950, aiter, amd_kernels")
@pytest.mark.parametrize(
    "rows",
    [
        1,
        16,
        akr_attention.WO_PACKED_MAX_ROWS,
        akr_attention.WO_PACKED_MAX_ROWS + 1,
        2048,
    ],
)
@override_parallel_groups(SingleRankGroup())
def test_wo_reads_the_packed_weight(default_vllm_config, rows):
    """Without dual weights `wo` is packed in place: the skinny kernel's rows
    and the rows above it (AITER's preshuffled GEMM on that layout) must equal
    the row-major GEMM."""
    from vllm.model_executor.layers.linear import RowParallelLinear

    gen = torch.Generator().manual_seed(0)
    w = (torch.randn(8192, 1024, generator=gen) * 1024**-0.5).bfloat16().cuda()
    wo = RowParallelLinear(
        1024,
        8192,
        bias=False,
        params_dtype=torch.bfloat16,
        reduce_results=False,
        disable_tp=True,
    ).cuda()
    wo.weight.data.copy_(w)
    layer = torch.nn.Module()
    layer.wo = wo
    akr = akr_attention.ErgoAttentionKernels(layer, is_local=False)
    assert not akr.dual
    akr.wo_packed = akr._pack(wo.weight, "attn_wo_skinny")
    assert akr.wo_packed is not None and not torch.equal(wo.weight.data, w)
    # non-vacuity: rows above the skinny kernel take the preshuffled GEMM
    assert getattr(akr.wo_packed, "is_shuffled", False)
    x = torch.randn(rows, 1024, device="cuda", dtype=torch.bfloat16)
    ref = (x.double() @ w.double().t()).float()
    out = akr.wo_proj(layer, x).float()
    assert (out - ref).norm() <= 4e-3 * ref.norm()


def _relu2_norm_experts_ready() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    try:
        import aiter  # noqa: F401
        import amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8  # noqa: F401
    except ImportError:
        return False
    return on_gfx950()


@pytest.mark.skipif(
    not _relu2_norm_experts_ready(), reason="needs gfx950, aiter, amd_kernels"
)
@pytest.mark.parametrize("activation", ["unset", "null"])
@override_parallel_groups(SingleRankGroup())
def test_routed_experts_follow_the_moe_activation(
    default_vllm_config, monkeypatch, tmp_path, activation
):
    """One rank's 32 MXFP4 routed experts at the checkpoint's shapes, against
    float64 on the same BF16 inputs: an unset `moe.activation` runs the
    declared MXFP8 default, an explicit `null` BF16 activations, whose error
    against float64 is an order of magnitude smaller."""
    from tests.models.common.specialized_decode.reference import dequant_mxfp4
    from tests.models.ergo.amd import mono_reference as M
    from tests.quantization.utils import quant_config_args
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.ergo.amd.model import ErgoShardingPlan
    from vllm.models.ergo.amd.moe import ErgoMoE
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    rocm_aiter_ops.refresh_env_variables()
    device = torch.device("cuda")
    init_workspace_manager(device)
    # the experts of one rank at EP8
    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG | {"num_experts": 32}))
    vc = default_vllm_config
    vc.model_config = ModelConfig(
        str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    if activation == "null":
        vc.model_config.quantization_config = quant_config_args(
            moe={"activation": None}
        )
    vc.quant_config = Mxfp4Config()
    vc.kernel_config.moe_backend = "aiter"
    config = vc.model_config.hf_config
    with set_default_torch_dtype(torch.bfloat16), device:
        moe = ErgoMoE(
            vc, config, prefix="model.layers.1.feed_forward", plan=ErgoShardingPlan(vc)
        )
    for name, p in moe.named_parameters():
        M._fill(name, p.data, 0)
    routed_experts = moe.experts.routed_experts
    w13, w13s, w2, w2s = (
        getattr(routed_experts, n).data.view(torch.uint8).clone()
        for n in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    )
    process_weights_after_loading(moe, vc.model_config, device)
    norm_scale = routed_experts.expert_output_norm_scale.double()
    gen = torch.Generator().manual_seed(0)
    # a decode step and a prefill-sized one
    for rows in (16, 600):
        x = torch.randn(rows, config.hidden_size, generator=gen).bfloat16().cuda()
        with set_forward_context(None, vc):
            out, _ = moe(x)
        ids, weights, clear = M.route(x, moe)
        ref = torch.zeros(out.shape, dtype=torch.float64, device=device)
        for e in range(config.num_experts):
            r, k = (ids == e).nonzero(as_tuple=True)
            v = (x[r].double() @ dequant_mxfp4(w13[e], w13s[e]).T).relu().square()
            y = v @ dequant_mxfp4(w2[e], w2s[e]).T
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + config.rms_norm_eps)
            ref.index_add_(0, r, y * norm_scale[e] * weights[r, k, None])
        # rows whose top-8 is not near a tie route alike in both
        assert 2 * clear.sum() >= rows
        err = M.rel(out[clear], ref[clear])
        assert (1e-2 < err < 1e-1) if activation == "unset" else err < 1e-2, (
            rows,
            err,
        )


def _relu2_row_skip_ready() -> bool:
    if not _relu2_norm_experts_ready():
        return False
    import inspect

    from amd_kernels.moe import prepare_relu2_norm_expert_weights

    return "w2_rows" in inspect.signature(prepare_relu2_norm_expert_weights).parameters


@pytest.mark.skipif(
    not _relu2_row_skip_ready(), reason="needs gfx950, aiter, amd_kernels with w2 rows"
)
@override_parallel_groups(SingleRankGroup())
def test_relu2_row_skip_keeps_the_routed_output(
    default_vllm_config, monkeypatch, tmp_path
):
    """`AmdKernelsConfig.ergo_relu2_row_skip` re-lays w2 at load and skips the
    zero ReLU² rows at decode; one rank's 32 routed experts give the same output
    with and without it at 16, 56 and 600 rows."""
    from tests.models.ergo.amd import mono_reference as M
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.ergo.amd.model import ErgoShardingPlan
    from vllm.models.ergo.amd.moe import ErgoMoE
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    rocm_aiter_ops.refresh_env_variables()
    device = torch.device("cuda")
    init_workspace_manager(device)
    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG | {"num_experts": 32}))
    vc = default_vllm_config
    vc.model_config = ModelConfig(
        str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    vc.quant_config = Mxfp4Config()
    vc.kernel_config.moe_backend = "aiter"
    # the shared expert's activation in its native form (both layers alike)
    vc.compilation_config.custom_ops = ["none"]
    config = vc.model_config.hf_config
    layers = {}
    for i, skip in enumerate((False, True)):
        vc.kernel_config.amd_kernels.ergo_relu2_row_skip = skip
        with set_default_torch_dtype(torch.bfloat16), device:
            moe = ErgoMoE(
                vc,
                config,
                prefix=f"model.layers.{i + 1}.feed_forward",
                plan=ErgoShardingPlan(vc),
            )
        for name, p in moe.named_parameters():
            M._fill(name, p.data, 0)
        process_weights_after_loading(moe, vc.model_config, device)
        layers[skip] = moe
    w2 = {
        k: m.experts.routed_experts.w2_weight.view(torch.uint8)
        for k, m in layers.items()
    }
    assert not torch.equal(w2[False], w2[True])  # the codes moved
    assert layers[True].akr_experts.weights.w2_rows
    gen = torch.Generator().manual_seed(0)
    for rows in (16, 56, 600):
        x = torch.randn(rows, config.hidden_size, generator=gen).bfloat16().cuda()
        with set_forward_context(None, vc):
            out = {k: m(x)[0].float() for k, m in layers.items()}
        assert torch.equal(out[False], out[True]), (
            rows,
            (out[False] - out[True]).abs().max(),
        )


def _skip_config(**over):
    """TP8 + EP8 with `ergo_relu2_row_skip` and the amd_kernels routes on (a
    stand-in: a real `VllmConfig` needs a device platform, and EPLB is checked
    per platform)."""
    kernel = SimpleNamespace(
        monokernel=over.pop("monokernel", False),
        amd_kernels=SimpleNamespace(
            enabled=True,
            disabled_routes=over.pop("disabled_routes", ()),
            ergo_relu2_row_skip=True,
            ergo_fused_ep_prefill=over.pop("fused_ep_prefill", False),
        ),
    )
    cfg = SimpleNamespace(
        kernel_config=kernel,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=over.pop("enable_expert_parallel", True),
            enable_eplb=over.pop("enable_eplb", False),
        ),
        weight_transfer_config=over.pop("weight_transfer_config", None),
    )
    assert not over, over
    return cfg


@pytest.mark.parametrize(
    "over, reason",
    [
        ({}, None),
        # the monokernel reads w2 in AITER's layout
        ({"monokernel": True}, "exclude each other"),
        # the fused-EP prefill route reads w2 in AITER's layout too
        ({"fused_ep_prefill": True}, "ergo_fused_ep_prefill"),
        # the route runs one contiguous block of experts per rank
        ({"enable_expert_parallel": False}, "needs expert parallelism"),
        ({"enable_eplb": True}, "no EPLB"),
        ({"disabled_routes": ("moe_experts",)}, "moe_experts route"),
        # transferred weights arrive in AITER's layout
        ({"weight_transfer_config": object()}, "no weight transfer"),
    ],
)
def test_relu2_row_skip_runs_only_where_the_route_takes_every_call(
    monkeypatch, over, reason
):
    """The re-laid w2 has no other reader: a deployment where the experts route
    could miss a call is refused at startup, with the reason."""
    monkeypatch.setattr(ops_moe, "available", lambda: True)
    got = ops_moe.relu2_row_skip_refusals(_skip_config(**over))
    if reason is None:
        assert got == []
    else:
        assert len(got) == 1 and reason in got[0], got


@pytest.mark.parametrize("skip", [False, True])
def test_prepare_keeps_to_the_installed_entry_signature(monkeypatch, skip):
    """An amd_kernels without `w2_rows` prepares the experts route as before with
    the option off, and declines with it on (no TypeError at either)."""
    akm = pytest.importorskip("amd_kernels.moe")
    calls = []

    def entry_without_w2_rows(w13, w1s, w2, w2s, top_k, *, shuffled=False):
        calls.append(top_k)
        return "stub: declined after the call"

    monkeypatch.setattr(
        akm, "prepare_relu2_norm_expert_weights", entry_without_w2_rows, raising=False
    )
    monkeypatch.setattr(akm, "prepare_expert_routing", None, raising=False)
    monkeypatch.setattr(ops_moe, "contiguous_expert_offset", lambda *a: 0)
    moe = SimpleNamespace(
        experts=SimpleNamespace(
            routed_experts=SimpleNamespace(_expert_map=None, w13_weight=0, w2_weight=0)
        ),
        n_local_physical_experts=32,
        top_k=8,
        relu2_row_skip=skip,
        max_step_rows=4096,
    )
    experts = SimpleNamespace(quant_config=SimpleNamespace(w1_scale=0, w2_scale=0))
    assert ops_moe.AkrExperts.prepare(moe, experts, None) is None
    assert calls == ([] if skip else [8])
