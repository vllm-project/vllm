# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's amd_kernels routes: the host-side decisions, no GPU or `amd_kernels`
needed. Which routes a config turns on (a route is off with its prerequisite)
and which step sizes the boundary routes take; both must agree on every TP
rank. Last, on gfx950 with `amd_kernels`: the weights `shared_ffn` computes
on, and the packed `wo` the projection routes compute on."""

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import (
    KernelConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.kernel import AmdKernelsConfig
from vllm.model_executor import amd_kernels_routes
from vllm.models.ergo.amd import akr_attention, akr_glue, akr_spec
from vllm.models.ergo.amd.ops import moe as ops_moe
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _concat_columns
from vllm.v1.worker.gpu.ubatch_utils import adjacent_rows, merge_ubatch_outputs

ALL_ROUTES = (akr_attention.ROUTES, akr_glue.ROUTES, akr_spec.ROUTES, ops_moe.ROUTES)


@pytest.fixture
def resolve(monkeypatch):
    """Resolve every Ergo route group from a config, as model build does."""
    monkeypatch.setattr(amd_kernels_routes, "available", lambda: True)

    def resolve_(**akr) -> set[str]:
        cfg = VllmConfig(
            kernel_config=KernelConfig(amd_kernels=AmdKernelsConfig(**akr))
        )
        on = set()
        with set_current_vllm_config(cfg):
            for routes in ALL_ROUTES:
                routes.reset()
                on |= {r for r in routes.names if routes.on(r)}
        return on

    yield resolve_
    for routes in ALL_ROUTES:
        routes.reset()


def test_route_switches(resolve):
    every = {r for routes in ALL_ROUTES for r in routes.names}
    assert resolve() == every
    assert resolve(enabled=False) == set()
    # a route is off with its prerequisite
    assert resolve(disabled_routes=["moe_experts"]) == every - {
        "moe_experts",
        "moe_router",
        "shared_overlap",
    }
    assert resolve(disabled_routes=["ergo_verify_sampler"]) == every - {
        "ergo_verify_sampler",
        "ergo_draft_markov_sharded",
    }


def test_failed_route_takes_its_dependents_out(resolve):
    resolve()
    ops_moe.ROUTES.fail("moe_experts", "test")
    akr_spec.ROUTES.fail("ergo_verify_sampler", "test")
    assert not ops_moe.ROUTES.on("moe_router")
    assert not ops_moe.ROUTES.on("shared_overlap")
    assert ops_moe.ROUTES.on("shared_ffn")
    assert not akr_spec.ROUTES.on("ergo_draft_markov_sharded")
    assert akr_spec.ROUTES.on("ergo_draft_markov")


def test_boundary_rows():
    """The boundary routes take steps of every size up to their measured tables
    (with `--monokernel` too: the mono takes its steps before any route)."""
    assert all(akr_glue.step_rows(m) for m in (1, 16, 17, 288, 16384))
    assert not akr_glue.step_rows(16385)
    # without a shared-expert term only where the fused call measured faster
    assert [akr_glue.step_rows(m, shared=False) for m in (3, 4, 112, 113)] == [
        False,
        True,
        True,
        False,
    ]
    assert [akr_glue.step_rows(m, shared=False) for m in (4095, 4096, 16385)] == [
        False,
        True,
        False,
    ]


def test_adjacent_rows_is_a_view_only_for_consecutive_rows():
    """`ergo_aux_staging` writes each micro-batch's rows in place; merging
    them must alias that buffer, and anything else must fall back to a cat."""
    buf = torch.arange(24.0).reshape(6, 4)
    merged = adjacent_rows([buf[:2], buf[2:5]])
    assert merged is not None
    assert merged.data_ptr() == buf.data_ptr()
    assert torch.equal(merged, buf[:5])
    assert adjacent_rows([buf[:2], buf[3:5]]) is None  # gap
    assert adjacent_rows([buf[2:4], buf[:2]]) is None  # out of order
    assert adjacent_rows([buf[:2], torch.zeros(2, 4)]) is None  # other buffer
    split = merge_ubatch_outputs([buf[:2], buf[3:]])
    assert torch.equal(split, torch.cat([buf[:2], buf[3:]]))


def test_concat_columns_is_a_view_only_for_adjacent_columns():
    """DSpark aux hidden states staged as column slices of one buffer are
    concatenated without a copy; other inputs match `torch.cat`."""
    buf = torch.arange(40.0).reshape(4, 10)
    parts = [buf[:3, 0:3], buf[:3, 3:6], buf[:3, 6:9]]
    merged = _concat_columns(parts)
    assert merged.data_ptr() == buf.data_ptr()
    assert torch.equal(merged, torch.cat(parts, dim=-1))
    gap = [buf[:, 0:3], buf[:, 4:7]]
    out = _concat_columns(gap)
    assert out.data_ptr() != buf.data_ptr()
    assert torch.equal(out, torch.cat(gap, dim=-1))
    loose = [torch.ones(2, 3), torch.zeros(2, 3)]
    assert torch.equal(_concat_columns(loose), torch.cat(loose, dim=-1))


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
def test_wo_rows_above_the_skinny_kernel_read_the_packed_weight(default_vllm_config):
    """Without dual weights `wo` is packed in place; rows above the skinny
    kernel run AITER's preshuffled GEMM on that layout, and must equal the
    row-major GEMM."""
    from types import SimpleNamespace

    gen = torch.Generator().manual_seed(0)
    w = (torch.randn(8192, 1024, generator=gen) * 1024**-0.5).bfloat16().cuda()
    wo = SimpleNamespace(
        weight=torch.nn.Parameter(w.clone(), requires_grad=False),
        reduce_results=False,
        tp_size=1,
    )
    layer = SimpleNamespace(wo=wo)
    akr = akr_attention.ErgoAttentionKernels(layer, is_local=False)
    assert not akr.dual
    akr.wo_packed = akr._pack(wo.weight, "attn_wo_skinny")
    assert akr.wo_packed is not None and not torch.equal(wo.weight.data, w)
    # non-vacuity: these rows take the preshuffled GEMM, not the unpack
    assert getattr(akr.wo_packed, "is_shuffled", False)
    for rows in (akr_attention.WO_PACKED_MAX_ROWS + 1, 2048):
        x = torch.randn(rows, 1024, device="cuda", dtype=torch.bfloat16)
        ref = (x.double() @ w.double().t()).float()
        out = akr.wo_proj(layer, x).float()
        assert (out - ref).norm() <= 4e-3 * ref.norm(), rows
