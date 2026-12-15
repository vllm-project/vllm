# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's amd_kernels routes on gfx950 with `amd_kernels`: the weights
`shared_ffn` computes on, and the packed `wo` the projection route computes
on."""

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
