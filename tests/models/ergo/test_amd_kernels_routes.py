# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's amd_kernels routes on gfx950 with `amd_kernels`: the weights
`shared_ffn` computes on, the packed `wo` the projection route computes on,
and the activations the routed experts run on."""

import json

import pytest
import torch

from tests.models.ergo.amd import mono_reference as M
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from tests.utils import multi_gpu_only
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


def _shared_reference(x, w1, w2):
    act = (x.double() @ w1.t()).bfloat16().float().relu().square().bfloat16()
    return (act.double() @ w2.t()).bfloat16().float()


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
        ref = _shared_reference(x, w1, w2)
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


@pytest.fixture
def aiter_moe():
    from vllm._aiter_ops import rocm_aiter_ops

    with pytest.MonkeyPatch.context() as m:
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        rocm_aiter_ops.refresh_env_variables()
        yield
    rocm_aiter_ops.refresh_env_variables()


@pytest.fixture
@override_parallel_groups(SingleRankGroup())
def moe_config(default_vllm_config, aiter_moe, tmp_path, workspace_init):
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config

    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG | {"num_experts": 32}))
    vc = default_vllm_config
    vc.model_config = ModelConfig(
        str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    vc.quant_config = Mxfp4Config()
    vc.kernel_config.moe_backend = "aiter"
    ops_moe.ROUTES.reset()
    yield vc
    ops_moe.ROUTES.reset()


def _load_moe(vc, device, rank):
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.ergo.amd.moe import ErgoMoE
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(torch.bfloat16), device:
        moe = ErgoMoE(
            vc, vc.model_config.hf_config, prefix="model.layers.1.feed_forward"
        )
    for name, p in moe.named_parameters():
        M._fill(name, p.data, rank)
    layer = moe.experts.routed_experts
    experts = tuple(
        getattr(layer, n).data.view(torch.uint8).clone()
        for n in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    )
    process_weights_after_loading(moe, vc.model_config, device)
    return moe, experts


@pytest.mark.skipif(not M.on_gfx950(), reason="gfx950 ROCm only")
def test_mxfp8_requires_available_experts(moe_config):
    from tests.quantization.utils import quant_config_args

    moe_config.model_config.quantization_config = quant_config_args(
        moe={"activation": "mxfp8"}
    )
    moe_config.kernel_config.amd_kernels.enabled = False
    with pytest.raises(ValueError, match="Ergo MXFP8 requires"):
        _load_moe(moe_config, torch.device("cuda"), 0)


@pytest.mark.skipif(
    not _relu2_norm_experts_ready(), reason="needs gfx950, aiter, amd_kernels"
)
@pytest.mark.parametrize("activation", ["unset", "null"])
def test_routed_experts_follow_the_moe_activation(moe_config, activation):
    """One rank's 32 MXFP4 routed experts at the checkpoint's shapes, against
    float64 on the same BF16 inputs: an unset `moe.activation` runs the
    declared MXFP8 default, an explicit `null` BF16 activations, whose error
    against float64 is an order of magnitude smaller."""
    from tests.models.common.specialized_decode.reference import dequant_mxfp4
    from tests.quantization.utils import quant_config_args
    from vllm.forward_context import set_forward_context

    device = torch.device("cuda")
    vc = moe_config
    if activation == "null":
        vc.model_config.quantization_config = quant_config_args(
            moe={"activation": None}
        )
    config = vc.model_config.hf_config
    moe, (w13, w13s, w2, w2s) = _load_moe(vc, device, 0)
    routed_experts = moe.experts.routed_experts
    norm_scale = routed_experts.expert_output_norm_scale.double()
    gen = torch.Generator().manual_seed(0)
    # Small decode, sorted decode, and prefill.
    for rows in (16, 405, 600):
        x = torch.randn(rows, config.hidden_size, generator=gen).bfloat16().cuda()
        uses_amd_kernels = moe.akr_experts is not None and moe.akr_experts.serves(x)
        assert uses_amd_kernels == (activation == "unset")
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


@pytest.mark.parametrize(
    ("rows", "graph_mode", "expected"),
    [
        (1, "FULL", 1),
        (1024, "FULL", 1024),
        (0, "FULL", None),
        (1025, "FULL", None),
        (8, "NONE", None),
        (8, "PIECEWISE", None),
    ],
)
def test_ergo_fused_ep_serves_full_decode_graphs(rows, graph_mode, expected):
    from vllm.config import CUDAGraphMode
    from vllm.models.ergo.amd.fused_ep import fused_ep_rows_hint

    assert fused_ep_rows_hint(rows, CUDAGraphMode[graph_mode]) == expected


@pytest.mark.skipif(not M.on_gfx950(), reason="amd-kernels requires gfx950")
def test_ergo_fused_ep_kernel_support():
    from amd_kernels.moe import (
        prepare_relu2_norm_expert_weights,
        relu2_norm_expert_parallel_blocker,
    )

    from vllm.models.ergo.amd.fused_ep import MAX_ROWS

    with torch.device("meta"):
        weights = prepare_relu2_norm_expert_weights(
            torch.empty(32, 4096, 4096, dtype=torch.uint8),
            torch.empty(32 * 4096, 256, dtype=torch.uint8),
            torch.empty(32, 8192, 2048, dtype=torch.uint8),
            torch.empty(32 * 8192, 128, dtype=torch.uint8),
            top_k=8,
            shuffled=True,
        )
    assert not isinstance(weights, str), weights
    assert (
        relu2_norm_expert_parallel_blocker(
            0,
            8,
            None,
            torch.device("cuda"),
            hidden=8192,
            inter=4096,
            top_k=8,
            experts_per_rank=32,
            max_tokens=MAX_ROWS,
        )
        is None
    )


@torch.inference_mode()
def _check_fused_ep(info, vc, cpu_group, activation):
    from vllm.config import CUDAGraphMode, LoggingConfig
    from vllm.distributed import get_ep_group
    from vllm.forward_context import set_forward_context
    from vllm.logger import configure_logging
    from vllm.v1.worker.workspace import init_workspace_manager

    configure_logging(LoggingConfig())
    init_workspace_manager(info.device)
    moe, experts = _load_moe(vc, info.device, info.rank)
    # Each rank sees a different slice. The reference routes all rows to the
    # owning ranks, then sums their weighted expert outputs in float64.
    rows = 4
    gen = torch.Generator(device=info.device).manual_seed(42)
    inputs = torch.randn(info.world_size * rows, M.CONFIG["hidden_size"], generator=gen)
    inputs = inputs.bfloat16()
    x = inputs.chunk(info.world_size)[info.rank]
    counts = torch.full((info.world_size,), rows, dtype=torch.int32, device="cpu")
    graph = torch.cuda.CUDAGraph()
    with set_forward_context(
        None,
        vc,
        num_tokens=rows,
        num_tokens_across_dp=counts,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
    ):
        moe(x)
        with torch.cuda.graph(graph):
            routed, shared = moe(x)
        routed.zero_()
        shared.zero_()
        graph.replay()

    view = {"x": inputs}
    if activation == "mxfp8":
        view["xq"], view["xqs"] = M.mxfp8(inputs.float())
    ref = M.routed_reference(view, moe, experts, get_ep_group(), moe.eps)
    expected = ref.chunk(info.world_size)[info.rank]
    shared_ref = _shared_reference(
        x, moe.shared_up_proj.weight.double(), moe.shared_down_proj.weight.double()
    )
    routed_error = M.rel(routed, expected)
    shared_error = M.rel(shared, shared_ref)
    # A BF16 fallback under the MXFP8 opt-in would miss the rounded reference.
    assert routed_error < 1e-2, routed_error
    assert shared_error < 1e-3, shared_error


@pytest.mark.skipif(not M.on_gfx950(), reason="gfx950 ROCm only")
@multi_gpu_only(num_gpus=8)
@pytest.mark.parametrize("activation", [None, "mxfp8"])
def test_fused_ep_forward_matches_torch(
    tmp_path, aiter_moe, caplog_mp_spawn, activation
):
    """Replay DP8/EP8 decode and check both MoE outputs against float64."""
    from tests.kernels.moe.modular_kernel_tools.parallel_utils import (
        parallel_launch_with_config,
    )
    from vllm.engine.arg_utils import EngineArgs

    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG))
    vc = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        moe_backend="aiter",
        data_parallel_size=8,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        quantization_config={"moe": {"activation": activation}} if activation else None,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    ).create_engine_config()
    with caplog_mp_spawn("INFO") as logs:
        parallel_launch_with_config(8, _check_fused_ep, vc, None, activation)
    assert ("Ergo's flat router for fused EP decode" in logs.text) == (
        activation == "mxfp8"
    )
