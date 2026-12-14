# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GEMM2 by column blocks (blocks of output columns) with the FP8 combine of
each block overlapped (VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS) for ROCm
AITER's DeepSeek-V4.1 a4w4 MoE.

The rearranged w2 column blocks are AITER's shuffle of the column slices; GEMM2
by column blocks computes what AITER's MoE computes; on two DP ranks the
column-block combine gives the bytes of `fp8_combine`, eager and replayed from a
CUDA graph, and the MoE stays within the FP8 combine's error; by default nothing
changes.
"""

import dataclasses
import os
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.distributed.device_communicators.fp8_combine import (
    GROUP_SIZE,
    column_combine_stream,
    fp8_combine,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
    _gemm2_in_column_blocks,
    column_blocks,
    rearrange_column_blocks_,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm AITER MoE only"
)

# DeepSeek-V4.1's MoE with the experts split over two DP ranks without expert
# parallelism (intermediate size per rank), a shape AITER tunes.
NUM_EXPERTS, TOPK, HIDDEN, INTERMEDIATE = 384, 6, 5120, 1152
FP8_MIN_TOKENS = 256
OVERLAP_MIN_TOKENS = 512
PARTS_ENV = "VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS"


def _on_gfx950_with_aiter() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm._aiter_ops import IS_AITER_FOUND
    from vllm.platforms.rocm import on_gfx950

    return IS_AITER_FOUND and on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950_with_aiter(), reason="needs gfx950 and AITER"
)
requires_two_gpus = pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="needs two GPUs"
)


def _skip_without_stage2_override():
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.fused_moe_supports_stage2_override():
        pytest.skip("AITER without _fused_moe_impl(_stage2_override=...)")


@pytest.fixture
def aiter_moe_env(monkeypatch):
    """Enable AITER MoE; rocm_aiter_ops caches the env on the class."""
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _moe_config(num_experts: int = NUM_EXPERTS, parallel_config=None):
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=INTERMEDIATE,
    )
    moe_config.use_mxfp4_w4a4_dsv4 = True
    if parallel_config is not None:
        moe_config.moe_parallel_config = parallel_config
    return moe_config


def _dp2_parallel_config(rank: int = 0) -> FusedMoEParallelConfig:
    """Two DP ranks without expert parallelism, with the AG/RS all2all."""
    return dataclasses.replace(
        FusedMoEParallelConfig.make_no_parallel(),
        tp_size=2,
        tp_rank=rank,
        dp_size=2,
        dp_rank=rank,
        all2all_backend="allgather_reducescatter",
    )


def _raw_weights(num_experts: int, seed: int, device) -> tuple[torch.Tensor, ...]:
    """Random MXFP4 w13, its scale, w2 and its scale, as loaded: any E2M1
    codes, e8m0 scales 2^-6..2^-4 to keep the outputs finite."""
    generator = torch.Generator(device=device).manual_seed(seed)

    def weight(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (num_experts, rows)
        w = torch.randint(
            0, 256, (*shape, cols // 2), generator=generator, device=device
        )
        s = torch.randint(
            121, 124, (*shape, cols // 32), generator=generator, device=device
        )
        return w.to(torch.uint8), s.to(torch.uint8)

    return (*weight(2 * INTERMEDIATE, HIDDEN), *weight(HIDDEN, INTERMEDIATE))


def _shuffle(w13, w13_scale, w2, w2_scale) -> tuple[torch.Tensor, ...]:
    """The weights in the layout `AiterMxfp4Experts` loads for the a4w4
    override (SEPARATED gate/up)."""
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            activation=MoEActivation.SILU, use_mxfp4_w4a4_dsv4=True
        )
    )
    w13, w2, w13_scale, w2_scale, _, _ = AiterMxfp4Experts.prepare_mxfp4_weights(
        layer, w13, w2, w13_scale, w2_scale, None, None, None
    )
    return w13, w13_scale, w2, w2_scale


def _experts(moe_config, w13_scale, w2, w2_scale, num_blocks: int):
    """Loaded `AiterMxfp4Experts` and their w2 (a copy, rearranged for
    `num_blocks` column blocks, if any)."""
    w2 = torch.nn.Parameter(w2.detach().clone(), requires_grad=False)
    w2.is_shuffled = True
    quant_config = mxfp4_w4a16_moe_quant_config(
        w1_scale=w13_scale, w2_scale=w2_scale.clone()
    )
    experts = AiterMxfp4Experts(moe_config, quant_config)
    with patch.dict(os.environ, {PARTS_ENV: str(num_blocks)}):
        experts.process_weights_after_loading(SimpleNamespace(w2_weight=w2))
    assert experts.gemm2_column_blocks == num_blocks
    return experts, w2


def _routed_tokens(num_tokens: int, seed: int, device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(seed)
    hidden_states = torch.randn(
        num_tokens, HIDDEN, generator=generator, device=device
    ).to(torch.bfloat16)
    topk_weights = torch.rand(num_tokens, TOPK, generator=generator, device=device)
    scores = torch.rand(num_tokens, NUM_EXPERTS, generator=generator, device=device)
    topk_ids = scores.argsort(dim=1)[:, :TOPK].to(torch.int32)
    return hidden_states, topk_weights, topk_ids


@pytest.mark.parametrize(
    "num_experts, num_blocks, row_bytes",
    [(1, 2, 8), (3, 2, 5), (7, 4, 16), (384, 4, 3)],
)
def test_rearrange_column_blocks_is_block_transpose(num_experts, num_blocks, row_bytes):
    """In place, [E, blocks, B] bytes become [blocks, E, B]; `column_blocks`
    views block i of every expert, for w2 [E, H, X] and its scale [E * H, X]."""
    rows = 2 * num_blocks
    w2 = torch.randint(0, 256, (num_experts, rows, row_bytes), dtype=torch.uint8)
    scale = w2.clone().view(num_experts * rows, row_bytes)
    expected = w2.view(num_experts, num_blocks, -1).transpose(0, 1).contiguous()
    rearrange_column_blocks_(w2, num_experts, num_blocks)
    rearrange_column_blocks_(scale, num_experts, num_blocks)
    assert torch.equal(w2.view(num_blocks, num_experts, -1), expected)
    assert torch.equal(scale.view(num_blocks, num_experts, -1), expected)

    w2.is_shuffled = True
    for i, (w2_block, scale_block) in enumerate(
        zip(column_blocks(w2, num_blocks), column_blocks(scale, num_blocks))
    ):
        assert w2_block.shape == (num_experts, 2, row_bytes)
        assert w2_block.is_shuffled
        assert scale_block.shape == (num_experts * 2, row_bytes)
        assert torch.equal(w2_block.reshape(num_experts, -1), expected[i])
        assert torch.equal(scale_block.reshape(num_experts, -1), expected[i])


@requires_gfx950
@pytest.mark.parametrize("num_blocks", [2, 4])
@torch.inference_mode()
def test_rearranged_blocks_are_shuffled_column_slices(num_blocks):
    """Block i of the rearranged w2 and scale holds the bytes AITER's shuffle
    gives the columns i * H / blocks:(i + 1) * H / blocks of the raw ones."""
    num_experts = 16
    w13, w13_scale, w2, w2_scale = _raw_weights(num_experts, 0, "cuda")
    _, _, w2_shuffled, scale_shuffled = _shuffle(w13, w13_scale, w2, w2_scale)
    rearrange_column_blocks_(w2_shuffled, num_experts, num_blocks)
    rearrange_column_blocks_(scale_shuffled, num_experts, num_blocks)

    width = HIDDEN // num_blocks
    for i, (w2_block, scale_block) in enumerate(
        zip(
            column_blocks(w2_shuffled, num_blocks),
            column_blocks(scale_shuffled, num_blocks),
        )
    ):
        cols = slice(i * width, (i + 1) * width)
        _, _, w2_ref, scale_ref = _shuffle(
            w13, w13_scale, w2[:, cols].contiguous(), w2_scale[:, cols].contiguous()
        )
        assert torch.equal(w2_block.view(torch.uint8), w2_ref.view(torch.uint8))
        assert torch.equal(scale_block.view(torch.uint8), scale_ref.view(torch.uint8))


@requires_gfx950
@pytest.mark.parametrize("num_blocks", [2, 4])
@pytest.mark.parametrize("num_tokens", [4, 300, 1345])
@torch.inference_mode()
def test_gemm2_by_column_blocks_matches_aiter(aiter_moe_env, num_blocks, num_tokens):
    """With w2 and its scale rearranged, AITER's MoE with GEMM2 by column
    blocks, copied back into one output, computes what the stock MoE computes
    from the original weights."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterQuantType,
        _gemm2_in_column_blocks,
        mxfp4_w4a16_extra_kwargs,
        rocm_aiter_fused_experts,
    )

    _skip_without_stage2_override()
    moe_config = _moe_config()
    w13, w13_scale, w2, w2_scale = _shuffle(*_raw_weights(NUM_EXPERTS, 0, "cuda"))
    hidden_states, topk_weights, topk_ids = _routed_tokens(num_tokens, 1, "cuda")

    def run(stage2_override=None) -> torch.Tensor:
        quant_config = mxfp4_w4a16_moe_quant_config(
            w1_scale=w13_scale, w2_scale=w2_scale
        )
        return rocm_aiter_fused_experts(
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            moe_config=moe_config,
            quant_type=AiterQuantType.BLOCK_1X32,
            quant_config=quant_config,
            output_dtype=torch.bfloat16,
            stage2_override=stage2_override,
            **mxfp4_w4a16_extra_kwargs(quant_config, moe_config),
        )

    ref = run()
    rearrange_column_blocks_(w2, NUM_EXPERTS, num_blocks)
    rearrange_column_blocks_(w2_scale, NUM_EXPERTS, num_blocks)
    output = torch.empty_like(ref)
    out = run(
        partial(
            _gemm2_in_column_blocks,
            num_blocks=num_blocks,
            output=output,
            combine=None,
            stream=None,
        )
    )
    torch.accelerator.synchronize()
    assert out is output
    assert torch.isfinite(ref).all()
    # GEMM2 sums the top-k with atomics: the two differ by summation order.
    diff = (out.float() - ref.float()).norm() / ref.float().norm()
    assert diff < 5e-3, diff


@pytest.mark.parametrize("change", [None, "arity", "w2", "moe_out", "w2_scale"])
def test_gemm2_by_column_blocks_checks_stage2_args(change):
    """GEMM2 by column blocks runs AITER's stage 2 once per block with the
    block's w2, scale, output slice and width; stage 2 arguments laid out
    otherwise (AITER's `_stage2_override` is private) raise a clear error
    before anything runs."""
    num_experts, rows, num_blocks = 8, 4, 2
    width = HIDDEN // num_blocks
    output = torch.zeros(rows, HIDDEN)
    w2 = torch.zeros(num_experts, HIDDEN, 4, dtype=torch.uint8)
    args = [None, None, w2, None, None, None, torch.empty(rows, HIDDEN), TOPK]
    kwargs = {"w2_scale": torch.zeros(num_experts * HIDDEN, 8, dtype=torch.uint8)}
    if change == "arity":
        args.append(None)
    elif change == "w2":
        args[2] = w2.view(num_experts, 4, HIDDEN)
    elif change == "moe_out":
        args[6] = torch.empty(rows + 1, HIDDEN)
    elif change == "w2_scale":
        del kwargs["w2_scale"]
    calls: list = []

    def stage2(
        a2, w1, w2_block, ids, expert_ids, num_valid, out, topk, *, w2_scale, model_dim
    ):
        out.fill_(len(calls))
        calls.append((tuple(w2_block.shape), tuple(w2_scale.shape), model_dim))

    run = partial(
        _gemm2_in_column_blocks,
        stage2,
        tuple(args),
        kwargs,
        num_blocks=num_blocks,
        output=output,
        combine=None,
        stream=None,
    )
    if change is not None:
        with pytest.raises(RuntimeError, match="does not support this AITER"):
            run()
        assert not calls
        return
    assert run() is output
    blocks = ((num_experts, width, 4), (num_experts * width, 8), width)
    assert calls == [blocks] * num_blocks
    for i in range(num_blocks):
        assert (output[:, i * width : (i + 1) * width] == i).all()


def test_off_by_default(monkeypatch):
    """Without VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS, or with it on layers
    it does not support (here: no data parallelism), loading leaves w2 and its
    scale as they are and AITER's MoE runs as before."""
    monkeypatch.delenv(PARTS_ENV, raising=False)
    monkeypatch.setenv("VLLM_MOE_AG_RS_FP8_COMBINE", "1")
    w2 = torch.randint(0, 256, (8, HIDDEN, 4), dtype=torch.uint8)
    w2_scale = torch.randint(0, 256, (8 * HIDDEN, 8), dtype=torch.uint8)
    original = w2.clone(), w2_scale.clone()
    for parts in (None, "2"):
        if parts is not None:
            monkeypatch.setenv(PARTS_ENV, parts)
        experts = AiterMxfp4Experts(
            _moe_config(8),
            mxfp4_w4a16_moe_quant_config(w1_scale=None, w2_scale=w2_scale),
        )
        experts.process_weights_after_loading(SimpleNamespace(w2_weight=w2))
        assert experts.gemm2_column_blocks == 0
        assert experts._stage2_override(torch.empty(4, HIDDEN)) is None
        assert torch.equal(w2, original[0])
        assert torch.equal(w2_scale, original[1])


def test_rearranged_weights_are_marked_and_kept(monkeypatch):
    """Loading marks w2 and its scale with their number of column blocks.
    Loading the marked tensors again (other experts) uses them as they are,
    with another number of blocks (or none) it fails, and they refuse to be
    dequantized."""
    import vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe as aiter_moe
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    monkeypatch.setenv("VLLM_MOE_AG_RS_FP8_COMBINE", "1")
    monkeypatch.setenv(PARTS_ENV, "2")
    monkeypatch.setattr(
        rocm_aiter_ops, "fused_moe_supports_stage2_override", lambda: True
    )
    monkeypatch.setattr(aiter_moe, "column_combine_stream", lambda device: None)
    num_experts = 8
    w2 = torch.randint(0, 256, (num_experts, HIDDEN, 4), dtype=torch.uint8)
    w2_scale = torch.randint(0, 256, (num_experts * HIDDEN, 8), dtype=torch.uint8)
    expected = [
        t.view(num_experts, 2, -1).transpose(0, 1).clone() for t in (w2, w2_scale)
    ]
    moe_config = _moe_config(num_experts, _dp2_parallel_config())
    moe_config.is_fused_shared_expert_requested = False

    def load() -> AiterMxfp4Experts:
        experts = AiterMxfp4Experts(
            moe_config, mxfp4_w4a16_moe_quant_config(w1_scale=None, w2_scale=w2_scale)
        )
        experts.process_weights_after_loading(SimpleNamespace(w2_weight=w2))
        return experts

    for _ in range(2):
        assert load().gemm2_column_blocks == 2
        assert w2.gemm2_column_blocks == w2_scale.gemm2_column_blocks == 2
        assert torch.equal(w2.view(2, num_experts, -1), expected[0])
        assert torch.equal(w2_scale.view(2, num_experts, -1), expected[1])
    for parts in ("4", "0"):
        monkeypatch.setenv(PARTS_ENV, parts)
        with pytest.raises(AssertionError, match="already rearranged into 2"):
            load()

    layer = SimpleNamespace(w2_weight=w2, w2_weight_scale=w2_scale)
    with pytest.raises(RuntimeError, match="rearranged into 2 column blocks"):
        Mxfp4MoEMethod.dequantize_weight(None, layer)


@requires_gfx950
@torch.inference_mode()
def test_reload_rearranges_fresh_weights_once(monkeypatch):
    """A reload writes freshly shuffled weights into the kept parameters, which
    still carry the marker from before: loading rearranges them once again."""
    from vllm.model_executor.utils import replace_parameter

    _skip_without_stage2_override()
    monkeypatch.setenv("VLLM_MOE_AG_RS_FP8_COMBINE", "1")
    monkeypatch.setenv(PARTS_ENV, "2")
    num_experts = 16
    raw = _raw_weights(num_experts, 0, "cuda")
    moe_config = _moe_config(num_experts, _dp2_parallel_config())
    moe_config.is_fused_shared_expert_requested = False
    w13, w13_scale, w2, w2_scale = _shuffle(*raw)
    assert w2.gemm2_column_blocks == w2_scale.gemm2_column_blocks == 0
    layer = torch.nn.Module()
    layer.w2_weight = w2
    layer.w2_weight_scale = torch.nn.Parameter(w2_scale, requires_grad=False)

    def load() -> tuple[torch.Tensor, torch.Tensor]:
        quant_config = mxfp4_w4a16_moe_quant_config(
            w1_scale=w13_scale, w2_scale=layer.w2_weight_scale
        )
        experts = AiterMxfp4Experts(moe_config, quant_config)
        experts.process_weights_after_loading(layer)
        assert layer.w2_weight.gemm2_column_blocks == 2
        return layer.w2_weight.clone(), layer.w2_weight_scale.clone()

    rearranged = load()
    _, _, w2, w2_scale = _shuffle(*raw)
    replace_parameter(layer, "w2_weight", w2)
    replace_parameter(layer, "w2_weight_scale", w2_scale)
    for _ in range(2):
        for actual, expected in zip(load(), rearranged):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("num_blocks, has_combine", [(0, True), (2, False), (2, True)])
def test_modular_kernel_hands_combine_to_column_block_experts(num_blocks, has_combine):
    """Experts computing GEMM2 by column blocks get the prepare/finalize's
    column combine for one call, which replaces the finalize; other experts
    (the default) write `output` and are finalized as before."""
    hidden_states = torch.randn(3, 256)
    gathered = torch.randn(5, 256)
    topk_ids = torch.zeros(3, 2, dtype=torch.int32)
    topk_weights = torch.ones(3, 2)
    calls: list = []
    combine = SimpleNamespace(finish=lambda: calls.append("finish"))

    def column_combine(output, num_tokens, blocks):
        calls.append(("column_combine", num_tokens, blocks))
        return combine if has_combine else None

    experts = SimpleNamespace(
        gemm2_column_blocks=num_blocks,
        column_combine=None,
        output_hidden_dim=lambda k: k,
    )

    def fused_experts(*, a1q, output_alias, **kwargs):
        calls.append(("experts", experts.column_combine, output_alias))
        return a1q

    def finalize(output, fused_out, *args, **kwargs):
        calls.append("finalize")
        return output.copy_(fused_out[: output.shape[0]])

    kernel = SimpleNamespace(
        prepare_finalize=SimpleNamespace(
            column_combine=column_combine, supports_async=lambda: False
        ),
        fused_experts=experts,
        router_weight_application=None,
        _prepare=lambda *args: (gathered, None, None, topk_ids, topk_weights),
        _fused_experts=fused_experts,
        _finalize=finalize,
    )
    w1 = torch.empty(4, 1, 1)
    out = FusedMoEKernelModularImpl.apply(
        kernel, hidden_states, w1, w1, topk_ids, topk_weights
    )

    assert experts.column_combine is None
    if num_blocks:
        assert calls.pop(0) == ("column_combine", 5, 2)
    (_, handed, alias), last = calls
    if num_blocks and has_combine:
        assert handed is combine and alias is None and last == "finish"
    else:
        assert handed is None and alias is out and last == "finalize"
        assert torch.equal(out, gathered[:3])


@pytest.mark.parametrize("supports_async", [False, True])
def test_modular_kernel_clears_column_combine(supports_async):
    """The experts hold the column combine only while they run, also when they
    raise; a prepare/finalize that finalizes asynchronously must not return
    one."""
    topk_ids = torch.zeros(3, 2, dtype=torch.int32)
    topk_weights = torch.ones(3, 2)
    gathered = torch.randn(5, 256)
    combine = SimpleNamespace(finish=lambda: None)
    experts = SimpleNamespace(
        gemm2_column_blocks=2, column_combine=None, output_hidden_dim=lambda k: k
    )
    held: list = []

    def fused_experts(**kwargs):
        held.append(experts.column_combine)
        raise RuntimeError("experts failed")

    kernel = SimpleNamespace(
        prepare_finalize=SimpleNamespace(
            column_combine=lambda *args: combine,
            supports_async=lambda: supports_async,
        ),
        fused_experts=experts,
        router_weight_application=None,
        _prepare=lambda *args: (gathered, None, None, topk_ids, topk_weights),
        _fused_experts=fused_experts,
    )
    w1 = torch.empty(4, 1, 1)
    error, match = (
        (AssertionError, "finalizes asynchronously")
        if supports_async
        else (RuntimeError, "experts failed")
    )
    with pytest.raises(error, match=match):
        FusedMoEKernelModularImpl.apply(
            kernel, torch.randn(3, 256), w1, w1, topk_ids, topk_weights
        )
    assert held == ([] if supports_async else [combine])
    assert experts.column_combine is None


def _communicator(aiter_rs: bool | None):
    """A `CudaCommunicator` of rank 0 of two, whose ROCm AITER custom
    reduce-scatter accepts (True) or declines (False) every input, or which
    has none (None)."""
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    communicator = object.__new__(CudaCommunicator)
    communicator.use_aiter_ag_rs = aiter_rs is not None
    communicator.aiter_ar_comm = (
        None
        if aiter_rs is None
        else SimpleNamespace(
            disabled=False, should_custom_rs=lambda *_, **__: aiter_rs
        )
    )
    communicator.pynccl_comm = SimpleNamespace(rank=0, world_size=2, disabled=False)
    return communicator


@pytest.mark.parametrize("aiter_rs", [None, False, True])
@pytest.mark.parametrize(
    "sizes", [[100, 100], [300, 200], [300, 300], [600, 600], [700, 500]]
)
def test_column_combine_where_moe_combine_takes_fp8(monkeypatch, aiter_rs, sizes):
    """`moe_combine` and the column combine decide alike: no FP8 below the FP8
    combine's threshold or where the ROCm AITER custom reduce-scatter accepts
    the step (here: a FULL CUDA graph of a uniform batch with equal rows per
    rank), and no column combine below the overlap threshold either."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    monkeypatch.setenv("VLLM_MOE_AG_RS_FP8_COMBINE", "1")
    monkeypatch.setenv("VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS", str(FP8_MIN_TOKENS))
    monkeypatch.setenv(
        "VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_MIN_TOKENS", str(OVERLAP_MIN_TOKENS)
    )
    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context",
        lambda: SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            batch_descriptor=SimpleNamespace(uniform=True),
        ),
    )
    communicator = _communicator(aiter_rs)
    rows = sum(sizes)
    aiter_takes_it = bool(aiter_rs) and sizes[0] == sizes[1]
    fp8 = rows >= FP8_MIN_TOKENS and not aiter_takes_it

    decided: list[bool] = []
    communicator._reduce_scatterv = lambda *args, fp8: decided.append(fp8)
    communicator.moe_combine(torch.empty(rows, HIDDEN, dtype=torch.bfloat16), sizes)
    assert decided == [fp8]

    manager = object.__new__(AgRsAll2AllManager)
    group = SimpleNamespace(
        world_size=2, rank_in_group=0, device_communicator=communicator
    )
    manager._get_comm_group = lambda is_sequence_parallel: group
    manager._get_sizes = lambda num_local_tokens, comm_group: sizes
    output = torch.empty(sizes[0], HIDDEN, dtype=torch.bfloat16)
    column_combine = manager.fp8_column_combine(output, rows, 2)
    assert (column_combine is not None) == (fp8 and rows >= OVERLAP_MIN_TOKENS)


def _contributions(sizes: list[int], rank: int, device) -> torch.Tensor:
    """This rank's expert outputs for all tokens, with per-row magnitudes
    spanning four orders of magnitude (the same draws on every rank)."""
    generator = torch.Generator().manual_seed(0)
    rows = sum(sizes)
    out = []
    for _ in sizes:
        magnitudes = torch.logspace(-2, 2, rows)[
            torch.randperm(rows, generator=generator)
        ]
        out.append(torch.randn(rows, HIDDEN, generator=generator) * magnitudes[:, None])
    return out[rank].to(torch.bfloat16).to(device)


@contextmanager
def _dp2(rank: int, dp_port: int):
    """Join two DP ranks without expert parallelism, with the AG/RS all2all
    backend; yields the DP metadata whose `local_sizes` the manager reads."""
    import vllm.distributed.device_communicators.all2all as all2all
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.accelerator.set_device_index(rank)
    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=2,
            data_parallel_rank=rank,
            all2all_backend="allgather_reducescatter",
            _data_parallel_master_port_list=[dp_port],
        )
    )
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=rank,
            backend=current_platform.dist_backend,
        )
        ensure_model_parallel_initialized(1, 1)
        init_workspace_manager(torch.device("cuda", rank))
        metadata = SimpleNamespace(local_sizes=None)
        metadata.get_chunk_sizes_across_dp_rank = lambda: metadata.local_sizes
        all2all.get_forward_context = lambda: SimpleNamespace(dp_metadata=metadata)
        yield metadata


def _combine_blocks(manager, output, blocks, stream) -> None:
    """The manager's column combine into `output` of `blocks` [n, rows, width],
    each block as GEMM2 by column blocks writes it."""
    num_blocks, rows, _ = blocks.shape
    column_combine = manager.fp8_column_combine(output, rows, num_blocks)
    for i in range(num_blocks):
        column_combine.add(i, blocks[i], stream)
    column_combine.finish()


def _column_combine_worker(rank: int, dp_port: int, cases: list[list[int]]):
    os.environ["VLLM_MOE_AG_RS_FP8_COMBINE"] = "1"
    os.environ["VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS"] = str(FP8_MIN_TOKENS)
    os.environ["VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_MIN_TOKENS"] = str(
        OVERLAP_MIN_TOKENS
    )
    from vllm.distributed import get_dp_group, get_ep_group

    with _dp2(rank, dp_port) as metadata:
        device = torch.device("cuda", rank)
        manager = get_ep_group().device_communicator.all2all_manager
        pynccl_comm = get_dp_group().device_communicator.pynccl_comm
        side = column_combine_stream(device)
        for sizes in cases:
            metadata.local_sizes = sizes
            rows = sum(sizes)
            x = _contributions(sizes, rank, device)
            output = x.new_empty((sizes[rank], HIDDEN))
            if rows < OVERLAP_MIN_TOKENS:
                assert manager.fp8_column_combine(output, rows, 2) is None
                continue
            fresh = x.flip(0)
            references = [fp8_combine(pynccl_comm, t, sizes) for t in (x, fresh)]
            for num_blocks in (2, 4):
                # Block i holds columns i * width:(i + 1) * width of every row,
                # contiguously.
                blocks = x.view(rows, num_blocks, -1).transpose(0, 1).contiguous()
                _combine_blocks(manager, output, blocks, side)
                torch.accelerator.synchronize()
                case = (sizes, num_blocks)
                assert torch.equal(output, references[0]), case

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _combine_blocks(manager, output, blocks, side)
                blocks.copy_(fresh.view(rows, num_blocks, -1).transpose(0, 1))
                output.zero_()
                graph.replay()
                torch.accelerator.synchronize()
                assert torch.equal(output, references[1]), case


@requires_two_gpus
def test_column_combine_is_fp8_combine_on_two_ranks():
    """Blocks combined one at a time on a side stream give the bytes of
    `fp8_combine` of the whole expert output, in eager mode and replayed from a
    CUDA graph; below the FP8 combine's or the overlap's token threshold the
    manager declines."""
    from vllm.utils.network_utils import get_open_port

    cases = [[96, 96], [100, 300], [0, 600], [5, 1100], [700, 645]]
    torch.multiprocessing.spawn(
        _column_combine_worker, args=(get_open_port(), cases), nprocs=2
    )


def _check_combined(result, contributions, sizes, rank, fp8: bool):
    """`result` is the sum of the ranks' expert outputs `contributions` for
    this rank's rows within the bf16 rounding of the sum, the FP8 rounding of
    the peer rows if `fp8` (see tests/distributed/test_moe_fp8_combine.py), and
    the summation-order noise of GEMM2 between runs, in norm."""
    start, rows = sum(sizes[:rank]), sizes[rank]
    assert result.shape == (rows, HIDDEN)
    if not rows:
        return
    parts = [c[start : start + rows].float() for c in contributions]
    exact = torch.stack(parts).sum(0)
    bound = exact.abs() * 2**-8
    if fp8:
        fp8_max = get_fp8_min_max()[1]
        for peer, part in enumerate(parts):
            if peer != rank:
                groups = part.view(rows, HIDDEN // GROUP_SIZE, GROUP_SIZE)
                scale = groups.abs().amax(-1, keepdim=True) / fp8_max
                bound += (groups.abs() * 2**-4 + scale * 2**-10).view(rows, HIDDEN)
    error = (result.float() - exact).norm()
    limit = bound.norm() + 5e-3 * exact.norm()
    assert error <= limit, (sizes, rank, error.item(), limit.item())


def _dp2_moe_worker(rank: int, dp_port: int, cases: list[list[int]]):
    """One of two DP ranks: the real naive DP prepare/finalize, AG/RS manager
    and AITER a4w4 experts (a different half of the intermediate size on each
    rank), stock and with GEMM2 by 2 and 4 column blocks."""
    os.environ.update(
        VLLM_ROCM_USE_AITER="1",
        VLLM_ROCM_USE_AITER_MOE="1",
        VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS="0",
        VLLM_MOE_AG_RS_FP8_COMBINE="1",
        VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=str(FP8_MIN_TOKENS),
    )
    import torch.distributed as dist

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import get_dp_group
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )

    rocm_aiter_ops.refresh_env_variables()
    with _dp2(rank, dp_port) as metadata, torch.inference_mode():
        device = torch.device("cuda", rank)
        moe_config = _moe_config(parallel_config=_dp2_parallel_config(rank))
        w13, w13_scale, w2, w2_scale = _shuffle(
            *_raw_weights(NUM_EXPERTS, rank, device)
        )
        kernels = {}
        for num_blocks in (0, 2, 4):
            experts, experts_w2 = _experts(
                moe_config, w13_scale, w2, w2_scale, num_blocks
            )
            prepare_finalize = MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2)
            kernel = FusedMoEKernelModularImpl(prepare_finalize, experts)
            kernels[num_blocks] = kernel, experts_w2
        stock = kernels[0][0]

        def apply(num_blocks, hidden_states, topk_weights, topk_ids) -> torch.Tensor:
            kernel, experts_w2 = kernels[num_blocks]
            return kernel.apply(
                hidden_states,
                w13,
                experts_w2,
                topk_ids,
                topk_weights,
                global_num_experts=NUM_EXPERTS,
            )

        for index, sizes in enumerate(cases):
            metadata.local_sizes = sizes
            tokens = _routed_tokens(sizes[rank], 100 * index + rank, device)
            hidden_states, topk_weights, topk_ids = tokens

            # This rank's expert outputs for all the tokens, from the stock
            # experts, and the other rank's.
            a1q, a1q_scale, _, gathered_ids, gathered_weights = stock._prepare(
                hidden_states, topk_weights, topk_ids, NUM_EXPERTS, None, False
            )
            mine = stock._fused_experts(
                in_dtype=torch.bfloat16,
                a1q=a1q,
                a1q_scale=a1q_scale,
                w1=w13,
                w2=w2,
                topk_weights=gathered_weights,
                topk_ids=gathered_ids,
                activation=MoEActivation.SILU,
                global_num_experts=NUM_EXPERTS,
                local_num_experts=NUM_EXPERTS,
                expert_map=None,
                apply_router_weight_on_input=False,
                expert_tokens_meta=None,
            ).clone()
            contributions = [torch.empty_like(mine) for _ in range(2)]
            dist.all_gather(contributions, mine, group=get_dp_group().device_group)

            fp8 = sum(sizes) >= FP8_MIN_TOKENS
            _check_combined(apply(0, *tokens), contributions, sizes, rank, fp8)
            for num_blocks in (2, 4):
                eager = apply(num_blocks, *tokens)
                torch.accelerator.synchronize()
                _check_combined(eager, contributions, sizes, rank, fp8)

                graph = torch.cuda.CUDAGraph()
                with (
                    graph_capture(device) as context,
                    torch.cuda.graph(graph, stream=context.stream),
                ):
                    replayed = apply(num_blocks, *tokens)
                graph.replay()
                torch.accelerator.synchronize()
                _check_combined(replayed, contributions, sizes, rank, fp8)
                del graph


@requires_gfx950
@requires_two_gpus
def test_dp2_moe_within_fp8_combine_error():
    """On two real DP ranks, the MoE with GEMM2 by column blocks (eager and
    replayed from a CUDA graph) is the sum of the ranks' expert outputs within
    the FP8 combine's error, for a rank without tokens, below the FP8 combine's
    threshold (no FP8), below the overlap's (the stock FP8 combine) and
    overlapped, with equal and unequal rows per rank. The ROCm AITER custom
    reduce-scatter does not run here (no FULL CUDA graph of a uniform batch);
    `test_column_combine_where_moe_combine_takes_fp8` covers that decision."""
    from vllm.utils.network_utils import get_open_port

    _skip_without_stage2_override()
    cases = [[0, 300], [100, 50], [300, 211], [700, 645], [640, 640], [0, 1100]]
    torch.multiprocessing.spawn(
        _dp2_moe_worker, args=(get_open_port(), cases), nprocs=2
    )
