# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash ReplaySSM verification and prefix materialization."""

import functools
import math
from pathlib import Path
from typing import NamedTuple

import torch

from vllm.config import VllmConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.replayssm_utils import _store_trackers, _tracker_row

RING_LEN = 32
WINDOW = 16
RING_DTYPES = (torch.float32, torch.float32, torch.float32)
MATERIALIZE_LAYERS = 8
_OPS = Path(__file__).parent / "ops"


def ring_views(
    pages: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[torch.Tensor, ...]:
    """The u, k and g rings `[H, R, D]` from the start of each `[S, C]` int8 page."""
    shape = (num_heads, RING_LEN, head_dim)
    views, offset = [], 0
    for dtype in RING_DTYPES:
        nbytes = math.prod(shape) * dtype.itemsize
        views.append(pages[:, offset : offset + nbytes].view(dtype).view(-1, *shape))
        offset += nbytes
    assert offset <= pages.size(1), "the rings must fit in one Mamba page"
    return tuple(views)


class _VerifyMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # A verify row's block table holds its state block and its ring block.
        self.num_speculative_blocks = 1
        self.spec_state_indices_tensor = self.spec_state_indices_tensor[:, :2]


class KDAReplaySSMVerifyBackend(GDNAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[GDNAttentionMetadataBuilder]:
        return _VerifyMetadataBuilder


def check_supported(
    vllm_config: VllmConfig,
    num_heads: int,
    head_dim: int,
    conv_size: int,
    state_dtypes: tuple[torch.dtype, torch.dtype],
    lower_bound: float | None,
    gate_projs: tuple[LinearBase, ...],
) -> None:
    cache_config = vllm_config.cache_config
    query_len = 1 + vllm_config.num_speculative_tokens
    # The step's fp32 exp of the summed gates (each >= lower_bound) of up to
    # `query_len` tokens must not flush to zero.
    min_lower_bound = math.log(torch.finfo(torch.float32).tiny) / query_len
    unsupported = {
        f"{query_len - 1} speculative tokens (needs 5 or 8)": query_len not in (6, 9),
        f"{num_heads} local heads (needs 8 or 16: TP8 or TP4)": num_heads
        not in (8, 16),
        "head_dim other than 128 or conv width other than 4": (head_dim, conv_size)
        != (128, 4),
        f"--replayssm-buffer-len other than {WINDOW}": (
            cache_config.replayssm_buffer_len != WINDOW
        ),
        "--mamba-backend other than triton": vllm_config.mamba_config.backend
        != MambaBackendEnum.TRITON,
        "the DS conv-state layout": is_conv_state_dim_first(),
        "a model dtype or cache dtypes other than bf16 / bf16 conv / fp32 state": (
            vllm_config.model_config.dtype,
            *state_dtypes,
        )
        != (torch.bfloat16, torch.bfloat16, torch.float32),
        "GPUs other than SM90 / SM100 / SM103": current_platform.get_device_capability()
        not in ((9, 0), (10, 0), (10, 3)),
        f"a gate lower bound outside ({min_lower_bound:.2f}, 0)": lower_bound is None
        or not min_lower_bound < lower_bound < 0,
        "quantized f_b / g_b projections": not all(
            isinstance(p.quant_method, UnquantizedLinearMethod) for p in gate_projs
        ),
        "LoRA": vllm_config.lora_config is not None,
    }
    reasons = [reason for reason, bad in unsupported.items() if bad]
    if reasons:
        raise ValueError("GLM-5.3 KDA ReplaySSM does not support " + ", ".join(reasons))
    _module()


@functools.cache
def _module():
    from flashinfer.jit.core import gen_jit_spec

    spec = gen_jit_spec(
        "glm5next_kda_replayssm",
        [_OPS / "kda_replayssm.cu", _OPS / "kda_replayssm_binding.cu"],
        extra_cuda_cflags=["-lineinfo"]
        + [f"-gencode=arch=compute_{a},code=sm_{a}" for a in ("90a", "100a", "103a")],
        use_fast_math=False,
    )
    return spec.build_and_load()


def kda_replayssm_step(
    x: torch.Tensor,
    beta: torch.Tensor,
    f_a: torch.Tensor,
    g_a: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    f_b_weight: torch.Tensor,
    g_b_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    slot: torch.Tensor,
    ring_slot: torch.Tensor,
    num_accepted: torch.Tensor,
    ring_start: torch.Tensor,
    num_committed: torch.Tensor,
    conv_state: torch.Tensor,
    checkpoint: torch.Tensor,
    u_ring: torch.Tensor,
    k_ring: torch.Tensor,
    g_ring: torch.Tensor,
    out: torch.Tensor,
    lower_bound: float,
    scale: float,
    norm_eps: float,
) -> None:
    """Shapes and dtypes are those of `step` in ops/kda_replayssm_binding.cu.
    Out rows past the batch total are zeroed."""
    module = _module()
    M, _, H, D = x.shape
    scratch_bytes = module.scratch_bytes(M, H, D)
    scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=x.device)
    module.step(
        x, beta, f_a, g_a, conv_weight, A_log, dt_bias, f_b_weight, g_b_weight,
        norm_weight, query_start_loc, slot, ring_slot, num_accepted, ring_start,
        num_committed,
        conv_state, checkpoint, u_ring, k_ring, g_ring, out, lower_bound, scale,
        norm_eps, scratch, num_compute_units(x.device.index),
    )  # fmt: skip


class StepCursors(NamedTuple):
    query_start_loc: torch.Tensor
    slot: torch.Tensor
    ring_slot: torch.Tensor
    num_accepted: torch.Tensor
    ring_start: torch.Tensor
    num_committed: torch.Tensor


def step_cursors(layer, metadata: GDNAttentionMetadata) -> StepCursors:
    held = get_forward_context().additional_kwargs.setdefault(
        "kda_replayssm_cursors", {}
    )
    if (cached := held.get(id(metadata))) is not None:
        return cached
    assert metadata.num_spec_decodes and not metadata.num_decodes
    assert metadata.spec_query_start_loc is not None
    assert metadata.spec_state_indices_tensor is not None
    assert metadata.num_accepted_tokens is not None
    slot = metadata.spec_state_indices_tensor[:, 0].contiguous()
    cursors = StepCursors(
        query_start_loc=metadata.spec_query_start_loc,
        slot=slot,
        ring_slot=metadata.spec_state_indices_tensor[:, 1].contiguous(),
        num_accepted=metadata.num_accepted_tokens,
        ring_start=layer._replayssm_ring_start.index_select(0, slot),
        num_committed=layer._replayssm_prev_num_accepted.index_select(0, slot),
    )
    held[id(metadata)] = cursors
    return cursors


@triton.jit
def _plan_folds_before_copy(
    idx_mapping,
    src_cols,
    dst_cols,
    block_tables,
    block_strides,
    tracker_ptrs,
    tracker_strides,
    layer_offsets,
    num_layers,
    src_slots_ptrs,
    dst_slots_ptrs,
    plan_start,
    plan_count,
    MAX_NUM_REQS: tl.constexpr,
    R: tl.constexpr,
    PAD: tl.constexpr,
):
    batch = tl.program_id(0)
    group = tl.program_id(1)
    req = batch if idx_mapping is None else tl.load(idx_mapping + batch)
    src_col = tl.load(src_cols + req, mask=req >= 0, other=-1)
    dst_col = tl.load(dst_cols + req, mask=req >= 0, other=-1)
    table = tl.load(block_tables + group).to(tl.pointer_type(tl.int32))
    row = table + batch * tl.load(block_strides + group)
    src = tl.load(row + src_col, mask=src_col >= 0, other=PAD)
    dst = tl.load(row + dst_col, mask=dst_col >= 0, other=PAD)
    moved = (src != PAD) & (dst != PAD) & (src != dst)
    first = tl.load(layer_offsets + group)
    layers = tl.load(num_layers + group)
    trackers = _tracker_row(tracker_ptrs, tracker_strides, first, src)
    start = tl.load(trackers, mask=moved, other=0)
    count = tl.load(trackers + 1, mask=moved, other=0)
    fold = moved & (count > 0)
    tl.store(plan_start + batch, start, mask=group == 0)
    tl.store(plan_count + batch, tl.where(fold, count, -1), mask=group == 0)
    sources = tl.load(src_slots_ptrs + group).to(tl.pointer_type(tl.int32))
    targets = tl.load(dst_slots_ptrs + group).to(tl.pointer_type(tl.int32))
    for layer in range(layers):
        offset = layer * MAX_NUM_REQS + batch
        tl.store(sources + offset, tl.where(fold, src, PAD))
        tl.store(targets + offset, tl.where(fold, src, PAD))
    _store_trackers(
        tracker_ptrs,
        tracker_strides,
        first,
        layers,
        src,
        (start + count) & (R - 1),
        0,
        fold,
    )


@triton.jit
def _slot_base(ptrs, strides, i, slot, DTYPE: tl.constexpr):
    return tl.load(ptrs + i).to(tl.pointer_type(DTYPE)) + slot * tl.load(strides + i)


@triton.jit
def _materialize_kernel(
    ptrs,
    strides,
    src_slots,
    idx_mapping,
    live_cols,
    dst_slots,
    ring_start,
    flush_count,
    active_request_indices,
    num_layers,
    PAD_SLOT_ID: tl.constexpr,
    MAX_NUM_REQS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    LAYERS: tl.constexpr,
):
    req = tl.load(active_request_indices + tl.program_id(0))
    if req < 0:
        return
    head = tl.program_id(1) % NUM_HEADS
    first_layer = tl.program_id(1) // NUM_HEADS * LAYERS
    rows = tl.arange(0, R)
    offs = tl.arange(0, D)
    count = tl.load(flush_count + req)
    records = rows[:, None] < count
    req_idx = req if idx_mapping is None else tl.load(idx_mapping + req)
    live_col = 0 if live_cols is None else tl.load(live_cols + req_idx)
    ring_rows = (tl.load(ring_start + req) + rows) & (R - 1)
    ring = head * R * D + ring_rows[:, None] * D + offs[None, :]
    state = head * D * D + offs[:, None] * D + offs[None, :]
    for layer in range(first_layer, min(first_layer + LAYERS, num_layers)):
        slot_offset = layer * MAX_NUM_REQS + req
        src = tl.load(src_slots + slot_offset).to(tl.int64)
        dst = tl.load(dst_slots + slot_offset).to(tl.int64)
        if (src != PAD_SLOT_ID) & (dst != PAD_SLOT_ID):
            i = 5 * layer
            table = _slot_base(ptrs, strides, i + 4, req.to(tl.int64), tl.int32)
            ring_slot = tl.load(table + live_col + 1, mask=count > 0, other=0).to(
                tl.int64
            )
            u = _slot_base(ptrs, strides, i + 1, ring_slot, tl.float32)
            k = _slot_base(ptrs, strides, i + 2, ring_slot, tl.float32)
            g = _slot_base(ptrs, strides, i + 3, ring_slot, tl.float32)
            u = tl.load(u + ring, mask=records, other=0.0)
            k = tl.load(k + ring, mask=records, other=0.0)
            g = tl.load(g + ring, mask=records, other=0.0)
            # S_n = S_0 e^{G} + sum_j u_j (k_j e^{gates after j})^T, G the gate sum.
            after = tl.cumsum(g, axis=0, reverse=True) - g
            S = tl.load(_slot_base(ptrs, strides, i, src, tl.float32) + state)
            S = S * tl.exp(tl.sum(g, axis=0))[None, :]
            S = tl.dot(tl.trans(u), k * tl.exp(after), S, input_precision="tf32x3")
            tl.store(_slot_base(ptrs, strides, i, dst, tl.float32) + state, S)


class KDAMaterializer:
    def __init__(self, grouped):
        rows = [
            (*m.kv_cache[1:5], table) for mixers, _, table in grouped for m in mixers
        ]
        self.ptrs, self.strides = (
            torch.tensor(
                [[f(t) for t in row] for row in rows],
                dtype=torch.int64,
                device=rows[0][0].device,
            )
            for f in (torch.Tensor.data_ptr, lambda t: t.stride(0))
        )
        self.num_heads, self.head_dim = rows[0][0].shape[1:3]

    def fold_before_copy(self, ctx, idx_mapping, src_cols, dst_cols, num_reqs):
        # The destination checkpoint can overwrite the source rings.
        _plan_folds_before_copy[(num_reqs, len(ctx.block_tables))](
            idx_mapping,
            src_cols,
            dst_cols,
            ctx.block_table_ptrs,
            ctx.block_table_strides,
            ctx.tracker_ptrs,
            ctx.tracker_slot_strides,
            ctx.layer_offsets,
            ctx.num_layers,
            ctx.src_slots_ptrs,
            ctx.dst_slots_ptrs,
            ctx.plan_ring_start,
            ctx.plan_flush_count,
            MAX_NUM_REQS=ctx.max_num_reqs,
            R=RING_LEN,
            PAD=NULL_BLOCK_ID,
        )
        ctx.materialize(idx_mapping, src_cols, num_reqs)

    def __call__(self, ctx, idx_mapping, live_cols, num_reqs):
        layers = len(ctx.mixers)
        _materialize_kernel[
            (num_reqs, self.num_heads * triton.cdiv(layers, MATERIALIZE_LAYERS))
        ](
            self.ptrs,
            self.strides,
            ctx.src_slots,
            idx_mapping,
            live_cols,
            ctx.dst_slots,
            ctx.plan_ring_start,
            ctx.plan_flush_count,
            ctx.active_request_indices,
            layers,
            PAD_SLOT_ID=NULL_BLOCK_ID,
            MAX_NUM_REQS=ctx.max_num_reqs,
            NUM_HEADS=self.num_heads,
            D=self.head_dim,
            R=RING_LEN,
            LAYERS=MATERIALIZE_LAYERS,
            num_warps=8,
        )
