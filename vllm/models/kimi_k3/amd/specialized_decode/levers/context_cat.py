# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pack five DSpark auxiliary rows in the final C1 AttnRes launch."""

import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch

from vllm import envs
from vllm.models.kimi_k3.amd.ops.attn_res import _attn_res_regtile_kernel
from vllm.triton_utils import tl, triton


@dataclass
class _Capture:
    fc: Any
    middle: Any = None
    pending: tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor] | None = None
    # K31_READY_FOLD: the target head's READY, armed for this capture.
    ready: Any = None


_active: ContextVar[_Capture | None] = ContextVar("k31_context_cat", default=None)


@contextmanager
def capture(fc, model, linear):
    # The temporary target-head hook must observe the same snapshots as
    # final AttnRes. Decline existing forward hooks that could mutate them.
    enabled = (
        fc is not None
        and os.getenv("K31_CONTEXT_CAT") == "1"
        and envs.VLLM_K3_ATTN_RES_REGTILE
        and not getattr(torch.nn.modules.module, "_global_forward_hooks", None)
        and not any(
            getattr(m, "_forward_hooks", None)
            for m in (model, linear, getattr(linear, "model", None))
        )
    )
    ctx = _Capture(fc) if enabled else None
    if (
        ctx is not None
        and os.getenv("K31_CONTEXT_MIDDLE") == "1"
        and not any(
            getattr(m, "_forward_pre_hooks", None)
            for m in (model, linear, getattr(linear, "model", None))
        )
    ):
        from vllm.models.kimi_k3.amd.specialized_decode.levers import context_middle

        ctx.middle = context_middle.prepare(fc, linear)
    token = _active.set(ctx)
    try:
        yield
    finally:
        _active.reset(token)


def pack_snapshot(model, step, outputs, prefix, delta, bank, prior):
    ctx = _active.get()
    return (
        ctx is not None
        and ctx.middle is not None
        and ctx.middle.arm(model, step, outputs, prefix, delta, bank, prior)
    )


def overlap(call, *, terminal=False):
    ctx = _active.get()
    if ctx is None or ctx.middle is None:
        return nullcontext()
    return ctx.middle.publish(call, terminal=terminal)


def take_local(fc, hidden, aux):
    ctx = _active.get()
    if ctx is None or ctx.middle is None:
        return None
    return ctx.middle.take(fc, hidden, aux)


def _layout(prefix, delta, bank, norm, qk, out, aux):
    if len(aux) != 5:
        return False
    spans = []
    for t, shape in (
        (bank, (8, 8, 7168)),
        (norm, (7168,)),
        (qk, (7168,)),
        *((x, (8, 7168)) for x in (prefix, delta, out, *aux)),
    ):
        if (
            not isinstance(t, torch.Tensor)
            or t.shape != shape
            or t.device != prefix.device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.is_neg()
            or t.data_ptr() % 16
        ):
            return False
        spans.append((t.data_ptr(), t.data_ptr() + t.numel() * 2))
    # In particular no auxiliary pointer may overlap the updated prefix.
    spans.sort()
    return all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def finish(prefix, delta, bank, norm, qk, out, aux, blocks, eps):
    ctx = _active.get()
    if ctx is None:
        return None
    ctx.pending = None
    if ctx.middle is not None and ctx.middle.matches(out, aux):
        # The private FC already consumed all snapshots. Use the usual
        # final AttnRes, without packing the same data a second time.
        if _fold_ready(ctx, prefix, delta, bank, norm, qk, out, blocks, eps):
            return out
        return None
    if blocks != 8 or not prefix.is_cuda or prefix.device != ctx.fc.weight.device:
        return None
    if out is None:
        # Warm up the JIT without the manager's persistent output buffers.
        if torch.cuda.is_current_stream_capturing():
            return None
        out = torch.empty_like(prefix)
    if not _layout(prefix, delta, bank, norm, qk, out, aux):
        return None
    packed = prefix.new_empty((8, 35840))
    _attn_res_cat[(88,)](
        prefix,
        delta,
        bank,
        norm,
        qk,
        out,
        *aux,
        packed,
        eps,
        4096,
        num_warps=8,
        num_stages=2,
    )
    ctx.pending = (out, tuple(aux), packed)
    return out


def arm_ready(ready):
    ctx = _active.get()
    if ctx is not None:
        ctx.ready = ready
    return ctx is not None and ready is not None


def _fold_ready(ctx, prefix, delta, bank, norm, qk, out, blocks, eps):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import ready_fold

    from .target_head import _full_target_forward

    ready = ctx.ready
    if ready is not None and ready.folded:
        raise RuntimeError("K31_READY_FOLD published READY without its head")
    if (
        ready is None
        or not torch.cuda.is_current_stream_capturing()
        or not _full_target_forward((prefix,))
        or not ready_fold.fits(prefix, delta, bank, norm, qk, out, blocks)
    ):
        return False
    ready_fold.launch(ready, prefix, delta, bank, norm, qk, out, eps)
    ready.folded = True
    return True


def ready_folded(context) -> bool:
    """The head launch of this capture: READY (and the context reduction)
    already ran in the final AttnRes launch."""
    ctx = _active.get()
    ready = ctx.ready if ctx is not None else None
    if ready is None or not ready.folded:
        return False
    if context is not None and context is not ready.split:
        raise RuntimeError("K31_READY_FOLD head does not match its READY")
    ready.folded = False
    ready.heads += 1
    return True


def take(fc, hidden, aux):
    """Consume one private packing only in the matching target forward."""
    ctx = _active.get()
    if ctx is None or ctx.pending is None:
        return None
    (out, sources, packed), ctx.pending = ctx.pending, None
    if (
        fc is ctx.fc
        and hidden is out
        and len(aux) == len(sources)
        and all(a is b for a, b in zip(aux, sources))
    ):
        return packed
    return None


@triton.jit
def _attn_res_cat(
    prefix,
    delta,
    bank,
    norm,
    qk,
    out,
    a0,
    a1,
    a2,
    a3,
    a4,
    packed,
    EPS: tl.constexpr,
    COPY: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < 8:
        # Same program IDs, strides, reduction tree, warps and stages as
        # the original eight-row dispatch. Only these CTAs write prefix.
        _attn_res_regtile_kernel(
            prefix,
            delta,
            bank,
            norm,
            qk,
            None,
            out,
            None,
            7168,
            7168,
            57344,
            7168,
            7168,
            8,
            7168,
            -1,
            EPS,
            0.0,
            HAS_DELTA=True,
            WRITE_BLOCK=False,
            APPLY_OUTPUT_NORM=False,
            QUANT_MAX=0.0,
            BLOCK_R=8,
            BLOCK_D=8192,
        )
    else:
        # Each extra CTA is independent of every capture output. All five
        # snapshots are complete before this kernel starts.
        blocks: tl.constexpr = tl.cdiv(7168, COPY)
        tile = pid - 8
        group = tile // blocks
        column = group % 5
        row = group // 5
        x = (tile % blocks) * COPY + tl.arange(0, COPY)
        if column == 0:
            src = a0
        elif column == 1:
            src = a1
        elif column == 2:
            src = a2
        elif column == 3:
            src = a3
        else:
            src = a4
        v = tl.load(src + row * 7168 + x, mask=x < 7168, other=0.0)
        tl.store(packed + group * 7168 + x, v, mask=x < 7168)
