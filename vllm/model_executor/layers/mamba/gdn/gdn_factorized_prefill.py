# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-prompt GDN prefill with linear decay gates and indexed VK state."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING

import triton
import triton.language as tl

if TYPE_CHECKING:
    import torch


@triton.jit
def _rows(data, tokens, head, valid, heads: tl.constexpr, norm: tl.constexpr):
    offsets = (tokens[:, None] * heads + head) * 128 + tl.arange(0, 128)[None, :]
    tile = tl.load(data + offsets, valid[:, None], 0.0)
    if norm:
        wide = tile.to(tl.float32)
        tile = (wide * tl.rsqrt(tl.sum(wide * wide, 1) + 1.0e-6)[:, None]).to(
            tl.bfloat16
        )
    return tile


@triton.jit
def _bf16_dot(left, right):
    return tl.dot(left.to(tl.bfloat16), right.to(tl.bfloat16), out_dtype=tl.float32)


@triton.jit
def _solve16(negative_lower):
    """Two FP32 8x8 solves packed into one 16x16 tile, then a BF16 merge."""
    rows = tl.arange(0, 16)
    same = (rows[:, None] // 8) == (rows[None, :] // 8)
    diagonal = tl.where(same, negative_lower, 0.0)
    result = diagonal + (rows[:, None] == rows[None, :]).to(tl.float32)
    # Strictly lower 8x8 blocks satisfy N^8 = 0, so the series ends at N^7.
    square = tl.dot(diagonal, diagonal, input_precision="ieee")
    fourth = tl.dot(square, square, input_precision="ieee")
    result = tl.dot(fourth, result, result, input_precision="ieee")
    result = tl.dot(square, result, result, input_precision="ieee")
    bridge = tl.where(same, 0.0, negative_lower)
    return result + _bf16_dot(result, _bf16_dot(bridge, result))


@triton.jit
def _blocks(matrix, HALF: tl.constexpr):
    top, bottom = tl.split(
        tl.permute(tl.reshape(matrix, (2, HALF, 2 * HALF)), (1, 2, 0))
    )
    left, _ = tl.split(tl.permute(tl.reshape(top, (HALF, 2, HALF)), (0, 2, 1)))
    bridge, right = tl.split(tl.permute(tl.reshape(bottom, (HALF, 2, HALF)), (0, 2, 1)))
    return left, bridge.to(tl.bfloat16), right


@triton.jit
def _merge(left, bridge, right, HALF: tl.constexpr):
    """The lower-left block of inv(I-N) is right @ N21 @ left."""
    product = _bf16_dot(bridge, left)
    solved = _bf16_dot(right, product)
    top = tl.join(left, tl.full((HALF, HALF), 0.0, tl.float32))
    bottom = tl.join(solved, right)
    return tl.reshape(
        tl.permute(tl.join(top, bottom), (3, 0, 2, 1)), (2 * HALF, 2 * HALF)
    )


@triton.jit
def _solve32(matrix):
    left, bridge, right = _blocks(matrix, 16)
    return _merge(_solve16(left), bridge, _solve16(right), 16)


@triton.jit
def _inverse(negative_lower):
    left, bridge, right = _blocks(negative_lower, 32)
    return _merge(_solve32(left), bridge, _solve32(right), 32)


@triton.jit
def gdn_prefill_producer(
    Query,
    Key,
    Value,
    Alpha,
    Beta,
    end,
    Weights,
    Values,
    Logs,
    Lower,
    HK: tl.constexpr,
    HV: tl.constexpr,
    NORM: tl.constexpr,
):
    """Compute per-chunk WY factors (Weights, Values), log decay, and causal QK^T.

    Shapes: Query/Key [1, T, HK, 128] bf16, Value [1, T, HV, 128] bf16,
    Alpha/Beta [1, T, HV] bf16/fp32. Assumes single packed sequence [0, end).
    """
    chunk = tl.program_id(0)
    group = tl.program_id(1)
    rows = tl.arange(0, 64)
    tokens = chunk * 64 + rows
    valid = tokens < end
    key = _rows(Key, tokens, group, valid, HK, NORM)
    gram = tl.dot(key, tl.trans(key))
    lower_gram = tl.where(rows[:, None] > rows[None, :], -gram, 0.0)
    # Separate loops keep the cross product out of the inverse's live range.
    query = _rows(Query, tokens, group, valid, HK, NORM)
    cross = tl.dot(query, tl.trans(key))
    for member in tl.range(HV // HK, disable_licm=True):
        head = group * (HV // HK) + member
        alpha = tl.load(Alpha + tokens * HV + head, valid, 1.0).to(tl.float32)
        logs = tl.cumsum(tl.log(tl.maximum(alpha, 1.17549436e-38)), 0)
        decay = tl.exp(tl.minimum(logs[:, None] - logs[None, :], 0.0))
        causal = tl.where(rows[:, None] >= rows[None, :], cross * decay, 0.0)
        base = (chunk * HV + head) * 64
        tl.store(Lower + (base + rows[:, None]) * 64 + rows[None, :], causal)
    for member in tl.range(HV // HK, disable_licm=True):
        head = group * (HV // HK) + member
        addr = tokens * HV + head
        alpha = tl.load(Alpha + addr, valid, 1.0).to(tl.float32)
        beta = tl.load(Beta + addr, valid, 0.0).to(tl.float32)
        logs = tl.cumsum(tl.log(tl.maximum(alpha, 1.17549436e-38)), 0)
        decay = tl.exp(tl.minimum(logs[:, None] - logs[None, :], 0.0))
        base = (chunk * HV + head) * 64
        tl.store(Logs + base + rows, logs)
        neg = lower_gram * decay * beta[:, None]
        transform = _inverse(neg) * beta[None, :]
        value_transform = transform.to(tl.bfloat16)
        offsets = (base + rows[:, None]) * 128 + tl.arange(0, 128)[None, :]
        weighted = (transform * tl.exp(logs)[None, :]).to(tl.bfloat16)
        tl.store(Weights + offsets, tl.dot(weighted, key))
        value = _rows(Value, tokens, head, valid, HV, False)
        tl.store(Values + offsets, tl.dot(value_transform, value))


@triton.jit
def gdn_prefill_vsplit_consumer(
    Query,
    Key,
    end,
    Weights,
    Values,
    Logs,
    Lower,
    State,
    Reads,
    Writes,
    Output,
    Checks,
    Starts,
    Slots,
    pool_stride,
    HK: tl.constexpr,
    HV: tl.constexpr,
    NORM: tl.constexpr,
    BV: tl.constexpr,
    EVERY: tl.constexpr,
):
    """Stream chunks with a register-resident [BV, 128] FP32 state slice.

    Reads State[Reads[0]] (or zeros if < 0), writes Output [T, HV, 128] bf16,
    sparse checkpoints when EVERY > 0, and final state to State[Writes[0]].
    """
    head = tl.program_id(0)
    cols = tl.program_id(1) * BV + tl.arange(0, BV)
    dims = tl.arange(0, 128)
    rows = tl.arange(0, 64)
    # Pool rows are [Hv, V, K] and may have padding between rows.
    tile = (head * 128 + cols[:, None]) * 128 + dims[None, :]
    stride: tl.constexpr = HV * 128 * 128
    read = tl.load(Reads).to(tl.int64)
    state = tl.load(State + read * pool_stride + tile, read >= 0, 0.0).to(tl.float32)
    for chunk in tl.range(tl.cdiv(end, 64), disable_licm=True):
        tokens = chunk * 64 + rows
        valid = tokens < end
        group = head // (HV // HK)
        pos = (chunk * HV + head) * 64 + rows
        logs = tl.load(Logs + pos)
        last = tl.load(Logs + (chunk * HV + head) * 64 + 63)
        weights = tl.load(Weights + pos[:, None] * 128 + dims[None, :])
        previous = tl.trans(state.to(tl.bfloat16))
        values = tl.load(Values + pos[:, None] * 128 + cols[None, :])
        delta = (values.to(tl.float32) - tl.dot(weights, previous)).to(tl.bfloat16)
        query = _rows(Query, tokens, group, valid, HK, NORM)
        history = tl.dot(query, previous) * tl.exp(logs)[:, None]
        lower = tl.load(Lower + pos[:, None] * 64 + rows[None, :])
        result = tl.dot(lower, delta, history) * 0.08838834764831845  # 1/sqrt(128)
        tl.store(
            Output + (tokens[:, None] * HV + head) * 128 + cols[None, :],
            result,
            valid[:, None],
        )
        key = _rows(Key, tokens, group, valid, HK, NORM)
        scaled = (delta * tl.exp(last - logs)[:, None]).to(tl.bfloat16)
        state = tl.dot(tl.trans(scaled), key, state * tl.exp(last))
        if EVERY > 0:
            completed = (chunk + 1) * 64
            if (completed <= end) & (completed % EVERY == 0):
                slot = tl.load(Starts).to(tl.int64) + completed // EVERY - 1
                if Slots is not None:
                    slot = tl.load(Slots + slot).to(tl.int64)
                if slot >= 0:
                    tl.store(Checks + slot * stride + tile, state)
    write = tl.load(Writes).to(tl.int64)
    if write >= 0:
        tl.store(State + write * pool_stride + tile, state)


_PRODUCER_WARPS = 4
_CONSUMER_WARPS = 4
_CONSUMER_STAGES = 2
_BV = 32
_MIN_TOKENS = 2048
_MAX_TOKENS = 16384
_LOCK = Lock()
_BUFFERS: dict[tuple[torch.device, int], torch.Tensor] = {}
_MAX_BYTES = 256 << 20


def _is_supported(
    sm: tuple[int, int],
    hk: int,
    hv: int,
    tokens: int,
    sequences: int,
    has_checkpoints: bool,
) -> bool:
    if (
        sequences != 1
        or (hk, hv) not in ((8, 16), (16, 32))
        or not (_MIN_TOKENS <= tokens <= _MAX_TOKENS)
    ):
        return False
    if sm == (8, 9):
        return not has_checkpoints
    return sm == (12, 0)


def _workspace(device: torch.device, stream: int, size: int) -> torch.Tensor | None:
    import torch

    if size > _MAX_BYTES:
        return None
    key = (device, stream)
    buf = _BUFFERS.get(key)
    if buf is None and sum(d == device for d, _ in _BUFFERS) >= 4:
        return None
    if buf is None or buf.numel() < size:
        buf = torch.empty(size, dtype=torch.uint8, device=device)
        _BUFFERS[key] = buf
    return buf[:size]


def gdn_factorized_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    state_indices: torch.Tensor,
    output_state_indices: torch.Tensor,
    output: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_state_indices: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (output, state) on supported SM89/SM120 shapes, else None."""
    import torch

    if not v.is_cuda or v.ndim != 4 or q.ndim != 4 or cu_seqlens is None:
        return None
    _, tokens, hv, _ = v.shape
    hk = q.size(2)
    sm = torch.cuda.get_device_capability(v.device)
    if not _is_supported(
        sm, hk, hv, tokens, cu_seqlens.numel() - 1, state_checkpoints is not None
    ):
        return None

    bf16 = torch.bfloat16
    floats = (bf16, torch.float32)
    indices = (torch.int32, torch.int64)
    state_shape = (hv, 128, 128)
    every = checkpoint_every_n_tokens

    def ok(t: torch.Tensor | None, shape: tuple[int, ...], dtypes: tuple) -> bool:
        return (
            t is not None
            and t.device == v.device
            and t.shape == shape
            and t.dtype in dtypes
            and t.is_contiguous()
        )

    checks_required = (
        (q, (1, tokens, hk, 128), (bf16,)),
        (k, q.shape, (bf16,)),
        (v, (1, tokens, hv, 128), (bf16,)),
        (output, v.shape[1:], (bf16,)),
        (g, v.shape[:3], floats),
        (beta, v.shape[:3], floats),
        (cu_seqlens, (2,), indices),
        (state_indices, (1,), indices),
        (output_state_indices, (1,), indices),
    )
    if (
        not all(ok(t, s, dt) for t, s, dt in checks_required)
        or initial_state is None
        or initial_state.device != v.device
        or initial_state.dtype not in floats
        or initial_state.shape[1:] != state_shape
        or initial_state.stride()[1:] != (16384, 128, 1)
        or initial_state.stride(0) < hv * 16384
    ):
        return None

    checks = state_checkpoints
    slots = checkpoint_state_indices
    if every:
        if (
            every < 0
            or every % 64
            or not ok(checkpoint_cu_starts, (2,), indices)
            or checks is None
            or checks.ndim != 4
            or (slots is None and checks.size(0) < tokens // every)
            or not ok(checks, (checks.size(0), *state_shape), floats)
            or (slots is not None and not ok(slots, (tokens // every,), indices))
        ):
            return None
    elif any(x is not None for x in (checks, checkpoint_cu_starts, slots)):
        return None

    chunks = triton.cdiv(tokens, 64)
    rows = chunks * hv * 64
    with torch.accelerator.device_index(v.device.index):
        if torch.cuda.is_current_stream_capturing() or not _LOCK.acquire(False):
            return None
        try:
            stream = torch.cuda.current_stream(v.device).cuda_stream
            buf = _workspace(v.device, stream, rows * 644)
            if buf is None:
                return None
            weights, values, logs, lower = buf.split(
                [rows * n for n in (256, 256, 4, 128)]
            )
            scratch = (
                weights.view(bf16),
                values.view(bf16),
                logs.view(torch.float32),
                lower.view(bf16),
            )
            layout = (hk, hv, use_qk_l2norm_in_kernel)
            gdn_prefill_producer[(chunks, hk)](
                q,
                k,
                v,
                g,
                beta,
                tokens,
                *scratch,
                *layout,
                num_warps=_PRODUCER_WARPS,
                num_stages=1,
            )
            gdn_prefill_vsplit_consumer[(hv, 128 // _BV)](
                q,
                k,
                tokens,
                *scratch,
                initial_state,
                state_indices,
                output_state_indices,
                output,
                checks,
                checkpoint_cu_starts,
                slots,
                initial_state.stride(0),
                *layout,
                _BV,
                every,
                num_warps=_CONSUMER_WARPS,
                num_stages=_CONSUMER_STAGES,
            )
        finally:
            _LOCK.release()
    return output.unsqueeze(0), initial_state
