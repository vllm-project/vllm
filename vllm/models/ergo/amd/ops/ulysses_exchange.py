# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's Ulysses all-to-all exchanges as a peer pull over torch symmetric
memory.

The caller writes an exchange's input into this rank's region of a symmetric
buffer (`q_buffer` or `o_buffer`). The pull waits on the buffer's device barrier;
then a Triton kernel reads this rank's slice from every rank's region and writes
it in the output layout, so no copy or layout transform runs around the exchange.
The QKV and O exchanges alternate on disjoint regions: a rank enters one
exchange's barrier only after its pull of the other region has finished, so that
barrier also keeps peers from restaging a region this rank still reads. An
exchange out of turn needs a barrier of its own after its pull.

The barrier has no sequence number, so every rank has to make the same
exchanges in the same order. The pull or RCCL choice therefore depends only on
inputs that are the same on all ranks (`UlyssesExchange.applies`), and the setup
is agreed by all ranks before any rank uses it.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, TypeVar

import torch
import torch.distributed._symmetric_memory as torch_symm_mem

from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, prev_power_of_2

T = TypeVar("T")
# K cache, V cache, slots, block size, block stride, page stride
KVCacheRows = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]

logger = init_logger(__name__)

# Larger steps exchange through RCCL: the buffer grows with the step.
MAX_TOKENS = 32768
# The kernels take every rank's region as a separate pointer argument.
MAX_RANKS = 8
# (rows a tile, warps, programs over all source ranks)
HEADS_CONFIG = (16, 8, 32)
# More tiles in flight hide the arithmetic of the QK norm and RoPE. At TP2 a
# tile has half the rows, as its twice as many heads would spill registers.
HEADS_NORM_CONFIG = (16, 8, 64)
TOKENS_CONFIG = (4, 4, 64)


@triton.jit
def _peer(s, p0, p1, p2, p3, p4, p5, p6, p7):
    # Separate pointer arguments keep their alignment, so loads stay 16-byte.
    src = p0
    src = tl.where(s == 1, p1, src)
    src = tl.where(s == 2, p2, src)
    src = tl.where(s == 3, p3, src)
    src = tl.where(s == 4, p4, src)
    src = tl.where(s == 5, p5, src)
    src = tl.where(s == 6, p6, src)
    src = tl.where(s == 7, p7, src)
    return src


@triton.jit
def _copy_rows(
    src,
    dst,
    load_mask,
    store_mask,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Copy `BLOCK_A + BLOCK_B` columns between `[rows, 1]` row pointers, with
    zeros where `load_mask` is off. All loads come first."""
    cols_a = tl.arange(0, BLOCK_A)[None, :]
    a = tl.load(src + cols_a, mask=load_mask, other=0)
    if BLOCK_B > 0:
        cols_b = BLOCK_A + tl.arange(0, BLOCK_B)[None, :]
        b = tl.load(src + cols_b, mask=load_mask, other=0)
    tl.store(dst + cols_a, a, mask=store_mask)
    if BLOCK_B > 0:
        tl.store(dst + cols_b, b, mask=store_mask)


@triton.jit(do_not_specialize=["rows", "rank"])
def _pull_heads_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    out,
    rows,
    rank,
    NUM_RANKS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # out[s * rows + i] = rank s's x[i, rank * COLS : (rank + 1) * COLS]
    s = (rank + tl.program_id(1)) % NUM_RANKS
    src = _peer(s, p0, p1, p2, p3, p4, p5, p6, p7)
    step = tl.num_programs(0) * BLOCK_ROWS
    for r0 in range(tl.program_id(0) * BLOCK_ROWS, rows, step):
        r = (r0 + tl.arange(0, BLOCK_ROWS))[:, None]
        mask = r < rows
        _copy_rows(
            src + r.to(tl.int64) * (NUM_RANKS * COLS) + rank * COLS,
            out + (s * rows + r).to(tl.int64) * COLS,
            mask,
            mask,
            BLOCK_A,
            BLOCK_B,
        )


@triton.jit
def _norm_heads(x, weight_ptr, eps, R: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    """FP32 `[R, H * D]` as `[R, H, D / 2, 2]`, each head RMS-normed."""
    x = tl.reshape(x, [R, H, D // 2, 2])
    mean = tl.sum(tl.sum(x * x, axis=3), axis=2) / D
    weight = tl.reshape(tl.load(weight_ptr + tl.arange(0, D)), [D // 2, 2])
    return x * (tl.rsqrt(mean + eps)[:, :, None, None] * weight[None, None, :, :])


@triton.jit
def _rotate_pairs(x, cos, sin):
    """Interleaved RoPE of `[R, H, D / 2, 2]`; `cos`, `sin` `[R, D / 2]`."""
    even, odd = tl.split(x)
    cos, sin = cos[:, None, :], sin[:, None, :]
    return tl.join(even * cos - odd * sin, even * sin + odd * cos)


@triton.jit(do_not_specialize=["rows", "num_tokens", "rank"])
def _pull_heads_norm_rope_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    q_out,
    k_out,
    v_out,
    positions,
    cos_sin,
    q_weight,
    k_weight,
    k_cache,
    v_cache,
    slots,
    block_size,
    block_stride,
    page_stride,
    rows,
    num_tokens,
    rank,
    eps,
    ROPE: tl.constexpr,
    STORE_KV: tl.constexpr,
    NUM_RANKS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # `_pull_heads_kernel`, then `ops.fused_qk_norm_rope` on the pulled Q and K:
    # columns [Q heads | K heads | V heads] of D each, written to a dense tensor
    # each and, with STORE_KV, K and V also to their BF16 cache rows (slot < 0:
    # none). All loads of a tile come before its arithmetic.
    Q: tl.constexpr = Q_HEADS * D
    KV: tl.constexpr = KV_HEADS * D
    COLS: tl.constexpr = Q + 2 * KV
    s = (rank + tl.program_id(1)) % NUM_RANKS
    src = _peer(s, p0, p1, p2, p3, p4, p5, p6, p7)
    q_cols = tl.arange(0, Q)[None, :]
    kv_cols = tl.arange(0, KV)[None, :]
    step = tl.num_programs(0) * BLOCK_ROWS
    for r0 in range(tl.program_id(0) * BLOCK_ROWS, rows, step):
        r = r0 + tl.arange(0, BLOCK_ROWS)
        token = s * rows + r
        mask = (r < rows) & (token < num_tokens)
        x = src + (r.to(tl.int64) * (NUM_RANKS * COLS) + rank * COLS)[:, None]
        t = token.to(tl.int64)[:, None]
        m = mask[:, None]
        q = tl.load(x + q_cols, mask=m, other=0)
        k = tl.load(x + Q + kv_cols, mask=m, other=0)
        v = tl.load(x + Q + KV + kv_cols, mask=m, other=0)
        if ROPE:
            pos = tl.load(positions + token, mask=mask, other=0)
            half = tl.arange(0, D // 2)[None, :]
            row = cos_sin + (pos.to(tl.int64) * D)[:, None]
            cos = tl.load(row + half)
            sin = tl.load(row + D // 2 + half)
        if STORE_KV:
            slot = tl.load(slots + token, mask=mask, other=-1).to(tl.int64)
        q = _norm_heads(q.to(tl.float32), q_weight, eps, BLOCK_ROWS, Q_HEADS, D)
        k = _norm_heads(k.to(tl.float32), k_weight, eps, BLOCK_ROWS, KV_HEADS, D)
        if ROPE:
            q = _rotate_pairs(q, cos, sin)
            k = _rotate_pairs(k, cos, sin)
        q = tl.reshape(q, [BLOCK_ROWS, Q]).to(tl.bfloat16)
        k = tl.reshape(k, [BLOCK_ROWS, KV]).to(tl.bfloat16)
        tl.store(q_out + t * Q + q_cols, q, mask=m)
        tl.store(k_out + t * KV + kv_cols, k, mask=m)
        tl.store(v_out + t * KV + kv_cols, v, mask=m)
        if STORE_KV:
            page = slot // block_size * block_stride + slot % block_size * page_stride
            held = (slot >= 0)[:, None]
            tl.store(k_cache + page[:, None] + kv_cols, k, mask=held)
            tl.store(v_cache + page[:, None] + kv_cols, v, mask=held)


@triton.jit(do_not_specialize=["rows", "num_tokens", "rank"])
def _pull_tokens_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    out,
    rows,
    num_tokens,
    rank,
    NUM_RANKS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # out[i, s * COLS : (s + 1) * COLS] = rank s's x[rank * rows + i], or zeros
    # from num_tokens on
    s = (rank + tl.program_id(1)) % NUM_RANKS
    src = _peer(s, p0, p1, p2, p3, p4, p5, p6, p7)
    step = tl.num_programs(0) * BLOCK_ROWS
    for r0 in range(tl.program_id(0) * BLOCK_ROWS, rows, step):
        r = (r0 + tl.arange(0, BLOCK_ROWS))[:, None]
        mask = r < rows
        token = rank * rows + r
        _copy_rows(
            src + token.to(tl.int64) * COLS,
            out + r.to(tl.int64) * (NUM_RANKS * COLS) + s * COLS,
            mask & (token < num_tokens),
            mask,
            BLOCK_A,
            BLOCK_B,
        )


class UlyssesExchange:
    """The symmetric buffer and kernels of the QKV (`pull_heads`) and O
    (`pull_tokens`) exchanges of steps up to `max_tokens` tokens, shared by
    every layer. `build` sets it up on all TP ranks or none."""

    def __init__(
        self,
        buffer: torch.Tensor,
        handle: Any,
        max_tokens: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        tp = get_tp_group()
        self.rank, self.world_size = tp.rank_in_group, tp.world_size
        self.handle = handle
        self.max_tokens = max_tokens
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_dim = head_dim
        self.o_cols = o_cols = num_heads * head_dim
        self.qkv_cols = qkv_cols = o_cols + 2 * num_kv_heads * head_dim
        rows = cdiv(max_tokens, self.world_size)
        q_shape = [rows, self.world_size * qkv_cols]
        o_shape = [rows * self.world_size, o_cols]
        q_numel = rows * self.world_size * qkv_cols
        self.q_buffer = buffer[:q_numel].view(q_shape)
        self.o_buffer = buffer[q_numel:].view(o_shape)
        # Every rank's views, padded to the kernels' 8 pointer arguments.
        views = [
            (
                handle.get_buffer(r, q_shape, buffer.dtype, 0),
                handle.get_buffer(r, o_shape, buffer.dtype, q_numel),
            )
            for r in range(self.world_size)
        ]
        views += views[:1] * (MAX_RANKS - self.world_size)
        self.q_peers, self.o_peers = (list(v) for v in zip(*views))
        self.heads_launch = self._launch_args(HEADS_CONFIG, qkv_cols)
        self.tokens_launch = self._launch_args(TOKENS_CONFIG, o_cols)

    def _launch_args(
        self, config: tuple[int, int, int], cols: int
    ) -> tuple[tuple[int, int], dict[str, int]]:
        rows_per_tile, num_warps, programs = config
        block_a = prev_power_of_2(cols)
        # Ergo's widths are one or two power-of-two blocks.
        block_b = cols - block_a
        assert block_b == prev_power_of_2(block_b)
        grid = (max(1, programs // self.world_size), self.world_size)
        return grid, dict(
            NUM_RANKS=self.world_size,
            COLS=cols,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            BLOCK_ROWS=rows_per_tile,
            num_warps=num_warps,
        )

    @classmethod
    def build(
        cls,
        max_num_tokens: int,
        num_heads: int,
        num_kv_heads: int,
        norm_weight: torch.Tensor,
        cos_sin: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> "UlyssesExchange | None":
        """The exchange for `num_heads` / `num_kv_heads` heads a rank, or None
        where the exchanges stay on RCCL. The kernels are compiled for the types
        of `norm_weight` (a QK norm weight) and `cos_sin` (the RoPE cache of the
        layers that rotate). Collective over the TP group."""
        tp = get_tp_group()
        if tp.world_size > MAX_RANKS or not all(
            in_the_same_node_as(tp.cpu_group, source_rank=0)
        ):
            logger.info_once(
                "Ergo Ulysses exchanges use RCCL: the peer pull needs at most "
                "%d TP ranks on one node.",
                MAX_RANKS,
            )
            return None
        max_tokens = min(max_num_tokens, MAX_TOKENS)
        head_dim = norm_weight.shape[0]
        cols = 2 * (num_heads + num_kv_heads) * head_dim
        numel = cdiv(max_tokens, tp.world_size) * tp.world_size * cols
        device = torch.device("cuda", torch.accelerator.current_device_index())

        def allocate() -> torch.Tensor:
            backend = torch_symm_mem.get_backend(device)
            if backend != "CUDA":
                raise RuntimeError(f"symmetric-memory backend {backend}, not CUDA")
            return torch_symm_mem.empty(numel, dtype=dtype, device=device)

        def connect(buffer: torch.Tensor) -> UlyssesExchange:
            handle = torch_symm_mem.rendezvous(buffer, tp.device_group.group_name)
            exchange = cls(
                buffer, handle, max_tokens, num_heads, num_kv_heads, head_dim
            )
            exchange._compile(norm_weight, cos_sin)
            return exchange

        def warm_up(exchange: UlyssesExchange) -> UlyssesExchange:
            exchange.pull_heads(1)
            exchange.pull_tokens(1, 1)
            torch.accelerator.synchronize()
            return exchange

        # Every rank reaches every agreement, and no rank starts a device-side
        # wait (`warm_up`) before all ranks finished their host-side setup: a
        # rank dropping out after that would leave its peers spinning.
        buffer = _agreed(allocate)
        if buffer is None:
            return None
        exchange = _agreed(partial(connect, buffer))
        if exchange is None or _agreed(partial(warm_up, exchange)) is None:
            return None
        logger.info_once(
            "Ergo Ulysses exchanges: symmetric-memory peer pull up to %d tokens "
            "(%.1f MiB).",
            max_tokens,
            buffer.nbytes / 2**20,
        )
        return exchange

    def _compile(self, norm_weight: torch.Tensor, cos_sin: torch.Tensor | None) -> None:
        """Compile the kernels without launching them."""
        q_out = self.q_buffer.new_empty(self.world_size, self.qkv_cols)
        grid, kwargs = self.heads_launch
        _pull_heads_kernel.warmup(
            *self.q_peers, q_out, 1, self.rank, grid=grid, **kwargs
        )
        o_out = self.o_buffer.new_empty(1, self.world_size * self.o_cols)
        grid, kwargs = self.tokens_launch
        _pull_tokens_kernel.warmup(
            *self.o_peers, o_out, 1, 1, self.rank, grid=grid, **kwargs
        )
        index = torch.zeros(1, dtype=torch.int64, device=self.q_buffer.device)
        caches: list[KVCacheRows | None] = [None]
        if self.num_kv_heads == 1:
            # Triton compiles separately for a tensor past 2 GiB, as a KV cache is.
            kv = torch.empty(2**31, dtype=torch.bfloat16, device="meta")
            caches.append((kv, kv, index, 16, 16, 16))
        for rope in (None,) if cos_sin is None else (None, cos_sin):
            for cache in caches:
                self.pull_heads_normed(
                    1,
                    norm_weight,
                    norm_weight,
                    0.0,
                    index,
                    rope,
                    cache,
                    compile_only=True,
                )

    def applies(self, num_tokens: int) -> bool:
        """Whether a step of `num_tokens` tokens exchanges through the pull. The
        inputs are the same on every rank, so all ranks take the same path."""
        if num_tokens > self.max_tokens:
            logger.info_once(
                "Ergo Ulysses exchanges: RCCL above %d tokens.", self.max_tokens
            )
            return False
        return True

    def pull_heads(self, rows: int) -> torch.Tensor:
        """Every rank's `q_buffer[:rows]` (columns grouped by rank) ->
        `[tp * rows, qkv_cols]`: this rank's columns of all rows, in rank order,
        padding rows included. `all_to_all_nd(x, out, scatter_dim=1,
        gather_dim=0)`."""
        self.handle.barrier()
        out = self.q_buffer.new_empty(self.world_size * rows, self.qkv_cols)
        grid, kwargs = self.heads_launch
        _pull_heads_kernel[grid](*self.q_peers, out, rows, self.rank, **kwargs)
        return out

    def pull_heads_normed(
        self,
        rows: int,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        cos_sin: torch.Tensor | None,
        cache: KVCacheRows | None,
        compile_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Q, K and V of `pull_heads(rows)`, one row for each of `positions`, after
        `ops.fused_qk_norm_rope` (no RoPE without `cos_sin`), in one launch that
        also stores K and V in `cache` where given."""
        num_tokens = positions.shape[0]
        q, k, v = (
            self.q_buffer.new_empty(num_tokens, heads * self.head_dim)
            for heads in (self.num_heads, self.num_kv_heads, self.num_kv_heads)
        )
        rows_per_tile, num_warps, programs = HEADS_NORM_CONFIG
        grid = (max(1, programs // self.world_size), self.world_size)
        if compile_only:
            launch = partial(_pull_heads_norm_rope_kernel.warmup, grid=grid)
        else:
            self.handle.barrier()
            launch = _pull_heads_norm_rope_kernel[grid]
        launch(
            *self.q_peers,
            q,
            k,
            v,
            None if cos_sin is None else positions,
            cos_sin,
            q_weight,
            k_weight,
            *(cache or (None, None, None, 0, 0, 0)),
            rows,
            num_tokens,
            self.rank,
            eps,
            ROPE=cos_sin is not None,
            STORE_KV=cache is not None,
            NUM_RANKS=self.world_size,
            Q_HEADS=self.num_heads,
            KV_HEADS=self.num_kv_heads,
            D=self.head_dim,
            BLOCK_ROWS=min(rows_per_tile, 4 * self.world_size),
            num_warps=num_warps,
        )
        return q, k, v

    def pull_tokens(self, num_tokens: int, rows: int) -> torch.Tensor:
        """Every rank's `o_buffer[:num_tokens]` -> `[rows, tp * o_cols]`: this
        rank's `rows` token rows with every rank's columns, in rank order.
        `all_to_all_nd(x, out, scatter_dim=0, gather_dim=1)` with `x` padded by
        zero rows to `tp * rows`."""
        self.handle.barrier()
        out = self.o_buffer.new_empty(rows, self.world_size * self.o_cols)
        grid, kwargs = self.tokens_launch
        _pull_tokens_kernel[grid](
            *self.o_peers, out, rows, num_tokens, self.rank, **kwargs
        )
        return out


def _agreed(step: Callable[[], T]) -> T | None:
    """`step()` on this rank, or None unless it returned on every TP rank."""
    try:
        result, error = step(), None
    except Exception as e:
        result, error = None, e
    if all_reduce_int(get_tp_group().cpu_group, int(error is None)):
        return result
    if error is None:
        logger.info_once(
            "Ergo Ulysses exchanges use RCCL: setup failed on another rank."
        )
    else:
        logger.warning("Ergo Ulysses exchanges use RCCL: %s", error)
    return None
