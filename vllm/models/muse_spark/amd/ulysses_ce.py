# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy-engine exchanges for the Ulysses prefill (`ulysses_sp`) on ROCm.

Part of `additional_config={"ulysses_prefill": "full"}` on ROCm; the exchanges
fall back to RCCL when the copy engines are unavailable. On eager steps of at
least `COPY_ENGINE_MIN_TOKENS` tokens the two Ulysses all-to-all exchanges, and with
`additional_config={"int8_reduce": true}` the MoE output's token reduce-scatter,
move as SDMA pushes into the peers' receive buffers (`sdma_exchange`) instead of
RCCL collectives. They use no compute units,
so the GEMMs beside them keep all of them, and the consuming kernels wait for the
peers' flags themselves:

* QKV: the QKV weight copy holds the ranks' column blocks in ring order from the
  next rank, so the projection runs as two GEMMs, the peers' blocks first, which
  are pushed while the rank's own block is projected. Steps with fewer than
  `_PIPE_MIN_ROWS` rows per rank project once and run the O-gate GEMM while the
  QKV pushes are in flight; otherwise it runs while the O pushes are.
* MoE (`int8_reduce`): the expert finalize writes each row as INT8 with one scale
  per `RS_GROUP` values straight into the send buffer, and the receiver sums the
  ranks' rows in float32. Between two layers the rows leave in two halves, and the
  next layer's boundary norm and QKV projection run per half as each half lands
  (`PendingReduce`).

The QKV and O-gate weight copies are separate (no fused QKV-gate copy), so the
FP8 `qkv_proj` weight is not aliased into them.

The buffers are sized for `max_num_batched_tokens` at load. An exchange kind's
send and receive buffers are rewritten only by its next exchange, a layer later;
the layer's MoE input all-gathers order that after every rank's reads.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from . import ulysses_sp as usp
from .ops import fp8_a2a

if TYPE_CHECKING:
    from .model import UlyssesShard
    from .sdma_exchange import SdmaExchange

logger = init_logger(__name__)

_PIPE_MIN_ROWS = 2048
RS_GROUP = 64


class CopyEngine:
    """The copy-engine exchanges and send buffers of a model's Ulysses steps of
    up to `max_tokens` tokens; `qkv_cols` / `o_cols`: one rank's attention
    columns; `int8_reduce`: with the MoE reduce-scatter of INT8 rows."""

    def __init__(
        self,
        max_tokens: int,
        qkv_cols: int,
        o_cols: int,
        head_dim: int,
        hidden: int,
        int8_reduce: bool = False,
    ) -> None:
        from .sdma_exchange import SdmaExchange, SdmaLinks

        group = get_tp_group()
        self.rank, self.world = group.rank_in_group, group.world_size
        self.max_tokens = max_tokens
        rows = -(-max_tokens // self.world) * self.world
        links = SdmaLinks(group)

        def kind(row_bytes: int) -> tuple["SdmaExchange", torch.Tensor]:
            sends: list[torch.Tensor] = []
            links.step(
                lambda: sends.append(
                    torch.empty(rows * row_bytes, dtype=torch.uint8, device="cuda")
                )
            )
            return SdmaExchange(links, rows * row_bytes), sends[0]

        self.qkv, self.qkv_send = kind(fp8_a2a.row_bytes(qkv_cols, head_dim))
        self.o, self.o_send = kind(fp8_a2a.row_bytes(o_cols, head_dim))
        self._moe = kind(fp8_a2a.row_bytes(hidden, RS_GROUP)) if int8_reduce else None
        logger.info(
            "Muse Spark Ulysses copy-engine exchanges ready (SDMA engine per peer %s).",
            {p: e.bit_length() - 1 for p, e in links.engines.items()},
        )

    @property
    def reduces(self) -> bool:
        """Whether the MoE reduce-scatter runs here (else on RCCL, in BF16)."""
        return self._moe is not None

    @property
    def moe(self) -> "SdmaExchange":
        assert self._moe is not None
        return self._moe[0]

    @property
    def moe_send(self) -> torch.Tensor:
        assert self._moe is not None
        return self._moe[1]

    def covers(self, num_tokens: int) -> bool:
        return usp.COPY_ENGINE_MIN_TOKENS <= num_tokens <= self.max_tokens


def _wait(exchange: "SdmaExchange", world: int) -> fp8_a2a.EpochWait:
    return fp8_a2a.EpochWait(exchange.flags, exchange.epoch, exchange.rank, world)


def _shift(world: int) -> int:
    """Where the next rank's QKV block sits in the ring-ordered layout."""
    return (get_tp_group().rank_in_group + 1) % world


def _ce(shard: "UlyssesShard") -> CopyEngine:
    assert shard.copy_engine is not None
    return shard.copy_engine


def pipelined(shard: "UlyssesShard") -> bool:
    """Whether the step's QKV projection pushes its blocks as they are done."""
    return shard.copy_engine is not None and shard.rows >= _PIPE_MIN_ROWS


def tokens_to_heads(
    ys: torch.Tensor,
    cols: int,
    shard: "UlyssesShard",
    head_dim: int,
    beside: Callable[[], object] | None = None,
) -> torch.Tensor:
    """`usp.a2a_tokens_to_heads` of the ring-ordered QKV projection `ys`. `beside`
    runs once the pushes are queued (copy-engine steps) or before the exchange."""
    world, rows = shard.world, shard.rows
    ce = shard.copy_engine
    if ce is None:
        send = fp8_a2a.quant_pack(ys, world, rows, head_dim, group_shift=_shift(world))
        recv = torch.empty_like(send)
        if beside is not None:
            beside()
        dist.all_to_all_single(recv, send, group=get_tp_group().device_group)
        return fp8_a2a.dequant_unpack(
            recv.view(1, world * rows, -1), shard.num_tokens, cols, head_dim, ys.dtype
        )
    nbytes = fp8_a2a.row_bytes(cols, head_dim)
    send = ce.qkv_send[: world * rows * nbytes].view(world, rows, nbytes)
    fp8_a2a.quant_pack(ys, world, rows, head_dim, send, _shift(world))
    ce.qkv.begin()
    gate = ce.qkv.gate()
    for p in ce.qkv.peers:
        ce.qkv.push(p, send[p], ce.rank * rows * nbytes, gate)
    if beside is not None:
        logger.info_once(
            "Muse Spark Ulysses O-gate GEMM runs during the QKV copy-engine pushes.",
            scope="process",
        )
        beside()
    return _unpack_qkv(ce, send, cols, shard, head_dim, ys.dtype)


def _unpack_qkv(
    ce: CopyEngine,
    send: torch.Tensor,
    cols: int,
    shard: "UlyssesShard",
    head_dim: int,
    dtype: torch.dtype,
    chunk_rows: int = 0,
) -> torch.Tensor:
    world, rows = shard.world, shard.rows
    recv = ce.qkv.buffer[: send.numel()].view(world, rows, -1)
    recv[ce.rank].copy_(send[ce.rank])
    return fp8_a2a.dequant_unpack(
        recv.view(1, world * rows, -1),
        shard.num_tokens,
        cols,
        head_dim,
        dtype,
        _wait(ce.qkv, world),
        chunk_rows,
    )


def qkv_pipelined(
    xq: usp.FP8Weight,
    w: usp.FP8Weight,
    out_dtype: torch.dtype,
    cols: int,
    shard: "UlyssesShard",
    head_dim: int,
) -> torch.Tensor:
    """`tokens_to_heads(gemm(xq, w), ...)` as two GEMMs: the peers' blocks of the
    ring-ordered weight `w`, packed and pushed, then this rank's own block."""
    logger.info_once(
        "Muse Spark Ulysses QKV projection pushes the peers' blocks before its own "
        "block is projected.",
        scope="process",
    )
    ce = _ce(shard)
    world, rows = shard.world, shard.rows
    nbytes = fp8_a2a.row_bytes(cols, head_dim)
    send = ce.qkv_send[: world * rows * nbytes].view(world, rows, nbytes)
    peers = (world - 1) * cols
    y = usp.gemm(xq, (w[0][:peers], w[1][:, :peers]), out_dtype)
    fp8_a2a.quant_pack(y, world - 1, rows, head_dim, send, _shift(world))
    ce.qkv.begin()
    gate = ce.qkv.gate()
    for p in ce.qkv.peers:
        ce.qkv.push(p, send[p], ce.rank * rows * nbytes, gate)
    y = usp.gemm(xq, (w[0][peers:], w[1][:, peers:]), out_dtype)
    fp8_a2a.quant_pack(y, 1, rows, head_dim, send, ce.rank)
    return _unpack_qkv(ce, send, cols, shard, head_dim, out_dtype)


class ChunkedQKV:
    """The QKV exchange fed per half of the rows (`add`) as the projection of each
    half is done, finished by `finish`."""

    def __init__(self, shard: "UlyssesShard", cols: int, head_dim: int) -> None:
        self.shard, self.cols, self.head_dim = shard, cols, head_dim
        self.ce = ce = _ce(shard)
        world, rows = shard.world, shard.rows
        self.nbytes = fp8_a2a.row_bytes(cols, head_dim)
        self.send = ce.qkv_send[: world * rows * self.nbytes].view(
            world, rows, self.nbytes
        )
        ce.qkv.begin()

    def add(self, c: int, h: int, y: torch.Tensor) -> None:
        """Rows `[c * h, (c + 1) * h)` of this rank's ring-ordered projection `y`."""
        ce, shard, nbytes = self.ce, self.shard, self.nbytes
        fp8_a2a.quant_pack(
            y,
            shard.world,
            shard.rows,
            self.head_dim,
            self.send,
            _shift(shard.world),
            c * h,
            h,
        )
        gate = ce.qkv.gate()
        offset = (ce.rank * shard.rows + c * h) * nbytes
        for p in ce.qkv.peers:
            ce.qkv.push(p, self.send[p, c * h : (c + 1) * h], offset, gate, c)

    def finish(self, h: int, dtype: torch.dtype) -> torch.Tensor:
        qkv = _unpack_qkv(
            self.ce, self.send, self.cols, self.shard, self.head_dim, dtype, h
        )
        _clear_chunk_flags(self.ce.qkv, self.shard.world)
        return qkv


def _clear_chunk_flags(exchange: "SdmaExchange", world: int) -> None:
    """Zero the second chunk's flags after their last consumer. Only chunked
    exchanges write them, so an old epoch could otherwise match again after the
    epochs wrap. The next exchange of the kind comes after a collective, so no
    peer writes them before this runs."""
    exchange.flags[world : 2 * world].zero_()


def heads_to_tokens_packed(
    y: torch.Tensor, shard: "UlyssesShard", head_dim: int
) -> tuple[torch.Tensor, fp8_a2a.EpochWait | None]:
    """`usp.a2a_heads_to_tokens_packed`, and the wait its consumer must pass to
    the unpacking kernel (None after RCCL)."""
    ce = shard.copy_engine
    if ce is None:
        return usp.a2a_heads_to_tokens_packed(y, shard, head_dim), None
    world, rows = shard.world, shard.rows
    nbytes = fp8_a2a.row_bytes(y.shape[1], head_dim)
    send = ce.o_send[: world * rows * nbytes].view(1, world * rows, nbytes)
    fp8_a2a.quant_pack(y, 1, world * rows, head_dim, send)
    send = send.view(world, rows, nbytes)
    ce.o.begin()
    gate = ce.o.gate()
    for p in ce.o.peers:
        ce.o.push(p, send[p], ce.rank * rows * nbytes, gate)
    recv = ce.o.buffer[: send.numel()].view(world, rows, nbytes)
    recv[ce.rank].copy_(send[ce.rank])
    return recv, _wait(ce.o, world)


def rs_send_buffer(shard: "UlyssesShard", hidden: int) -> torch.Tensor:
    """The `[W * rows, row_bytes]` send buffer the MoE finalize packs its INT8
    rows into (`muse_moe_runner.packed_moe_output`); rows past the step's tokens
    are zero."""
    ce = _ce(shard)
    rows = shard.rows * shard.world
    send = ce.moe_send[: rows * fp8_a2a.row_bytes(hidden, RS_GROUP)].view(rows, -1)
    if rows > shard.num_tokens:
        send[shard.num_tokens :].zero_()
    return send


def _push_rows(shard: "UlyssesShard", send: torch.Tensor, chunks: int) -> None:
    ce = _ce(shard)
    world, rows = shard.world, shard.rows
    nbytes = send.shape[-1]
    send = send.view(world, rows, nbytes)
    ce.moe.begin()
    gate = ce.moe.gate()
    h = rows // chunks
    for p in ce.moe.peers:
        for c in range(chunks):
            offset = (ce.rank * rows + c * h) * nbytes
            ce.moe.push(p, send[p, c * h : (c + 1) * h], offset, gate, c)


def _recv_rows(shard: "UlyssesShard", send: torch.Tensor) -> torch.Tensor:
    ce = _ce(shard)
    return ce.moe.buffer[: send.numel()].view(shard.world, shard.rows, -1)


def reduce_scatter(
    send: torch.Tensor,
    shard: "UlyssesShard",
    hidden: int,
    dtype: torch.dtype,
    quant: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """The sum over ranks of the packed MoE rows `send` (`rs_send_buffer`) on this
    rank's token shard: `[rows, hidden]` of `dtype`, or with `quant` the per-token
    FP8 rows and scales."""
    logger.info_once(
        "Muse Spark Ulysses MoE reduce-scatter: copy-engine pushes of INT8 rows.",
        scope="process",
    )
    ce = _ce(shard)
    _push_rows(shard, send, 1)
    own = send.view(shard.world, shard.rows, -1)
    return fp8_a2a.sum_groups(
        _recv_rows(shard, send),
        own,
        ce.rank,
        hidden,
        RS_GROUP,
        dtype,
        quant,
        _wait(ce.moe, shard.world),
    )


def unpool_fp8(
    unpooler: torch.nn.Module, xq: torch.Tensor, xs: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """The FP8 unpooler on per-token FP8 rows (the summing kernel's output)."""
    # Some FP8 linear kernels keep the `[K, N]` view of the `[N, K]` weight.
    w = unpooler.weight.data
    w = w if w.is_contiguous() else w.t()
    return usp.gemm((xq, xs), (w, unpooler.weight_scale.data.view(1, -1)), dtype)


def chains(shard: "UlyssesShard") -> bool:
    """Whether the step's MoE reduce-scatter can leave as a `PendingReduce`."""
    return (
        shard.copy_engine is not None
        and shard.chain_next
        and shard.rows % 2 == 0
        and shard.rows * shard.world == shard.num_tokens
    )


@dataclass
class PendingReduce:
    """A MoE reduce-scatter in flight as two row halves (`start_chunked_reduce`);
    `reduce(c)` sums half `c` once its flags land and applies the FP8 unpooler."""

    shard: "UlyssesShard"
    send: torch.Tensor
    hidden: int
    epoch: int
    unpooler: torch.nn.Module
    dtype: torch.dtype

    @property
    def half(self) -> int:
        return self.shard.rows // 2

    @property
    def rows(self) -> int:
        return self.shard.rows

    def reduce(self, c: int) -> torch.Tensor:
        ce, world, h = _ce(self.shard), self.shard.world, self.half
        flags = ce.moe.flags[c * world : (c + 1) * world]
        xq, xs = fp8_a2a.sum_groups(
            _recv_rows(self.shard, self.send),
            self.send.view(world, self.rows, -1),
            ce.rank,
            self.hidden,
            RS_GROUP,
            self.dtype,
            True,
            fp8_a2a.EpochWait(flags, self.epoch, ce.rank, world),
            (c * h, (c + 1) * h),
        )
        if c == 1:
            _clear_chunk_flags(ce.moe, world)
        return unpool_fp8(self.unpooler, xq, xs, self.dtype)


def start_chunked_reduce(
    send: torch.Tensor,
    shard: "UlyssesShard",
    hidden: int,
    unpooler: torch.nn.Module,
    dtype: torch.dtype,
) -> PendingReduce:
    """`reduce_scatter(..., quant=True)` and the unpooler, pushed as two row halves
    per peer and summed by the consumer (`PendingReduce.reduce`)."""
    logger.info_once(
        "Muse Spark Ulysses MoE reduce-scatter leaves in two row halves; the next "
        "layer's boundary norm and QKV projection run per half.",
        scope="process",
    )
    _push_rows(shard, send, 2)
    return PendingReduce(shard, send, hidden, _ce(shard).moe.epoch, unpooler, dtype)
