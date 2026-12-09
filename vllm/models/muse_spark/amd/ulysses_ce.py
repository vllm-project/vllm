# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy-engine exchanges for the Ulysses prefill (`ulysses_sp`) on ROCm.

Part of `additional_config={"ulysses_prefill": "full"}` on ROCm; the exchanges
fall back to RCCL when the copy engines are unavailable. On eager steps of at least
`COPY_ENGINE_MIN_TOKENS` tokens the MoE output's token reduce-scatter moves as SDMA
pushes into the peers' receive buffers (`sdma_exchange`) instead of an RCCL
collective: the expert finalize writes each row as INT8 with one scale per
`RS_GROUP` values straight into the send buffer, and the receiver's summing kernel
waits for the peers' flags itself and sums the ranks' rows in float32. The pushes
use no compute units.

The buffers are sized for `max_num_batched_tokens` at load. The send and receive
buffers are rewritten only by the next exchange, a layer later; the layer's MoE
input all-gathers order that after every rank's reads.
"""

from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from . import ulysses_sp as usp
from .ops import fp8_a2a

if TYPE_CHECKING:
    from .model import UlyssesShard
    from .sdma_exchange import SdmaExchange

logger = init_logger(__name__)

RS_GROUP = 64


class CopyEngine:
    """The copy-engine exchanges and send buffers of a model's Ulysses steps of
    up to `max_tokens` tokens; `hidden`: the MoE output's width."""

    def __init__(self, max_tokens: int, hidden: int) -> None:
        from .sdma_exchange import SdmaExchange, SdmaLinks

        group = get_tp_group()
        self.rank, self.world = group.rank_in_group, group.world_size
        self.max_tokens = max_tokens
        rows = -(-max_tokens // self.world) * self.world
        links = SdmaLinks(group)
        nbytes = rows * fp8_a2a.row_bytes(hidden, RS_GROUP)
        sends: list[torch.Tensor] = []
        links.step(
            lambda: sends.append(torch.empty(nbytes, dtype=torch.uint8, device="cuda"))
        )
        self.moe = SdmaExchange(links, nbytes)
        self.moe_send = sends[0]
        logger.info(
            "Muse Spark Ulysses copy-engine exchanges ready (SDMA engine per peer %s).",
            {p: e.bit_length() - 1 for p, e in links.engines.items()},
        )

    def covers(self, num_tokens: int) -> bool:
        return usp.COPY_ENGINE_MIN_TOKENS <= num_tokens <= self.max_tokens


def _wait(exchange: "SdmaExchange", world: int) -> fp8_a2a.EpochWait:
    return fp8_a2a.EpochWait(exchange.flags, exchange.epoch, exchange.rank, world)


def _ce(shard: "UlyssesShard") -> CopyEngine:
    assert shard.copy_engine is not None
    return shard.copy_engine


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


def _push_rows(shard: "UlyssesShard", send: torch.Tensor) -> None:
    ce = _ce(shard)
    world, rows = shard.world, shard.rows
    nbytes = send.shape[-1]
    send = send.view(world, rows, nbytes)
    ce.moe.begin()
    gate = ce.moe.gate()
    for p in ce.moe.peers:
        ce.moe.push(p, send[p], ce.rank * rows * nbytes, gate)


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
    _push_rows(shard, send)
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
