# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional C1 target embedding lookup and step-start operation."""

import os
from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton


@triton.jit(debug=True)
def _embed_begin(
    ids,
    table,
    dst,
    epoch,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    projection=None,
    out=None,
    receipts=None,
    NWORDS: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(epoch, (tl.load(epoch).to(tl.int64) + 1).to(tl.int32))
    row = pid // (7168 // BLOCK)
    token = tl.load(ids + row)
    valid = (token >= 0) & (token < N)
    tl.device_assert(valid, "Kimi C1 embedding index outside vocabulary")
    token = tl.where(valid, token, 0)
    lane = tl.arange(0, BLOCK)
    # The clear covers X (one tile), LSE (13), or the adjacent X and
    # native LSE ranges (14). All 224 workgroups retire before the joins.
    if receipts is not None:
        tl.static_assert(NWORDS % BLOCK == 0 and NWORDS <= 8 * 7168)
        if pid < NWORDS // BLOCK:
            tl.store(receipts + pid * BLOCK + lane, 0)
    col = pid % (7168 // BLOCK) * BLOCK + lane
    vector = tl.load(table + token * 7168 + col)
    tl.store(dst + pid * BLOCK + lane, vector)
    if projection is not None:
        projected = tl.load(projection + token * 6288 + col, mask=col < 6288, other=0)
        tl.store(out + row * 6288 + col, projected, mask=col < 6288)


@dataclass(eq=False)
class Eager:
    """K31_EAGER_EMBED=1: the FULL C1 target graph is captured without its
    first kernel. This step-start launch (embedding rows, optional dense
    projection panel, epoch increment, receipt clear) runs eagerly on the same
    stream before each replay, into the graph-owned outputs it retains, and
    the verify-ID combine (levers.verify_ids) can carry it in the same launch.
    Same operands, same kernel body, same order on the stream."""

    ids: torch.Tensor
    table: torch.Tensor
    dst: torch.Tensor
    epoch: torch.Tensor
    projection: torch.Tensor | None
    out: torch.Tensor | None
    receipts: torch.Tensor | None
    grid: int
    desc: object = None
    # Within run_fullgraph, before the replay: a launch may carry this step
    # start (armed) and then marks it done.
    armed: bool = False
    done: bool = False

    @property
    def nwords(self) -> int:
        return 0 if self.receipts is None else self.receipts.numel()

    def launch(self) -> None:
        _embed_begin[(self.grid,)](
            self.ids,
            self.table,
            self.dst,
            self.epoch,
            self.table.shape[0],
            256,
            self.projection,
            self.out,
            receipts=self.receipts,
            NWORDS=self.nwords,
            num_warps=1,
        )


# The FULL target graph captured without its embedding, per device.
_eager: dict[torch.device, Eager] = {}


def eager_enabled() -> bool:
    return os.getenv("K31_EAGER_EMBED", "0") == "1"


def _full_capture() -> bool:
    """The FULL target capture: capturing, forward context not PIECEWISE (the
    FULL graph is captured with runtime mode NONE)."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return (
        torch.cuda.is_current_stream_capturing()
        and is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    )


def eager_for(device) -> Eager | None:
    return _eager.get(torch.device("cuda", torch.device(device).index or 0))


def reset_eager(device) -> None:
    _eager.pop(torch.device("cuda", torch.device(device).index or 0), None)


def _start(ids, table, dst, epoch, grid, projection=None, out=None, receipts=None):
    if eager_enabled() and _full_capture():
        # Retained here: the graph pool keeps both outputs while it lives.
        key = torch.device("cuda", dst.device.index or 0)
        _eager[key] = Eager(ids, table, dst, epoch, projection, out, receipts, grid)
        return
    _embed_begin[(grid,)](
        ids,
        table,
        dst,
        epoch,
        table.shape[0],
        256,
        projection,
        out,
        receipts=receipts,
        NWORDS=0 if receipts is None else receipts.numel(),
        num_warps=1,
    )


def embed_begin(ids, table, epoch, receipts=None):
    block = 256
    dst = table.new_empty((8, 7168))
    _start(ids, table, dst, epoch, 8 * 7168 // block, receipts=receipts)
    return dst


def embed_panel(ids, table, epoch, projection, receipts=None):
    # This graph owns both outputs. The table is immutable across captures.
    dst = table.new_empty((8, 7168))
    panel = projection.new_empty((8, 6288))
    _start(ids, table, dst, epoch, 224, projection, panel, receipts)
    return dst, panel


def target_table(ids, embedding, runner):
    """Only the unmodified replicated BF16 target with a plain mono epoch."""
    table = getattr(embedding, "_sd_full_weight", None)
    epoch = runner.epoch
    if (
        runner.akr_k1 is not None
        or runner.akr_k2 is not None
        or runner.dcp != 1
        or runner.num_spec != 7
        or ids.shape != (8,)
        or ids.dtype != torch.int32
        or not ids.is_contiguous()
        or not ids.is_cuda
        or table is None
        or getattr(embedding, "_sd_lookup", None) is not embedding.forward
        or embedding._forward_pre_hooks
        or embedding._forward_hooks
        or table.shape != (163840, 7168)
        or table.dtype != torch.bfloat16
        or not table.is_contiguous()
        or table.device != ids.device
        or epoch.shape != (1,)
        or epoch.device != ids.device
        or epoch.dtype != torch.int32
    ):
        return None
    return table


def try_embed(ids, embedding, runner):
    table = target_table(ids, embedding, runner)
    if table is None:
        return None
    return embed_begin(
        ids, table, runner.epoch, getattr(runner, "early_lse_words", None)
    )
