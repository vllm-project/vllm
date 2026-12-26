# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local CuTe vocabulary gather: sharded table + framework TP all-reduce, or (target decode
head, K31_EMB_REPL) a replicated table with no all-reduce. K31_EMB_REPL is read when the
decode head is built, so changing it needs a server restart.

Replicated mode (K31_EMB_REPL, default on; K31_EMB_REPL=0 opts out; k31-gb300 SERVEGAP-4):
only the target's specialized decode head (runtime/decode.py) asks for it with
replicate=True; every other PreparedEmbedding (e.g. the drafter's) keeps the sharded
table. Every rank then holds the full table (the vocab shards all-gathered once when the
decode head is built, ~2.3 GB/rank at TP32) and gathers the row locally, with no
all-reduce. Bitwise equal to the stock path: the all-reduce sums one owner row with zeros
(exact; -0 becomes +0), and the replicated table is canonicalized once (+0.0 added, which
maps -0 to +0 and leaves every other value unchanged). Removes the head's embedding
all-reduce (two-shot, ~8 us serial before layer 0 in the served composite, sgl3-ab1
profile). Off when K31_EMBED_HOST moves the table to host memory, and at TP1."""

import builtins
import os
from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from .host import architecture, fake
from .primitives import launch

logger = init_logger(__name__)


class EmbeddingGather:
    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, (7, args[0].shape[0], 1), 128, pdl=False)

    @cute.kernel
    def kernel(self, args):
        ids, weight, out, start, vocab = args[0:5]
        lane, _, _ = cute.arch.thread_idx()
        tile, token, _ = cute.arch.block_idx()
        token_id = c.Int64(ids[token])
        row, column = token_id - start, tile * 1024 + lane * 8
        values = cute.make_rmem_tensor((8,), c.BFloat16)
        values.fill(c.BFloat16(0))
        if (token_id >= 0) & (token_id < vocab) & (row >= 0) & (row < weight.shape[0]):
            source = weight.iterator + row * 7168 + column
            cute.autovec_copy(cute.make_tensor(source, cute.make_layout((8,))), values)
        destination = out.iterator + token * 7168 + column
        cute.autovec_copy(values, cute.make_tensor(destination, cute.make_layout((8,))))


@cache
def compile_gather(dtype, shard, arch):
    batch = cute.sym_int32()
    args: tuple = (fake((batch,), None, dtype, dtype.itemsize), fake((shard, 7168)))
    args += (fake((batch, 7168)), c.Int64(0), c.Int64(0))
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    options = f"--gpu-arch={arch} --enable-tvm-ffi"
    return cute.compile(EmbeddingGather(), *args, stream, options=options)


class PreparedEmbedding:
    def __init__(self, embedding, tp, rank, replicate: bool = False):
        weight = embedding.weight
        # The gather moves 7 x 1024 BF16 columns of contiguous rows.
        if weight.dim() != 2 or weight.shape[1] != 7168 or not weight.is_contiguous():
            raise ValueError(
                f"embedding shard must be a contiguous [V, 7168] tensor, got "
                f"{tuple(weight.shape)}"
            )
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"embedding shard must be BF16, got {weight.dtype}")
        self.group, self.weight = get_tp_group(), weight.detach()
        self.start, self.vocab = rank * weight.shape[0], embedding.org_vocab_size
        with torch.accelerator.device_index(weight.device.index):
            arch, ids = architecture(weight.device), (torch.int32, torch.int64)
            self.kernels = {t: compile_gather(t, weight.shape[0], arch) for t in ids}
            self.full = None
            if replicate and tp > 1:
                self.full = torch.empty(
                    (weight.shape[0] * tp, weight.shape[1]),
                    dtype=weight.dtype,
                    device=weight.device,
                )
                self.refresh()
                self.kernels_full = {
                    t: compile_gather(t, self.full.shape[0], arch) for t in ids
                }
                logger.info_once(
                    "K31_EMB_REPL: replicated embedding table %s = %.2f GiB/rank "
                    "(allocated %.2f GiB after the build)",
                    tuple(self.full.shape),
                    self.full.numel() * self.full.element_size() / 2**30,
                    torch.cuda.memory_allocated(weight.device) / 2**30,
                )

    def refresh(self):
        """(Re)build the replicated table from the shards (after load or a reload)."""
        if self.full is None:
            return
        torch.distributed.all_gather_into_tensor(
            self.full, self.weight.contiguous(), group=self.group.device_group
        )
        self.full.add_(0.0)  # -0 -> +0, as the all-reduce's sum with zeros gives

    def run(self, ids, out):
        if ids.dim() != 1 or ids.dtype not in self.kernels:
            raise ValueError(
                f"token ids must be 1-D int32/int64, got {ids.dtype} {tuple(ids.shape)}"
            )
        if out.shape != (ids.shape[0], 7168) or not out.is_contiguous():
            raise ValueError(
                f"embedding output must be contiguous [{ids.shape[0]}, 7168]"
            )
        if self.full is not None:
            self.kernels_full[ids.dtype](ids, self.full, out, 0, self.vocab)
            # Engagement marker for the k31 A/B harness (hb_gb installs the builtin);
            # a no-op otherwise (one host-side attribute lookup).
            marker = getattr(builtins, "hb_engaged", None)
            if marker is not None:
                marker("K31_EMB_REPL replicated gather")
            return out
        self.kernels[ids.dtype](ids, self.weight, out, self.start, self.vocab)
        reduced = self.group.all_reduce(out)
        if reduced is not out:
            out.copy_(reduced)
        return out


def replicate_embedding() -> bool:
    """K31_EMB_REPL for the target decode head: on unless K31_EMB_REPL is set to
    something other than 1/true, and off when K31_EMBED_HOST keeps the table in host
    memory. Logs the mode once."""
    v = os.environ.get("K31_EMB_REPL", "1").strip().lower()
    host = os.environ.get("K31_EMBED_HOST", "0") not in ("", "0")
    on = v in ("1", "true") and not host
    logger.info_once(
        "K31_EMB_REPL: %s (K31_EMB_REPL=%r, K31_EMBED_HOST=%s)",
        "on" if on else "off", v, host,
    )
    return on
