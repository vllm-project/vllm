# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_DENSE_NF12=1``: a lossless NF12 copy of the layer-zero dense gate/up
for the joined lookup launch (dense layer 0, KDA 1 and 2, DSA 3 projection).

The copy uses runtime/nf12_stack.py's codec with one base a row: one base a 16-row
task would escape 0.9% of the layer-zero fragments (up to 519 a task), one base a
row 0.07% (at most 23 a task, CAP 48). Each rank packs its own tiled (8448, 7168)
shard on the CPU and checks that the kernel's decode rebuilds every BF16 operand bit
for bit (``nf12_stack.decode_gu``). The tiled BF16 matrix stays: dense_pair and the
unjoined fallback read it. Only the private row 0 of the joined lookup descriptor
table points at the copy (``DenseNF12.redirect`` at capture). 91,373,568 B a rank.
"""

import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.logger import init_logger

from . import tiled
from .peer import tp_agree

if TYPE_CHECKING:
    from ..mono.run import RunBuild

logger = init_logger(__name__)

SHAPE = (8448, 7168)


class DenseNF12(NamedTuple):
    base: "RunBuild"
    key: "RunBuild"
    source: tiled._K2Ref
    data: torch.Tensor

    def redirect(self, joined, rows):
        """Validate row 0 created by DenseEntry.prepend at capture; swap its gate/up."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        at = run.ROW_FIELDS.index
        device = self.data.device
        first: Any = rows[0] if rows else None
        if (
            joined is not self.base
            or len(rows) != 4
            or len(first) != run.ROW_WORDS
            or first[at("slot")]
            or first[at("bw")]
            or first[at("skip_k1")]
            or first[at("w_sgu")] != self.source.check(device)
        ):
            raise RuntimeError("Dense NF12 layer-zero row changed")
        first[at("w_sgu")] = self.data.data_ptr()
        return self.key


def _prepare(first):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import dense, run

    from . import nf12_stack
    from .runs import compile_run

    head = first.dense_head
    runner = first.runner
    base = head.dense_exit
    if (
        base is not first.dense_lookup.key
        or base != run.dense_grid_key(run._dense_entry())
        or runner.world != 8
        or not 0 <= runner.rank < 8
        or head.width != 8
        or head.dense_nf12 is not None
        or not first.first
        or first.width != 8
        or first.dense_tail is None
        or os.getenv("COMPILE_ONLY") == "1"
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Expected the admitted TP8 BF16 dense lookup before capture")
    key = replace(base, dense_nf12=1)
    compile_run(run, key, dense_lookup=True)
    device = runner.epoch.device
    source = tiled._K2Ref.retain(first.dense_tail[1]["w_gu"], SHAPE, device)
    host = source.tensor.detach().cpu()
    buf, count, _ = nf12_stack.pack_gu(host, SHAPE)
    if buf is None:
        raise ValueError(f"a layer-zero gate/up task has {int(count.max())} escapes")
    if buf.numel() != dense.NF_BYTES or not torch.equal(
        nf12_stack.decode_gu(buf, SHAPE).view(torch.int16), host.view(torch.int16)
    ):
        raise AssertionError("NF12 layer-zero gate/up decode differs from BF16")
    return DenseNF12(base, key, source, buf.to(device))


def configure(first, cpu):
    """Called once after all ranks have admitted the ordinary lookup."""
    if not tp_agree(os.getenv("K31_DENSE_NF12") == "1", cpu):
        return
    candidate = None
    try:
        candidate = _prepare(first)
    except Exception as exc:
        logger.warning("K31_DENSE_NF12 unavailable on this rank (%s)", exc)
    if tp_agree(candidate is not None, cpu):
        assert candidate is not None
        first.dense_head.dense_nf12 = candidate
        logger.info(
            "K31_DENSE_NF12 enabled on the layer-zero gate/up (%.1f MiB per rank)",
            candidate.data.numel() / 2**20,
        )
    else:
        logger.warning("K31_DENSE_NF12 disabled on all ranks")
