# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable TP-local KDA0 pre-convolution rows for replicated token IDs."""

import os
from typing import NamedTuple

import torch

from vllm.logger import init_logger

from .embedding import embed_panel, target_table
from .peer import tp_agree

logger = init_logger(__name__)

_VOCAB = 163840
_WIDTH = 6288


def _identity(t):
    version = None if t.is_inference() else t._version
    return id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, version


class DenseLookup(NamedTuple):
    """Bound before KV profiling. The model's weights must remain immutable."""

    table: torch.Tensor
    sources: tuple
    key: object

    def embed(self, step, first, embedding, ids):
        head = first.dense_head
        if (
            head is None
            or head.dense_exit is not self.key
            or not head.takes_dense(step)
        ):
            return None
        emb = target_table(ids, embedding, first.runner)
        if emb is None or first.paired_dense is None:
            return None
        inputs = (emb, first.layer.input_layernorm.weight, first.paired_dense[2].data)
        if tuple(map(_identity, inputs)) != self.sources:
            return None
        receipts = getattr(first.runner, "early_lse_words", None)
        if receipts is not None:
            return embed_panel(ids, emb, first.runner.epoch, self.table, receipts)
        return embed_panel(ids, emb, first.runner.epoch, self.table)


def _warm(stream):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.dense_prime import kernels

    norm, project = kernels()
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        norm(0, 0, 0, 0, 0, stream=stream)
        project(0, 0, 0, stream=stream)
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old
    return norm, project


def _project(emb, norm_w, weight):
    import flydsl.expr as fx

    from vllm.models.kimi_k3.amd.specialized_decode.mono.dense_prime import BATCH
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    stream = torch.cuda.current_stream(emb.device)
    norm, project = _warm(stream)
    wrapped = fx.Stream(stream)
    if _VOCAB % BATCH or BATCH % 128:
        raise ValueError("Expected complete eight-token panels")
    # NaN fill turns a missing row or an incomplete tile into setup failure.
    table = emb.new_full((_VOCAB, _WIDTH), float("nan"))
    block = emb.new_empty((BATCH, 7168))
    x = torch.empty_like(block)
    receipt = emb.new_zeros((_VOCAB,), dtype=torch.int32)

    def chunk(src, dst, stamp):
        _run_compiled(
            norm,
            src.data_ptr(),
            norm_w.data_ptr(),
            block.data_ptr(),
            x.data_ptr(),
            stamp.data_ptr(),
            wrapped,
        )
        _run_compiled(project, x.data_ptr(), weight.data_ptr(), dst.data_ptr(), wrapped)

    # No capture or live model scratch. One stream orders every reuse of x.
    for start in range(0, _VOCAB, BATCH):
        chunk(emb[start:], table[start:], receipt[start:])
    checks = [(receipt == 1).all()]
    for part in table.split(BATCH):
        checks.append(torch.isfinite(part).all() & (part[:, -4:] == 0).all())
    if not bool(torch.stack(checks).all()):
        raise ValueError("Incomplete or invalid KDA0 projection table")

    # Repeat a boundary sample at all eight token positions and across the
    # final, half-full 32-row output tile. Also warm the actual graph gather
    # on a private epoch, including its final 144-element masked vector.
    ids = emb.new_tensor(
        [0, BATCH - 1, BATCH, 1039, 77777, 160001, _VOCAB - 2, _VOCAB - 1],
        dtype=torch.int32,
    )
    order = torch.cat(
        [ids.roll(i) for i in range(8)] + [ids[i : i + 1].expand(8) for i in range(8)]
    ).repeat(BATCH // 128)
    rotated = emb.index_select(0, order)
    compare = torch.full_like(table[:BATCH], float("nan"))
    flags = torch.zeros_like(receipt[:BATCH])
    chunk(rotated, compare, flags)
    epoch = torch.zeros_like(receipt[:1])
    hidden, panel = embed_panel(ids, emb, epoch, table)
    if (
        not bool((flags == 1).all())
        or not _same(block, rotated)
        or not _same(compare, table.index_select(0, order))
        or not _same(hidden, rotated[:8])
        or not _same(panel, compare[:8])
        or epoch.item() != 1
    ):
        raise ValueError("KDA0 embedding, permutation or panel validation failed")
    return table


def _same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _prepare(first, embedding):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .runs import compile_run

    runner = first.runner
    key = first.dense_head.dense_exit
    if (
        key != run.dense_grid_key(run._dense_entry())
        or not first.first
        or first.width != 8
        or first.layer.layer_idx != 0
        or runner.world != 8
        or torch.cuda.is_current_stream_capturing()
        or os.getenv("COMPILE_ONLY") == "1"
    ):
        raise ValueError("Expected the checked dense C1 graph before capture")
    probe = runner.epoch.new_zeros((8,))
    emb = target_table(probe, embedding, runner)
    if emb is None:
        raise ValueError("Expected the original replicated BF16 embedding")
    norm = first.layer.input_layernorm.weight
    weight = first.paired_dense[2].for_weight(first.input_weight())
    inputs = emb, norm, weight
    if (
        norm.shape != (7168,)
        or norm.dtype != torch.bfloat16
        or weight.numel() != 393 * 56 * 848
        or weight.dtype != torch.int32
        or any(
            t.device != emb.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in inputs
        )
    ):
        raise ValueError("Unexpected layer zero projection layout")
    compile_run(run, key, dense_lookup=True)
    sources = tuple(map(_identity, inputs))
    table = _project(*inputs)
    if tuple(map(_identity, inputs)) != sources:
        raise ValueError("KDA0 input weights changed during setup")
    return DenseLookup(table, sources, key)


def configure_lookup(first, embedding, cpu):
    """Only publish the table after every rank completes setup and validation."""
    ready = first.paired_dense is not None and first.dense_head is not None
    if not tp_agree(ready, cpu):
        return
    lookup = None
    try:
        lookup = _prepare(first, embedding)
    except Exception as exc:
        logger.warning("K31_DENSE_LOOKUP unavailable on this rank (%s)", exc)
    if tp_agree(lookup is not None, cpu):
        first.dense_lookup = lookup
        logger.info("K31_DENSE_LOOKUP admitted (1965 MiB per rank)")
    else:
        logger.warning("K31_DENSE_LOOKUP disabled on all ranks")
