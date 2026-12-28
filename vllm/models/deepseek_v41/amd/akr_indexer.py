# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `indexer`: the decode rows of DeepSeek-V4.1's MXFP4 top-512 indexer on
amd_kernels (`indexer.prepare_mxfp4_indexer_topk`). Route `prefill_topk`: the
prefill rows' top-512 over the stock scorer's logits on amd_kernels
(`indexer.mxfp4_prefill_topk`).

One entry scores the paged MXFP4 keys, selects the top 512 and writes the
sparse attention's ragged slot lists itself, which this layer then publishes as
its `_topk_ragged_cache` (the stock packer is skipped). The dense layers score
the whole context (the candidate source also writes its candidate blocks); the
candidate consumers score only the source's candidates. Prefill rows of the
same step stay on the stock op (`skip_decode`).

A layer stays stock when its longest row, `max_model_len / compress_ratio`
compressed entries (or `indexer_max_ctx`), exceeds the kernel's limit. Per
step: no uniform decode length, sharded decode rows or a row count the entry
declines run the stock op.
"""

from typing import Any

import torch

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import covered
from vllm.models.deepseek_v41.amd.akr_routes import (
    INDEXER_MAX_ENTRIES,
    MAX_ROWS,
    PREFILL_TOPK_MIN_ENTRIES,
    PREFILL_TOPK_MIN_ROWS,
    indexer_bound,
    indexer_rows_ok,
    prepared,
)

logger = init_logger(__name__)

TOPK = 512


class IndexerState:
    """`LayerState.indexer` of one index layer."""

    def __init__(self, topk, bound: int, candidates, write: bool) -> None:
        self.topk = topk  # the entry's handle, bound to this layer's bounds
        self.bound = bound
        self.consumer = candidates is not None and not write
        self.candidates = candidates
        self.buffers: Buffers | None = None


class Buffers:
    """Static outputs shared by every indexer layer of one device (the layers
    run one after another on one stream)."""

    def __init__(self, device: torch.device) -> None:
        i32 = torch.int32
        self.slots = torch.zeros(MAX_ROWS * TOPK, dtype=i32, device=device)
        self.indptr = torch.zeros(MAX_ROWS + 1, dtype=i32, device=device)
        self.lens = torch.zeros(MAX_ROWS, dtype=i32, device=device)
        self.scores: dict[int, torch.Tensor] = {}

    def scores_for(self, max_ctx: int) -> torch.Tensor | None:
        from amd_kernels.indexer import mxfp4_indexer_scores_cols

        cols = mxfp4_indexer_scores_cols(max_ctx)
        if cols is None:
            return None
        buf = self.scores.get(cols)
        if buf is None:
            buf = torch.empty(
                MAX_ROWS, cols, dtype=torch.float32, device=self.slots.device
            )
            self.scores[cols] = buf
        return buf


def dispatch(layer, index_q, index_q_scale, index_weights) -> bool:
    """Run this step's decode rows on the kernel where it serves. Returns
    whether the stock indexer op still has rows to do."""
    st = layer.akr.indexer
    if st is None:
        return True
    op = layer.indexer.indexer_op
    op.skip_decode = False
    if index_q_scale is None or not _run_decode(
        layer, st, index_q, index_q_scale, index_weights
    ):
        return True
    op.skip_decode = True
    md: Any = get_forward_context().attn_metadata
    return md[layer.indexer.k_cache.prefix].prefill is not None


def _run_decode(layer, st: IndexerState, q, q_scale, weights) -> bool:
    from amd_kernels.indexer import mxfp4_indexer_ragged

    md: Any = get_forward_context().attn_metadata
    if not isinstance(md, dict):
        return False
    imeta = md[layer.indexer.k_cache.prefix]
    native = imeta.decode_native
    row_ends = imeta.decode_row_lens
    if imeta.decode is None or row_ends is None or native is None:
        return False
    if imeta.decode_shard is not None:
        return False
    rows = row_ends.shape[0]
    next_n = native.next_n
    if (
        not 0 < rows <= MAX_ROWS
        or rows % next_n
        or not indexer_rows_ok(st.bound, rows, st.consumer)
        or not covered(st.topk.op, st.topk.blocker(q[:rows]))
    ):
        return False
    swa = md.get(layer.swa_cache_layer.prefix)
    comp = md.get(layer.compressed_cache_prefix)
    if (
        swa is None
        or comp is None
        or swa.is_valid_token is None
        or swa.num_decode_tokens != rows
    ):
        return False
    block_table = comp.block_table[: rows // next_n]
    if block_table.dtype != torch.int32 or block_table.stride(1) != 1:
        return False
    buffers = st.buffers
    assert buffers is not None
    ragged = mxfp4_indexer_ragged(
        slots=buffers.slots[: rows * TOPK],
        indptr=buffers.indptr[: rows + 1],
        lens=buffers.lens[:rows],
        is_valid=_is_valid_i32(swa, rows),
        slot_block_table=block_table,
        slot_block_size=comp.block_size // layer.compress_ratio,
    )
    args = (
        q[:rows],
        q_scale[:rows],
        weights[:rows],
        layer.indexer.k_cache.kv_cache,
        native.block_table,
        row_ends,
    )
    out = layer.topk_indices_buffer[:rows]
    candidates = None if st.candidates is None else st.candidates[:rows]
    if st.consumer:
        st.topk.candidate_topk(*args, candidates, out, ragged=ragged)
    else:
        st.topk(
            *args,
            out,
            candidates_out=candidates,
            ragged=ragged,
            scores=buffers.scores_for(st.bound),
        )
    layer._topk_ragged_cache = {
        layer.compress_ratio: (ragged.slots, ragged.indptr, ragged.lens)
    }
    layer.akr.ragged_fresh = True
    return True


def _is_valid_i32(swa_metadata, rows: int) -> torch.Tensor:
    """One int32 copy of the step's valid-token mask, shared by the layers."""
    held = get_forward_context().additional_kwargs
    key = f"akr_is_valid_i32_{rows}"
    valid = held.get(key)
    if valid is None:
        valid = swa_metadata.is_valid_token[:rows].to(torch.int32)
        held[key] = valid
    return valid


def post_load(model, draft: bool) -> None:
    from amd_kernels.indexer import prepare_mxfp4_indexer_topk

    from vllm.config import get_current_vllm_config
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    cfg = get_current_vllm_config()
    mml = cfg.model_config.max_model_len
    block = cfg.cache_config.block_size
    override = cfg.kernel_config.amd_kernels.indexer_max_ctx
    spec = cfg.speculative_config
    next_n = 1 if spec is None else spec.num_speculative_tokens + 1
    layers: list[Any] = [
        m
        for m in model.modules()
        if isinstance(m, DeepseekV41ROCMAiterMLAAttention)
        and m.akr is not None
        and m.indexer is not None
    ]
    on: list[Any] = []
    for layer in layers:
        if layer.akr.indexer is not None:
            continue
        indexer = layer.indexer
        why: str | None
        bound = indexer_bound(mml, layer.compress_ratio, override)
        if not getattr(indexer.k_cache, "rocm_mxfp4", False) or not indexer.use_fp4_kv:
            why = "the indexer cache is not the ROCm MXFP4 layout"
        elif bound > INDEXER_MAX_ENTRIES:
            why = (
                f"rows up to {bound} entries exceed {INDEXER_MAX_ENTRIES}; "
                "lower --max-model-len or set amd_kernels.indexer_max_ctx"
            )
        else:
            topk = prepare_mxfp4_indexer_topk(
                indexer.n_head,
                indexer.head_dim,
                block // layer.compress_ratio,
                bound,
                next_n,
            )
            why = topk if isinstance(topk, str) else None
        if why is not None:
            logger.info("amd_kernels indexer: %s stays stock: %s", layer.prefix, why)
            continue
        op = indexer.indexer_op
        layer.akr.indexer = IndexerState(
            prepared("indexer", topk),
            bound,
            getattr(op, "candidate_blocks", None),
            bool(getattr(op, "candidate_write", False)),
        )
        on.append(layer)
    if not on:
        return
    buffers = Buffers(on[0].topk_indices_buffer.device)
    for layer in on:
        layer.akr.indexer.buffers = buffers
        # allocate the shared workspace before graph capture
        buffers.scores_for(layer.akr.indexer.bound)
    logger.info("amd_kernels indexer on %d of %d index layers", len(on), len(layers))


class PrefillTopk:
    """`RocmSparseAttnIndexer.prefill_topk` of route `prefill_topk`: a prefill
    chunk's top-512 over `[0, row_ends[row])` on `indexer.mxfp4_prefill_topk`.

    The entry writes the same set as the stock top-k (up to ties at the 512th
    value) in ascending column order, where the stock kernel's order is
    unspecified; every consumer of the indices reads them as a set."""

    def __init__(self, device: torch.device) -> None:
        self.starts = torch.zeros(0, dtype=torch.int32, device=device)

    def __call__(
        self, logits: torch.Tensor, row_ends: torch.Tensor, out: torch.Tensor
    ) -> bool:
        from amd_kernels.indexer import mxfp4_prefill_topk, mxfp4_prefill_topk_blocker

        rows = logits.shape[0]
        if (
            rows < PREFILL_TOPK_MIN_ROWS
            or logits.shape[1] < PREFILL_TOPK_MIN_ENTRIES
            or out.shape[1] != TOPK
        ):
            return False
        if self.starts.shape[0] < rows:
            self.starts = torch.zeros(rows, dtype=torch.int32, device=logits.device)
        starts = self.starts[:rows]
        if not covered(
            "mxfp4_prefill_topk",
            mxfp4_prefill_topk_blocker(logits, starts, row_ends, out),
        ):
            return False
        mxfp4_prefill_topk(logits, starts, row_ends, out)
        return True


def post_load_prefill_topk(model, draft: bool) -> None:
    from amd_kernels.indexer import mxfp4_prefill_topk_shapes

    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    if (TOPK,) not in mxfp4_prefill_topk_shapes():
        raise RuntimeError(f"amd_kernels serves no prefill top-{TOPK}")
    layers: list[Any] = [
        m
        for m in model.modules()
        if isinstance(m, DeepseekV41ROCMAiterMLAAttention) and m.indexer is not None
    ]
    topk: PrefillTopk | None = None
    on = 0
    for layer in layers:
        indexer = layer.indexer
        op = indexer.indexer_op
        if (
            not getattr(indexer.k_cache, "rocm_mxfp4", False)
            or not indexer.use_fp4_kv
            or not hasattr(op, "prefill_topk")
            or getattr(op, "topk_tokens", TOPK) != TOPK
        ):
            logger.info(
                "amd_kernels prefill_topk: %s stays stock (not the ROCm MXFP4 "
                "top-%d indexer)",
                layer.prefix,
                TOPK,
            )
            continue
        if topk is None:
            topk = PrefillTopk(layer.topk_indices_buffer.device)
        op.prefill_topk = topk
        on += 1
    logger.info("amd_kernels prefill_topk on %d of %d index layers", on, len(layers))
