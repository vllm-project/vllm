# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nex-N3 BF16 sparse MLA backend, paged KV gathering, and fallback attention."""

from dataclasses import dataclass
from functools import cache
from typing import ClassVar, cast

import torch

from vllm.config.cache import CacheDType
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec


@dataclass
class NexN3BF16FlashMLAMetadata(DeepseekV4FlashMLAMetadata):
    # Host query offsets and sequence-length upper bounds for paged scoring.
    indexer_bounds: tuple[list[int], list[int]] | None = None


class NexN3BF16SparseMLAMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    """Metadata builder for Nex-N3 BF16 paged sparse attention and indexer."""

    metadata_cls = NexN3BF16FlashMLAMetadata

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hf_config = self.model_config.hf_config
        kv_cache_spec = self.kv_cache_spec
        self.build_indexer_bounds = (
            isinstance(kv_cache_spec, AttentionSpec)
            and kv_cache_spec.dtype == torch.bfloat16
            and kv_cache_spec.head_size == getattr(hf_config, "index_head_dim", None)
        )
        # BF16 decode gathers into a dense workspace whose stride is captured.
        self.capture_fixed_decode_width = (
            self.vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> NexN3BF16FlashMLAMetadata:
        metadata = cast(
            NexN3BF16FlashMLAMetadata,
            super().build(
                common_prefix_len, common_attn_metadata, fast_build=fast_build
            ),
        )
        if (
            self.build_indexer_bounds
            and common_attn_metadata.max_query_len > 1
            and common_attn_metadata.seq_lens_cpu_upper_bound is not None
        ):
            metadata.indexer_bounds = (
                common_attn_metadata.query_start_loc_cpu[
                    : common_attn_metadata.num_reqs + 1
                ].tolist(),
                common_attn_metadata.seq_lens_cpu_upper_bound[
                    : common_attn_metadata.num_reqs
                ].tolist(),
            )
        return metadata

    def _get_c128a_topk_width(self, cm: CommonAttentionMetadata) -> int:
        if self.capture_fixed_decode_width and cm.max_query_len == 1:
            return self.c128a_max_compressed
        return super()._get_c128a_topk_width(cm)


class NexN3BF16SparseMLABackend(DeepseekV4SparseMLABackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "BF16_SPARSE_NEX_N3"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128, 512]

    @staticmethod
    def get_builder_cls() -> type[NexN3BF16SparseMLAMetadataBuilder]:
        return NexN3BF16SparseMLAMetadataBuilder


@triton.jit
def _pack_indices(
    TopLens,
    SwaLens,
    Out,
    K: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.arange(0, BLOCK)
    top = tl.load(TopLens + row) if K else 0
    swa = tl.load(SwaLens + row)
    base = row * (K + W)
    idx = tl.where(p < top, base + p, base + K + p - top)
    idx = tl.where(p < top + swa, idx, -1)
    tl.store(Out + row * C + p, idx, p < C)


def pack_decode_indices(topk_lens, max_topk, swa_lens, max_swa, *, out=None):
    """Pack compressed and SWA decode indices into a 16-aligned dense table."""
    rows = swa_lens.shape[0]
    capacity = max(16, triton.cdiv(max_topk + max_swa, 16) * 16)
    if out is None:
        out = torch.empty((rows, capacity), dtype=torch.int32, device=swa_lens.device)
    assert out.shape == (rows, capacity) and out.is_contiguous()
    if max_topk:
        assert topk_lens is not None and topk_lens.is_contiguous()
    assert swa_lens.is_contiguous()
    if rows:
        _pack_indices[(rows,)](
            topk_lens if max_topk else swa_lens,
            swa_lens,
            out,
            max_topk,
            max_swa,
            capacity,
            triton.next_power_of_2(capacity),
        )
    return out


@triton.jit(do_not_specialize=["is0", "os0"])
def _gather_valid_decode_rows(
    Cache,
    Indices,
    Lengths,
    Out,
    PAGE: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    is0,
    IS1: tl.constexpr,
    os0,
    D: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(Lengths + row)
    elements = tl.arange(0, TILE_ROWS * D)
    dim = elements % D
    for tile in range(tl.program_id(1), tl.cdiv(length, TILE_ROWS), tl.num_programs(1)):
        col = tile * TILE_ROWS + elements // D
        live = col < length
        slot = tl.load(Indices + row * is0 + col * IS1, live, other=-1).to(tl.int64)
        values = tl.load(
            Cache + (slot // PAGE) * CS0 + (slot % PAGE) * CS1 + dim * CS2,
            live & (slot >= 0),
            other=0,
        )
        tl.store(Out + row * os0 + col * D + dim, values, live)


def gather_decode_bf16(
    kv_cache, topk_indices, swa_cache, swa_indices, *, lengths=None, out=None
):
    """Gather compressed and SWA decode KV rows into one dense BF16 buffer."""
    rows, window = swa_indices.shape
    topk = topk_indices.shape[1] if topk_indices is not None else 0
    dim = swa_cache.shape[-1]
    if out is None:
        out = torch.empty(
            (rows, topk + window, dim), dtype=swa_cache.dtype, device=swa_cache.device
        )
    assert out.shape == (rows, topk + window, dim) and out.is_contiguous()
    assert out.dtype == swa_cache.dtype == torch.bfloat16
    if topk:
        assert kv_cache is not None and kv_cache.dtype == torch.bfloat16
    if not rows:
        return out

    if lengths is None:
        device = swa_cache.device
        topk_lens = (
            torch.full((rows,), topk, dtype=torch.int32, device=device)
            if topk
            else None
        )
        swa_lens = torch.full((rows,), window, dtype=torch.int32, device=device)
    else:
        topk_lens, swa_lens = lengths

    tile_rows = 4
    pairs = (
        (
            (kv_cache, topk_indices, topk_lens, out),
            (swa_cache, swa_indices, swa_lens, out[:, topk:]),
        )
        if topk
        else ((swa_cache, swa_indices, swa_lens, out),)
    )
    for kv_buf, indices, lengths_for_cache, output in pairs:
        assert lengths_for_cache is not None and lengths_for_cache.is_contiguous()
        groups = min(
            triton.cdiv(indices.shape[1], tile_rows), max(8, triton.cdiv(512, rows))
        )
        if not groups:
            continue
        _gather_valid_decode_rows[(rows, groups)](
            kv_buf,
            indices,
            lengths_for_cache,
            output,
            kv_buf.shape[1],
            *kv_buf.stride(),
            *indices.stride(),
            out.stride(0),
            dim,
            tile_rows,
            num_warps=4,
        )
    return out


@triton.jit(do_not_specialize=["width", "out_row_stride"])
def _gather_prefill(
    Out,
    KV,
    Seq,
    Gather,
    Table,
    HAS_GATHER: tl.constexpr,
    width,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    out_row_stride,
    OS1: tl.constexpr,
    OS2: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col, dim = x // D, x % D
    seq_len = tl.load(Seq + row)
    count = tl.load(Gather + row) if HAS_GATHER else seq_len
    pos = seq_len - count + col
    valid = (col < count) & (col < width)
    # Promote before multiplying: 65536 * 64 * 512 already equals 2**31.
    page = tl.load(Table + row * TS0 + (pos // PAGE) * TS1, valid, other=0).to(tl.int64)
    value = tl.load(KV + page * KS0 + (pos % PAGE) * KS1 + dim * KS2, valid, other=0)
    tl.store(Out + row * out_row_stride + col * OS1 + dim * OS2, value, valid)


def gather_prefill_bf16(out, cache, seq_lens, gather_lens, block_table, block_size):
    rows, width, dim = out.shape
    assert rows == seq_lens.shape[0]
    assert seq_lens.is_contiguous()
    assert gather_lens is None or gather_lens.is_contiguous()
    assert out.dtype == cache.dtype == torch.bfloat16
    if rows and width:
        _gather_prefill[(triton.cdiv(width * dim, 512), rows)](
            out,
            cache,
            seq_lens,
            gather_lens if gather_lens is not None else seq_lens,
            block_table,
            gather_lens is not None,
            width,
            dim,
            block_size,
            *out.stride(),
            *cache.stride(),
            *block_table.stride(),
            512,
        )


_SCORE_BYTES = 64 * 1024 * 1024


@cache
def _kernels():
    @triton.jit(do_not_specialize=["N", "K", "IS0", "LS"])
    def score(
        Q,
        KV,
        Ids,
        Lens,
        Scores,
        H: tl.constexpr,
        D: tl.constexpr,
        N,
        K,
        QS0: tl.constexpr,
        QS1: tl.constexpr,
        QS2: tl.constexpr,
        VS0: tl.constexpr,
        VS2: tl.constexpr,
        IS0,
        IS2: tl.constexpr,
        LS,
        SCALE: tl.constexpr,
        HAS_LENS: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64) * BH + tl.arange(0, BH).to(tl.int64)
        k = tl.program_id(2).to(tl.int64) * BK + tl.arange(0, BK).to(tl.int64)
        count = tl.load(Lens + row * LS) if HAS_LENS else K
        ids = tl.load(Ids + row * IS0 + k * IS2, (k < K) & (k < count), -1)
        ids = ids.to(tl.int64)
        valid = (ids >= 0) & (ids < N)
        acc = tl.zeros((BH, BK), tl.float32)
        for start in range(tl.cdiv(D, BD)):
            d = start * BD + tl.arange(0, BD).to(tl.int64)
            q = tl.load(
                Q + row * QS0 + h[:, None] * QS1 + d[None, :] * QS2,
                (h[:, None] < H) & (d[None, :] < D),
                0,
            )
            keys = tl.load(
                KV + ids[None, :] * VS0 + d[:, None] * VS2,
                valid[None, :] & (d[:, None] < D),
                0,
            )
            acc = tl.dot(q, keys, acc)
        scaled = (acc.to(tl.bfloat16).to(tl.float32) * SCALE).to(tl.bfloat16)
        scaled = tl.where(valid[None, :], scaled, -3.3895313892515355e38)
        tl.store(
            Scores + (row * H + h[:, None]) * K + k[None, :],
            scaled,
            (h[:, None] < H) & (k[None, :] < K),
        )

    @triton.jit(do_not_specialize=["N", "K", "IS0", "LS"])
    def softmax(
        Scores,
        Ids,
        Lens,
        Sink,
        H: tl.constexpr,
        N,
        K,
        IS0,
        IS2: tl.constexpr,
        LS,
        SS: tl.constexpr,
        HAS_LENS: tl.constexpr,
        HAS_SINK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row_head = tl.program_id(0).to(tl.int64)
        row, head = row_head // H, row_head % H
        base = Scores + row_head * K
        lane = tl.arange(0, BLOCK).to(tl.int64)
        count = tl.load(Lens + row * LS) if HAS_LENS else K
        maximum = tl.full((), -float("inf"), tl.float32)
        has_values = tl.full((), False, tl.int1)
        if HAS_SINK:
            sink = tl.load(Sink + head * SS).to(tl.bfloat16).to(tl.float32)
            maximum = sink
            has_values = tl.full((), True, tl.int1)
        for start in range(tl.cdiv(K, BLOCK)):
            k = start * BLOCK + lane
            values = tl.load(base + k, k < K, -float("inf")).to(tl.float32)
            maximum = tl.maximum(maximum, tl.max(values, 0))
            ids = tl.load(Ids + row * IS0 + k * IS2, (k < K) & (k < count), -1)
            has_values |= tl.sum(((ids >= 0) & (ids < N)).to(tl.int32), 0) > 0
        maximum = tl.where(has_values, maximum, 0.0)
        denominator = tl.full((), 0.0, tl.float32)
        if HAS_SINK:
            shifted_sink = (sink - maximum).to(tl.bfloat16).to(tl.float32)
            denominator = tl.exp(shifted_sink)
        for start in range(tl.cdiv(K, BLOCK)):
            k = start * BLOCK + lane
            values = tl.load(base + k, k < K, -float("inf")).to(tl.float32)
            shifted = (values - maximum).to(tl.bfloat16).to(tl.float32)
            denominator += tl.sum(tl.where(k < K, tl.exp(shifted), 0.0), 0)
        denominator = tl.where(has_values, denominator, 1.0)
        for start in range(tl.cdiv(K, BLOCK)):
            k = start * BLOCK + lane
            values = tl.load(base + k, k < K, -float("inf")).to(tl.float32)
            shifted = (values - maximum).to(tl.bfloat16).to(tl.float32)
            ids = tl.load(Ids + row * IS0 + k * IS2, (k < K) & (k < count), -1)
            valid = (ids >= 0) & (ids < N)
            probs = (tl.exp(shifted) / denominator).to(tl.bfloat16)
            tl.store(base + k, tl.where(valid, probs, 0.0), k < K)

    @triton.jit(do_not_specialize=["N", "K", "IS0", "LS"])
    def value(
        KV,
        Ids,
        Lens,
        Probs,
        Out,
        H: tl.constexpr,
        DV: tl.constexpr,
        N,
        K,
        VS0: tl.constexpr,
        VS2: tl.constexpr,
        IS0,
        IS2: tl.constexpr,
        LS,
        HAS_LENS: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64) * BH + tl.arange(0, BH).to(tl.int64)
        d = tl.program_id(2).to(tl.int64) * BD + tl.arange(0, BD).to(tl.int64)
        count = (
            tl.minimum(tl.maximum(tl.load(Lens + row * LS), 0), K) if HAS_LENS else K
        )
        acc = tl.zeros((BH, BD), tl.float32)
        for start in range(tl.cdiv(count, BK)):
            k = start * BK + tl.arange(0, BK).to(tl.int64)
            ids = tl.load(Ids + row * IS0 + k * IS2, k < count, -1).to(tl.int64)
            probs = tl.load(
                Probs + (row * H + h[:, None]) * K + k[None, :],
                (h[:, None] < H) & (k[None, :] < count),
                0,
            )
            values = tl.load(
                KV + ids[:, None] * VS0 + d[None, :] * VS2,
                (ids[:, None] >= 0) & (ids[:, None] < N) & (d[None, :] < DV),
                0,
            )
            acc = tl.dot(probs, values, acc)
        tl.store(
            Out + (row * H + h[:, None]) * DV + d[None, :],
            acc.to(tl.bfloat16),
            (h[:, None] < H) & (d[None, :] < DV),
        )

    return score, softmax, value


def _query_chunk_size(tokens: int, heads: int, width: int) -> int:
    return min(tokens, max(1, _SCORE_BYTES // max(2 * heads * width, 1)))


def _sparse_attention_cuda(q, kv, indices, scale, sink, lengths, out):
    score, softmax, value = _kernels()
    tokens, heads, dim = q.shape
    width = indices.shape[-1]
    chunk = _query_chunk_size(tokens, heads, width)
    scores = torch.empty((chunk, heads, width), device=q.device, dtype=q.dtype)
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        queries, ids = q[start:end], indices[start:end]
        lens = lengths[start:end] if lengths is not None else ids
        shared = dict(
            H=heads,
            N=kv.shape[0],
            K=width,
            IS0=ids.stride(0),
            IS2=ids.stride(2),
            LS=lens.stride(0),
            HAS_LENS=lengths is not None,
        )
        if width:
            score[(end - start, triton.cdiv(heads, 16), triton.cdiv(width, 64))](
                queries,
                kv,
                ids,
                lens,
                scores,
                D=dim,
                QS0=queries.stride(0),
                QS1=queries.stride(1),
                QS2=queries.stride(2),
                VS0=kv.stride(0),
                VS2=kv.stride(2),
                SCALE=scale,
                BH=16,
                BK=64,
                BD=64,
                **shared,
                num_warps=4,
                enable_fp_fusion=False,
            )
        softmax[((end - start) * heads,)](
            scores,
            ids,
            lens,
            sink if sink is not None else q,
            SS=sink.stride(0) if sink is not None else 0,
            HAS_SINK=sink is not None,
            BLOCK=min(4096, triton.next_power_of_2(max(1, width))),
            **shared,
            num_warps=4,
            enable_fp_fusion=False,
        )
        value[(end - start, triton.cdiv(heads, 16), triton.cdiv(out.shape[-1], 64))](
            kv,
            ids,
            lens,
            scores,
            out[start:end],
            DV=out.shape[-1],
            VS0=kv.stride(0),
            VS2=kv.stride(2),
            BH=16,
            BK=64,
            BD=64,
            **shared,
            num_warps=4,
            enable_fp_fusion=False,
        )


@torch.no_grad()
def native_bf16_mla_sparse_interface(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    *,
    attn_sink: torch.Tensor | None = None,
    indices_lens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend global flattened workspace IDs with native BF16 numerics on CUDA."""
    assert q.is_cuda and q.dtype == kv.dtype == torch.bfloat16
    assert q.ndim == 3 and kv.ndim == 3 and indices.ndim == 3
    tokens, heads, dim = q.shape
    if out is None:
        out = torch.empty((tokens, heads, dim), dtype=q.dtype, device=q.device)
    else:
        assert out.shape == (tokens, heads, dim) and out.is_contiguous()
    if tokens == 0:
        return out
    if kv.shape[0] == 0 or (indices.shape[-1] == 0 and attn_sink is None):
        out.zero_()
        return out
    _sparse_attention_cuda(
        q, kv, indices, float(sm_scale), attn_sink, indices_lens, out
    )
    return out
