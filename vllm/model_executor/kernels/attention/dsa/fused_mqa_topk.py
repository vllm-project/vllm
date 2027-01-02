# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused FP8 MQA-logits + top-k prefill selection (LiteTopK, SM100 family)"""

import functools

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# Current restrictions of the fused_mqa_topk kernel:
FUSED_MQA_TOPK_HEADS = (32, 64)
FUSED_MQA_TOPK_HEAD_DIM = 128
FUSED_MQA_TOPK_TOPKS = (512, 1024, 2048)
FUSED_MQA_TOPK_MAX_KEYS = 1 << 20
# Rows per fused_mqa_topk call. The kernel has no row limit, but prefill chunks above
# 16384 rows (--max-num-batched-tokens > 16384) are not validated end to end yet,
# so the chunk planner splits fused_mqa_topk chunks at this many rows.
FUSED_MQA_TOPK_MAX_ROWS = 16384
# Each window reuses the same candidate storage. A row that exceeds its
# capacity is rescored exactly. Two 4096-entry stages fit in the selector.
FUSED_MQA_TOPK_WINDOW_ROWS = 4096
_CANDIDATES_PER_ROW = {512: 6144, 1024: 7168, 2048: 8192}
_SAMPLE_STRIDE = 65


@functools.cache
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


@functools.cache
def fused_mqa_topk_available() -> bool:
    """True when the fused_mqa_topk op is compiled in and the GPU is SM100-family."""
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and hasattr(torch.ops._C, "fused_mqa_topk_prefill")
        # Older extensions have a different workspace signature.
        and torch.ops._C.fused_mqa_topk_prefill.default._schema.arguments[-1].name
        == "row_state"
    )


def use_fused_mqa_topk(
    *,
    query_shape: tuple[int, ...],
    topk: int,
    fp4_cache: bool,
    full_context: bool,
    candidate_selection: bool = False,
) -> bool:
    """Whether an indexer may use the fused_mqa_topk kernel: the single
    eligibility rule of the prefill chunk planner and the indexer layers (each
    prefill chunk then also needs fused_mqa_topk_chunk).

    query_shape: one token's indexer queries, (heads, head_dim) with heads 32
    or 64 and head_dim 128;
    topk: the per-row top-k (pools for kpool indexers) in {512, 1024, 2048};
    fp4_cache: the MXFP4 indexer cache (and its FP4 queries) stays dense;
    full_context: every rank ranks its rows over the whole context (no DCP, or
    PCP after the KV all-gather); pure DCP needs the per-shard top-k merge;
    candidate_selection: v4.1 two-level selection needs the logits.
    VLLM_BATCH_INVARIANT keeps the dense path because dispatch depends on
    the other requests in the chunk.
    """
    return (
        envs.VLLM_USE_FUSED_MQA_TOPK
        and not envs.VLLM_BATCH_INVARIANT
        and not fp4_cache
        and full_context
        and not candidate_selection
        and len(query_shape) == 2
        and query_shape[0] in FUSED_MQA_TOPK_HEADS
        and query_shape[1] == FUSED_MQA_TOPK_HEAD_DIM
        and topk in FUSED_MQA_TOPK_TOPKS
        and fused_mqa_topk_available()
    )


def fused_mqa_topk_chunk(
    max_seqlen_k: int, keys: int, topk: int, rows: int, *, heads: int
) -> bool:
    """Small chunks need longer contexts to amortize the launch overhead."""
    # B200 crossover at 20K/24K/28K keys for 32 heads, 4K more for 64.
    min_keys = {512: 20480, 1024: 24576, 2048: 28672}[topk]
    min_keys += 4096 if heads == 64 else 0
    if rows < 1024:
        min_keys = 1 << 16
    return min_keys <= max_seqlen_k and keys <= FUSED_MQA_TOPK_MAX_KEYS


def get_fused_mqa_topk_workspaces(
    device: torch.device,
    rows: int,
    heads: int = 64,
    keys: int = FUSED_MQA_TOPK_MAX_KEYS,
    topk: int = 2048,
) -> list[torch.Tensor]:
    """Allocate one window of scratch. Defaults reserve the profiling peak."""
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    rows = min(rows, FUSED_MQA_TOPK_WINDOW_ROWS)
    blocks = -(-rows // (256 // heads))
    # Up to 32 scan pieces per block, one CTA per SM. Each tile samples
    # 256 keys and stores eight 16-bit codes per key.
    ctas = min(_sm_count(index), 32 * blocks)
    tiles = -(-keys // (_SAMPLE_STRIDE * 256))
    cap = _CANDIDATES_PER_ROW[topk]
    # After selection, recovery reuses the scores for dense blocks of up to
    # eight rows. Even the smallest window must accommodate one such block.
    scores = max(rows * cap, 8 * keys)
    empty = functools.partial(torch.empty, device=device)
    return [
        torch.zeros(blocks + 1, dtype=torch.int32, device=device),  # flags and bitmap
        empty(ctas * tiles * 1024, dtype=torch.int32),  # sample codes
        empty(scores, dtype=torch.float32),
        empty((rows, cap), dtype=torch.int32),  # candidate indices
        empty((2, rows), dtype=torch.int32),  # counts and threshold bits
    ]


def fused_mqa_topk_key_scales(scales: torch.Tensor) -> torch.Tensor:
    """Per-key fp32 scales from the gathered indexer K-cache scales.

    scales: [keys, 4] uint8. SM100 caches store each power-of-two scale as four
    equal UE8M0 bytes; the fp32 value 2**(e - 127) has bit pattern `e << 23`.
    """
    exponents = scales.view(torch.int32).squeeze(-1) & 0xFF
    return (exponents << 23).view(torch.float32)


def fused_mqa_topk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Fused replacement of `fp8_fp4_mqa_logits` + `top_k_per_row_prefill`.

    Rank the sampled candidates in fp32 and rescore any overflow or shortfall
    on device. Output indices are unordered, relative to each row's `start`
    and padded with `-1` when fewer than k keys are visible.
    """
    rows, heads, _ = q.shape
    topk = output.shape[1]
    logger.info_once(
        "Using the fused LiteTopK MQA+top-k prefill kernels (FP8, %d heads, top-k %d).",
        heads,
        topk,
    )
    workspaces = get_fused_mqa_topk_workspaces(q.device, rows, heads, k.shape[0], topk)
    for start in range(0, rows, FUSED_MQA_TOPK_WINDOW_ROWS):
        window = slice(start, start + FUSED_MQA_TOPK_WINDOW_ROWS)
        torch.ops._C.fused_mqa_topk_prefill(
            q[window],
            k,
            scales,
            weights[window],
            starts[window],
            ends[window],
            output[window],
            *workspaces,
        )
