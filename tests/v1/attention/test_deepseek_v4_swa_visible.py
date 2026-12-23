# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DeepSeek-V4 in-image bidirectional SWA visibility (vision variant).

The reference semantics are a torch port of the official
`get_image_visible` / `get_window_topk_idxs_visible`: inside an image span
[span_start, span_end] (inclusive), a token at `pos` sees
`min(pos - span_start, max_image_tokens - 1)` extra tokens to the left and
`min(span_end - pos, max_image_tokens)` to the right; the window then starts
at `max(pos - (window - 1) - max(left - (window - 1), 0), 0)` and ends at
`pos + right` (inclusive).
"""

import inspect

import pytest
import torch
from transformers import DeepseekV4Config
from typing_extensions import TypedDict

from tests.v1.attention.utils import create_vllm_config
from vllm.models.deepseek_v4.common.ops.cache_utils import (
    build_flashinfer_mixed_sparse_indices,
    combine_topk_swa_indices,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadataBuilder,
    _compute_image_visibility_kernel,
    _compute_swa_indices_and_lens_kernel,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec

DEVICE_TYPE = current_platform.device_type

requires_accelerator = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA, ROCm or XPU device",
)

WINDOW = 8
MAX_IMG = 6
WIDTH = WINDOW + MAX_IMG
BLOCK_SIZE = 64


def ref_left_right(
    seq_lens: list[int],
    query_lens: list[int],
    spans_per_req: list[list[tuple[int, int]]],
    max_image_tokens: int,
) -> tuple[list[int], list[int]]:
    """Per-token (left, right) for the flattened decode-first token stream."""
    lefts: list[int] = []
    rights: list[int] = []
    for seq_len, query_len, spans in zip(seq_lens, query_lens, spans_per_req):
        prefix_len = seq_len - query_len
        for i in range(query_len):
            pos = prefix_len + i
            left = right = 0
            for span_start, span_end in spans:
                if span_start <= pos <= span_end:
                    left = min(pos - span_start, max_image_tokens - 1)
                    right = min(span_end - pos, max_image_tokens)
            lefts.append(left)
            rights.append(right)
    return lefts, rights


def ref_swa_bounds(
    pos: int, window: int, left: int, right: int, replay_start: int = 0
) -> tuple[int, int]:
    """Reference [start, end) window bounds for one query token. Under SWA
    bounded replay no window KV exists below `replay_start`."""
    left_add = max(left - (window - 1), 0)
    start = max(pos - (window - 1) - left_add, 0, replay_start)
    return start, pos + right + 1


def make_batch(
    seq_lens: list[int],
    query_lens: list[int],
    device: torch.device,
):
    """Build the kernel inputs for a decode-first batch."""
    num_reqs = len(seq_lens)
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    query_start_loc[1:] = torch.tensor(
        query_lens, dtype=torch.int32, device=device
    ).cumsum(0)
    num_tokens = int(query_start_loc[-1])
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32, device=device),
        torch.tensor(query_lens, dtype=torch.int32, device=device),
    )
    max_blocks = (max(seq_lens) + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_table = torch.arange(
        num_reqs * max_blocks, dtype=torch.int32, device=device
    ).view(num_reqs, max_blocks)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    return query_start_loc, seq_lens_t, token_to_req, slot_mapping, block_table


def ref_swa_slot_rows(
    seq_lens: list[int],
    query_lens: list[int],
    spans_per_req: list[list[tuple[int, int]]],
    block_table: torch.Tensor,
    window: int,
    max_image_tokens: int,
    width: int,
    replay_starts: list[int] | None = None,
) -> tuple[list[list[int]], list[int]]:
    """Reference paged slot-id rows and lens for every token in the batch."""
    block_table_cpu = block_table.cpu()
    lefts, rights = ref_left_right(
        seq_lens, query_lens, spans_per_req, max_image_tokens
    )
    replay_starts = replay_starts or [0] * len(seq_lens)
    rows: list[list[int]] = []
    lens: list[int] = []
    token = 0
    for req, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens)):
        prefix_len = seq_len - query_len
        for i in range(query_len):
            pos = prefix_len + i
            start, end = ref_swa_bounds(
                pos, window, lefts[token], rights[token], replay_starts[req]
            )
            row = []
            for p in range(start, end):
                blk = int(block_table_cpu[req, p // BLOCK_SIZE])
                row.append(blk * BLOCK_SIZE + p % BLOCK_SIZE)
            lens.append(len(row))
            row.extend([-1] * (width - len(row)))
            rows.append(row)
            token += 1
    return rows, lens


def run_swa_kernel(
    seq_lens: list[int],
    query_lens: list[int],
    spans_per_req: list[list[tuple[int, int]]],
    window: int = WINDOW,
    max_image_tokens: int = MAX_IMG,
    with_image: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(DEVICE_TYPE)
    query_start_loc, seq_lens_t, token_to_req, slot_mapping, block_table = make_batch(
        seq_lens, query_lens, device
    )
    num_tokens = int(query_start_loc[-1])
    width = window + (max_image_tokens if with_image else 0)
    swa_indices = torch.zeros(num_tokens, 1, width, dtype=torch.int32, device=device)
    swa_lens = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    is_valid = slot_mapping >= 0
    replay_start_t = torch.zeros(len(seq_lens), dtype=torch.int32, device=device)

    if with_image:
        lefts, rights = ref_left_right(
            seq_lens, query_lens, spans_per_req, max_image_tokens
        )
        left_t = torch.tensor(lefts, dtype=torch.int32, device=device)
        right_t = torch.tensor(rights, dtype=torch.int32, device=device)
    else:
        left_t = right_t = swa_lens  # unused dummies

    _compute_swa_indices_and_lens_kernel[(num_tokens,)](
        swa_indices,
        swa_indices.stride(0),
        swa_lens,
        window,
        width,
        left_t,
        right_t,
        query_start_loc,
        seq_lens_t,
        token_to_req,
        is_valid,
        block_table,
        block_table.stride(0),
        BLOCK_SIZE,
        replay_start_t,
        token_offset=0,
        HAS_IMAGE=with_image,
        TRITON_BLOCK_SIZE=1024,
    )
    return swa_indices[:, 0], swa_lens


# seq_lens, query_lens, spans per request (positions are prompt-absolute,
# inclusive on both ends, matching the reference's sentinel-bracketed spans).
class _Case(TypedDict):
    seq_lens: list[int]
    query_lens: list[int]
    spans: list[list[tuple[int, int]]]


CASES: list[_Case] = [
    # two image spans in one request, one pure-text request
    {
        "seq_lens": [30, 12],
        "query_lens": [30, 12],
        "spans": [[(4, 12), (20, 24)], []],
    },
    # span larger than max_image_tokens, straddling the window boundary
    {
        "seq_lens": [26],
        "query_lens": [26],
        "spans": [[(2, 17)]],
    },
    # chunked prefill: span fully inside the second chunk's query
    {
        "seq_lens": [40, 9],
        "query_lens": [16, 9],
        "spans": [[(30, 38)], []],
    },
    # span ending exactly at the prompt end; tiny request
    {
        "seq_lens": [7, 15],
        "query_lens": [7, 15],
        "spans": [[(0, 6)], [(10, 14)]],
    },
]


@requires_accelerator
@pytest.mark.parametrize("case", CASES)
def test_swa_indices_kernel_with_image_spans(case):
    rows, lens = ref_swa_slot_rows(
        case["seq_lens"],
        case["query_lens"],
        case["spans"],
        make_batch(case["seq_lens"], case["query_lens"], torch.device(DEVICE_TYPE))[4],
        WINDOW,
        MAX_IMG,
        WIDTH,
    )
    indices, actual_lens = run_swa_kernel(
        case["seq_lens"], case["query_lens"], case["spans"], with_image=True
    )
    assert actual_lens.cpu().tolist() == lens
    assert indices.cpu().tolist() == rows


@requires_accelerator
@pytest.mark.parametrize("case", CASES)
def test_swa_indices_kernel_without_image_unchanged(case):
    """HAS_IMAGE=False must reproduce the plain causal sliding window."""
    rows, lens = ref_swa_slot_rows(
        case["seq_lens"],
        case["query_lens"],
        [[] for _ in case["seq_lens"]],
        make_batch(case["seq_lens"], case["query_lens"], torch.device(DEVICE_TYPE))[4],
        WINDOW,
        MAX_IMG,
        WINDOW,
    )
    indices, actual_lens = run_swa_kernel(
        case["seq_lens"], case["query_lens"], case["spans"], with_image=False
    )
    assert indices.shape[-1] == WINDOW
    assert actual_lens.cpu().tolist() == lens
    assert indices.cpu().tolist() == rows


@requires_accelerator
def test_image_visibility_kernel():
    """The builder's visibility kernel must match get_image_visible."""
    device = torch.device(DEVICE_TYPE)
    seq_lens = [30, 12]
    query_lens = [30, 12]
    spans = [[(4, 12), (20, 24)], []]
    query_start_loc, seq_lens_t, token_to_req, _, _ = make_batch(
        seq_lens, query_lens, device
    )
    num_tokens = int(query_start_loc[-1])

    # CSR span layout: request -> contiguous [start, end) span list.
    indptr = [0, 2, 2]
    starts = [4, 20]
    ends = [12, 24]
    left = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    right = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    _compute_image_visibility_kernel[(num_tokens,)](
        left,
        right,
        torch.tensor(indptr, dtype=torch.int32, device=device),
        torch.tensor(starts, dtype=torch.int32, device=device),
        torch.tensor(ends, dtype=torch.int32, device=device),
        query_start_loc,
        seq_lens_t,
        token_to_req,
        MAX_IMG,
        token_offset=0,
    )
    ref_left, ref_right = ref_left_right(seq_lens, query_lens, spans, MAX_IMG)
    assert left.cpu().tolist() == ref_left
    assert right.cpu().tolist() == ref_right


def combine_case(
    compress_ratio: int,
    topk: int,
    seq_lens: list[int],
    query_lens: list[int],
    spans: list[list[tuple[int, int]]],
    with_image: bool,
    replay_starts: list[int] | None = None,
    combine_fn=combine_topk_swa_indices,
    in_range_topk: bool = False,
):
    """Run combine_topk_swa_indices and return (indices, lens, expected).

    `in_range_topk` draws top-k indices below N, for combiners that drop
    out-of-range ones.
    """
    device = torch.device(DEVICE_TYPE)
    num_reqs = len(seq_lens)
    replay_starts = replay_starts or [0] * num_reqs
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    query_start_loc[1:] = torch.tensor(
        query_lens, dtype=torch.int32, device=device
    ).cumsum(0)
    num_tokens = int(query_start_loc[-1])
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    # The builder's gather covers only the context above the replay start.
    gather_lens = torch.tensor(
        [
            q + min(max(s - q - r, 0), WINDOW - 1)
            for s, q, r in zip(seq_lens, query_lens, replay_starts)
        ],
        dtype=torch.int32,
        device=device,
    )
    N = (max(seq_lens) + compress_ratio - 1) // compress_ratio
    M = N + int(gather_lens.max()) + 8
    gen = torch.Generator(device="cpu").manual_seed(0)
    topk_indices = torch.randint(
        0,
        N if in_range_topk else 4096,
        (num_tokens, max(topk, 1)),
        generator=gen,
        dtype=torch.int32,
    ).to(device)
    topk_indices = topk_indices[:, : max(topk, 1)]

    if with_image:
        lefts, rights = ref_left_right(seq_lens, query_lens, spans, MAX_IMG)
        left_t = torch.tensor(lefts, dtype=torch.int32, device=device)
        right_t = torch.tensor(rights, dtype=torch.int32, device=device)
    else:
        left_t = right_t = None

    # V4.1's combine has no image windows (causal SWA only).
    has_image = "left_visible" in inspect.signature(combine_fn).parameters
    image_kwargs = (
        dict(left_visible=left_t, right_visible=right_t, max_image_tokens=MAX_IMG)
        if has_image
        else {}
    )
    combined_indices, combined_lens = combine_fn(
        topk_indices,
        query_start_loc,
        seq_lens_t,
        gather_lens,
        WINDOW,
        compress_ratio,
        topk,
        M,
        N,
        **image_kwargs,
    )

    # Reference rows.
    lefts, rights = ref_left_right(
        seq_lens,
        query_lens,
        spans if with_image else [[] for _ in seq_lens],
        MAX_IMG,
    )
    topk_cpu = topk_indices.cpu()
    width = WINDOW + (MAX_IMG if has_image else 0)
    combined_topk = (topk + width + 127) // 128 * 128
    rows = []
    lens = []
    token = 0
    for b, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens)):
        prefix_len = seq_len - query_len
        gather_start = seq_len - int(gather_lens[b])
        for i in range(query_len):
            pos = prefix_len + i
            topk_len = min((pos + 1) // compress_ratio, topk)
            start, end = ref_swa_bounds(pos, WINDOW, lefts[token], rights[token])
            # The window never reaches below the gathered buffer.
            start = max(start, gather_start)
            swa_len = end - start
            row = [-1] * combined_topk
            for j in range(topk_len):
                row[j] = int(topk_cpu[token, j]) + M * b
            for j in range(swa_len):
                row[topk_len + j] = M * b + N + start + j - gather_start
            rows.append(row)
            lens.append(topk_len + swa_len)
            token += 1
    return combined_indices, combined_lens, rows, lens


COMBINE_CASES = [
    dict(compress_ratio=1, topk=0),  # SWA-only layer
    dict(compress_ratio=4, topk=16),  # C4A layer
]


@requires_accelerator
@pytest.mark.parametrize("cfg", COMBINE_CASES)
def test_combine_topk_swa_with_image_spans(cfg):
    case = CASES[0]
    indices, lens, rows, exp_lens = combine_case(
        cfg["compress_ratio"],
        cfg["topk"],
        case["seq_lens"],
        case["query_lens"],
        case["spans"],
        with_image=True,
    )
    assert lens.cpu().tolist() == exp_lens
    assert indices.cpu().tolist() == rows


@requires_accelerator
@pytest.mark.parametrize("cfg", COMBINE_CASES)
@pytest.mark.parametrize("query_len", [24, 20])
def test_v41_combine_topk_swa_stops_at_replay_start(cfg, query_len):
    """SWA bounded replay: the gathered buffer starts at replay_start, so the
    window never indexes below it."""
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        combine_topk_swa_indices as combine_v41,
    )

    # Request 0 replays from 16: a 24-token chunk starts there, a 20-token
    # chunk leaves only 4 context tokens above it (fewer than the window).
    indices, lens, rows, exp_lens = combine_case(
        cfg["compress_ratio"],
        cfg["topk"],
        seq_lens=[40, 12],
        query_lens=[query_len, 12],
        spans=[[], []],
        with_image=False,
        replay_starts=[16, 0],
        combine_fn=combine_v41,
        in_range_topk=True,
    )
    assert lens.cpu().tolist() == exp_lens
    assert indices.cpu().tolist() == rows


@requires_accelerator
@pytest.mark.parametrize("cfg", COMBINE_CASES)
def test_combine_topk_swa_without_image_unchanged(cfg):
    """left_visible=None must reproduce the plain causal combined indices."""
    case = CASES[0]
    indices, lens, rows, exp_lens = combine_case(
        cfg["compress_ratio"],
        cfg["topk"],
        case["seq_lens"],
        case["query_lens"],
        case["spans"],
        with_image=False,
    )
    assert lens.cpu().tolist() == exp_lens
    assert indices.cpu().tolist() == rows


@requires_accelerator
def test_flashinfer_mixed_sparse_indices_with_image_spans():
    device = torch.device(DEVICE_TYPE)
    # 1 decode token (req 0) + two prefill requests (reqs 1, 2).
    seq_lens = [20, 30, 9]
    query_lens = [1, 30, 9]
    spans = [[], [(4, 12)], [(0, 6)]]
    query_start_loc = torch.tensor([0, 1, 31, 40], dtype=torch.int32, device=device)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    token_to_req = torch.tensor(
        [0] + [1] * 30 + [2] * 9, dtype=torch.int32, device=device
    )
    block_table = torch.arange(3, dtype=torch.int32, device=device).view(3, 1)
    decode_swa = torch.tensor(
        [[100, 101, 102, 103, 104, 105, 106, 107]], dtype=torch.int32, device=device
    )
    prefill_topk = torch.zeros(39, 0, dtype=torch.int32, device=device)

    lefts, rights = ref_left_right(seq_lens, query_lens, spans, MAX_IMG)
    left_t = torch.tensor(lefts, dtype=torch.int32, device=device)
    right_t = torch.tensor(rights, dtype=torch.int32, device=device)

    sparse_indices, sparse_lens = build_flashinfer_mixed_sparse_indices(
        decode_swa_indices=decode_swa,
        decode_compressed_indices=None,
        decode_compressed_topk_lens=None,
        prefill_topk_indices=prefill_topk,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens_t,
        token_to_req_indices=token_to_req,
        swa_block_table=block_table,
        swa_block_size=BLOCK_SIZE,
        compressed_block_table=None,
        compressed_block_size=BLOCK_SIZE,
        window_size=WINDOW,
        compress_ratio=1,
        topk=0,
        prefill_left_visible=left_t,
        prefill_right_visible=right_t,
        max_image_tokens=MAX_IMG,
    )

    swa_total = WINDOW + MAX_IMG
    assert sparse_indices.shape == (40, swa_total)
    assert sparse_lens.cpu().tolist() == [swa_total] * 40
    # Decode row: slots copied, image-extension columns padded with -1.
    decode_row = sparse_indices[0].cpu().tolist()
    assert decode_row[:WINDOW] == list(range(100, 108))
    assert decode_row[WINDOW:] == [-1] * MAX_IMG
    # Prefill rows: paged slot ids over the widened window.
    exp_rows, _ = ref_swa_slot_rows(
        seq_lens, query_lens, spans, block_table, WINDOW, MAX_IMG, swa_total
    )
    actual = sparse_indices[1:].cpu().tolist()
    assert actual == exp_rows[1:]


def make_builder(
    vision: bool,
    window: int = WINDOW,
    max_image_tokens: int = MAX_IMG,
    max_num_batched_tokens: int = 64,
    model_name: str = "Qwen/Qwen3-0.6B",
    builder_cls: type[
        DeepseekSparseSWAMetadataBuilder
    ] = DeepseekSparseSWAMetadataBuilder,
    deepseek_v4_config: bool = True,
) -> DeepseekSparseSWAMetadataBuilder:
    vision_fields = dict(vision_n_layers=2, vision_max_n_token=max_image_tokens)
    vllm_config = create_vllm_config(
        model_name=model_name,
        max_model_len=4096,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=8,
        hf_config_override={"sliding_window": window}
        | (vision_fields if vision and not deepseek_v4_config else {}),
    )
    if vision and deepseek_v4_config:
        # Only V4 configs widen the SWA window in-kernel over image spans
        vllm_config.model_config.hf_config = DeepseekV4Config(
            num_hidden_layers=1,
            layer_types=["sliding_attention"],
            sliding_window=window,
            **vision_fields,
        )
    spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
        model_version="deepseek_v4",
    )
    return builder_cls(
        kv_cache_spec=spec,
        layer_names=["layer0"],
        vllm_config=vllm_config,
        device=torch.device(DEVICE_TYPE),
    )


def build_metadata(
    builder: DeepseekSparseSWAMetadataBuilder,
    seq_lens: list[int],
    query_lens: list[int],
    mm_req_doc_ranges: dict[int, list[tuple[int, int]]] | None,
    replay_starts: list[int] | None = None,
):
    device = torch.device(DEVICE_TYPE)
    query_start_loc, seq_lens_t, _, slot_mapping, block_table = make_batch(
        seq_lens, query_lens, device
    )
    replay_start = (
        None
        if replay_starts is None
        else torch.tensor(replay_starts, dtype=torch.int32, device=device)
    )
    return builder.build(
        0,
        CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc.cpu(),
            seq_lens=seq_lens_t,
            seq_lens_cpu_upper_bound=seq_lens_t.cpu(),
            num_reqs=len(seq_lens),
            num_actual_tokens=int(query_start_loc[-1]),
            max_query_len=max(query_lens),
            max_seq_len=max(seq_lens),
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
            causal=True,
            mm_req_doc_ranges=mm_req_doc_ranges,
        ),
        replay_start=replay_start,
    )


@requires_accelerator
def test_builder_in_image_visibility():
    seq_lens = [30, 12]
    query_lens = [30, 12]
    spans = [[(4, 12), (20, 24)], []]
    builder = make_builder(vision=True)
    md = build_metadata(builder, seq_lens, query_lens, {0: spans[0], 1: spans[1]})
    assert md.num_prefills == 2
    assert md.num_decode_tokens == 0
    assert md.prefill_swa_indices.shape[-1] == WIDTH
    assert md.prefill_left_visible is not None
    assert md.prefill_right_visible is not None

    ref_left, ref_right = ref_left_right(seq_lens, query_lens, spans, MAX_IMG)
    assert md.prefill_left_visible.cpu().tolist() == ref_left
    assert md.prefill_right_visible.cpu().tolist() == ref_right

    _, _, _, _, block_table = make_batch(
        seq_lens, query_lens, torch.device(DEVICE_TYPE)
    )
    rows, lens = ref_swa_slot_rows(
        seq_lens, query_lens, spans, block_table, WINDOW, MAX_IMG, WIDTH
    )
    assert md.prefill_swa_lens.cpu().tolist() == lens
    assert md.prefill_swa_indices[:, 0].cpu().tolist() == rows


@requires_accelerator
def test_builder_no_image_spans_fast_path():
    """Vision model, image-free batch: no visibility tensors, plain window."""
    seq_lens = [30, 12]
    query_lens = [30, 12]
    builder = make_builder(vision=True)
    md = build_metadata(builder, seq_lens, query_lens, {0: [], 1: []})
    assert md.prefill_left_visible is None
    assert md.prefill_right_visible is None

    _, _, _, _, block_table = make_batch(
        seq_lens, query_lens, torch.device(DEVICE_TYPE)
    )
    rows, lens = ref_swa_slot_rows(
        seq_lens, query_lens, [[], []], block_table, WINDOW, MAX_IMG, WIDTH
    )
    assert md.prefill_swa_lens.cpu().tolist() == lens
    assert md.prefill_swa_indices[:, 0].cpu().tolist() == rows


@requires_accelerator
def test_builder_text_model_unchanged():
    """Text-only model: buffers stay window-sized and spans are ignored."""
    seq_lens = [30, 12]
    query_lens = [30, 12]
    builder = make_builder(vision=False)
    assert builder.max_image_tokens == 0
    md = build_metadata(builder, seq_lens, query_lens, None)
    assert md.prefill_swa_indices.shape[-1] == WINDOW
    assert md.prefill_left_visible is None

    _, _, _, _, block_table = make_batch(
        seq_lens, query_lens, torch.device(DEVICE_TYPE)
    )
    rows, lens = ref_swa_slot_rows(
        seq_lens, query_lens, [[], []], block_table, WINDOW, MAX_IMG, WINDOW
    )
    assert md.prefill_swa_lens.cpu().tolist() == lens
    assert md.prefill_swa_indices[:, 0].cpu().tolist() == rows


@requires_accelerator
@pytest.mark.parametrize("compress_ratio", [0, 1, 2])
@pytest.mark.parametrize("query_len", [100, 4000])
def test_v41_image_prefill_uses_causal_swa(compress_ratio, query_len):
    """V4.1 image tokens use the same causal SWA as text, including in chunks."""
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        combine_topk_swa_indices as combine_v41,
    )
    from vllm.models.deepseek_v41.sparse_mla import DeepseekV41SparseSWAMetadataBuilder

    seq_len, window, max_image_tokens = 4000, 128, 2048
    spans = [(1900, 3947)]
    builder = make_builder(
        True,
        window,
        max_image_tokens,
        query_len,
        builder_cls=DeepseekV41SparseSWAMetadataBuilder,
        deepseek_v4_config=False,
    )
    assert builder.max_image_tokens == 0
    md = build_metadata(builder, [seq_len], [query_len], {0: spans})
    assert md.prefill_left_visible is None
    assert md.prefill_right_visible is None
    assert md.prefill_swa_indices.shape[-1] == window
    plan = md.get_prefill_chunk_plan(
        compress_ratio, prefill_chunk_size=4, has_compressed=compress_ratio > 0
    )
    [(start, end, n, m)] = plan
    gather_len = int(md.prefill_gather_lens[0])
    assert (start, end, m - n) == (0, 1, gather_len)
    assert gather_len == query_len + min(seq_len - query_len, window - 1)
    indices, lens = combine_v41(
        torch.empty(query_len, 0, dtype=torch.int32, device=DEVICE_TYPE),
        md.query_start_loc,
        md.prefill_seq_lens,
        md.prefill_gather_lens,
        window,
        compress_ratio,
        0,
        m,
        n,
    )
    indices, lens = indices.cpu(), lens.cpu().tolist()
    paged_indices = md.prefill_swa_indices.cpu()
    paged_lens = md.prefill_swa_lens.cpu().tolist()
    for token, pos in enumerate(range(seq_len - query_len, seq_len)):
        lo, hi = max(0, pos - window + 1), pos + 1
        row = indices[token, : lens[token]]
        assert lens[token] == hi - lo
        assert torch.all((row >= n) & (row < m))
        absolute_keys = row - n + seq_len - gather_len
        assert absolute_keys.tolist() == list(range(lo, hi))
        assert paged_lens[token] == hi - lo
        assert paged_indices[token, 0, : hi - lo].tolist() == list(range(lo, hi))


# SWA bounded replay: every prefill index path clamps the window at replay_start.


@requires_accelerator
def test_builder_replay_start_bounds_prefill_window_and_gather():
    """Paged-direct prefill indices stop at replay_start and the FlashMLA
    gather only covers the context the request may see."""
    seq_lens = [40, 12, 30]
    query_lens = [24, 12, 10]
    replay_starts = [12, 0, 0]
    builder = make_builder(vision=False)
    md = build_metadata(builder, seq_lens, query_lens, None, replay_starts)
    assert md.replay_start is not None
    assert md.replay_start.cpu().tolist() == replay_starts

    _, _, _, _, block_table = make_batch(
        seq_lens, query_lens, torch.device(DEVICE_TYPE)
    )
    rows, lens = ref_swa_slot_rows(
        seq_lens,
        query_lens,
        [[], [], []],
        block_table,
        WINDOW,
        MAX_IMG,
        WINDOW,
        replay_starts=replay_starts,
    )
    assert md.prefill_swa_lens.cpu().tolist() == lens
    assert md.prefill_swa_indices[:, 0].cpu().tolist() == rows
    # Request 0: the first replayed row (pos 16) sees [12, 16]; its last row
    # (pos 39) is a full window above the replay start and sees all of it.
    assert md.prefill_swa_lens[0].item() == 16 - 12 + 1
    assert md.prefill_swa_lens[23].item() == WINDOW
    # gather_len = query_len + min(prefix_len - replay_start, WINDOW - 1).
    assert md.prefill_gather_lens.cpu().tolist() == [
        24 + min(16 - 12, WINDOW - 1),
        12,
        10 + min(20, WINDOW - 1),
    ]


@requires_accelerator
def test_builder_replaying_group_builds_without_replay_start():
    """Graph captures build without model-specific kwargs: a replaying group's
    metadata then bounds nothing."""
    builder = make_builder(vision=False)
    md = build_metadata(builder, [40, 12], [24, 12], None)
    assert not md.replay_start.any()
    assert md.prefill_swa_lens[0].item() == WINDOW


@requires_accelerator
def test_v41_flashinfer_mixed_sparse_indices_respect_replay_start():
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        build_flashinfer_mixed_sparse_indices as build_v41,
    )

    device = torch.device(DEVICE_TYPE)
    # 1 decode token (req 0) + two prefill requests; req 1 resumes at 16.
    seq_lens = [20, 40, 9]
    query_lens = [1, 24, 9]
    replay_starts = [0, 16, 0]
    query_start_loc = torch.tensor([0, 1, 25, 34], dtype=torch.int32, device=device)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    token_to_req = torch.tensor(
        [0] + [1] * 24 + [2] * 9, dtype=torch.int32, device=device
    )
    block_table = torch.arange(3, dtype=torch.int32, device=device).view(3, 1)
    kwargs = dict(
        decode_swa_indices=torch.zeros((1, WINDOW), dtype=torch.int32, device=device),
        decode_compressed_indices=None,
        decode_compressed_topk_lens=None,
        prefill_topk_indices=torch.empty((33, 0), dtype=torch.int32, device=device),
        query_start_loc=query_start_loc,
        seq_lens=seq_lens_t,
        token_to_req_indices=token_to_req,
        swa_block_table=block_table,
        swa_block_size=BLOCK_SIZE,
        compressed_block_table=None,
        compressed_block_size=BLOCK_SIZE,
        window_size=WINDOW,
        compress_ratio=1,
        topk=0,
    )
    plain, _ = build_v41(
        replay_start=torch.zeros(3, dtype=torch.int32, device=device), **kwargs
    )
    bounded, _ = build_v41(
        replay_start=torch.tensor(replay_starts, dtype=torch.int32, device=device),
        **kwargs,
    )
    rows, _ = ref_swa_slot_rows(
        seq_lens,
        query_lens,
        [[], [], []],
        block_table,
        WINDOW,
        MAX_IMG,
        WINDOW,
        replay_starts=replay_starts,
    )
    # Decode row is copied through; prefill rows follow the bounded window.
    assert bounded[0].cpu().tolist() == plain[0].cpu().tolist()
    assert bounded[1:].cpu().tolist() == rows[1:]


def _on_gfx950() -> bool:
    # vllm.platforms.rocm calls torch.cuda at import time; only import it on ROCm.
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


@requires_accelerator
@pytest.mark.parametrize("rocm", [False, True])
def test_dspark_noncausal_draft_decode_update_matches_build(rocm):
    """A DSpark draft graph refreshes its non-causal SWA metadata in place
    instead of rebuilding it, so the refresh must match a fresh build. The ROCm
    builder also refreshes the ragged form its decode kernel reads."""
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_dspark_swa_index_width,
    )

    if rocm and not _on_gfx950():
        pytest.skip("the ROCm builder updates draft metadata in place on gfx950")
    builder_cls = DeepseekSparseSWAMetadataBuilder
    if rocm:
        from vllm.models.deepseek_v41.amd.rocm import (
            DeepseekV41ROCMAiterSparseSWAMetadataBuilder,
        )

        builder_cls = DeepseekV41ROCMAiterSparseSWAMetadataBuilder
    num_spec = 4
    query_lens = [num_spec] * 3

    def make_dspark_builder():
        builder = make_builder(vision=False, builder_cls=builder_cls)
        builder.is_dspark = True
        builder.noncausal_index_width = get_dspark_swa_index_width(WINDOW, num_spec)
        builder.decode_threshold = num_spec
        if rocm and isinstance(builder, DeepseekV41ROCMAiterSparseSWAMetadataBuilder):
            # Sized in __init__ from a DSpark spec config, which this config lacks.
            max_tokens = builder.vllm_config.scheduler_config.max_num_batched_tokens
            builder.decode_swa_ragged_indices_buffer = torch.empty(
                max_tokens * builder.noncausal_index_width,
                dtype=torch.int32,
                device=builder.device,
            )
        return builder

    def common_metadata(seq_lens):
        query_start_loc, seq_lens_t, _, slot_mapping, block_table = make_batch(
            seq_lens, query_lens, torch.device(DEVICE_TYPE)
        )
        return CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc.cpu(),
            seq_lens=seq_lens_t,
            seq_lens_cpu_upper_bound=seq_lens_t.cpu(),
            num_reqs=len(seq_lens),
            num_actual_tokens=int(query_start_loc[-1]),
            max_query_len=num_spec,
            max_seq_len=max(seq_lens),
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
            causal=False,
        )

    captured_seq_lens = [6, 40, 130]
    replay_seq_lens = [130, 9, 90]
    builder = make_dspark_builder()
    captured = common_metadata(captured_seq_lens)
    md = builder.build(0, captured)
    replay = common_metadata(replay_seq_lens)
    expected = make_dspark_builder().build(0, replay)

    # A replay sees new inputs through the same device buffers.
    captured.seq_lens.copy_(replay.seq_lens)
    captured.block_table_tensor.copy_(replay.block_table_tensor)
    builder.update_draft_decode_metadata(md)

    assert md.decode_swa_width == builder.noncausal_index_width
    torch.testing.assert_close(md.decode_swa_lens, expected.decode_swa_lens)
    torch.testing.assert_close(md.decode_swa_indices, expected.decode_swa_indices)
    if rocm:
        indptr = expected.decode_swa_ragged_indptr
        torch.testing.assert_close(md.decode_swa_ragged_indptr, indptr)
        nnz = int(indptr[-1])
        torch.testing.assert_close(
            md.decode_swa_ragged_indices[:nnz],
            expected.decode_swa_ragged_indices[:nnz],
        )


class _StubLinear(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight_block_size = None


def _prefix_replay_attention_cls():
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    class _Backend:
        @staticmethod
        def get_name() -> str:
            return "STUB"

    class Layer(DeepseekV4Attention):
        backend_cls = _Backend

        @classmethod
        def get_padded_num_q_heads(cls, num_heads: int) -> int:
            return num_heads

        def forward_mqa(
            self,
            q: torch.Tensor,
            kv: torch.Tensor,
            positions: torch.Tensor,
            output: torch.Tensor,
        ) -> None:
            return None

        def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor):
            return attn_out

    return Layer


@requires_accelerator
@pytest.mark.parametrize(
    "is_rocm,cdna,flag,replays_window",
    [
        (False, 0, True, True),
        (True, 4, True, True),
        (True, 3, True, True),
        (True, 2, True, False),
        (True, 4, False, False),
    ],
)
def test_prefix_cache_replays_the_swa_window(
    monkeypatch, is_rocm, cdna, flag, replays_window
):
    """Prefix caching stays on, and the window is replayed on a compatible
    CDNA version.

    tests/v1/core/test_prefix_replay.py already checks that a
    bounded-replay SWA spec makes a prefix hit recompute the window.
    This is the spec the attention layer actually publishes. Forcing
    the window back into the prefix cache, on a compatible CDNA version
    or off it, fails here.
    The replay_start clamp used by the gather kernels is covered by
    test_builder_replay_start_bounds_prefill_window_and_gather.
    """
    from vllm.config import set_current_vllm_config
    from vllm.models.deepseek_v41 import attention as attn

    if is_rocm and not current_platform.is_cuda_alike():
        pytest.skip("vllm.platforms.rocm requires a CUDA or ROCm torch build")

    monkeypatch.setattr(attn, "MergedColumnParallelLinear", _StubLinear)
    monkeypatch.setattr(attn, "ColumnParallelLinear", _StubLinear)
    monkeypatch.setattr(attn, "DeepseekV4GroupedWoA", _StubLinear)
    monkeypatch.setattr(attn, "RowParallelLinear", _StubLinear)
    monkeypatch.setattr(attn, "RMSNorm", _StubLinear)
    monkeypatch.setattr(attn, "build_deepseek_v4_rope", lambda *a, **k: None)
    monkeypatch.setattr(attn, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: object())
    monkeypatch.setattr(current_platform, "is_rocm", lambda: is_rocm)
    if is_rocm:
        import vllm.platforms.rocm as rocm_platform

        monkeypatch.setattr(rocm_platform, "get_cdna_version", lambda: cdna)

    window = 128
    vllm_config = create_vllm_config(
        max_model_len=256, max_num_seqs=4, max_num_batched_tokens=64
    )
    vllm_config.cache_config.swa_bounded_replay = flag
    assert vllm_config.cache_config.enable_prefix_caching
    vllm_config.model_config.hf_config = DeepseekV4Config(
        num_hidden_layers=1,
        hidden_size=128,
        num_attention_heads=8,
        q_lora_rank=32,
        o_lora_rank=32,
        head_dim=64,
        qk_rope_head_dim=16,
        o_groups=8,
        sliding_window=window,
        compress_ratios=[0],
    )
    layer_cls = _prefix_replay_attention_cls()
    with set_current_vllm_config(vllm_config):
        layer = layer_cls(vllm_config, prefix="model.layers.0.self_attn")
    config = layer.swa_cache_layer.get_kv_cache_config(vllm_config).manager_config
    assert config.params.bounded_replay is replays_window
    assert config.manager_cls.prefix_cacheable(config) is not replays_window
    assert config.manager_cls.prefix_replay_tokens(config) == (
        window if replays_window else 0
    )


class _FakePCPGroup:
    def __init__(self, world_size: int, rank_in_group: int) -> None:
        self.world_size = world_size
        self.rank_in_group = rank_in_group

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat([tensor] * self.world_size, dim=dim)


def _split_counts(md) -> tuple[int, int, int, int]:
    return (
        md.num_decodes,
        md.num_prefills,
        md.num_decode_tokens,
        md.num_prefill_tokens,
    )


def _make_cpu_pcp_builders(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pcp_size: int = 2,
    pcp_rank: int = 0,
):
    from tests.config_utils import create_test_vllm_config
    from vllm.config import DeviceConfig, ParallelConfig, SchedulerConfig
    from vllm.models.deepseek_v41 import sparse_mla as dsv41_sparse_mla
    from vllm.v1.attention.backends.mla import indexer as indexer_mod
    from vllm.v1.attention.backends.mla import sparse_swa as swa_mod
    from vllm.v1.attention.ops import metadata as metadata_ops

    pcp_group = _FakePCPGroup(world_size=pcp_size, rank_in_group=pcp_rank)
    monkeypatch.setattr(indexer_mod, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(dsv41_sparse_mla, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(indexer_mod, "num_compute_units", lambda _=0: 1)
    monkeypatch.setattr(indexer_mod, "has_deep_gemm", lambda: False)
    monkeypatch.setattr(
        swa_mod, "get_mla_metadata", lambda: (swa_mod.FlashMLASchedMeta(), None)
    )

    def _cpu_token_to_req_indices(query_start_loc, out, num_mapped, num_tokens):
        num_reqs = query_start_loc.shape[0] - 1
        tokens = torch.arange(num_tokens, dtype=torch.int32)
        reqs = torch.searchsorted(
            query_start_loc[1 : num_reqs + 1], tokens, right=True
        ).clamp_(max=max(num_reqs - 1, 0))
        out[:num_tokens] = torch.where(tokens < num_mapped, reqs, 0)
        return out[:num_tokens]

    def _cpu_compute_prefill_metadata(
        prefill_gather_lens,
        seq_lens,
        query_start_loc,
        replay_start,
        num_prefills,
        num_decodes,
        window_size,
    ):
        q_lens = torch.diff(
            query_start_loc[num_decodes : num_decodes + num_prefills + 1]
        )
        prefix = seq_lens[num_decodes : num_decodes + num_prefills] - q_lens
        visible = (
            prefix - replay_start[num_decodes : num_decodes + num_prefills]
        ).clamp(min=0, max=window_size - 1)
        prefill_gather_lens.copy_(q_lens + visible)

    monkeypatch.setattr(
        metadata_ops, "compute_token_to_req_indices", _cpu_token_to_req_indices
    )
    monkeypatch.setattr(
        indexer_mod,
        "_BUILD_PREFILL_CHUNK_METADATA_KERNEL",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        swa_mod, "_COMPUTE_PREFILL_METADATA_KERNEL", _cpu_compute_prefill_metadata
    )
    monkeypatch.setattr(
        swa_mod, "_COMPUTE_SWA_INDICES_AND_LENS_KERNEL", lambda *_a, **_kw: None
    )

    hf_config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "llama",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 1024,
        "max_position_embeddings": 8192,
        "sliding_window": WINDOW,
        "compress_ratios": [0, 1, 2],
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
    }
    vllm_config = create_test_vllm_config(
        hf_config,
        model_config_kwargs={"max_model_len": 8192},
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=pcp_size,
            distributed_executor_backend="mp",
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=8192,
            is_encoder_decoder=False,
        ),
    )
    cpu = torch.device("cpu")
    indexer_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=1,
    )
    swa_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
        model_version="deepseek_v4",
    )
    indexer_builder = indexer_mod.DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=indexer_spec,
        layer_names=["model.layers.0.self_attn.indexer.k_cache"],
        vllm_config=vllm_config,
        device=cpu,
        block_table_width=(8192 + BLOCK_SIZE - 1) // BLOCK_SIZE,
    )
    swa_builder = dsv41_sparse_mla.DeepseekV41SparseSWAMetadataBuilder(
        kv_cache_spec=swa_spec,
        layer_names=["model.layers.0.self_attn.swa_cache"],
        vllm_config=vllm_config,
        device=cpu,
    )
    return indexer_builder, swa_builder


def _make_cpu_pcp_common_metadata(
    seq_lens: list[int],
    query_lens: list[int],
    is_prefilling: list[bool],
    *,
    pcp_partitioned: bool,
    pcp_size: int = 2,
) -> CommonAttentionMetadata:
    query_start_loc, seq_lens_t, _, local_slots, block_table = make_batch(
        seq_lens, query_lens, torch.device("cpu")
    )
    positions = torch.cat(
        [
            torch.arange(s - q, s, dtype=torch.int64)
            for s, q in zip(seq_lens, query_lens)
        ]
    )
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens_t,
        seq_lens_cpu_upper_bound=seq_lens_t,
        num_reqs=len(seq_lens),
        num_actual_tokens=int(query_start_loc[-1]),
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table,
        slot_mapping=local_slots.repeat(pcp_size) if pcp_partitioned else local_slots,
        causal=True,
        pcp_partitioned=pcp_partitioned,
        positions=positions,
        is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
    )


@pytest.mark.parametrize("pcp_rank,seq_len", [(0, 4094), (1, 4095)])
def test_pcp_short_prefill_extend_classified_as_prefill(
    monkeypatch: pytest.MonkeyPatch, pcp_rank: int, seq_len: int
) -> None:
    """Under PCP, a 1-token rank-local prefill extend must route to prefill in
    both DeepseekV32IndexerMetadataBuilder and DeepseekV41SparseSWAMetadataBuilder."""
    indexer_builder, swa_builder = _make_cpu_pcp_builders(
        monkeypatch, pcp_size=2, pcp_rank=pcp_rank
    )
    cm = _make_cpu_pcp_common_metadata([seq_len], [1], [True], pcp_partitioned=True)

    idx_md = indexer_builder.build(0, cm)
    swa_md = swa_builder.build(0, cm)

    assert _split_counts(idx_md) == _split_counts(swa_md) == (0, 1, 0, 1)
    assert idx_md.decode is None and idx_md.prefill is not None
    assert [(c.token_start, c.token_end) for c in idx_md.prefill.chunks] == [(0, 1)]
    assert swa_md.decode_swa_indices is not None
    assert swa_md.decode_swa_indices.shape[0] == 0
    assert swa_md.prefill_swa_indices is not None
    assert swa_md.prefill_swa_indices.shape[0] == 1
    assert swa_md.prefill_seq_lens is not None
    assert swa_md.prefill_seq_lens.tolist() == [seq_len]
    assert swa_md.prefill_query_lens_cpu is not None
    assert swa_md.prefill_query_lens_cpu.tolist() == [1]
    assert swa_md.prefill_gather_lens is not None
    assert swa_md.prefill_gather_lens.tolist() == [WINDOW]
    assert swa_md.get_prefill_chunk_plan(
        compress_ratio=2, prefill_chunk_size=4, has_compressed=True
    ) == [(0, 1, seq_len // 2, seq_len // 2 + WINDOW)]


def test_pcp_real_decode_classified_as_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under PCP, real decode requests (is_prefilling=False) stay in decode."""
    indexer_builder, swa_builder = _make_cpu_pcp_builders(monkeypatch)
    cm = _make_cpu_pcp_common_metadata(
        [128, 256], [1, 1], [False, False], pcp_partitioned=True
    )

    idx_md = indexer_builder.build(0, cm)
    swa_md = swa_builder.build(0, cm)

    assert _split_counts(idx_md) == _split_counts(swa_md) == (2, 0, 2, 0)
    assert idx_md.decode is not None and idx_md.prefill is None
    assert swa_md.prefill_seq_lens is None and swa_md.prefill_swa_indices is None
    assert swa_md.decode_swa_indices is not None
    assert swa_md.decode_swa_indices.shape[0] == 2


def test_pcp_mixed_decode_and_short_prefill_extend_split_identically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed decode + 1-token PCP prefill extend batches split at the same
    token boundary across the sparse indexer and SWA builders."""
    indexer_builder, swa_builder = _make_cpu_pcp_builders(monkeypatch)
    cm = _make_cpu_pcp_common_metadata(
        [200, 4094], [1, 1], [False, True], pcp_partitioned=True
    )

    idx_md = indexer_builder.build(0, cm)
    swa_md = swa_builder.build(0, cm)

    assert _split_counts(idx_md) == _split_counts(swa_md) == (1, 1, 1, 1)
    assert idx_md.decode is not None and idx_md.prefill is not None
    assert [(c.token_start, c.token_end) for c in idx_md.prefill.chunks] == [
        (swa_md.num_decode_tokens, 2)
    ]
    assert swa_md.decode_swa_indices is not None
    assert swa_md.decode_swa_indices.shape[0] == 1
    assert swa_md.prefill_swa_indices is not None
    assert swa_md.prefill_swa_indices.shape[0] == 1
    assert swa_md.prefill_seq_lens is not None
    assert swa_md.prefill_seq_lens.tolist() == [4094]
    assert swa_md.prefill_query_lens_cpu is not None
    assert swa_md.prefill_query_lens_cpu.tolist() == [1]


def test_non_pcp_short_extend_preserves_decode_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When pcp_partitioned=False, 1-token extends keep running as decodes."""
    indexer_builder, swa_builder = _make_cpu_pcp_builders(
        monkeypatch, pcp_size=1, pcp_rank=0
    )
    cm = _make_cpu_pcp_common_metadata(
        [4094], [1], [True], pcp_partitioned=False, pcp_size=1
    )

    idx_md = indexer_builder.build(0, cm)
    swa_md = swa_builder.build(0, cm)

    assert _split_counts(idx_md) == _split_counts(swa_md) == (1, 0, 1, 0)
