# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from unittest.mock import MagicMock

import pytest
import torch

from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops import triton_unified_attention as attention
from vllm.v1.attention.ops.triton_attention_helpers import (
    apply_softcap,
    compute_tile_loop_bounds,
    softmax_step,
    split_k_segment_layout,
)
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    reduce_segments,
    unified_attention,
)
from vllm.v1.kv_cache_interface import KVQuantMode

pytestmark = pytest.mark.skip_global_cleanup

DEVICE_TYPE = current_platform.device_type

NUM_HEADS = [(4, 4), (8, 2), (5, 1)]
HEAD_SIZES = [128, 256]
BLOCK_SIZES = [16]

DTYPES = [torch.bfloat16]
QDTYPES = [None, current_platform.fp8_dtype()]
FP8_DTYPE = current_platform.fp8_dtype()

# one value large enough to test overflow in index calculation.
# one value small enough to test the schema op check
NUM_BLOCKS = [32768, 2048]

# 0: use 2D kernel for decode
# 8: use 3D kernel for decode
SEQ_THRESHOLD_3D_VALUES = [0, 8]


def _scratch(rows):
    shapes = [(rows, 8, 16, 128), (rows, 8, 16), (rows, 8, 16)]
    return [torch.empty(shape, dtype=torch.float32, device="cpu") for shape in shapes]


def _launch_kwargs(
    monkeypatch,
    query_len,
    scratch,
    *,
    causal=True,
    threshold=8,
    mm_prefix=None,
    num_seqs=2,
    window_size=(-1, -1),
    chunk_lookback=-1,
    rswa_window=None,
    window_aware_segments=True,
    num_query_heads=8,
    head_size=128,
    block_size=128,
    table_cols=1,
    with_qq_bias=False,
):
    """Run the launcher with both kernels mocked. Returns the launch kwargs of
    kernel_unified_attention and of reduce_segments (None if not launched)."""
    query = torch.empty(
        (num_seqs * query_len, num_query_heads, head_size),
        dtype=torch.bfloat16,
        device="cpu",
    )
    cache = torch.empty(
        (1, block_size, 1, head_size), dtype=torch.bfloat16, device="cpu"
    )
    kernel = MagicMock()
    reduce = MagicMock()
    monkeypatch.setattr(attention, "kernel_unified_attention", kernel)
    monkeypatch.setattr(attention, "reduce_segments", reduce)
    unified_attention(
        query,
        cache,
        cache,
        torch.empty_like(query),
        torch.arange(num_seqs + 1, dtype=torch.int32, device="cpu") * query_len,
        query_len,
        torch.full(
            (num_seqs,), table_cols * block_size, dtype=torch.int32, device="cpu"
        ),
        table_cols * block_size,
        head_size**-0.5,
        causal,
        window_size,
        torch.zeros((num_seqs, table_cols), dtype=torch.int32, device="cpu"),
        0.0,
        None,
        None,
        None,
        seq_threshold_3D=threshold,
        num_par_softmax_segments=16,
        softmax_segm_output=scratch[0],
        softmax_segm_max=scratch[1],
        softmax_segm_expsum=scratch[2],
        mm_prefix_range=mm_prefix,
        qq_bias=torch.zeros((query_len, query_len), device="cpu")
        if with_qq_bias
        else None,
        chunk_lookback=chunk_lookback,
        rswa_prefix_lens=(
            torch.zeros(num_seqs, dtype=torch.int32, device="cpu")
            if rswa_window is not None
            else None
        ),
        rswa_window=rswa_window,
        window_aware_segments=window_aware_segments,
    )
    reduce_call = reduce.__getitem__.return_value.call_args
    return (
        kernel.__getitem__.return_value.call_args.kwargs,
        None if reduce_call is None else reduce_call.kwargs,
    )


def _uses_splitk(monkeypatch, query_len, scratch, **options):
    return _launch_kwargs(monkeypatch, query_len, scratch, **options)[0]["IS_3D"]


def _spy_reduce_segments(monkeypatch):
    original = attention.reduce_segments
    grids = []

    def launch(grid):
        grids.append(grid)
        return original[grid]

    spy = MagicMock()
    spy.__getitem__.side_effect = launch
    monkeypatch.setattr(attention, "reduce_segments", spy)
    return grids


@pytest.mark.parametrize(
    "query_len,options,expected",
    [
        (1, {}, True),
        (1, {"causal": False}, True),
        (5, {}, True),
        (6, {"num_seqs": 1}, True),
        (8, {}, True),
        (9, {"num_seqs": 1}, False),
        (5, {"causal": False}, False),
        (5, {"causal": "per_sequence"}, False),
        (5, {"threshold": 1}, False),
        (5, {"batch_invariant": True}, False),
        (5, {"mm_prefix": True}, False),
        # BLOCK_Q is 2 for 8 query heads per KV head: 4 * ceil(4 / 2) <= 8.
        (4, {"num_seqs": 4}, True),
        (5, {"num_seqs": 4}, False),
        (5, {"scratch_rows": 9}, False),
    ],
)
def test_splitk_admission_preserves_decode_and_bounds_verification(
    monkeypatch, query_len, options, expected
):
    options = options.copy()
    monkeypatch.setattr(
        attention, "is_batch_invariant", options.pop("batch_invariant", False)
    )
    num_seqs = options.setdefault("num_seqs", 2)
    if options.get("causal") == "per_sequence":
        options["causal"] = torch.ones(num_seqs, dtype=torch.bool, device="cpu")
    if options.get("mm_prefix"):
        options["mm_prefix"] = torch.zeros(
            (num_seqs, 1, 2), dtype=torch.int32, device="cpu"
        )
    scratch = _scratch(options.pop("scratch_rows", num_seqs * query_len))
    assert _uses_splitk(monkeypatch, query_len, scratch, **options) is expected


@pytest.mark.parametrize(
    "query_len,options,expect_3d,expect_window_segments",
    [
        (1, {}, True, True),
        (1, {"window_size": (-1, -1)}, True, False),
        (1, {"window_aware_segments": False}, True, False),
        # Spec-decode verify still runs split-K, but with several queries.
        (5, {}, True, False),
        (1, {"threshold": 1}, False, False),
        (1, {"causal": False}, True, False),
        (1, {"causal": "per_sequence"}, True, False),
        (1, {"mm_prefix": True}, True, False),
        (1, {"chunk_lookback": 1}, True, False),
        (1, {"rswa_window": 512}, True, False),
    ],
)
def test_window_aware_segments_gate(
    monkeypatch, query_len, options, expect_3d, expect_window_segments
):
    """Only plain causal sliding-window decode splits the window's tiles into
    the split-K segments, and both kernels get the same segment layout."""
    num_seqs = 2
    options = {"window_size": (1023, 0), **options}
    if options.get("causal") == "per_sequence":
        options["causal"] = torch.ones(num_seqs, dtype=torch.bool, device="cpu")
    if options.get("mm_prefix"):
        options["mm_prefix"] = torch.zeros(
            (num_seqs, 1, 2), dtype=torch.int32, device="cpu"
        )
    kernel, reduce = _launch_kwargs(
        monkeypatch,
        query_len,
        _scratch(num_seqs * query_len),
        num_seqs=num_seqs,
        **options,
    )
    assert kernel["IS_3D"] is expect_3d
    assert kernel["WINDOW_SEGMENTS"] is expect_window_segments
    if expect_3d:
        assert reduce["WINDOW_SEGMENTS"] is expect_window_segments
        assert reduce["SLIDING_WINDOW"] == (1024 if expect_window_segments else 0)
    else:
        assert reduce is None


@pytest.mark.parametrize(
    "capability,query_len,options,expected",
    [
        ((9, 0), 1, {}, {"num_stages": 2, "maxnreg": 168}),
        ((9, 0), 9, {}, {"num_stages": 2, "maxnreg": 168}),
        ((10, 0), 1, {}, {"num_stages": 2, "maxnreg": 168}),
        ((10, 3), 1, {}, {"num_stages": 2, "maxnreg": 168}),
        # SM100's tuned large-head prefill launch (BLOCK_M 32, 8 warps).
        ((10, 0), 9, {}, {"num_stages": 2, "num_warps": 8}),
        # The 168-register cap is for BLOCK_M 16 at head size 256 only.
        # SM90 head size 512 3D decode uses its tuned 2-stage, 4-warp launch.
        ((9, 0), 1, {"head_size": 512}, {"num_stages": 2, "num_warps": 4}),
        ((9, 0), 1, {"num_query_heads": 32}, {}),
        ((9, 0), 1, {"head_size": 128}, {}),
        ((9, 0), 1, {"window_size": (-1, -1)}, {}),
        ((9, 0), 9, {"causal": False}, {}),
        ((8, 0), 1, {}, {}),
        ((12, 0), 1, {}, {}),
    ],
)
def test_sm90_sm100_window_v_load_launch(
    monkeypatch, capability, query_len, options, expected
):
    """The SM90 / SM100 head-256 window launch (2 stages, 168 registers) only
    applies to BLOCK_M 16 with default warps; other shapes keep the defaults."""
    monkeypatch.setattr(attention, "is_batch_invariant", False)
    monkeypatch.setattr(attention, "is_gfx1100", False)
    monkeypatch.setattr(attention, "is_gfx1201", False)
    platform = type(current_platform)
    monkeypatch.setattr(platform, "is_cuda", lambda self: True)
    monkeypatch.setattr(platform, "is_xpu", lambda self: False)
    monkeypatch.setattr(
        platform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(*capability)),
    )
    options = {"window_size": (1023, 0), "head_size": 256, **options}
    kernel, _ = _launch_kwargs(
        monkeypatch, query_len, _scratch(2 * query_len), **options
    )
    launch = {
        key: kernel[key]
        for key in ("num_stages", "num_warps", "maxnreg")
        if key in kernel
    }
    assert launch == expected


@triton.jit
def _split_k_tile_ranges(
    output_ptr,
    seq_lens_ptr,
    SLIDING_WINDOW: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    WINDOW_SEGMENTS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    segm_idx = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    base_tile, tiles_per_segment, num_active = split_k_segment_layout(
        seq_len, 16, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
    )
    # One decode query at position seq_len - 1, as in kernel_unified_attention.
    loop_lo, loop_hi, _ = compute_tile_loop_bounds(
        seq_len - 1,  # context_len
        seq_len,
        1,  # cur_batch_query_len
        0,  # q_block_local_idx
        segm_idx,
        tiles_per_segment,
        TILE_SIZE,
        16,  # BLOCK_M
        2,  # BLOCK_Q
        8,  # num_queries_per_kv
        SLIDING_WINDOW,
        False,  # USE_MM_PREFIX
        True,  # IS_3D
        segm_base_tile_or_0=base_tile,
    )
    out = output_ptr + (seq_idx * 16 + segm_idx) * 3
    tl.store(out, loop_lo)
    tl.store(out + 1, loop_hi)
    tl.store(out + 2, num_active)


@pytest.mark.parametrize(
    "sliding_window,tile_size,window_segments,seq_lens",
    [
        (2048, 16, True, [1, 100, 2047, 2048, 2049, 4096, 4103, 33000, 131072]),
        # All 16 segments active.
        (1024, 32, True, [4096, 131072]),
        # 17 window tiles: 2 per segment, only 9 segments active.
        (257, 16, True, [1040]),
        # Windows that are not / are a multiple of the tile size.
        (17, 16, True, [1, 16, 17, 18, 1000]),
        (16, 16, True, [16, 17, 33]),
        # Window inside a single tile.
        (8, 32, True, [1, 5000]),
        # Without window segments the whole sequence is split, as before.
        (0, 16, False, [1, 1000, 4103]),
    ],
)
def test_split_k_window_segment_tile_ranges(
    sliding_window, tile_size, window_segments, seq_lens
) -> None:
    """Active split-K segments walk disjoint, consecutive slices of the
    window's tiles that cover it exactly, at most cdiv(window_tiles, 16)
    tiles each; inactive segments walk nothing."""
    num_segments = 16
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE_TYPE)
    ranges = torch.empty(
        (len(seq_lens), num_segments, 3), dtype=torch.int32, device=DEVICE_TYPE
    )
    _split_k_tile_ranges[(len(seq_lens), num_segments)](
        ranges,
        seq_lens_t,
        SLIDING_WINDOW=sliding_window,
        TILE_SIZE=tile_size,
        WINDOW_SEGMENTS=window_segments,
    )
    for seq_len, seq_ranges in zip(seq_lens, ranges.tolist()):
        end_tile = -(-seq_len // tile_size)
        first_tile = 0
        if window_segments:
            first_tile = max(seq_len - sliding_window, 0) // tile_size
        num_tiles = end_tile - first_tile
        per_segment = -(-num_tiles // num_segments)
        num_active = -(-num_tiles // per_segment)
        if not window_segments:
            assert per_segment == -(-seq_len // (num_segments * tile_size))
        for segm_idx, (lo, hi, active) in enumerate(seq_ranges):
            assert active == num_active
            if segm_idx < num_active:
                assert lo < hi
                assert (lo, hi) == (
                    first_tile + segm_idx * per_segment,
                    min(first_tile + (segm_idx + 1) * per_segment, end_tile),
                )
            else:
                assert hi <= lo


@pytest.mark.parametrize("empty_state", ["masked", "unvisited", "all_empty"])
def test_reduce_segments_ignores_empty_softmax_states(empty_state: str) -> None:
    """Empty segments must not suppress strongly negative, nonempty segments."""
    output = torch.full((1, 1, 32), float("nan"), device=DEVICE_TYPE)
    partial = torch.zeros((1, 1, 16, 32), device=DEVICE_TYPE)
    maxima = torch.full((1, 1, 16), -float("inf"), device=DEVICE_TYPE)
    masses = torch.ones_like(maxima)
    if empty_state != "all_empty":
        partial[:, :, 0] = 3.0
        maxima[:, :, 0] = -1000.0
    if empty_state in ("masked", "all_empty"):
        maxima[:, :, 1:] = 0.0
        masses[:, :, 1:] = 0.0
    reduce_segments[(1, 1)](
        output,
        partial,
        maxima,
        masses,
        torch.tensor([32], dtype=torch.int32, device=DEVICE_TYPE),
        1,
        1,
        1.0,
        output.stride(0),
        output.stride(1),
        1,
        16,
        32,
        32,
        torch.tensor([0, 1], dtype=torch.int32, device=DEVICE_TYPE),
        16,
        16,
        False,
    )
    torch.testing.assert_close(
        output, torch.full_like(output, 0.0 if empty_state == "all_empty" else 3.0)
    )


@triton.jit
def _softmax_after_empty_tile(output_ptr):
    maximum = tl.full((1,), float("-inf"), tl.float32)
    mass = tl.full((1,), 1.0, tl.float32)
    empty_scores = tl.full((1, 16), float("-inf"), tl.float32)
    maximum, mass, _, _ = softmax_step(empty_scores, maximum, mass)
    scores = tl.full((1, 16), -1000.0, tl.float32)
    _, mass, probabilities, _ = softmax_step(scores, maximum, mass)
    tl.store(output_ptr + tl.arange(0, 16), tl.sum(probabilities, axis=0) / mass)


def test_splitk_softmax_recovers_after_fully_masked_tile() -> None:
    """A masked first tile must not suppress later, strongly negative logits."""
    probabilities = torch.empty(16, device=DEVICE_TYPE)
    _softmax_after_empty_tile[(1,)](probabilities)
    torch.testing.assert_close(probabilities, torch.full_like(probabilities, 1 / 16))


@pytest.mark.parametrize(
    "query_lens,seq_lens", [([5, 0], [5, 0]), ([0], [0]), ([5], [0]), ([5], [5])]
)
def test_reduce_segments_leaves_graph_padding_untouched(query_lens, seq_lens) -> None:
    """A padded reducer row must return before reading sequence or scratch data."""
    output = torch.full((10, 1, 32), 123.0, device=DEVICE_TYPE)
    partial = torch.zeros((10, 1, 16, 32), device=DEVICE_TYPE)
    maxima = torch.zeros((10, 1, 16), device=DEVICE_TYPE)
    masses = torch.ones_like(maxima)
    query_starts = torch.tensor(
        [0] + query_lens, dtype=torch.int32, device=DEVICE_TYPE
    ).cumsum(0, dtype=torch.int32)
    reduce_segments[(10, 1)](
        output,
        partial,
        maxima,
        masses,
        torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE_TYPE),
        len(seq_lens),
        1,
        1.0,
        output.stride(0),
        output.stride(1),
        1,
        16,
        32,
        32,
        query_starts,
        16,
        16,
        False,
    )
    active_rows = sum(q for q, kv in zip(query_lens, seq_lens) if kv > 0)
    torch.testing.assert_close(
        output[:active_rows], torch.zeros_like(output[:active_rows])
    )
    torch.testing.assert_close(
        output[active_rows:], torch.full_like(output[active_rows:], 123.0)
    )


@pytest.mark.parametrize(
    ("seq_lens", "num_heads", "q_dtype"),
    [
        *[
            pytest.param([(w, 128), (w, 129), (w, 257)], (8, 1), None, id=f"w{w}")
            for w in range(2, MAX_3D_QUERY_LEN + 1, 2)
        ],
        # Prefill chunk, verification, decode, padding, short query.
        pytest.param(
            [(8, 8), (6, 129), (1, 257), (0, 0), (3, 64)], (8, 1), None, id="mixed"
        ),
        *[
            pytest.param(
                [(6, 128), (6, 129), (6, 257)],
                heads,
                FP8_DTYPE,
                id=f"w6-fp8q-kv{heads[1]}",
            )
            for heads in [(8, 1), (8, 8)]
        ],
    ],
)
@pytest.mark.parametrize("sliding_window", [None, 32])
def test_speculative_splitk_matches_reference(
    monkeypatch, seq_lens, num_heads, q_dtype, sliding_window
):
    reduce_grids = _spy_reduce_segments(monkeypatch)
    test_triton_unified_attn(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size=128,
        sliding_window=sliding_window,
        dtype=torch.bfloat16,
        block_size=128,
        soft_cap=None,
        num_blocks=8,
        q_dtype=q_dtype,
        seq_threshold_3D=32,
    )
    assert len(reduce_grids) == 1


def test_speculative_splitk_bf16_query_fp8_kv(monkeypatch):
    reduce_grids = _spy_reduce_segments(monkeypatch)
    test_triton_unified_attn_bf16_query_fp8_kv(
        seq_lens=[(6, 128), (6, 129), (6, 4097)],
        num_heads=(8, 1),
        head_size=128,
        block_size=128,
        num_blocks=64,
        seq_threshold_3D=16,
    )
    assert len(reduce_grids) == 1


@triton.jit
def _compute_clamped_mm_tile_bounds(
    output_ptr,
    mm_prefix_range_ptr,
    USE_CAUSAL: tl.constexpr,
    USE_PER_SEQ_CAUSAL: tl.constexpr,
    CHUNK_LOOKBACK: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        0,  # context_len
        4096,  # seq_len
        4096,  # cur_batch_query_len
        140,  # q_block_local_idx: query positions [1120, 1127]
        0,  # segm_idx_or_0
        0,  # tiles_per_segment_or_0
        32,  # TILE_SIZE
        16,  # BLOCK_M
        8,  # BLOCK_Q
        2,  # num_queries_per_kv
        1024,  # SLIDING_WINDOW
        True,  # USE_MM_PREFIX
        False,  # IS_3D
        USE_CAUSAL,
        USE_PER_SEQ_CAUSAL,
        CHUNK_LOOKBACK,
        CHUNK_SIZE,
        False,  # USE_R_SWA
        True,  # MM_PREFIX_CLAMP_SW
        2,  # MAX_MM_RANGES
        mm_prefix_range_ptr,
        0,  # seq_idx
    )
    tl.store(output_ptr, loop_lo)
    tl.store(output_ptr + 1, loop_hi)
    tl.store(output_ptr + 2, max_seq_prefix_len)


def test_clamped_mm_prefix_prunes_sliding_window_tiles() -> None:
    """Retain an intersecting image range without scanning the full sequence."""
    mm_prefix_ranges = torch.tensor(
        [[[1024, 2303], [0, 0]]], dtype=torch.int32, device=DEVICE_TYPE
    )
    bounds = torch.empty(3, dtype=torch.int32, device=DEVICE_TYPE)

    _compute_clamped_mm_tile_bounds[(1,)](
        bounds,
        mm_prefix_ranges,
        USE_CAUSAL=True,
        USE_PER_SEQ_CAUSAL=False,
        CHUNK_LOOKBACK=-1,
        CHUNK_SIZE=-1,
    )

    # The range is wider than the sliding window, so the upper bound must use
    # its inclusive endpoint rather than query_pos + sliding_window.
    assert bounds.tolist() == [3, 72, 4096]


@pytest.mark.parametrize(
    ("use_causal", "use_per_seq_causal"), [(False, False), (True, True)]
)
def test_clamped_mm_prefix_preserves_noncausal_right_window(
    use_causal: bool, use_per_seq_causal: bool
) -> None:
    """Union the non-causal right window with intersecting image ranges."""
    mm_prefix_ranges = torch.tensor(
        [[[1024, 1500], [0, 0]]], dtype=torch.int32, device=DEVICE_TYPE
    )
    bounds = torch.empty(3, dtype=torch.int32, device=DEVICE_TYPE)

    _compute_clamped_mm_tile_bounds[(1,)](
        bounds,
        mm_prefix_ranges,
        USE_CAUSAL=use_causal,
        USE_PER_SEQ_CAUSAL=use_per_seq_causal,
        CHUNK_LOOKBACK=-1,
        CHUNK_SIZE=-1,
    )

    # q_hi=1127 and window=1024 admit keys through 2150, beyond the image
    # range endpoint at 1500. Tile 67 must therefore remain in the loop.
    assert bounds.tolist() == [3, 68, 4096]


def ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    causal: bool = True,
) -> torch.Tensor:
    num_seqs = len(query_lens)
    block_tables = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    head_size_v = value_cache.shape[-1]

    outputs: list[torch.Tensor] = []
    start_idx = 0
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        q = query[start_idx : start_idx + query_len]
        q *= scale

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables[i, :num_kv_blocks]

        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size_v)
        v = v[:kv_len]

        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        empty_mask = torch.ones(query_len, kv_len)
        if causal:
            mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        else:
            mask = torch.zeros(query_len, kv_len, dtype=torch.bool)
        if sliding_window is not None:
            sliding_window_mask = (
                torch.triu(
                    empty_mask, diagonal=kv_len - (query_len + sliding_window) + 1
                )
                .bool()
                .logical_not()
            )
            mask |= sliding_window_mask
            if not causal:
                right_mask = torch.triu(
                    empty_mask, diagonal=kv_len - query_len + sliding_window
                ).bool()
                mask |= right_mask
        if soft_cap is not None and soft_cap > 0:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        attn.masked_fill_(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        out = torch.einsum("hqk,khd->qhd", attn, v)

        outputs.append(out)
        start_idx += query_len

    return torch.cat(outputs, dim=0)


@torch.inference_mode()
def test_fp8_softmax_preserves_small_probabilities() -> None:
    """Keep exp(-8) contributions that underflow when cast directly to E4M3."""
    device = torch.device(DEVICE_TYPE)
    num_tokens = block_size = 32
    head_size = 128

    query = torch.zeros(1, 1, head_size, dtype=FP8_DTYPE, device=device)
    query[..., 0] = 1
    key_cache = torch.zeros(1, block_size, 1, head_size, dtype=FP8_DTYPE, device=device)
    key_cache[:, 1:, :, 0] = -8
    value_cache = torch.ones_like(key_cache)
    value_cache[:, 0] = 0
    output = torch.empty(1, 1, head_size, dtype=torch.bfloat16, device=device)

    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    seqused_k = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        seqused_k=seqused_k,
        max_seqlen_k=num_tokens,
        softmax_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )

    scores = torch.einsum("qhd,thd->qht", query.float(), key_cache[0].float())
    probabilities = torch.softmax(scores, dim=-1)
    expected = torch.einsum("qht,thd->qhd", probabilities, value_cache[0].float())

    torch.testing.assert_close(output.float(), expected, atol=5e-5, rtol=1e-2)


def ref_paged_clamped_mm_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    mm_ranges: list[list[tuple[int, int]]],
    scale: float,
    sliding_window: int,
    chunk_lookback: int,
) -> torch.Tensor:
    block_tables_cpu = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    chunk_size = sliding_window // (chunk_lookback + 1)

    outputs: list[torch.Tensor] = []
    query_start = 0
    for req_idx, (query_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        query_i = query[query_start : query_start + query_len].float()
        context_len = kv_len - query_len
        query_pos = torch.arange(query_len, device=query.device) + context_len
        key_pos = torch.arange(kv_len, device=query.device)

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_cpu[req_idx, :num_kv_blocks]
        key_i = key_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        value_i = value_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        if query_i.shape[1] != key_i.shape[1]:
            repeats = query_i.shape[1] // key_i.shape[1]
            key_i = torch.repeat_interleave(key_i, repeats, dim=1)
            value_i = torch.repeat_interleave(value_i, repeats, dim=1)

        delta = query_pos[:, None] - key_pos[None, :]
        keep = (delta >= 0) & (
            query_pos[:, None] // chunk_size - key_pos[None, :] // chunk_size
            <= chunk_lookback
        )
        for range_start, range_end in mm_ranges[req_idx]:
            q_in_range = (query_pos >= range_start) & (query_pos <= range_end)
            k_in_range = (key_pos >= range_start) & (key_pos <= range_end)
            mm_mask = q_in_range[:, None] & k_in_range[None, :]
            keep |= mm_mask & (delta < sliding_window)

        scores = torch.einsum("qhd,khd->hqk", query_i, key_i.float()) * scale
        scores.masked_fill_(~keep[None], float("-inf"))
        probs = scores.softmax(-1).to(value_i.dtype)
        outputs.append(torch.einsum("hqk,khd->qhd", probs, value_i))
        query_start += query_len

    return torch.cat(outputs)


@torch.inference_mode()
def test_triton_unified_attn_clamped_mm_matches_dense_reference() -> None:
    set_random_seed(0)
    query_lens = [384, 96]
    kv_lens_list = [384, 320]
    mm_ranges = [[(32, 351)], [(160, 287)]]
    sliding_window = 128
    chunk_lookback = 0
    block_size = 16
    num_query_heads = 4
    num_kv_heads = 2
    head_size = 128
    scale = head_size**-0.5

    query = torch.randn(
        sum(query_lens),
        num_query_heads,
        head_size,
        dtype=torch.bfloat16,
        device=DEVICE_TYPE,
    )
    num_blocks_per_req = [
        (kv_len + block_size - 1) // block_size for kv_len in kv_lens_list
    ]
    total_blocks = sum(num_blocks_per_req)
    key_cache = torch.randn(
        total_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=torch.bfloat16,
        device=DEVICE_TYPE,
    )
    value_cache = torch.randn_like(key_cache)

    block_tables = torch.zeros(
        len(query_lens),
        max(num_blocks_per_req),
        dtype=torch.int32,
        device=DEVICE_TYPE,
    )
    block_start = 0
    for req_idx, num_blocks in enumerate(num_blocks_per_req):
        block_tables[req_idx, :num_blocks] = torch.arange(
            block_start,
            block_start + num_blocks,
            dtype=torch.int32,
            device=DEVICE_TYPE,
        )
        block_start += num_blocks

    cu_seqlens_q = torch.tensor(
        [0] + query_lens, dtype=torch.int32, device=DEVICE_TYPE
    ).cumsum(0, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device=DEVICE_TYPE)
    mm_prefix_range = torch.tensor(
        [[[32, 351]], [[160, 287]]], dtype=torch.int32, device=DEVICE_TYPE
    )
    actual = torch.empty_like(query)

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=actual,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(query_lens),
        seqused_k=kv_lens,
        max_seqlen_k=max(kv_lens_list),
        softmax_scale=scale,
        causal=True,
        window_size=(sliding_window - 1, 0),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        mm_prefix_range=mm_prefix_range,
        chunk_lookback=chunk_lookback,
        mm_prefix_clamp_sliding_window=True,
    )

    expected = ref_paged_clamped_mm_attn(
        query,
        key_cache,
        value_cache,
        query_lens,
        kv_lens_list,
        block_tables,
        mm_ranges,
        scale,
        sliding_window,
        chunk_lookback,
    )
    chunk_only = ref_paged_clamped_mm_attn(
        query,
        key_cache,
        value_cache,
        query_lens,
        kv_lens_list,
        block_tables,
        [[], []],
        scale,
        sliding_window,
        chunk_lookback,
    )

    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)
    assert not torch.allclose(expected, chunk_only, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 64, 128, 256])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("q_dtype", QDTYPES)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    dtype: torch.dtype,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    q_dtype: torch.dtype | None,
    seq_threshold_3D: int,
) -> None:
    torch.set_default_device(DEVICE_TYPE)

    set_random_seed(0)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty_like(query)

    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    q_descale = None
    k_descale = None
    v_descale = None
    kv_quant_mode = KVQuantMode.NONE
    if q_dtype is not None:
        # Use non-1 scales so FP8 Q/K/V descale handling is tested explicitly.
        q_scale = torch.tensor(0.75, dtype=torch.float32)
        k_scale = torch.tensor(0.5, dtype=torch.float32)
        v_scale = torch.tensor(0.25, dtype=torch.float32)
        q_descale = q_scale
        scale_shape = (num_seqs, num_kv_heads)
        k_descale = torch.full(scale_shape, k_scale.item(), dtype=torch.float32)
        v_descale = torch.full(scale_shape, v_scale.item(), dtype=torch.float32)
        maybe_quantized_query = (query / q_scale).to(q_dtype)
        maybe_quantized_key_cache = (key_cache / k_scale).to(q_dtype)
        maybe_quantized_value_cache = (value_cache / v_scale).to(q_dtype)
        kv_quant_mode = KVQuantMode.FP8_PER_TENSOR

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    scratch_rows = seq_threshold_3D * (
        max_query_len if max_query_len <= MAX_3D_QUERY_LEN else 1
    )
    softmax_segm_output = torch.empty(
        (scratch_rows, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (scratch_rows, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (scratch_rows, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=maybe_quantized_query,
        k=maybe_quantized_key_cache,
        v=maybe_quantized_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
        kv_quant_mode=kv_quant_mode,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )
    atol, rtol = 1.5e-2, 1e-2
    if q_dtype is not None:
        atol, rtol = 1.5e-1, 1.5e-1
    (
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output - ref_output))}",
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (1, 37), (1, 600), (1, 2011)],
        [(1, 1328), (1, 37), (5, 600), (129, 2011)],
    ],
)
@pytest.mark.parametrize("num_heads", [(16, 8), (8, 2)])
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("sliding_window", [64, 1024])
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_sliding_window_ignores_nan_outside_window(
    monkeypatch,
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int,
    seq_threshold_3D: int,
) -> None:
    """Cached K/V outside a causal sliding window must not reach the output,
    even when it holds NaN (stale blocks). Decode-only batches with a split-K
    threshold run the 3D kernel, the others the 2D kernel."""
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)
    reduce_grids = _spy_reduce_segments(monkeypatch)
    query_lens = [q for q, _ in seq_lens]
    kv_lens = torch.tensor([k for _, k in seq_lens], dtype=torch.int32)
    num_query_heads, num_kv_heads = num_heads
    block_size = 16
    max_blocks = (int(kv_lens.max()) + block_size - 1) // block_size
    num_blocks = len(seq_lens) * max_blocks
    scale = head_size**-0.5

    query = torch.randn(
        sum(query_lens), num_query_heads, head_size, dtype=torch.bfloat16
    )
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=torch.bfloat16
    )
    value_cache = torch.randn_like(key_cache)
    # Distinct blocks per sequence: each cached token belongs to one window.
    block_tables = torch.randperm(num_blocks, dtype=torch.int32).view(
        len(seq_lens), max_blocks
    )
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    ref_output = ref_paged_attn(
        query=query.clone(),
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=None,
    )
    for i, (query_len, kv_len) in enumerate(seq_lens):
        pos = torch.arange(max(kv_len - query_len + 1 - sliding_window, 0))
        blocks = block_tables[i, pos // block_size].long()
        key_cache[blocks, pos % block_size] = float("nan")
        value_cache[blocks, pos % block_size] = float("nan")

    num_segments = 16
    head_size_padded = next_power_of_2(head_size)
    scratch_rows = seq_threshold_3D * (
        max(query_lens) if max(query_lens) <= MAX_3D_QUERY_LEN else 1
    )
    output = torch.empty_like(query)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max(query_lens),
        max_seqlen_k=int(kv_lens.max()),
        softmax_scale=scale,
        causal=True,
        window_size=(sliding_window - 1, 0),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=torch.empty(
            (scratch_rows, num_query_heads, num_segments, head_size_padded),
            dtype=torch.float32,
        ),
        softmax_segm_max=torch.empty(
            (scratch_rows, num_query_heads, num_segments), dtype=torch.float32
        ),
        softmax_segm_expsum=torch.empty(
            (scratch_rows, num_query_heads, num_segments), dtype=torch.float32
        ),
        kv_quant_mode=KVQuantMode.NONE,
    )
    assert len(reduce_grids) == int(seq_threshold_3D > 0 and max(query_lens) == 1)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_bf16_query_fp8_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    num_blocks: int,
    seq_threshold_3D: int,
) -> None:
    """Test bf16 Q with FP8 per-tensor KV cache (dequant via _cast_kv_tile)."""
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)

    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (-1, -1)
    scale = head_size**-0.5

    dtype = torch.bfloat16
    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)

    k_scale = torch.tensor(0.5, dtype=torch.float32)
    v_scale = torch.tensor(0.25, dtype=torch.float32)
    fp8_key_cache = (key_cache / k_scale).to(FP8_DTYPE)
    fp8_value_cache = (value_cache / v_scale).to(FP8_DTYPE)

    scale_shape = (num_seqs, num_kv_heads)
    k_descale = torch.full(scale_shape, k_scale.item(), dtype=torch.float32)
    v_descale = torch.full(scale_shape, v_scale.item(), dtype=torch.float32)

    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty_like(query)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    scratch_rows = seq_threshold_3D * (
        max_query_len if max_query_len <= MAX_3D_QUERY_LEN else 1
    )
    softmax_segm_output = torch.empty(
        (scratch_rows, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (scratch_rows, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (scratch_rows, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=query,
        k=fp8_key_cache,
        v=fp8_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_t,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=k_descale,
        v_descale=v_descale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
    )

    atol, rtol = 1.5e-1, 1.5e-1
    (
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output - ref_output))}",
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (5, 18), (129, 463)],
        [(1, 523), (1, 37), (1, 2011)],
        [(1, 1)] * 533,
        [(533, 533)] * 533,
    ],
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 64, 128, 256])
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_fp16_input_fp8_output(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    seq_threshold_3D: int,
) -> None:
    """Test with fp16 input and fp8 output using output_scale."""
    torch.set_default_device(DEVICE_TYPE)

    set_random_seed(0)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    dtype = torch.float16
    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_tensor = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty(sum(query_lens), num_query_heads, head_size, dtype=FP8_DTYPE)

    output_scale = torch.tensor(0.5, dtype=torch.float32)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_tensor,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        output_scale=output_scale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )

    output_fp16 = output.to(torch.float32) * output_scale.item()
    output_fp16 = output_fp16.to(torch.float16)

    atol, rtol = 2e-1, 2e-1
    (
        torch.testing.assert_close(output_fp16, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output_fp16 - ref_output))}",
    )


# USE_TD path covers two head-size regimes:
# - pow2 (HEAD_SIZE == HEAD_SIZE_PADDED): full TD path including Q/O.
# - non-pow2 (96, HEAD_SIZE_PADDED=128): gates USE_TD_QO off — Q load
#   and output store fall back to pointer path, KV tile TD load remains.
# The non-pow2 case mirrors real models like Phi-3-mini (head_size=96).
HEAD_SIZES_USE_TD = [128, 256, 96]


def _run_use_td_case(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    sliding_window: int | None,
    soft_cap: float | None,
    seq_threshold_3D: int,
    dtype: torch.dtype = torch.bfloat16,
    num_blocks: int = 2048,
) -> None:
    """Shared driver for the USE_TD test cases.

    Runs `unified_attention(..., use_td=True)` and compares against the
    reference paged-attention implementation that the sibling non-TD
    tests use.
    """
    if not current_platform.is_xpu():
        pytest.skip("TRITON_ATTN only uses tensor descriptors on XPU")
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)

    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_tensor = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty_like(query)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_tensor,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
        use_td=True,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES_USE_TD)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 128])
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_use_td(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    seq_threshold_3D: int,
) -> None:
    """Exercise the USE_TD (tensor-descriptor) Q/K/V load/store path.

    Covers both 2D and 3D kernels via `seq_threshold_3D`. Two routes
    to the USE_TD_QO=False fallback (pointer path for Q/O with TD still
    active for KV tile loads):

    - non-pow2 `num_queries_per_kv` via `NUM_HEADS` entry `(5, 1)`,
    - non-pow2 `head_size` via `HEAD_SIZES_USE_TD` entry `96`.
    """
    _run_use_td_case(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size=head_size,
        block_size=block_size,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        seq_threshold_3D=seq_threshold_3D,
        num_blocks=num_blocks,
    )


# Prefill-heavy shape: long query drives the prefill kernel path where
# ``_get_tile_size`` returns 32, which exceeds block_size=16 and must be
# clamped by the fix in 'clamp TILE_SIZE to block_size when USE_TD'.
# Only the prefill launch exercises the clamp, so parameterize only over
# the (num_heads, seq_threshold_3D=0) combinations needed to cover it.
@pytest.mark.parametrize("num_heads", [(4, 4), (5, 1)])
@torch.inference_mode()
def test_triton_unified_attn_use_td_tile_clamp(
    num_heads: tuple[int, int],
) -> None:
    """Regression guard: `USE_TD` needs `BLOCK_SIZE % TILE_SIZE == 0`.

    With `block_size=16` and `head_size=128` (non-Gemma3),
    `_get_tile_size` returns 32 for prefill, which violates the
    `USE_TD` constraint unless clamped to `block_size`.  Without
    the clamp the triton kernel `static_assert` fires at compile time.
    """
    _run_use_td_case(
        seq_lens=[(256, 256), (128, 128)],
        num_heads=num_heads,
        head_size=128,
        block_size=16,
        sliding_window=None,
        soft_cap=None,
        seq_threshold_3D=0,
    )


@triton.jit
def _softcap_probe_kernel(
    scores_ptr,
    out_ptr,
    numel,
    soft_cap,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    scores = tl.load(scores_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, apply_softcap(scores, soft_cap), mask=mask)


@torch.inference_mode()
def test_softcap_does_not_overflow_on_large_scores() -> None:
    """Scores above ~88 * soft_cap must not overflow to inf/NaN.

    The exp-based softcap computes `(exp(y) - exp(-y)) / (exp(y) + exp(-y))`
    with `y = S / soft_cap`. For `|y| > ~88` the exponentials overflow to
    `inf` and the ratio becomes `inf / inf = NaN`, poisoning the whole
    attention row. Gemma-2 style models use `attn_logit_softcapping = 50`,
    so scores above 4400 are in range for their large attention logits.
    """
    soft_cap = 50.0
    scores = torch.tensor(
        [1.0, 100.0, 1000.0, 3000.0, 5000.0, 10000.0, -1.0, -10000.0, 4400.0],
        device=DEVICE_TYPE,
        dtype=torch.float32,
    )
    out = torch.empty_like(scores)
    _softcap_probe_kernel[(1,)](scores, out, scores.numel(), soft_cap, BLOCK=16)
    ref = soft_cap * torch.tanh(scores / soft_cap)
    assert torch.isfinite(out).all(), out
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("num_heads", [(8, 1), (5, 1)])
# 17: not a multiple of the tile; 300 and 2048: several tiles per segment.
@pytest.mark.parametrize("sliding_window", [17, 300, 2048])
@pytest.mark.parametrize("use_sinks", [False, True])
@torch.inference_mode()
def test_triton_unified_attn_window_aware_segments(
    num_heads: tuple[int, int],
    sliding_window: int,
    use_sinks: bool,
) -> None:
    """Decode on the 3D path with contexts far beyond the sliding window.

    Splitting only the window's tiles into segments must give the same result
    as splitting the whole sequence. Covers sinks (applied by segment 0 only)
    and windows that are not a multiple of the tile size.
    """
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)
    num_query_heads, num_kv_heads = num_heads
    head_size, block_size, num_blocks = 128, 16, 2048
    dtype = torch.bfloat16
    num_par_softmax_segments = 16

    # Decode only: one query token per sequence, contexts below, at and far
    # beyond the window.
    kv_lens_list = [1, sliding_window - 1, sliding_window, sliding_window + 1]
    kv_lens_list += [1000, 4103]
    num_seqs = len(kv_lens_list)
    max_kv_len = max(kv_lens_list)
    scale = head_size**-0.5

    query = torch.randn(num_seqs, num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.arange(num_seqs + 1, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )
    sinks = torch.randn(num_query_heads, dtype=torch.float32) if use_sinks else None

    def run(window_aware_segments: bool) -> torch.Tensor:
        output = torch.empty_like(query)
        segm_shape = (num_seqs, num_query_heads, num_par_softmax_segments)
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_query_lens,
            seqused_k=kv_lens,
            max_seqlen_q=1,
            max_seqlen_k=max_kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=(sliding_window - 1, 0),
            block_table=block_tables,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            # num_seqs <= threshold: decode runs on the 3D (segmented) path.
            seq_threshold_3D=num_seqs,
            num_par_softmax_segments=num_par_softmax_segments,
            # Finite stale values (not NaN, which reduce_segments filters), so
            # a kernel/reduce disagreement on the active segments shows up.
            softmax_segm_output=torch.full(
                (*segm_shape, next_power_of_2(head_size)), 1e3, dtype=torch.float32
            ),
            softmax_segm_max=torch.zeros(segm_shape, dtype=torch.float32),
            softmax_segm_expsum=torch.ones(segm_shape, dtype=torch.float32),
            sinks=sinks,
            window_aware_segments=window_aware_segments,
        )
        return output

    output = run(window_aware_segments=True)
    torch.testing.assert_close(
        output, run(window_aware_segments=False), atol=1.5e-2, rtol=1e-2
    )
    if not use_sinks:
        ref_output = ref_paged_attn(
            query=query.clone(),
            key_cache=key_cache,
            value_cache=value_cache,
            query_lens=[1] * num_seqs,
            kv_lens=kv_lens_list,
            block_tables=block_tables,
            scale=scale,
            sliding_window=sliding_window,
        )
        torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "case_desc,seq_lens,num_heads,head_size,sliding_window",
    [
        # Gemma 4 Global (head_size=512):
        # 1. Prefill (E2B / E4B geometry)
        ("hd512_prefill_e2b", [(512, 512)], (8, 1), 512, None),
        ("hd512_prefill_12b", [(1024, 1024)], (16, 1), 512, None),
        # 2. Decode (31B geometry)
        ("hd512_decode", [(1, 2048)] * 4, (32, 4), 512, None),
        ("hd512_decode_short", [(1, 512)] * 4, (32, 4), 512, None),
        ("hd512_mtp_q5", [(5, 4096)] * 4, (32, 4), 512, None),
        # 3. Mixed batch: 1 prefill + 7 decode (26B-A4B geometry)
        ("hd512_mixed_batch", [(2048, 2048)] + [(1, 4096)] * 7, (16, 2), 512, None),
        # Gemma 4 SWA (head_size=256):
        # 4. SWA prefill (E4B and 32Q/16KV geometry)
        ("hd256_swa1024_prefill", [(512, 512)], (8, 2), 256, 1024),
        ("hd256_swa512_prefill", [(512, 512)], (32, 16), 256, 512),
        # 5. SWA decode with W=512, B=1 (3D active)
        ("hd256_swa512_b1", [(1, 2048)], (8, 1), 256, 512),
        # 6. SWA decode with W=1024, B=4 (3D active)
        ("hd256_swa1024_b4", [(1, 2048)] * 4, (16, 8), 256, 1024),
        # 7. SWA decode with W=1024, B=16
        ("hd256_swa1024_b16", [(1, 2048)] * 16, (16, 8), 256, 1024),
        # 8. MTP short-query: 16 requests with q=4 tokens, ctx=2048, W=1024
        ("hd256_mtp_q4", [(4, 2048)] * 16, (16, 8), 256, 1024),
        # 9. Padded decode with seq_len=0 sequence: must not read uninitialized segment
        ("hd256_swa512_padded_decode", [(0, 0), (1, 2048)], (8, 1), 256, 512),
    ],
)
@torch.inference_mode()
def test_gemma4_large_head_and_swa_attention(
    case_desc: str,
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
) -> None:
    dtype = torch.bfloat16
    block_size = 16
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens_list = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens_list)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    gen = torch.Generator(device=DEVICE_TYPE).manual_seed(42)
    with torch.device(DEVICE_TYPE):
        query = torch.randn(
            sum(query_lens), num_query_heads, head_size, dtype=dtype, generator=gen
        )
        num_blocks_per_req = [
            (kv_len + block_size - 1) // block_size for kv_len in kv_lens_list
        ]
        num_blocks = sum(num_blocks_per_req)
        key_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_size, dtype=dtype, generator=gen
        )
        value_cache = torch.randn(key_cache.shape, dtype=dtype, generator=gen)

        block_tables = torch.zeros(
            (num_seqs, max(max(num_blocks_per_req), 1)),
            dtype=torch.int32,
        )
        block_start = 0
        for req_idx, nb in enumerate(num_blocks_per_req):
            if nb > 0:
                block_tables[req_idx, :nb] = torch.arange(
                    block_start, block_start + nb, dtype=torch.int32
                )
                block_start += nb

        cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
            dim=0, dtype=torch.int32
        )
        kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32)

        output = torch.empty_like(query)
        seq_threshold_3D = 512
        num_par_softmax_segments = 16
        head_size_padded = next_power_of_2(head_size)
        # Initialize segment buffers with NaN so any uninitialized segment
        # read fails immediately. Size rows >= sum(query_lens) so multi-query
        # 3D split-K cases (e.g. MTP verify) actually exercise the 3D path.
        num_segm_rows = max(sum(query_lens), num_seqs)
        softmax_segm_output = torch.full(
            (
                num_segm_rows,
                num_query_heads,
                num_par_softmax_segments,
                head_size_padded,
            ),
            float("nan"),
            dtype=torch.float32,
        )
        softmax_segm_max = torch.full(
            (num_segm_rows, num_query_heads, num_par_softmax_segments),
            float("nan"),
            dtype=torch.float32,
        )
        softmax_segm_expsum = torch.full(
            (num_segm_rows, num_query_heads, num_par_softmax_segments),
            float("nan"),
            dtype=torch.float32,
        )

        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_query_lens,
            seqused_k=kv_lens,
            max_seqlen_q=max_query_len,
            max_seqlen_k=max_kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=window_size,
            block_table=block_tables,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            seq_threshold_3D=seq_threshold_3D,
            num_par_softmax_segments=num_par_softmax_segments,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
        )

        ref_output = ref_paged_attn(
            query=query.clone(),
            key_cache=key_cache,
            value_cache=value_cache,
            query_lens=query_lens,
            kv_lens=kv_lens_list,
            block_tables=block_tables,
            scale=scale,
            sliding_window=sliding_window,
        )

        torch.testing.assert_close(
            output.float(), ref_output.float(), atol=2e-2, rtol=2e-2
        )


@pytest.mark.parametrize(
    "is_gfx950,query_len,options,expect_bm64,expect_3d",
    [
        # 3D path (vLLM's unchanged threshold): grid_fill >= 64 and avg_q_rows > 16*B.
        (True, 4, {"num_seqs": 64, "threshold": 128}, True, True),
        (
            True,
            4,
            {"num_seqs": 64, "threshold": 128, "window_size": (2047, 0)},
            True,
            True,
        ),
        (
            True,
            5,
            {"num_seqs": 64, "threshold": 256, "num_query_heads": 5, "head_size": 96},
            True,
            True,
        ),
        # 2D path: grid_fill >= 128 and avg_q_rows > 32*B (causal & non-causal).
        (True, 8, {"num_seqs": 128, "threshold": 128}, True, False),
        (True, 8, {"num_seqs": 128, "threshold": 128, "causal": False}, True, False),
        (
            True,
            8,
            {"num_seqs": 128, "threshold": 128, "window_size": (4095, 0)},
            True,
            False,
        ),
        # With fewer than 256 pairs, keep at least four default Q blocks.
        (True, 5, {"num_seqs": 128, "threshold": 128}, False, False),
        (True, 6, {"num_seqs": 128, "threshold": 128}, False, False),
        (True, 7, {"num_seqs": 128, "threshold": 128}, True, False),
        (True, 5, {"num_seqs": 256, "threshold": 128}, True, False),
        # Avoid padding a short block-table row or reading extra bias rows.
        (
            True,
            8,
            {"num_seqs": 128, "threshold": 128, "block_size": 16, "table_cols": 6},
            False,
            False,
        ),
        (
            True,
            8,
            {"num_seqs": 128, "threshold": 128, "block_size": 16, "table_cols": 8},
            True,
            False,
        ),
        (
            True,
            4,
            {"num_seqs": 64, "threshold": 128, "with_qq_bias": True},
            False,
            True,
        ),
        (
            True,
            6,
            {"num_seqs": 256, "threshold": 128, "with_qq_bias": True},
            False,
            False,
        ),
        # Low-occupancy 3D (< 64) and mid-batch 2D (< 128) stay on BLOCK_M=16.
        (True, 8, {"num_seqs": 1, "threshold": 128}, False, True),
        (True, 8, {"num_seqs": 32, "threshold": 128}, False, True),
        (True, 8, {"num_seqs": 64, "threshold": 128}, False, False),
        # Small sliding window (< 2048) stays BM16 on both 3D and 2D.
        (
            True,
            4,
            {"num_seqs": 64, "threshold": 128, "window_size": (511, 0)},
            False,
            True,
        ),
        (
            True,
            8,
            {"num_seqs": 128, "threshold": 128, "window_size": (511, 0)},
            False,
            False,
        ),
        # Insufficient avg query rows (<= 16*B on 3D, <= 32*B on 2D) stay BM16.
        (True, 2, {"num_seqs": 64, "threshold": 128}, False, True),
        (True, 4, {"num_seqs": 128, "threshold": 128}, False, False),
        # Non-qualifying arch / decode / prefill / GQA / head_size / batch-invariant.
        (False, 4, {"num_seqs": 64, "threshold": 128}, False, True),
        (False, 8, {"num_seqs": 128, "threshold": 128}, False, False),
        (True, 1, {"num_seqs": 64, "threshold": 128}, False, True),
        (True, MAX_3D_QUERY_LEN + 1, {"num_seqs": 128, "threshold": 128}, False, False),
        (
            True,
            8,
            {"num_seqs": 128, "threshold": 128, "num_query_heads": 16},
            False,
            False,
        ),
        (
            True,
            4,
            {"num_seqs": 64, "threshold": 128, "head_size": 256},
            False,
            True,
        ),
        (
            True,
            8,
            {"num_seqs": 128, "threshold": 128, "batch_invariant": True},
            False,
            False,
        ),
    ],
)
def test_gfx950_block_m64_launch_selection(
    monkeypatch, is_gfx950, query_len, options, expect_bm64, expect_3d
) -> None:
    """Verify gfx950 post-2D/3D BLOCK_M=64 selection and launch parameters
    without importing ROCm platform modules on CUDA workers."""
    options = options.copy()
    batch_invariant = options.pop("batch_invariant", False)
    monkeypatch.setattr(attention, "is_batch_invariant", batch_invariant)
    monkeypatch.setattr(attention, "is_gfx950", is_gfx950)
    monkeypatch.setattr(attention, "is_gfx1100", False)
    monkeypatch.setattr(attention, "is_gfx1201", False)
    platform = type(current_platform)
    # Prevent the host's SM100 head-size-256 tuning from affecting this test.
    monkeypatch.setattr(
        platform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(9, 5)),
    )
    monkeypatch.setattr(platform, "is_rocm", lambda self: True)
    monkeypatch.setattr(platform, "is_cuda", lambda self: False)
    monkeypatch.setattr(platform, "is_xpu", lambda self: False)

    num_seqs = options["num_seqs"]
    num_query_heads = options.get("num_query_heads", 8)
    head_size = options.get("head_size", 128)
    rows = num_seqs * query_len
    scratch = [
        torch.empty(
            (rows, num_query_heads, 16, next_power_of_2(head_size)),
            dtype=torch.float32,
            device="cpu",
        ),
        torch.empty((rows, num_query_heads, 16), dtype=torch.float32, device="cpu"),
        torch.empty((rows, num_query_heads, 16), dtype=torch.float32, device="cpu"),
    ]
    kernel, _ = _launch_kwargs(monkeypatch, query_len, scratch, **options)
    assert kernel["BLOCK_M"] == (64 if expect_bm64 else 16)
    assert kernel["IS_3D"] is expect_3d
    if expect_bm64 and not expect_3d:
        assert kernel["TILE_SIZE"] == 64
        assert kernel.get("num_warps") == 4
        assert kernel.get("num_stages") == 2
    else:
        assert "num_warps" not in kernel
        assert "num_stages" not in kernel


@pytest.mark.parametrize("short_index", [0, 1, 2])
@pytest.mark.parametrize("is_gfx950", [False, True])
def test_short_scratch_falls_back_all_buffers(
    monkeypatch, short_index, is_gfx950
) -> None:
    """Every split-K scratch buffer (output, max, expsum) must have at least
    q.shape[0] rows, otherwise unified_attention falls back safely to 2D."""
    monkeypatch.setattr(attention, "is_batch_invariant", False)
    monkeypatch.setattr(attention, "is_gfx950", is_gfx950)
    monkeypatch.setattr(attention, "is_gfx1100", False)
    monkeypatch.setattr(attention, "is_gfx1201", False)
    num_seqs, query_len = 64, 4
    scratch = _scratch(num_seqs * query_len)
    scratch[short_index] = scratch[short_index][:-1]
    kernel, reduce = _launch_kwargs(
        monkeypatch, query_len, scratch, num_seqs=num_seqs, threshold=128
    )
    assert kernel["BLOCK_M"] == 16
    assert not kernel["IS_3D"]
    assert reduce is None


@pytest.mark.parametrize("num_heads", [(8, 1), (5, 1), (7, 1)])
@pytest.mark.parametrize("head_size", [64, 96, 128])
@pytest.mark.parametrize("mode", ["3d_causal", "2d_causal", "2d_noncausal"])
@pytest.mark.parametrize("sliding_window", [None, 2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gfx950_block_m64_correctness(
    num_heads: tuple[int, int],
    head_size: int,
    mode: str,
    sliding_window: int | None,
    dtype: torch.dtype,
) -> None:
    """Correctness of gfx950 BLOCK_M=64 across both the 3D path (B=64, Q=4)
    and 2D path (B=128/256, Q=8, causal & non-causal), including non-divisor GQA
    ratios, non-pow2 head sizes, ragged query lengths, and sliding windows."""
    if not attention.is_gfx950:
        pytest.skip("gfx950-only test")

    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)
    num_query_heads, num_kv_heads = num_heads
    block_size = 16
    scale = head_size**-0.5
    causal = mode != "2d_noncausal"

    if mode == "3d_causal":
        # B=64 with ragged q_lens in [3, 4] (avg_q_rows > 16*B) stays on 3D
        # under seq_threshold_3D=128 (64 * ceil(4/2) == 128) and takes BM=64.
        num_seqs = 64
        q_lens = [4 if i % 4 != 0 else 3 for i in range(num_seqs)]
    else:
        # GQA=5 needs 256 pairs to exercise the larger 2D tile.
        num_seqs = 256 if num_query_heads == 5 else 128
        q_lens = [8 if i % 4 != 0 else 7 for i in range(num_seqs)]

    kv_lens = [max(q_lens[i], 32 + (i * 53) % 512) for i in range(num_seqs)]
    if sliding_window:
        # Make at least one row exercise the window's left edge.
        kv_lens[-1] = sliding_window + 73
    total_q = sum(q_lens)
    max_q = max(q_lens)
    max_kv = max(kv_lens)
    # Match the worker's block-table alignment in tokens.
    max_blocks_per_seq = ((max_kv + 127) // 128) * (128 // block_size)
    num_blocks = num_seqs * max_blocks_per_seq

    query = torch.randn(total_q, num_query_heads, head_size, dtype=dtype) * 0.5
    key_cache = (
        torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype) * 0.5
    )
    value_cache = (
        torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype) * 0.5
    )
    cu_q = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(q_lens), dim=0).tolist()),
        dtype=torch.int32,
    )
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32)
    block_tables = torch.arange(num_blocks, dtype=torch.int32).view(
        num_seqs, max_blocks_per_seq
    )
    output = torch.empty_like(query)

    num_segments = 16
    segm_shape = (total_q, num_query_heads, num_segments)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_kv,
        softmax_scale=scale,
        causal=causal,
        window_size=(sliding_window - 1, 0) if sliding_window else (-1, -1),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=128,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=torch.empty(
            (*segm_shape, next_power_of_2(head_size)), dtype=torch.float32
        ),
        softmax_segm_max=torch.empty(segm_shape, dtype=torch.float32),
        softmax_segm_expsum=torch.empty(segm_shape, dtype=torch.float32),
    )

    ref_output = ref_paged_attn(
        query=query.clone(),
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=q_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        causal=causal,
    )
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(output, ref_output, atol=tol, rtol=tol)
