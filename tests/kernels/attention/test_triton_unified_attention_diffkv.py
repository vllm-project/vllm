# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Triton DiffKV unified-attention kernel."""

from unittest.mock import patch

import pytest
import torch

from tests.kernels.attention.test_triton_unified_attention import ref_paged_attn
from vllm.platforms import current_platform
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    set_random_seed,
)
from vllm.v1.attention.backends.fa_utils import (
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.ops import triton_unified_attention_diffkv as diffkv_module
from vllm.v1.attention.ops.triton_unified_attention_diffkv import (
    unified_attention_diffkv,
)

pytestmark = pytest.mark.skip_global_cleanup

DEVICE_TYPE = current_platform.device_type

# (num_query_heads, num_kv_heads): MHA, GQA, and the num_kv_heads==1
# (degenerate-stride) case.
NUM_HEADS = [(4, 4), (8, 2), (5, 1)]
# (head_size_qk, head_size_v).  (192, 128) is the canonical asymmetric
# DiffKV shape; FA4 on Blackwell only supports head_size>128 when it is
# 192, and FA3 on Hopper supports it too -- so this pair is runnable on
# both.  (128, 128) keeps the equal-dim path covered through the DiffKV
# kernel.
HEAD_SIZES = [(128, 128), (192, 128)]
BLOCK_SIZES = [16]
DTYPES = [torch.bfloat16]
# None keeps the KV cache in the query dtype.
KV_CACHE_DTYPES = [None, current_platform.fp8_dtype()]

NUM_BLOCKS = 2048

# 0: 2D decode kernel; 8: 3D (split-KV) decode kernel.
SEQ_THRESHOLD_3D_VALUES = [0, 8]

NUM_PAR_SOFTMAX_SEGMENTS = 16


def _alloc_segm_buffers(seq_threshold_3D: int, num_query_heads: int, head_size_v: int):
    """Allocate the split-KV softmax scratch (last dim == head_size_v)."""
    head_size_v_padded = next_power_of_2(head_size_v)
    segm_output = torch.empty(
        (
            seq_threshold_3D,
            num_query_heads,
            NUM_PAR_SOFTMAX_SEGMENTS,
            head_size_v_padded,
        ),
        dtype=torch.float32,
    )
    segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, NUM_PAR_SOFTMAX_SEGMENTS),
        dtype=torch.float32,
    )
    segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, NUM_PAR_SOFTMAX_SEGMENTS),
        dtype=torch.float32,
    )
    return segm_output, segm_max, segm_expsum


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (5, 18), (129, 463)],  # mixed prefill + decode
        [(1, 523), (1, 37), (1, 2011)],  # decode-only (exercises 3D path)
    ],
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_sizes", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 128])
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_diffkv_vs_reference(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_sizes: tuple[int, int],
    sliding_window: int | None,
    soft_cap: float | None,
    dtype: torch.dtype,
    kv_cache_dtype: torch.dtype | None,
    block_size: int,
    seq_threshold_3D: int,
    quant_query: bool = False,
) -> None:
    head_size_qk, head_size_v = head_sizes

    # FA3/FA4 is the reference on NVIDIA; ROCm and the FP8 KV cache (FA would
    # also quantize Q) use the PyTorch oracle.
    use_torch_ref = current_platform.is_rocm() or kv_cache_dtype is not None
    if not use_torch_ref:
        fa_version = get_flash_attn_version(
            head_size=head_size_qk, head_size_v=head_size_v
        )
        if not is_flash_attn_varlen_func_available() or fa_version not in (3, 4):
            pytest.skip(f"FA DiffKV needs FA3/FA4 (got version {fa_version}).")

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
    scale = head_size_qk**-0.5

    query = torch.randn(sum(query_lens), num_query_heads, head_size_qk, dtype=dtype)
    # Packed KV cache: [num_blocks, block_size, num_kv_heads, hqk + hv].
    kv_cache = torch.randn(
        NUM_BLOCKS,
        block_size,
        num_kv_heads,
        head_size_qk + head_size_v,
        dtype=dtype,
    )
    key_cache = kv_cache[..., :head_size_qk]
    value_cache = kv_cache[..., head_size_qk:]
    q_descale = k_descale = v_descale = None
    if kv_cache_dtype is not None:
        # Non-power-of-two scales exercise descale rounding.
        k_descale = torch.tensor(0.3, dtype=torch.float32)
        v_descale = torch.tensor(0.7, dtype=torch.float32)
        kv_cache = torch.cat(
            [key_cache / k_descale, value_cache / v_descale], dim=-1
        ).to(kv_cache_dtype)
        key_cache = kv_cache[..., :head_size_qk]
        value_cache = kv_cache[..., head_size_qk:]

    if quant_query:
        q_descale = torch.tensor(0.2, dtype=torch.float32)
        query = (query / q_descale).to(kv_cache_dtype)

    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, NUM_BLOCKS, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    if use_torch_ref:
        ref_key_cache = key_cache.float()
        ref_value_cache = value_cache.float()
        if kv_cache_dtype is not None:
            ref_key_cache *= k_descale
            ref_value_cache *= v_descale
        # FP32 also keeps the helper's in-place scaling off the kernel input.
        ref_query = query.float()
        if quant_query:
            ref_query *= q_descale
        ref_out = ref_paged_attn(
            ref_query,
            ref_key_cache,
            ref_value_cache,
            query_lens,
            kv_lens,
            block_tables,
            scale,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
        ).to(dtype)
    else:
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

        assert fa_version is not None
        # FA's TMA path needs aligned singleton strides (num_kv_heads == 1).
        fa_k = canonicalize_singleton_dim_strides(key_cache)
        fa_v = canonicalize_singleton_dim_strides(value_cache)
        ref_out = torch.empty(
            sum(query_lens), num_query_heads, head_size_v, dtype=dtype
        )
        flash_attn_varlen_func(
            q=query,
            k=fa_k,
            v=fa_v,
            out=ref_out,
            cu_seqlens_q=cu_query_lens,
            max_seqlen_q=max_query_len,
            seqused_k=kv_lens_t,
            max_seqlen_k=max_kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=list(window_size),
            block_table=block_tables,
            softcap=soft_cap if soft_cap is not None else 0,
            fa_version=fa_version,
        )

    # ---- Triton DiffKV --------------------------------------------------
    segm_output, segm_max, segm_expsum = _alloc_segm_buffers(
        seq_threshold_3D, num_query_heads, head_size_v
    )
    triton_out = torch.empty(sum(query_lens), num_query_heads, head_size_v, dtype=dtype)
    unified_attention_diffkv(
        q=query,
        k=key_cache,
        v=value_cache,
        out=triton_out,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_t,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        max_seqlen_q=max_query_len,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
        softmax_segm_output=segm_output,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_expsum,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    torch.testing.assert_close(triton_out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not current_platform.supports_fp8(),
    reason="FP8 query requires FP8 support",
)
@pytest.mark.parametrize(
    "seq_lens,seq_threshold_3D",
    [([(129, 463)], 0), ([(1, 2011)], 0), ([(1, 2011)], 8)],
)
def test_triton_unified_attn_diffkv_fp8_query(seq_lens, seq_threshold_3D):
    test_triton_unified_attn_diffkv_vs_reference(
        seq_lens=seq_lens,
        num_heads=(8, 2),
        head_sizes=(192, 128),
        sliding_window=None,
        soft_cap=None,
        dtype=torch.bfloat16,
        kv_cache_dtype=current_platform.fp8_dtype(),
        block_size=16,
        seq_threshold_3D=seq_threshold_3D,
        quant_query=True,
    )


def _capture_diffkv_launch(
    query_lens: list[int], max_seqlen_q: int, segm_first_dim: int
):
    """Run the launcher with both Triton kernels mocked; return grid/kwargs."""
    num_query_heads, num_kv_heads = 8, 2
    head_size_qk, head_size_v = 128, 128
    num_seqs = len(query_lens)
    num_tokens = sum(query_lens)

    query = torch.zeros(
        num_tokens, num_query_heads, head_size_qk, dtype=torch.bfloat16, device="cpu"
    )
    kv_cache = torch.zeros(
        NUM_BLOCKS,
        BLOCK_SIZES[0],
        num_kv_heads,
        head_size_qk + head_size_v,
        dtype=torch.bfloat16,
        device="cpu",
    )
    key_cache = kv_cache[..., :head_size_qk]
    value_cache = kv_cache[..., head_size_qk:]
    out = torch.zeros(
        num_tokens, num_query_heads, head_size_v, dtype=torch.bfloat16, device="cpu"
    )
    cu_seqlens_q = torch.tensor(
        [0] + query_lens, dtype=torch.int32, device="cpu"
    ).cumsum(dim=0, dtype=torch.int32)
    seqused_k = torch.full((num_seqs,), 512, dtype=torch.int32, device="cpu")
    block_tables = torch.zeros(num_seqs, 32, dtype=torch.int32, device="cpu")
    segm_output, segm_max, segm_expsum = _alloc_segm_buffers(
        segm_first_dim, num_query_heads, head_size_v
    )

    with (
        patch.object(diffkv_module, "kernel_unified_attention_diffkv") as mock_kernel,
        patch.object(diffkv_module, "kernel_reduce_segments_diffkv") as mock_reduce,
    ):
        unified_attention_diffkv(
            q=query,
            k=key_cache,
            v=value_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            softmax_scale=head_size_qk**-0.5,
            causal=True,
            window_size=(-1, -1),
            block_table=block_tables,
            softcap=0,
            max_seqlen_q=max_seqlen_q,
            seq_threshold_3D=8,
            num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
            softmax_segm_output=segm_output,
            softmax_segm_max=segm_max,
            softmax_segm_expsum=segm_expsum,
        )

    grid = mock_kernel.__getitem__.call_args.args[0]
    kwargs = mock_kernel.__getitem__.return_value.call_args.kwargs
    return grid, kwargs, mock_reduce.__getitem__.called


def test_spec_verify_block_m_grouping_and_launch_kwargs() -> None:
    """Pin program granularity for verify/decode without launching Triton."""
    verify_grid, verify_kwargs, verify_reduce = _capture_diffkv_launch(
        query_lens=[8, 8], max_seqlen_q=8, segm_first_dim=16
    )
    num_queries_per_kv = 4
    expected_block_m = min(128, next_power_of_2(8 * num_queries_per_kv))
    assert verify_grid == (4, 2, NUM_PAR_SOFTMAX_SEGMENTS)
    assert verify_kwargs["IS_3D"] is True
    assert verify_kwargs["BLOCK_M"] == expected_block_m
    assert verify_kwargs["BLOCK_Q"] == expected_block_m // num_queries_per_kv
    assert verify_kwargs["TILE_SIZE"] == 16
    assert verify_kwargs["num_warps"] == 4
    assert "num_stages" not in verify_kwargs
    assert verify_reduce

    decode_grid, decode_kwargs, decode_reduce = _capture_diffkv_launch(
        query_lens=[1], max_seqlen_q=1, segm_first_dim=8
    )
    assert decode_grid == (1, 2, NUM_PAR_SOFTMAX_SEGMENTS)
    assert decode_kwargs["IS_3D"] is True
    assert decode_kwargs["BLOCK_M"] == 16
    assert decode_kwargs["BLOCK_Q"] == 4
    assert decode_kwargs["TILE_SIZE"] == 16
    assert "num_warps" not in decode_kwargs
    assert "num_stages" not in decode_kwargs
    assert decode_reduce


@torch.inference_mode()
def test_reduce_segments_diffkv_leaves_graph_padding_untouched() -> None:
    """Graph-capture padding sequences (seq_len == 0) must return early without
    dividing by zero or overwriting the padding rows of `out`."""
    torch.set_default_device(DEVICE_TYPE)
    num_heads, head_size_v, num_segs = 4, 64, 4
    sentinel = 7.5
    out = torch.full((3, num_heads, head_size_v), sentinel, dtype=torch.bfloat16)
    segm_output = torch.zeros(
        (3, num_heads, num_segs, head_size_v), dtype=torch.float32
    )
    segm_max = torch.full((3, num_heads, num_segs), float("-inf"), dtype=torch.float32)
    segm_expsum = torch.zeros((3, num_heads, num_segs), dtype=torch.float32)

    # Active rows 0 and 2 hold finite segment partials; padding row 1 holds NaN.
    segm_output[0, :, 0, :] = 1.5
    segm_max[0, :, 0] = 0.0
    segm_expsum[0, :, 0] = 1.0
    segm_output[1].fill_(float("nan"))
    segm_max[1].fill_(float("nan"))
    segm_expsum[1].fill_(float("nan"))
    segm_output[2, :, 0, :] = -2.25
    segm_max[2, :, 0] = -1.0
    segm_expsum[2, :, 0] = 1.0

    seq_lens = torch.tensor([128, 0, 64], dtype=torch.int32)
    cu_q = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    diffkv_module.kernel_reduce_segments_diffkv[(3, num_heads)](
        out,
        segm_output,
        segm_max,
        segm_expsum,
        seq_lens,
        3,
        num_heads,
        out.stride(0),
        out.stride(1),
        16,
        head_size_v,
        head_size_v,
        cu_q,
        1,
        num_segs,
    )
    torch.testing.assert_close(out[0], torch.full_like(out[0], 1.5))
    assert torch.equal(out[1], torch.full_like(out[1], sentinel))
    torch.testing.assert_close(out[2], torch.full_like(out[2], -2.25))


@pytest.mark.parametrize(
    "empty_state",
    [
        "zero_max_zero_expsum",
        "neginf_max_one_expsum",
        "stale_nan_output_neginf_max",
        "stale_nan_max_zero_expsum",
        "stale_nan_expsum",
        "inf_expsum_neginf_max",
        "inf_expsum_finite_max",
        "posinf_max_finite_expsum",
    ],
)
@torch.inference_mode()
def test_reduce_segments_diffkv_ignores_empty_softmax_states(
    empty_state: str,
) -> None:
    """Empty or unvisited segments must not bias overall_max or inject NaN."""
    torch.set_default_device(DEVICE_TYPE)
    num_heads, head_size_v, num_segs = 4, 64, 4
    out = torch.empty((1, num_heads, head_size_v), dtype=torch.bfloat16)
    segm_output = torch.zeros(
        (1, num_heads, num_segs, head_size_v), dtype=torch.float32
    )
    segm_max = torch.full((1, num_heads, num_segs), float("-inf"), dtype=torch.float32)
    segm_expsum = torch.zeros((1, num_heads, num_segs), dtype=torch.float32)

    if empty_state == "zero_max_zero_expsum":
        segm_max.zero_()
    elif empty_state == "neginf_max_one_expsum":
        segm_expsum.fill_(1.0)
    elif empty_state == "stale_nan_output_neginf_max":
        segm_output.fill_(float("nan"))
    elif empty_state == "stale_nan_max_zero_expsum":
        segm_max.fill_(float("nan"))
        segm_output.fill_(float("nan"))
    elif empty_state == "stale_nan_expsum":
        segm_max.zero_()
        segm_expsum.fill_(float("nan"))
        segm_output.fill_(float("nan"))
    elif empty_state == "inf_expsum_neginf_max":
        segm_expsum.fill_(float("inf"))
        segm_output.fill_(float("nan"))
    elif empty_state == "inf_expsum_finite_max":
        segm_max.zero_()
        segm_expsum.fill_(float("inf"))
        segm_output.fill_(float("nan"))
    elif empty_state == "posinf_max_finite_expsum":
        segm_max.fill_(float("inf"))
        segm_expsum.fill_(1.0)
        segm_output.fill_(float("nan"))

    # Valid segment has strongly negative max (-120.0), so any spurious 0.0 max
    # from an empty segment would underflow exp(-120) to 0 and wipe the output.
    segm_output[0, :, 0, :] = 2.0
    segm_max[0, :, 0] = -120.0
    segm_expsum[0, :, 0] = 1.0

    seq_lens = torch.tensor([128], dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    diffkv_module.kernel_reduce_segments_diffkv[(1, num_heads)](
        out,
        segm_output,
        segm_max,
        segm_expsum,
        seq_lens,
        1,
        num_heads,
        out.stride(0),
        out.stride(1),
        16,
        head_size_v,
        head_size_v,
        cu_q,
        1,
        num_segs,
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.full_like(out, 2.0))


@torch.inference_mode()
def test_reduce_segments_diffkv_all_invalid_segments_return_zero() -> None:
    """A positive-length query whose segments are all empty/invalid must emit
    zeros via the zero-denominator fallback rather than NaN."""
    torch.set_default_device(DEVICE_TYPE)
    num_heads, head_size_v, num_segs = 4, 64, 4
    out = torch.full((1, num_heads, head_size_v), float("nan"), dtype=torch.bfloat16)
    segm_output = torch.full(
        (1, num_heads, num_segs, head_size_v), float("nan"), dtype=torch.float32
    )
    segm_max = (
        torch.tensor(
            [float("-inf"), 0.0, float("nan"), float("-inf")], dtype=torch.float32
        )
        .view(1, 1, num_segs)
        .expand(1, num_heads, num_segs)
        .contiguous()
    )
    segm_expsum = (
        torch.tensor([1.0, 0.0, float("nan"), float("inf")], dtype=torch.float32)
        .view(1, 1, num_segs)
        .expand(1, num_heads, num_segs)
        .contiguous()
    )

    seq_lens = torch.tensor([128], dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    diffkv_module.kernel_reduce_segments_diffkv[(1, num_heads)](
        out,
        segm_output,
        segm_max,
        segm_expsum,
        seq_lens,
        1,
        num_heads,
        out.stride(0),
        out.stride(1),
        16,
        head_size_v,
        head_size_v,
        cu_q,
        1,
        num_segs,
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.zeros_like(out))


@torch.inference_mode()
def test_diffkv_3d_sinks_and_sliding_window_matches_reference() -> None:
    """End-to-end 3D decode with sinks and a sliding window where early splits
    are fully masked must preserve single-counted sink normalization and match
    the dense reference."""
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(11)
    num_q_heads, num_kv_heads, head_qk, head_v, block_size = 4, 1, 128, 64, 16
    kv_len, sliding_window = 256, 32
    num_blocks = kv_len // block_size
    dtype = torch.bfloat16
    scale = head_qk**-0.5

    q = torch.randn(1, num_q_heads, head_qk, dtype=dtype)
    k = torch.randn(num_blocks, block_size, num_kv_heads, head_qk, dtype=dtype)
    v = torch.randn(num_blocks, block_size, num_kv_heads, head_v, dtype=dtype)
    sinks = torch.tensor([0.5, -1.0, 2.0, -0.25], dtype=torch.float32)
    block_table = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0)

    segm_output, segm_max, segm_expsum = _alloc_segm_buffers(8, num_q_heads, head_v)
    segm_output.fill_(float("nan"))
    segm_max.fill_(float("nan"))
    segm_expsum.fill_(float("nan"))

    out = torch.empty((1, num_q_heads, head_v), dtype=dtype)
    unified_attention_diffkv(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        seqused_k=torch.tensor([kv_len], dtype=torch.int32),
        softmax_scale=scale,
        causal=True,
        window_size=(sliding_window - 1, 0),
        block_table=block_table,
        softcap=0.0,
        max_seqlen_q=1,
        sinks=sinks,
        seq_threshold_3D=8,
        num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
        softmax_segm_output=segm_output,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_expsum,
    )

    # Dense FP32 reference over the visible sliding window + per-head sink.
    k_win = (
        k.reshape(kv_len, num_kv_heads, head_qk)[-sliding_window:]
        .float()
        .repeat_interleave(num_q_heads, dim=1)
    )
    v_win = (
        v.reshape(kv_len, num_kv_heads, head_v)[-sliding_window:]
        .float()
        .repeat_interleave(num_q_heads, dim=1)
    )
    scores = torch.einsum("hd,khd->hk", q[0].float(), k_win) * scale
    logits = torch.cat([scores, sinks[:, None]], dim=-1)
    probs = torch.softmax(logits, dim=-1)[:, :sliding_window]
    ref = torch.einsum("hk,khd->hd", probs, v_win).unsqueeze(0).to(dtype)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_diffkv_2d_all_masked_query_rows_return_zero_not_nan() -> None:
    """When graph-capture dummy seq_len < query_len leaves early causal rows
    with no visible keys (L == 0), the 2D epilogue must emit 0 instead of NaN."""
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(7)
    num_q_heads, num_kv_heads, head_qk, head_v, block_size = 4, 1, 128, 64, 16
    dtype = torch.bfloat16
    scale = head_qk**-0.5

    q = torch.randn(4, num_q_heads, head_qk, dtype=dtype)
    k = torch.randn(2, block_size, num_kv_heads, head_qk, dtype=dtype)
    v = torch.randn(2, block_size, num_kv_heads, head_v, dtype=dtype)
    out = torch.empty((4, num_q_heads, head_v), dtype=dtype)
    unified_attention_diffkv(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
        seqused_k=torch.tensor([2], dtype=torch.int32),
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        softcap=0.0,
        max_seqlen_q=4,
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:2], torch.zeros_like(out[:2]))
    # Rows 2 and 3 correspond to abs positions 0 and 1 over keys [0..1].
    k_ref = k[0, :2].float().repeat_interleave(num_q_heads, dim=1)
    v_ref = v[0, :2].float().repeat_interleave(num_q_heads, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q[2:].float(), k_ref) * scale
    causal_mask = torch.triu(torch.ones((2, 2), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask[None, :, :], float("-inf"))
    ref_valid = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_ref).to(
        dtype
    )
    torch.testing.assert_close(out[2:], ref_valid, atol=2e-2, rtol=2e-2)
