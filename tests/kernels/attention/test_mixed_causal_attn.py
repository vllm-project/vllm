# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for per-request causal/non-causal attention (mixed batches).

Validates that both triton and flash-attention backends correctly handle
batches where some sequences use causal masking and others use non-causal
(bidirectional) masking — needed by DiffusionGemma.

Covers both full attention and sliding-window layers. The sliding-window
cases guard the per-sequence semantics fixed in
vllm-project/flash-attention#154: causal sequences keep a one-sided window
over the past while bidirectional sequences in the same batch use a
symmetric window.
"""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

# Mixed causal/non-causal attention is only validated on a subset of GPUs:
# the Triton path on Hopper (SM90) and B200 (SM100); the FA4 path on Hopper
# (SM90) only; and FA2 on XPU.
_device_capability = current_platform.get_device_capability()
_major = _device_capability.major if _device_capability is not None else None

NUM_HEADS = [(4, 4), (8, 2)]
HEAD_SIZES = [128]
BLOCK_SIZES = [16]
DTYPES = [torch.bfloat16]


def ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    per_seq_causal: list[bool],
    sliding_window: int | None = None,
) -> torch.Tensor:
    num_seqs = len(query_lens)
    block_tables_np = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape

    outputs: list[torch.Tensor] = []
    start_idx = 0
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        q = query[start_idx : start_idx + query_len]
        q = q * scale

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_np[i, :num_kv_blocks]
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]

        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)

        attn = torch.einsum("qhd,khd->hqk", q, k).float()

        if per_seq_causal[i]:
            mask = torch.triu(
                torch.ones(query_len, kv_len, device=attn.device),
                diagonal=kv_len - query_len + 1,
            ).bool()
        else:
            mask = torch.zeros(query_len, kv_len, device=attn.device).bool()

        if sliding_window is not None:
            # Per-sequence sliding-window semantics shared by both kernels
            # (dist = query_abs_pos - key_pos): a causal sequence keeps a
            # one-sided window over the past, a bidirectional sequence uses
            # a symmetric window.
            q_pos = torch.arange(kv_len - query_len, kv_len, device=attn.device)
            k_pos = torch.arange(kv_len, device=attn.device)
            dist = q_pos[:, None] - k_pos[None, :]
            sw_mask = dist >= sliding_window
            if not per_seq_causal[i]:
                sw_mask |= dist <= -sliding_window
            mask |= sw_mask

        attn.masked_fill_(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        out = torch.einsum("hqk,khd->qhd", attn, v)
        outputs.append(out)
        start_idx += query_len

    return torch.cat(outputs, dim=0)


# ---- Triton backend test ----


@pytest.mark.skipif(
    _major not in (9, 10),
    reason="Triton mixed causal attention requires Hopper (SM90) or B200 (SM100).",
)
@pytest.mark.parametrize(
    "seq_lens",
    [[(1, 128), (5, 64), (1, 256)], [(129, 256), (5, 64), (65, 128)]],
)
@pytest.mark.parametrize(
    "per_seq_causal",
    [[True, False, True], [False, True, False], [True, True, False]],
)
@pytest.mark.parametrize("sliding_window", [None, 64])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_triton_mixed_causal(
    seq_lens: list[tuple[int, int]],
    per_seq_causal: list[bool],
    sliding_window: int | None,
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
):
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    set_random_seed(42)
    device = "cuda"

    num_query_heads, num_kv_heads = num_heads
    assert len(seq_lens) == len(per_seq_causal)

    query_lens = [s[0] for s in seq_lens]
    kv_lens = [s[1] for s in seq_lens]
    num_seqs = len(seq_lens)

    num_query_tokens = sum(query_lens)
    max_kv_len = max(kv_lens)
    max_num_blocks = (max_kv_len + block_size - 1) // block_size
    num_blocks = max_num_blocks * num_seqs + 10

    scale = head_size**-0.5
    query = torch.randn(
        num_query_tokens, num_query_heads, head_size, dtype=dtype, device=device
    )
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype, device=device
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype, device=device
    )

    block_tables_list = []
    for i in range(num_seqs):
        n_blocks = (kv_lens[i] + block_size - 1) // block_size
        blocks = list(range(i * max_num_blocks, i * max_num_blocks + n_blocks))
        blocks += [0] * (max_num_blocks - n_blocks)
        block_tables_list.append(blocks)
    block_tables = torch.tensor(block_tables_list, dtype=torch.int32, device=device)

    cu_seqlens_q = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
    for i, ql in enumerate(query_lens):
        cu_seqlens_q[i + 1] = cu_seqlens_q[i] + ql

    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    max_seqlen_q = max(query_lens)
    max_seqlen_k = max(kv_lens)

    causal_tensor = torch.tensor(per_seq_causal, dtype=torch.bool, device=device)

    output = torch.empty_like(query)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        seqused_k=seqused_k,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=scale,
        causal=causal_tensor,
        # Decoder layers hand the kernel a causal-shaped window; the kernel
        # resolves the per-sequence (a)symmetry internally.
        window_size=(sliding_window - 1, 0) if sliding_window is not None else (-1, -1),
        block_table=block_tables,
        softcap=0.0,
        q_descale=None,
        k_descale=1.0,
        v_descale=1.0,
    )

    ref_output = ref_paged_attn(
        query,
        key_cache,
        value_cache,
        query_lens,
        kv_lens,
        block_tables,
        scale,
        per_seq_causal,
        sliding_window=sliding_window,
    )

    torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=1e-2)


# ---- Flash Attention 4 backend test (native per_seq_causal) ----


@pytest.mark.skipif(
    _major != 9,
    reason="FA4 mixed causal attention requires Hopper (SM90).",
)
@pytest.mark.parametrize(
    "seq_lens",
    [[(1, 128), (5, 64), (1, 256)], [(129, 256), (5, 64), (65, 128)]],
)
@pytest.mark.parametrize(
    "per_seq_causal",
    [[True, False, True], [False, True, False]],
)
@pytest.mark.parametrize("sliding_window", [None, 64])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_flash_attn4_mixed_causal(
    seq_lens: list[tuple[int, int]],
    per_seq_causal: list[bool],
    sliding_window: int | None,
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
):
    if not current_platform.is_cuda():
        pytest.skip("Flash attention requires CUDA")

    try:
        from vllm.vllm_flash_attn import (
            fa_version_unsupported_reason,
            flash_attn_varlen_func,
            is_fa_version_supported,
        )
    except ImportError:
        pytest.skip("vllm_flash_attn not available")

    if not is_fa_version_supported(4):
        reason = fa_version_unsupported_reason(4)
        pytest.skip(f"FA4 not supported: {reason}")

    _run_flash_attn_mixed_causal(
        flash_attn_varlen_func,
        4,
        seq_lens,
        per_seq_causal,
        num_heads,
        head_size,
        dtype,
        block_size,
    )


def _run_flash_attn_mixed_causal(
    flash_attn_varlen_func,
    fa_version: int,
    seq_lens: list[tuple[int, int]],
    per_seq_causal: list[bool],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
):
    set_random_seed(42)
    device = current_platform.device_type

    num_query_heads, num_kv_heads = num_heads
    assert len(seq_lens) == len(per_seq_causal)

    query_lens = [s[0] for s in seq_lens]
    kv_lens = [s[1] for s in seq_lens]
    num_seqs = len(seq_lens)

    num_query_tokens = sum(query_lens)
    max_kv_len = max(kv_lens)
    max_num_blocks = (max_kv_len + block_size - 1) // block_size
    num_blocks = max_num_blocks * num_seqs + 10

    scale = head_size**-0.5
    query = torch.randn(
        num_query_tokens, num_query_heads, head_size, dtype=dtype, device=device
    )
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype, device=device
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype, device=device
    )

    block_tables_list = []
    for i in range(num_seqs):
        n_blocks = (kv_lens[i] + block_size - 1) // block_size
        blocks = list(range(i * max_num_blocks, i * max_num_blocks + n_blocks))
        blocks += [0] * (max_num_blocks - n_blocks)
        block_tables_list.append(blocks)
    block_tables = torch.tensor(block_tables_list, dtype=torch.int32, device=device)

    cu_seqlens_q = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
    for i, ql in enumerate(query_lens):
        cu_seqlens_q[i + 1] = cu_seqlens_q[i] + ql

    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    per_seq_causal_tensor = torch.tensor(
        per_seq_causal, dtype=torch.int32, device=device
    )

    ref_output = ref_paged_attn(
        query,
        key_cache,
        value_cache,
        query_lens,
        kv_lens,
        block_tables,
        scale,
        per_seq_causal,
        sliding_window=sliding_window,
    )

    # Mirror FlashAttentionImpl.forward: full-attention layers compile the
    # kernel causal (dynamic_causal is read in the causal branch); sliding
    # window layers symmetrize the window (_maybe_symmetrize_window) and
    # compile the kernel local (causal=False), relying on dynamic_causal to
    # restore the one-sided window for causal sequences
    # (vllm-project/flash-attention#154).
    if sliding_window is None:
        causal = True
        window_size = None
    else:
        causal = False
        window_size = [sliding_window - 1, sliding_window - 1]

    output = torch.empty_like(query)
    flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(query_lens),
        seqused_k=seqused_k,
        max_seqlen_k=max(kv_lens),
        softmax_scale=scale,
        causal=causal,
        window_size=window_size,
        block_table=block_tables,
        softcap=0.0,
        dynamic_causal=per_seq_causal_tensor,
        fa_version=fa_version,
    )

    torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not current_platform.is_xpu(), reason="XPU FA2 mixed causal requires XPU."
)
# Each case has a bidirectional sequence with more than one query token,
# where causal and bidirectional outputs differ.
@pytest.mark.parametrize(
    "seq_lens",
    [[(4, 128), (5, 64), (1, 256)]],
)
@pytest.mark.parametrize(
    "per_seq_causal",
    [[True, False, True], [False, True, False]],
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_xpu_flash_attn2_mixed_causal(
    seq_lens: list[tuple[int, int]],
    per_seq_causal: list[bool],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
):
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

    _run_flash_attn_mixed_causal(
        flash_attn_varlen_func,
        2,
        seq_lens,
        per_seq_causal,
        num_heads,
        head_size,
        dtype,
        block_size,
    )


# ---- FlashInfer mixed-causal metadata test ----


@pytest.mark.parametrize("causal_dtype", [torch.bool, torch.int32])
def test_flashinfer_mixed_causal_metadata(causal_dtype: torch.dtype):
    pytest.importorskip("flashinfer")

    from vllm.v1.attention.backends.flashinfer import _fill_mixed_causal_metadata

    device = "cuda"
    window_left = 3
    # (query_len, seq_len, causal); the empty last request is CUDA graph padding.
    reqs = [(4, 10, True), (6, 6, False), (1, 9, False), (2, 12, True), (0, 0, False)]
    num_tokens = 16  # 13 query tokens + 3 padding tokens
    query_lens, seq_lens, causal = zip(*reqs)
    query_start_loc = torch.tensor([0, *query_lens], device=device).cumsum(0)
    bounds = torch.full((2, num_tokens), -1, dtype=torch.int32, device=device)
    token_causal = torch.ones(num_tokens, dtype=torch.bool, device=device)
    _fill_mixed_causal_metadata(
        query_start_loc.to(torch.int32),
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
        torch.tensor(causal, dtype=causal_dtype, device=device),
        num_tokens,
        {window_left: bounds},
        token_causal,
    )

    expected_bounds, expected_causal = [], []
    for query_len, seq_len, is_causal in reqs:
        for pos in range(seq_len - query_len, seq_len):
            visible = [
                k
                for k in range(seq_len)
                if abs(k - pos) <= window_left and (k <= pos or not is_causal)
            ]
            expected_bounds.append([visible[0], visible[-1]])
            expected_causal.append(is_causal)
    num_padding = num_tokens - len(expected_causal)
    expected_bounds += [[0, 0]] * num_padding
    expected_causal += [False] * num_padding
    assert bounds.T.tolist() == expected_bounds
    assert token_causal.tolist() == expected_causal
