# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse_mod
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend,
    _use_rocm_sparse_triton,
    fit_kpool_and_convert_to_global_index,
    fit_kpool_indices_to_aiter,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _sparse_kv_row_offset,
    _validate_dsv4_sparse_dims,
    _validate_sparse_dims,
)
from vllm.v1.kv_cache_interface import KVCacheLayout


@triton.jit
def _store_sparse_kv_row_offset_kernel(slot_ptr, output_ptr, stride: tl.constexpr):
    slot = tl.load(slot_ptr)
    tl.store(output_ptr, _sparse_kv_row_offset(slot, stride))


def _fit_kpool_indices_reference(
    token_indices: torch.Tensor, topk_tokens: int
) -> torch.Tensor:
    history = token_indices[:, :topk_tokens]
    tail = token_indices[:, topk_tokens:]
    valid_history = (history >= 0).sum(dim=1)
    valid_tail = (tail >= 0).sum(dim=1)
    keep_history = torch.minimum(valid_history, topk_tokens - valid_tail)

    columns = torch.arange(topk_tokens, device=token_indices.device).unsqueeze(0)
    tail_offsets = columns - keep_history.unsqueeze(1)
    tail_values = torch.gather(
        tail, 1, tail_offsets.clamp(min=0, max=tail.shape[1] - 1)
    )
    output = torch.where(columns < keep_history.unsqueeze(1), history, tail_values)
    valid_output = columns < (keep_history + valid_tail).unsqueeze(1)
    return torch.where(valid_output, output, -1)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
def test_fit_kpool_indices_preserves_tail_and_best_history():
    token_indices = torch.tensor(
        [
            [10, 9, 8, 7, 6, 5, 100, 101],
            [10, 9, 8, -1, -1, -1, 100, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device="cuda",
    )

    fitted = fit_kpool_indices_to_aiter(token_indices, topk_tokens=6)

    assert fitted.tolist() == [
        [10, 9, 8, 7, 100, 101],
        [10, 9, 8, 100, -1, -1],
        [-1, -1, -1, -1, -1, -1],
    ]


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
@pytest.mark.parametrize(
    ("num_tokens", "topk_tokens", "tail_width"),
    [(1, 4, 1), (7, 6, 2), (13, 128, 128), (3, 2048, 128)],
)
def test_fit_kpool_indices_matches_eager_reference(num_tokens, topk_tokens, tail_width):
    """The Triton fit must reproduce the eager packing rule exactly."""
    set_random_seed(topk_tokens + num_tokens)
    width = topk_tokens + tail_width
    token_indices = torch.randint(0, 4096, (num_tokens, width), dtype=torch.int32)
    valid = torch.rand((num_tokens, width)) < 0.5
    valid[0] = False
    valid[-1] = True
    token_indices = torch.where(valid, token_indices, -1).cuda()

    fitted = fit_kpool_indices_to_aiter(token_indices, topk_tokens=topk_tokens)

    torch.testing.assert_close(
        fitted, _fit_kpool_indices_reference(token_indices, topk_tokens)
    )


def _expanded_kpool_rows(
    num_tokens: int, topk_tokens: int, tail_width: int, max_tokens: int
) -> torch.Tensor:
    """Rows shaped like `expand_pools_and_append_tail` output: expanded pools
    (some invalid), then the trailing partial pool, then -1."""
    kpool = tail_width + 1
    width = topk_tokens + tail_width
    boundary_lens = [0, 1, kpool - 1, kpool, kpool + 1, topk_tokens - 1]
    boundary_lens += [topk_tokens, topk_tokens + tail_width, max_tokens]
    rows = torch.full((num_tokens, width), -1, dtype=torch.int32)
    for r in range(num_tokens):
        if r < len(boundary_lens):
            seq_len = boundary_lens[r]
        else:
            seq_len = int(torch.randint(0, max_tokens + 1, ()))
        tail_start = seq_len // kpool * kpool
        history_len = min(tail_start, topk_tokens)
        num_pools = history_len // kpool
        if num_pools:
            pools = torch.randint(0, max(tail_start // kpool, 1), (num_pools,))
            pools[torch.rand(num_pools) < 0.1] = -1
            tokens = pools[:, None] * kpool + torch.arange(kpool)
            rows[r, :history_len] = torch.where(pools[:, None] >= 0, tokens, -1).view(
                -1
            )[:history_len]
        tail_count = seq_len - tail_start
        rows[r, history_len : history_len + tail_count] = torch.arange(
            tail_start, seq_len
        )
    return rows


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
@pytest.mark.parametrize(
    ("num_tokens", "topk_tokens", "tail_width", "block_size"),
    [
        (0, 2048, 3, 64),
        (1, 2048, 3, 64),
        (9, 2048, 3, 640),
        (32, 2048, 3, 64),
        (257, 2048, 3, 640),
        (7, 2048, 0, 64),
        (11, 512, 3, 64),
        (13, 640, 7, 16),
        (5, 128, 128, 64),
    ],
)
@pytest.mark.parametrize("rows", ["expanded", "random"])
def test_fit_kpool_and_convert_matches_two_kernels(
    num_tokens, topk_tokens, tail_width, block_size, rows
):
    """The fused launch must be bit-identical to fit then convert."""
    set_random_seed(num_tokens * 7 + topk_tokens + tail_width + block_size)
    num_requests = max(num_tokens, 1)
    max_blocks = 40
    max_tokens = max_blocks * block_size
    block_stride_rows = block_size + 3
    width = topk_tokens + tail_width

    if rows == "expanded":
        token_rows = _expanded_kpool_rows(
            num_tokens, topk_tokens, tail_width, max_tokens
        )
    else:
        # Out-of-range and negative ids exercise the invalid-block paths.
        token_rows = torch.randint(-3, max_tokens + 2 * block_size, (num_tokens, width))
        token_rows[torch.rand(num_tokens, width) < 0.5] = -1
        token_rows = token_rows.to(torch.int32)
    # A row slice of a wider buffer, as the backend passes it.
    topk_start = 2
    buffer = torch.randint(-1, 100, (num_tokens + 5, width), dtype=torch.int32)
    buffer[topk_start : topk_start + num_tokens] = token_rows
    buffer = buffer.cuda()
    token_indices = buffer[topk_start : topk_start + num_tokens]

    req_id = torch.randint(0, num_requests, (num_tokens,), dtype=torch.int32).cuda()
    block_table = torch.randint(
        0, 5000, (num_requests, max_blocks), dtype=torch.int32
    ).cuda()
    seg_lens = torch.randint(0, topk_tokens + 1, (num_tokens,))
    # Empty and full-width output segments.
    edge_lens = torch.tensor([0, topk_tokens])[:num_tokens]
    seg_lens[: edge_lens.numel()] = edge_lens
    cu_seqlens = torch.zeros(num_tokens + 1, dtype=torch.int32)
    cu_seqlens[1:] = torch.cumsum(seg_lens, 0)
    cu_seqlens = cu_seqlens.cuda()

    sentinel = -7777
    expected = torch.full(
        (num_tokens * topk_tokens + 17,), sentinel, dtype=torch.int32, device="cuda"
    )
    fused = expected.clone()

    fitted = fit_kpool_indices_to_aiter(token_indices, topk_tokens)
    if num_tokens:
        triton_convert_req_index_to_global_index(
            req_id,
            block_table,
            fitted,
            cu_seqlens,
            expected,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            BLOCK_SIZE=block_size,
            NUM_TOPK_TOKENS=topk_tokens,
        )
    fit_kpool_and_convert_to_global_index(
        req_id,
        block_table,
        token_indices,
        cu_seqlens,
        fused,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        BLOCK_SIZE=block_size,
        NUM_TOPK_TOKENS=topk_tokens,
    )

    assert torch.equal(fused, expected)
    if num_tokens:
        written = (expected != sentinel).sum().item()
        assert written == int(seg_lens.sum())


def test_fit_kpool_and_convert_rejects_narrow_input():
    with pytest.raises(ValueError, match="at least topk_tokens"):
        fit_kpool_and_convert_to_global_index(
            torch.zeros(1, dtype=torch.int32),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros((1, 3), dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
            BLOCK_STRIDE_ROWS=64,
            NUM_TOPK_TOKENS=4,
        )


def test_fit_kpool_indices_exact_width_is_noop():
    token_indices = torch.tensor([[3, 2, 1, -1]], dtype=torch.int32)

    fitted = fit_kpool_indices_to_aiter(token_indices, topk_tokens=4)

    assert fitted.data_ptr() == token_indices.data_ptr()


def test_fit_kpool_indices_rejects_narrow_input():
    with pytest.raises(ValueError, match="at least topk_tokens"):
        fit_kpool_indices_to_aiter(
            torch.zeros((1, 3), dtype=torch.int32), topk_tokens=4
        )


def test_rocm_sparse_mla_supports_glm_packed_layout():
    assert KVCacheLayout.BLHNC in ROCMAiterMLASparseBackend.supported_kv_cache_layouts()


@pytest.mark.parametrize(
    (
        "kv_cache_dtype",
        "head_size",
        "num_prefills",
        "num_decodes",
        "num_decode_tokens",
        "max_query_len",
        "expected",
    ),
    [
        ("auto", 512, 1, 0, 0, 32, True),
        ("auto", 512, 1, 2, 2, 32, True),
        ("auto", 512, 0, 2, 2, 1, True),
        ("fp8", 512, 1, 0, 0, 32, False),
        ("auto", 576, 1, 0, 0, 32, False),
        ("auto", 512, 0, 2, 4, 2, True),
        ("auto", 512, 0, 2, 12, 6, True),
        ("auto", 512, 0, 0, 0, 0, False),
    ],
)
def test_rocm_sparse_triton_route(
    kv_cache_dtype,
    head_size,
    num_prefills,
    num_decodes,
    num_decode_tokens,
    max_query_len,
    expected,
):
    """Validate Triton routing for prefill, decode, and MTP verification."""
    assert (
        _use_rocm_sparse_triton(
            kv_cache_dtype=kv_cache_dtype,
            head_size=head_size,
            kv_lora_rank=512,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            max_query_len=max_query_len,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("gfx942", "fp8", "num_prefills", "num_decodes", "prefill_max_seq_len", "route"),
    [
        pytest.param(True, False, 1, 0, 129, "triton", id="above-topk"),
        pytest.param(False, False, 1, 0, 129, "aiter", id="gfx950"),
        pytest.param(True, True, 1, 0, 129, "aiter", id="fp8"),
        pytest.param(True, False, 0, 2, 129, "aiter", id="decode-only"),
        pytest.param(True, False, 1, 1, 129, "aiter", id="mixed"),
        pytest.param(True, False, 1, 0, 128, "aiter", id="equal-topk"),
        pytest.param(True, False, 1, 0, 127, "aiter", id="below-topk"),
        pytest.param(True, False, 0, 0, 129, "aiter", id="empty"),
        pytest.param(
            True, False, 1, 0, None, "missing", id="required-prefill-metadata"
        ),
    ],
)
def test_rocm_long_bf16_prefill_dispatch(
    monkeypatch, gfx942, fp8, num_prefills, num_decodes, prefill_max_seq_len, route
):
    """Check the new dispatch gate using CPU tensors and intercepted kernels."""
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx942", lambda: gfx942)

    class KernelSelected(Exception):
        pass

    def triton_kernel(**kwargs):
        raise KernelSelected("triton")

    def aiter_kernel(*args, **kwargs):
        raise KernelSelected("aiter")

    monkeypatch.setattr(sparse_mod, "rocm_sparse_attn_prefill", triton_kernel)
    monkeypatch.setattr(sparse_mod.rocm_aiter_ops, "mla_decode_fwd", aiter_kernel)
    impl = object.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    impl.num_heads = 64
    impl.kv_lora_rank = 512
    impl.kv_cache_dtype = "fp8" if fp8 else "auto"
    impl.scale = 576**-0.5
    impl.sinks = None

    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    q = torch.empty(2, 64, 576, dtype=dtype)
    kv = torch.empty(4, 1, 576, dtype=dtype)
    metadata = SimpleNamespace(
        attn_out_dtype=torch.bfloat16,
        num_prefills=num_prefills,
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        max_query_len=2,
        prefill_max_seq_len=prefill_max_seq_len,
        topk_tokens=128,
        work_meta_data=None,
        qo_indptr=torch.arange(3, dtype=torch.int32),
        paged_kv_indices=torch.empty(0, dtype=torch.int32),
        paged_kv_indptr=torch.zeros(3, dtype=torch.int32),
        paged_kv_last_page_len=torch.ones(2, dtype=torch.int32),
    )
    # Irrelevant routes must not inspect prefill-only metadata.
    if (
        not gfx942
        or fp8
        or num_decodes
        or not num_prefills
        or prefill_max_seq_len is None
    ):
        del metadata.prefill_max_seq_len
        del metadata.topk_tokens
    layer = SimpleNamespace(_q_scale=1.0, _k_scale=1.0)
    error = AttributeError if route == "missing" else KernelSelected
    match = "prefill_max_seq_len" if route == "missing" else f"^{route}$"
    with pytest.raises(error, match=match):
        impl._forward_mla(layer, q, kv, metadata)


@pytest.mark.parametrize("gfx942", [False, True])
@pytest.mark.parametrize("num_heads", [8, 12])
def test_rocm_sparse_triton_route_preserves_padded_sinks(
    monkeypatch, num_heads, gfx942
):
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx942", lambda: gfx942)
    captured = {}

    def fake_rocm_sparse_attn_prefill(**kwargs):
        output = kwargs["output"]
        captured["attn_sink"] = kwargs["attn_sink"]
        output.copy_(
            captured["attn_sink"].to(output.dtype).view(1, -1, 1).expand_as(output)
        )

    monkeypatch.setattr(
        sparse_mod, "rocm_sparse_attn_prefill", fake_rocm_sparse_attn_prefill
    )

    impl = object.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = 512
    impl.kv_cache_dtype = "auto"
    impl.scale = 512**-0.5
    impl.sinks = torch.arange(num_heads, dtype=torch.float32)

    q = torch.zeros(2, 16, 512, dtype=torch.bfloat16)
    kv = torch.zeros(4, 1, 512, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        attn_out_dtype=torch.bfloat16,
        num_prefills=1,
        num_decodes=0,
        num_decode_tokens=0,
        max_query_len=2,
        paged_kv_indices=torch.empty(0, dtype=torch.int32),
        paged_kv_indptr=torch.zeros(3, dtype=torch.int32),
    )

    output, lse = impl._forward_mla(SimpleNamespace(), q, kv, metadata)

    if num_heads == 8:
        expected_sinks = impl.sinks.repeat_interleave(2)
    else:
        expected_sinks = torch.cat((impl.sinks, impl.sinks[:4]))
    torch.testing.assert_close(captured["attn_sink"], expected_sinks)
    assert output.shape == (2, num_heads, 512)
    torch.testing.assert_close(
        output[:, :, 0].float(),
        impl.sinks.expand(2, -1),
    )
    assert lse is None


def test_rocm_sparse_attention_accepts_glm_nope_dimensions():
    _validate_sparse_dims(512, 512, 0, "test")


def test_rocm_sparse_attention_rejects_inconsistent_dimensions():
    with pytest.raises(AssertionError, match="expected head_dim"):
        _validate_sparse_dims(511, 512, 0, "test")


def test_dsv4_sparse_attention_keeps_layout_constraint():
    _validate_dsv4_sparse_dims(512, 448, 64, "test")
    with pytest.raises(AssertionError, match="expects 448 NoPE dims"):
        _validate_dsv4_sparse_dims(512, 512, 0, "test")


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
def test_sparse_prefill_kv_row_offset_does_not_overflow_int32():
    # GLM's 640-token pages cross the signed-int32 address boundary at block
    # 6554 for a 512-element KV row. The production kernel must promote the
    # slot before multiplying by the row stride.
    slot = torch.tensor([6554 * 640], dtype=torch.int32, device="cuda")
    output = torch.empty(1, dtype=torch.int64, device="cuda")

    _store_sparse_kv_row_offset_kernel[(1,)](slot, output, stride=512)

    assert output.item() == 6554 * 640 * 512
