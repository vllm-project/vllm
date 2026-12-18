# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse_mod
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend,
    _all_rows_select_topk,
    _use_rocm_sparse_triton,
    fit_kpool_indices_to_aiter,
    generate_sparse_seqlen_triton,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _get_aiter_sparse_mla_pp,
    _sparse_kv_row_offset,
    _validate_dsv4_sparse_dims,
    _validate_sparse_dims,
    rocm_sparse_attn_prefill,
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
        uniform_topk=False,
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
        uniform_topk=False,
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


@pytest.mark.parametrize("uniform_topk", [False, True])
def test_rocm_sparse_triton_route_forwards_uniform_topk(monkeypatch, uniform_topk):
    """_forward_mla passes topk_tokens to the prefill op only for uniform batches."""
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx942", lambda: False)
    captured = {}
    monkeypatch.setattr(
        sparse_mod, "rocm_sparse_attn_prefill", lambda **kwargs: captured.update(kwargs)
    )

    impl = object.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    impl.num_heads = 16
    impl.kv_lora_rank = 512
    impl.kv_cache_dtype = "auto"
    impl.scale = 512**-0.5
    impl.sinks = None
    metadata = SimpleNamespace(
        attn_out_dtype=torch.bfloat16,
        num_prefills=1,
        num_decodes=0,
        num_decode_tokens=0,
        max_query_len=2,
        topk_tokens=2048,
        uniform_topk=uniform_topk,
        paged_kv_indices=torch.empty(0, dtype=torch.int32),
        paged_kv_indptr=torch.zeros(3, dtype=torch.int32),
    )
    q = torch.zeros(2, 16, 512, dtype=torch.bfloat16)
    kv = torch.zeros(4, 1, 512, dtype=torch.bfloat16)

    impl._forward_mla(SimpleNamespace(), q, kv, metadata)

    assert captured["uniform_topk"] == (2048 if uniform_topk else None)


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


@pytest.mark.parametrize(
    ("seq_lens", "query_lens", "slack", "expected"),
    [
        pytest.param([18431], [16384], 0, True, id="second_prefill_chunk"),
        pytest.param([16384], [16384], 0, False, id="first_prefill_chunk"),
        pytest.param([18436, 2058], [16384, 6], 5, True, id="spec_row_at_bound"),
        pytest.param([18436, 2057], [16384, 6], 5, False, id="spec_row_below_bound"),
    ],
)
def test_all_rows_select_topk(seq_lens, query_lens, slack, expected):
    seq_lens, query_lens = np.array(seq_lens), np.array(query_lens)
    assert _all_rows_select_topk(seq_lens, query_lens, 2048, slack) is expected
    if not current_platform.is_rocm():
        return
    # Check against the per-row key counts the builder writes to paged_kv_indptr.
    query_start_loc = np.concatenate([[0], np.cumsum(query_lens)])
    counts = generate_sparse_seqlen_triton(
        torch.tensor(seq_lens - slack, dtype=torch.int32, device="cuda"),
        torch.tensor(query_start_loc, dtype=torch.int32, device="cuda"),
        2048,
        int(query_start_loc[-1]),
        int(query_lens.max()),
    )
    assert bool((counts == 2048).all()) is expected


@pytest.fixture
def aiter_mla_enabled():
    from vllm._aiter_ops import rocm_aiter_ops

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()
        _get_aiter_sparse_mla_pp.cache_clear()
        yield
    rocm_aiter_ops.refresh_env_variables()
    _get_aiter_sparse_mla_pp.cache_clear()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm required")
def test_uniform_topk_prefill_matches_stock_path(aiter_mla_enabled, monkeypatch):
    pp = _get_aiter_sparse_mla_pp()
    num_tokens, topk, dim = 512, 2048, 512
    if pp is None or not pp.sparse_mla_pp_preferred(num_tokens, topk):
        pytest.skip("needs gfx942 and AITER sparse_mla_pp")
    calls = []
    pp_fwd = pp.sparse_mla_pp_fwd_flydsl

    def spy(q, *args, **kwargs):
        calls.append(q.shape[0])
        return pp_fwd(q, *args, **kwargs)

    monkeypatch.setattr(pp, "sparse_mla_pp_fwd_flydsl", spy)
    set_random_seed(0)
    kv = torch.randn(65536, 1, dim, dtype=torch.bfloat16, device="cuda")
    indices = torch.randint(
        0, kv.shape[0], (num_tokens * topk,), dtype=torch.int32, device="cuda"
    )
    indptr = torch.arange(num_tokens + 1, dtype=torch.int32, device="cuda") * topk
    q = torch.randn(num_tokens, 16, dim, dtype=torch.bfloat16, device="cuda")
    expected, actual = torch.empty_like(q), torch.empty_like(q)
    for output, uniform_topk in ((expected, None), (actual, topk)):
        rocm_sparse_attn_prefill(
            q=q,
            kv=kv,
            indices=None,
            topk_length=None,
            scale=dim**-0.5,
            head_dim=dim,
            nope_head_dim=dim,
            rope_head_dim=0,
            attn_sink=None,
            output=output,
            ragged_indices=indices,
            ragged_indptr=indptr,
            uniform_topk=uniform_topk,
        )
    assert calls == [num_tokens]
    rel_err = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert rel_err < 1e-2
