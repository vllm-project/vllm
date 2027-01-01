# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionType, CommonAttentionMetadata

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)

HYBRID, ORIGINAL = "ROCM_AITER_HYBRID_ATTN", "ROCM_ATTN"


def _pick(
    cfg=None, heads=(32, 2), hybrid=True, spec=None, gfx942=True, aiter=True, skip=()
):
    from vllm.platforms import rocm
    from vllm.v1.attention.selector import AttentionSelectorConfig

    model = MagicMock(is_hybrid=hybrid, attn_type="hybrid")
    model.get_num_attention_heads.return_value = heads[0]
    model.get_num_kv_heads.return_value = heads[1]
    vllm_config = MagicMock(model_config=model, speculative_config=spec)
    vllm_config.cache_config.cache_dtype = "auto"
    vllm_config.cache_config.kv_cache_dtype_skip_layers = list(skip)
    selector = AttentionSelectorConfig(
        **{
            "head_size": 256,
            "dtype": torch.bfloat16,
            "kv_cache_dtype": "fp8",
            "block_size": None,
            **(cfg or {}),
        }
    )
    # Only the master switch is set, so the other AITER flags keep their defaults.
    ops = "vllm._aiter_ops.rocm_aiter_ops."
    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=vllm_config),
        patch.object(rocm, "on_gfx942", return_value=gfx942),
        patch(ops + "_AITER_ENABLED", aiter),
    ):
        valid, _ = rocm.RocmPlatform.get_valid_backends(
            device_capability=None, attn_selector_config=selector
        )
    return min(valid, key=lambda item: item[1])[0].name


@pytest.mark.parametrize("kv_cache_dtype", [None, "auto", "bfloat16", "fp8"])
def test_picked_for_the_measured_shape(kv_cache_dtype):
    assert _pick({"kv_cache_dtype": kv_cache_dtype}) == HYBRID


@pytest.mark.parametrize(
    "change",
    [
        {"hybrid": False},
        {"heads": (16, 1)},
        {"heads": (32, 8)},
        {"spec": object()},
        {"gfx942": False},
        {"aiter": False},
        {"skip": ["3"]},
        {"cfg": {"head_size": 128}},
        {"cfg": {"dtype": torch.float16}},
        {"cfg": {"kv_cache_dtype": "fp8_e5m2"}},
        {"cfg": {"has_sliding_window": True}},
    ],
    ids=str,
)
def test_other_configurations_keep_rocm_attn(change):
    assert _pick(**change) == ORIGINAL


def test_attention_backend_argument_selects_rocm_attn():
    from vllm.platforms import rocm
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    selector = AttentionSelectorConfig(
        head_size=256, dtype=torch.bfloat16, kv_cache_dtype="fp8", block_size=None
    )
    with patch.object(rocm.RocmPlatform, "get_device_capability", return_value=(9, 4)):
        path = rocm.RocmPlatform.get_attn_backend_cls(
            AttentionBackendEnum.ROCM_ATTN, selector, num_heads=32
        )
    assert path == AttentionBackendEnum.ROCM_ATTN.get_path()


def _batch(query_lens, seq_lens, block_table=None):
    starts = torch.tensor([0, *query_lens]).cumsum(0).int()
    if block_table is None:
        block_table = torch.zeros(len(seq_lens), 1).int()
    return CommonAttentionMetadata(
        num_reqs=len(seq_lens),
        num_actual_tokens=sum(query_lens),
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=torch.tensor(seq_lens),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens),
        block_table_tensor=block_table,
        slot_mapping=torch.arange(sum(query_lens)),
        causal=True,
    )


@pytest.mark.parametrize(
    "query_lens, seq_lens, expected",
    [
        ([5, 3], [5, 3], True),
        ([5, 3], [5, 9], False),
    ],
    ids=["no cached tokens", "one request with cached tokens"],
)
def test_metadata_marks_batches_without_cached_tokens(query_lens, seq_lens, expected):
    from vllm.v1.attention.backends.rocm_aiter_hybrid_attn import (
        RocmAiterHybridAttentionMetadataBuilder,
    )

    common = _batch(query_lens, seq_lens)
    builder = object.__new__(RocmAiterHybridAttentionMetadataBuilder)
    assert builder.build(0, common).no_cached_tokens is expected


def test_decode_only_batches_use_the_parent_metadata():
    from vllm.v1.attention.backends import rocm_aiter_hybrid_attn as hybrid

    builder = object.__new__(hybrid.RocmAiterHybridAttentionMetadataBuilder)
    metadata = builder.build(0, _batch([1, 1], [40, 17]))
    assert not isinstance(metadata, hybrid.RocmAiterHybridAttentionMetadata)
    assert (metadata.num_actual_tokens, metadata.max_query_len) == (2, 1)


def test_metadata_splits_decode_requests_out_of_a_mixed_batch():
    from vllm.v1.attention.backends.rocm_aiter_hybrid_attn import (
        RocmAiterHybridAttentionMetadataBuilder,
    )

    query_lens, seq_lens = [1, 5, 1, 3], [40, 90, 17, 3]
    common = _batch(query_lens, seq_lens, torch.arange(8).view(4, 2))
    builder = object.__new__(RocmAiterHybridAttentionMetadataBuilder)
    metadata = builder.build(0, common)
    decode = metadata.decode
    assert type(decode) is type(metadata.base)
    assert metadata.decode_tokens.tolist() == [0, 6]
    assert (decode.num_actual_tokens, decode.max_query_len) == (2, 1)
    assert decode.max_seq_len == 40
    assert decode.query_start_loc.tolist() == [0, 1, 2]
    assert decode.seq_lens.tolist() == [40, 17]
    assert decode.block_table.tolist() == [[0, 1], [4, 5]]


@pytest.mark.parametrize("kv_cache_dtype", ["bfloat16", "fp8"])
def test_prefill_views_address_the_cache_the_decode_kernel_reads(kv_cache_dtype):
    from vllm.v1.attention.backends.rocm_aiter_hybrid_attn import (
        RocmAiterHybridAttentionImpl,
    )

    blocks, block_size, kv_heads, head = 3, 48, 2, 256
    fp8 = kv_cache_dtype == "fp8"
    impl = object.__new__(RocmAiterHybridAttentionImpl)
    impl.head_size, impl.kv_cache_dtype = head, kv_cache_dtype
    impl.fp8_dtype, impl._shuffle_kv_layout = torch.uint8, False
    pool = torch.randint(0, 200, (blocks, kv_heads, block_size + 7, 2 * head))
    pool = pool.to(torch.uint8 if fp8 else torch.bfloat16)
    cache = pool[:, :, :block_size]
    k, v = impl._split_kv_cache(cache)
    kc, vc = impl._prefill_views(cache, no_cached_tokens=False)
    x = 16 // pool.element_size()
    assert kc.shape == (blocks, kv_heads, head // x, block_size, x)
    assert torch.equal(kc.transpose(2, 3).flatten(-2), k.transpose(1, 2))
    assert torch.equal(vc.transpose(2, 3), v.transpose(1, 2))

    kc, vc = impl._prefill_views(cache, no_cached_tokens=True)
    assert kc.stride()[1:] == (head * block_size, x * block_size, x, 1)
    assert vc.stride()[1:] == (head * block_size, block_size, 1)


@pytest.mark.parametrize(
    "block_size, cache_bytes, cached, spills, expected",
    [
        (2096, 36 << 30, True, True, 1),
        (4176, 73 << 30, True, True, 1),
        (16, (2 << 30) - (1 << 20), True, True, 1),
        (64, (2 << 30) - (1 << 20), True, True, 1),
        (16, 2 << 30, True, True, None),
        (16, 3 << 30, True, True, None),
        (64, 3 << 30, True, True, None),
        (2096, 36 << 30, False, True, None),
        (2096, 36 << 30, True, False, None),
    ],
)
def test_unroll_1_only_where_it_is_not_slower(
    block_size, cache_bytes, cached, spills, expected
):
    from vllm.v1.attention.backends.rocm_aiter_hybrid_attn import (
        RocmAiterHybridAttentionImpl,
    )

    impl = object.__new__(RocmAiterHybridAttentionImpl)
    impl.unroll_4_spills = spills
    block = (2, block_size, 512)
    pool = torch.empty(cache_bytes // 2, dtype=torch.bfloat16, device="meta")
    blocks = pool.numel() // (2 * block_size * 512)
    kv_cache = pool[: blocks * 2 * block_size * 512].view(blocks, *block)
    assert impl._cache_unroll(kv_cache, no_cached_tokens=not cached) == expected


@pytest.mark.parametrize(
    "query_lens, seq_lens",
    [
        ([1, 1, 5, 3], [40, 17, 90, 3]),
        ([1, 5, 1, 3], [40, 90, 17, 3]),
        ([1, 1], [40, 17]),
        ([5, 3], [90, 3]),
    ],
    ids=["decodes first", "interleaved", "decodes only", "prompts only"],
)
def test_each_request_is_launched_once(query_lens, seq_lens):
    from vllm.v1.attention.backends import rocm_aiter_hybrid_attn as hybrid

    n, heads, kv_heads, head = sum(query_lens), 32, 2, 256
    common = _batch(query_lens, seq_lens)
    builder = object.__new__(hybrid.RocmAiterHybridAttentionMetadataBuilder)
    metadata = builder.build(0, common)

    impl = object.__new__(hybrid.RocmAiterHybridAttentionImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = heads, kv_heads, head
    impl.attn_type, impl.kv_cache_dtype = AttentionType.DECODER, "bfloat16"
    impl.fp8_dtype, impl.scale = torch.float8_e4m3fnuz, head**-0.5
    impl.sliding_window, impl.alibi_slopes, impl.sinks = (-1, -1), None, None
    impl.logits_soft_cap, impl.unroll_4_spills = 0.0, True
    impl._shuffle_kv_layout = impl._use_shuffle_kv = False
    decoded, prefilled, unrolls = [], [], []

    def unified_attention(*, q, out, cu_seqlens_q, max_seqlen_q, seqused_k, **_):
        assert max_seqlen_q == 1
        assert cu_seqlens_q.tolist() == list(range(len(q) + 1))
        decoded.extend(seqused_k.tolist())
        out.copy_(q)

    def context_attention_fwd(
        *, q, o, b_start_loc, b_seq_len, skip_decode, cache_unroll, **_
    ):
        unrolls.append(cache_unroll)
        for start, end, seq_len in zip(b_start_loc, b_start_loc[1:], b_seq_len):
            if end - start > 1 or not skip_decode:
                prefilled.append(int(seq_len))
                o[start:end] = q[start:end]

    impl.unified_attention = unified_attention
    query = torch.arange(1, n + 1).view(n, 1, 1).expand(n, heads, head).float()
    output = torch.zeros(n, heads, head)
    layer = SimpleNamespace(_q_scale=None, _k_scale=None, _v_scale=None)
    kv_cache = torch.zeros(1, kv_heads, 96, 2 * head, dtype=torch.bfloat16)
    with patch.object(hybrid, "context_attention_fwd", context_attention_fwd):
        impl.forward(layer, query, query, query, kv_cache, metadata, output)

    assert decoded == [s for q, s in zip(query_lens, seq_lens) if q == 1]
    assert prefilled == [s for q, s in zip(query_lens, seq_lens) if q > 1]
    assert unrolls == ([1] if prefilled else [])
    assert torch.equal(output, query)
