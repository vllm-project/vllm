# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.models.qwen4_exp.cpu.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.cpu.ops.qsa import (
    qsa_compress_groups_with_ratio,
    qsa_select_paged_tokens,
    qsa_sparse_paged_attention,
    qsa_store_cache_rows,
)
from vllm.models.qwen4_exp.cpu.qsa import Qwen4ExpQSACPUAttentionImpl
from vllm.models.qwen4_exp.cpu.qsa_indexer import apply_qsa_rope
from vllm.models.qwen4_exp.cpu.runtime import has_active_triton_cpu_backend
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(),
    reason="Qwen4Exp CPU QSA tests require a CPU platform",
)
requires_triton_cpu = pytest.mark.skipif(
    not has_active_triton_cpu_backend(),
    reason="Qwen4Exp sparse QSA requires an active Triton-CPU backend",
)


@pytest.mark.parametrize("has_triton", [True, False])
def test_qsa_metadata_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    has_triton: bool,
) -> None:
    monkeypatch.setattr(qsa_indexer, "HAS_TRITON", has_triton)
    assert (
        qsa_indexer._select_qsa_metadata_fn(torch.device("cpu"))
        is qsa_indexer._build_qsa_metadata_torch
    )

    query_start_loc = torch.tensor([0, 2, 3], dtype=torch.int32)
    seq_lens = torch.tensor([4, 2], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=2,
        max_seq_len=4,
        block_table_tensor=torch.tensor([[0], [1]], dtype=torch.int32),
        slot_mapping=torch.tensor([2, 3, 5, -1], dtype=torch.int64),
    )
    token_to_req, logical_positions, visible_blocks, _ = qsa_indexer.build_qsa_metadata(
        common,
        torch.full((4,), 9, dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        storage_block_size=4,
        compress_ratio=2,
    )
    assert token_to_req.tolist() == [0, 0, 1, 0]
    assert logical_positions.tolist() == [2, 3, 1, -1]
    assert visible_blocks.tolist() == [1, 2, 1, 0]


@requires_triton_cpu
def test_qsa_sparse_attention_matches_native_checkpoint_shape() -> None:
    torch.manual_seed(2)
    num_query_heads, num_kv_heads, head_dim = 24, 2, 256
    page_size, topk = 128, 2048
    num_blocks = topk // page_size

    query = torch.randn(1, num_query_heads, head_dim, dtype=torch.bfloat16)
    key_cache = torch.randn(
        num_blocks, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16
    )
    value_cache = torch.randn_like(key_cache)
    logical_indices = torch.arange(topk, dtype=torch.int32).view(1, -1)
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)
    token_to_req = torch.zeros(1, dtype=torch.int32)

    actual = qsa_sparse_paged_attention(
        query, key_cache, value_cache, logical_indices, block_table, token_to_req
    )

    repeat = num_query_heads // num_kv_heads
    keys = key_cache.flatten(0, 1).repeat_interleave(repeat, dim=1)
    values = value_cache.flatten(0, 1).repeat_interleave(repeat, dim=1)
    scores = torch.einsum("hd,khd->hk", query[0].float(), keys.float())
    probs = torch.softmax(scores * head_dim**-0.5, dim=-1)
    expected = torch.einsum("hk,khd->hd", probs, values.float()).bfloat16()
    torch.testing.assert_close(actual[0], expected, rtol=2e-2, atol=2e-2)


@requires_triton_cpu
def test_qsa_cpu_selection_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head_dim = 16
    query = torch.ones(3, 2, head_dim, dtype=torch.bfloat16)
    key_cache = (
        torch.tensor([1, 3, 2, 6, 4, 5], dtype=torch.bfloat16)
        .view(3, 2, 1, 1)
        .expand(-1, -1, 1, head_dim)
        .contiguous()
    )
    page_table = torch.tensor([[0, -1, -1], [0, 1, 2]], dtype=torch.int32)
    output = torch.full((3, 5), 99, dtype=torch.int32)
    monkeypatch.setattr(qsa_ops, "_LOGITS_WORKSPACE_BYTES", 8)

    actual = qsa_select_paged_tokens(
        query,
        key_cache,
        page_table,
        torch.tensor([0, 1, -1], dtype=torch.int32),
        torch.tensor([1, 11, 7], dtype=torch.int64),
        torch.tensor([2, 12], dtype=torch.int32),
        compress_ratio=2,
        token_topk=4,
        out=output,
    )
    assert actual is output
    assert actual.tolist() == [
        [0, 1, -1, -1, -1],
        [6, 7, 10, 11, -1],
        [-1, -1, -1, -1, -1],
    ]

    # Unallocated (-1) pages must be filtered out rather than returning invalid slots.
    filtered = qsa_select_paged_tokens(
        torch.ones(1, 2, head_dim, dtype=torch.bfloat16),
        torch.ones(1, 2, 1, head_dim, dtype=torch.bfloat16),
        torch.tensor([[0, -1]], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([8], dtype=torch.int32),
        token_topk=8,
        compress_ratio=2,
    )
    assert sorted(filtered[0, :4].tolist()) == [0, 1, 2, 3]
    assert filtered[0, 4:].tolist() == [-1, -1, -1, -1, -1]

    with pytest.raises(ValueError, match="divisible by ratio"):
        qsa_select_paged_tokens(
            query[:1],
            key_cache[:1],
            page_table[:1, :1],
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int64),
            torch.tensor([4], dtype=torch.int32),
            token_topk=4,
            compress_ratio=0,
        )


@requires_triton_cpu
@pytest.mark.parametrize("use_rope_cache", [False, True], ids=["1d", "mrope-ring8"])
def test_qsa_cpu_streaming_compression_and_cache_store(
    use_rope_cache: bool,
) -> None:
    ring_capacity = 8 if use_rope_cache else 4
    raw_keys = torch.arange(6 * 4, dtype=torch.bfloat16).reshape(6, 1, 4)
    state_cache = torch.zeros(1, ring_capacity, 1, 4, dtype=torch.bfloat16)
    state_cache[0, 0, 0] = -2
    state_cache[0, 1, 0] = -1
    if use_rope_cache:
        rope_cache = torch.zeros(1, ring_capacity, 1, 3, dtype=torch.int64)
        rope_cache[0, 0, 0] = torch.tensor([10, 20, 30], dtype=torch.int64)
        rope_cache[0, 1, 0] = torch.tensor([11, 21, 31], dtype=torch.int64)
        raw_positions = (
            torch.stack(
                [torch.arange(12, 18), torch.arange(22, 28), torch.arange(32, 38)],
                dim=1,
            )
            .to(torch.int64)
            .unsqueeze(1)
            .contiguous()
        )
    else:
        rope_cache = None
        raw_positions = (
            torch.arange(2, 8, dtype=torch.int64).view(6, 1, 1).expand(-1, 1, 3)
        )

    compressed_slots = torch.full((6,), -1, dtype=torch.int64)
    compressed_slots[[1, 5]] = torch.tensor([0, 1])
    pooled, first_positions = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        torch.tensor([[0]], dtype=torch.int32),
        torch.zeros(6, dtype=torch.int32),
        torch.tensor([0, 6], dtype=torch.int32),
        torch.arange(2, 8, dtype=torch.int64),
        compressed_slots,
        compress_ratio=4,
        rope_cache=rope_cache,
    )

    expected_first = (
        torch.stack(
            (state_cache[0, 0, 0], state_cache[0, 1, 0], raw_keys[0, 0], raw_keys[1, 0])
        )
        .float()
        .mean(0)
    )
    torch.testing.assert_close(pooled[1, 0], expected_first.bfloat16())
    torch.testing.assert_close(
        pooled[5, 0], raw_keys[2:6, 0].float().mean(0).bfloat16()
    )

    if use_rope_cache:
        assert rope_cache is not None
        assert first_positions[1].tolist() == [10, 20, 30]
        assert first_positions[5].tolist() == [14, 24, 34]
        qsa_store_cache_rows(
            rope_cache, torch.arange(2, 8, dtype=torch.int64), raw_positions
        )
        assert rope_cache[0, 2, 0].tolist() == [12, 22, 32]
        assert rope_cache[0, 7, 0].tolist() == [17, 27, 37]
    else:
        assert first_positions[[1, 5], 0].tolist() == [0, 4]
        qsa_store_cache_rows(state_cache, torch.tensor([-1, 3, 0, 1, 2, -1]), raw_keys)
        torch.testing.assert_close(state_cache[0, 3, 0], raw_keys[1, 0])
        torch.testing.assert_close(state_cache[0, 0, 0], raw_keys[2, 0])


@pytest.mark.parametrize("mrope_interleaved", [False, True])
def test_qsa_cpu_apply_qsa_rope(
    default_vllm_config: None,
    mrope_interleaved: bool,
) -> None:
    del default_vllm_config
    torch.manual_seed(7)
    head_dim, rotary_dim = 64, 32
    mrope = MRotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=128,
        base=10000.0,
        is_neox_style=True,
        dtype=torch.bfloat16,
        mrope_section=[6, 5, 5],
        mrope_interleaved=mrope_interleaved,
        positions_factor=1,
    )
    positions = torch.tensor(
        [[0, 1, 2, 5, 6], [0, 1, 3, 5, 7], [0, 2, 4, 5, 8]], dtype=torch.int64
    )
    tensor = torch.randn(5, 4, head_dim, dtype=torch.bfloat16)

    actual = apply_qsa_rope(mrope, positions, tensor)
    expected, _ = mrope.forward_native(
        positions,
        tensor.reshape(5, -1).clone(),
        tensor[:, :1].reshape(5, -1).clone(),
    )
    torch.testing.assert_close(actual, expected.reshape_as(tensor))

    # Also verify [1, T] broadcast and 2D positions passed to 1D RotaryEmbedding.
    pos_1d = positions[0]
    torch.testing.assert_close(
        apply_qsa_rope(mrope, pos_1d.unsqueeze(0), tensor),
        apply_qsa_rope(mrope, pos_1d.unsqueeze(0).expand(3, -1), tensor),
    )
    rope_1d = RotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=128,
        base=10000.0,
        is_neox_style=True,
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(
        apply_qsa_rope(rope_1d, pos_1d.unsqueeze(0).expand(3, -1), tensor),
        apply_qsa_rope(rope_1d, pos_1d, tensor),
    )


def test_qsa_cpu_kv_cache_update_handles_padded_kv_and_negative_slots() -> None:
    impl = Qwen4ExpQSACPUAttentionImpl(
        num_heads=4,
        head_size=8,
        num_kv_heads=2,
        kv_cache_dtype="bfloat16",
    )
    kv_cache = torch.zeros(2, 2, 4, 16, dtype=torch.bfloat16)
    key = torch.arange(1, 5 * 2 * 8 + 1, dtype=torch.bfloat16).reshape(5, 2, 8)
    value = -key
    slot_mapping = torch.tensor([1, -1, 6], dtype=torch.int64)

    impl.do_kv_cache_update(torch.nn.Module(), key, value, kv_cache, slot_mapping)

    assert torch.equal(kv_cache[0, :, 1, :8], key[0])
    assert torch.equal(kv_cache[0, :, 1, 8:], value[0])
    assert torch.equal(kv_cache[1, :, 2, :8], key[2])
    assert torch.equal(kv_cache[1, :, 2, 8:], value[2])
    assert torch.count_nonzero(kv_cache[0, :, 0]) == 0
    assert torch.count_nonzero(kv_cache[1, :, 0]) == 0
