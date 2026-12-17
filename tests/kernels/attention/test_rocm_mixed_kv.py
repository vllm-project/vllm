# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.quantization.turboquant.centroids import get_centroids
from vllm.v1.attention.backends.turboquant_attn import _build_hadamard
from vllm.v1.attention.ops.rocm_mixed_kv.attention import (
    fused_attention,
    native_decode,
    restored_attention,
    write_native,
)
from vllm.v1.attention.ops.rocm_mixed_kv.integration import (
    RESTORE_PLAN_BYTES,
    flash_restore_workspace_bytes,
    fused_workspace_bytes,
    graph_restore_workspace_bytes,
)
from vllm.v1.attention.ops.rocm_mixed_kv.restore import (
    flash_restored_attention,
    plan_restoration,
    restore_descriptor_bytes,
)
from vllm.v1.attention.ops.rocm_mixed_kv.storage import (
    MixedKVCapacity,
    NativePagePolicy,
)
from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store


def test_sidecar_budget_includes_block_map():
    plan = MixedKVCapacity.from_budget(1009, 32, 128, 2, 64, 7)
    assert plan.num_blocks == 18
    assert plan.total_bytes <= 1009 < plan.total_bytes + 36
    aligned = MixedKVCapacity.from_budget(460, 32, 128, 1, packed_alignment=128)
    assert aligned.num_blocks == 8
    assert aligned.total_bytes <= 460
    # The next logical block would round the packed backing up to 384 B.
    assert 384 + 128 + 9 * 4 > 460


def test_graph_restore_reservation_covers_single_prefill_and_decode():
    for max_tokens, max_requests, heads, kv_heads in (
        (2048, 80, 16, 2),
        (512, 8, 32, 8),
    ):
        budget = graph_restore_workspace_bytes(
            max_tokens, max_requests, 1024, heads, kv_heads, 128, 32, max_seq_len=8192
        )
        packed = fused_workspace_bytes(max_tokens, heads, 128, 32)
        assert packed + 4 * 1024 * kv_heads * 128 <= budget
        for decodes in range(max_requests):
            restore = flash_restore_workspace_bytes(
                1, 1024, max_tokens - decodes, heads, kv_heads, 128
            )
            split = fused_workspace_bytes(decodes, heads, 128, 32)
            assert restore + split + RESTORE_PLAN_BYTES <= budget


def test_graph_restore_reservation_covers_ragged_prefill_and_decode():
    max_tokens, max_requests, max_seq_len = 2048, 80, 8192
    tile, heads, kv_heads, dim, splits = 1024, 16, 2, 128, 32
    budget = graph_restore_workspace_bytes(
        max_tokens,
        max_requests,
        tile,
        heads,
        kv_heads,
        dim,
        splits,
        max_seq_len=max_seq_len,
    )
    resident_tile = 4 * tile * kv_heads * dim
    for decodes in range(max_requests - 1):
        prefill_tokens = max_tokens - decodes
        needed = (
            flash_restore_workspace_bytes(2, tile, prefill_tokens, heads, kv_heads, dim)
            + fused_workspace_bytes(decodes, heads, dim, splits)
            + restore_descriptor_bytes(2, tile, prefill_tokens, max_seq_len)
            + resident_tile
        )
        assert needed <= budget


def test_ragged_restore_descriptor_budget():
    tile = 1024
    offsets = [0, 349, 2033]
    lengths = [4096, 1684]
    plan = tuple(plan_restoration(offsets, lengths, tile, torch.device("cpu")))
    descriptors = (
        tensor
        for step in plan
        for part in step.partitions
        for tensor in (part.query_indices, part.kv_indices, part.cu_query, part.cu_kv)
        if isinstance(tensor, torch.Tensor)
    )
    allocated = sum((tensor.nbytes + 511) // 512 * 512 for tensor in descriptors)
    assert 0 < allocated <= restore_descriptor_bytes(2, tile, offsets[-1], max(lengths))


def test_sidecar_eviction_and_reuse():
    policy = NativePagePolicy(2)
    assert policy.update([1, 2, 3], [3, 2, 1], [1, 2, 3]) == {3: 0, 2: 1}
    assert policy.update([4], [4, 1, 3, 2], [4]) == {2: -1, 4: 1}
    assert policy.update([3], [4, 3], []) == {3: -1}
    assert policy.update([], [3, 4], [3]) == {3: 0}
    # A cache hit on a previously demoted generation cannot recover native KV.
    assert policy.update([], [2, 3], []) == {4: -1}
    assert policy.slots == {3: 0}


def _unpack_tq4(
    cache: torch.Tensor,
    rotation: torch.Tensor,
    centroids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache = cache.contiguous()
    dim = rotation.shape[0]
    codes = cache[..., : dim // 2]
    key_indices = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
    norm = cache[..., dim // 2 : dim // 2 + 2].contiguous().view(torch.float16)
    key = torch.nn.functional.normalize(centroids[key_indices.long()], dim=-1)
    key = (key * norm.float()) @ rotation.T
    codes = cache[..., dim // 2 + 2 : dim + 2]
    value_indices = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
    scale_offset = cache[..., dim + 2 :].contiguous().view(torch.float16).float()
    value = value_indices * scale_offset[..., :1] + scale_offset[..., 1:]
    return key, value


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="ROCm MixedKV"
)
@pytest.mark.parametrize(("head_dim", "gqa_ratio"), [(128, 4), (128, 8), (256, 4)])
@pytest.mark.parametrize("selected_pages", [(), (2, 3), (1, 2, 3, 4)])
def test_mixed_attention_matches_reconstructed_cache(
    head_dim, gqa_ratio, selected_pages
):
    device = torch.device("cuda")
    torch.manual_seed(12)
    num_blocks, page_size, kv_heads = 5, 16, 2
    query_heads = kv_heads * gqa_ratio
    slots = torch.arange(page_size, num_blocks * page_size, device=device)
    shape = (slots.numel(), kv_heads, head_dim)
    keys = torch.randn(shape, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    packed = torch.zeros(
        (num_blocks, page_size, kv_heads, head_dim + 6),
        device=device,
        dtype=torch.uint8,
    )
    rotation = _build_hadamard(head_dim, str(device))
    centroids = get_centroids(head_dim, 4).to(device)
    midpoints = (centroids[1:] + centroids[:-1]) / 2
    triton_turboquant_store(
        keys, values, packed, slots, rotation, midpoints, 4, head_dim // 2 + 2, 4
    )

    if not selected_pages:
        optimized = torch.zeros_like(packed)
        triton_turboquant_store(
            keys,
            values,
            optimized,
            slots,
            rotation,
            midpoints,
            4,
            head_dim // 2 + 2,
            4,
            inline_hadamard=True,
        )
        for original, actual in zip(
            _unpack_tq4(packed, rotation, centroids),
            _unpack_tq4(optimized, rotation, centroids),
        ):
            torch.testing.assert_close(actual, original, atol=0.001, rtol=0.001)

    native_map = torch.full((num_blocks,), -1, device=device, dtype=torch.int32)
    sidecar_shape = (max(1, len(selected_pages)), page_size, kv_heads, head_dim)
    native_kv = (
        keys.new_full(sidecar_shape, torch.nan),
        values.new_full(sidecar_shape, torch.nan),
    )
    for slot, block in enumerate(selected_pages):
        native_map[block] = slot
    write_native(keys, values, native_kv, slots, native_map)
    for slot, block in enumerate(selected_pages):
        start = (block - 1) * page_size
        torch.testing.assert_close(native_kv[0][slot], keys[start : start + page_size])
        torch.testing.assert_close(
            native_kv[1][slot], values[start : start + page_size]
        )

    table = torch.tensor([[3, 1, 0], [2, 3, 4]], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([21, 35], device=device, dtype=torch.int32)
    query_starts = torch.tensor([0, 1, 7], device=device, dtype=torch.int32)
    # One extra query models graph padding; both consumers must write zero.
    query = torch.randn((8, query_heads, head_dim), device=device, dtype=keys.dtype)
    scale = head_dim**-0.5
    reference_k, reference_v = _unpack_tq4(packed, rotation, centroids)
    for slot, block in enumerate(selected_pages):
        reference_k[block] = native_kv[0][slot]
        reference_v[block] = native_kv[1][slot]

    expected = torch.zeros_like(query)
    expected_lse = query.new_empty(query.shape[:2], dtype=torch.float32)
    for batch, (start, end, length) in enumerate([(0, 1, 21), (1, 7, 35)]):
        k = reference_k[table[batch]].flatten(0, 1)[:length]
        v = reference_v[table[batch]].flatten(0, 1)[:length]
        k = k.repeat_interleave(query_heads // kv_heads, dim=1)
        v = v.repeat_interleave(query_heads // kv_heads, dim=1)
        logits = torch.einsum("qhd,khd->hqk", query[start:end].float(), k) * scale
        q_positions = torch.arange(length - (end - start), length, device=device)
        mask = torch.arange(length, device=device) > q_positions[:, None]
        logits = logits.masked_fill(mask, -torch.inf)
        expected_lse[start:end] = logits.logsumexp(dim=-1).transpose(0, 1)
        weights = logits.softmax(dim=-1)
        expected[start:end] = torch.einsum("hqk,khd->qhd", weights, v)

    args = (
        query,
        packed,
        native_kv,
        native_map,
        table,
        query_starts,
        seq_lens,
        rotation,
        centroids,
        scale,
    )
    fused = fused_attention(*args, num_splits=4, block_kv=8, query_tile_tokens=3)
    if head_dim == 128 and torch.cuda.get_device_properties(
        device
    ).gcnArchName.startswith(("gfx1151", "gfx1201")):
        decode_queries = query[[0, 6]].contiguous()
        decode_offsets = torch.arange(3, dtype=torch.int32, device=device)
        lse = torch.empty_like(expected_lse[:2])
        grouped = fused_attention(
            decode_queries,
            *args[1:5],
            decode_offsets,
            *args[6:],
            num_splits=4,
            lse=lse,
            grouped_k4v4=True,
        )
        torch.testing.assert_close(grouped, expected[[0, 6]], atol=0.008, rtol=0.016)
        torch.testing.assert_close(lse, expected_lse[[0, 6]], atol=0.008, rtol=0)
        tiled = fused_attention(
            decode_queries,
            *args[1:5],
            decode_offsets,
            *args[6:],
            num_splits=4,
            query_tile_tokens=1,
            grouped_k4v4=True,
        )
        torch.testing.assert_close(tiled, grouped, atol=0, rtol=0)
        if not selected_pages:
            packed_only = fused_attention(
                decode_queries,
                packed,
                None,
                None,
                table,
                decode_offsets,
                *args[6:],
                num_splits=32,
                lse=lse,
                grouped_k4v4=True,
            )
            torch.testing.assert_close(
                packed_only, expected[[0, 6]], atol=0.008, rtol=0.016
            )
            torch.testing.assert_close(lse, expected_lse[[0, 6]], atol=0.008, rtol=0)
    if head_dim == 128 and gqa_ratio == 4 and selected_pages == (2, 3):
        offsets = torch.arange(3, device=device, dtype=torch.int32)
        decode_args = (query[[0, 6]].contiguous(), *args[1:5], offsets, *args[6:])
        torch.testing.assert_close(
            fused_attention(*decode_args, uniform_decode=True),
            fused_attention(*decode_args),
            atol=0,
            rtol=0,
        )
        # Replay with a different active batch size and page format at the
        # same addresses, as the uniform decode graph does.
        decode_query = decode_args[0]
        decode_lens = seq_lens.clone()
        padded_args = (*decode_args[:6], decode_lens, *decode_args[7:])
        graph_output = torch.empty_like(decode_query)
        fused_attention(*padded_args, padded_decode=True, output=graph_output)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_attention(*padded_args, padded_decode=True, output=graph_output)
        graph.replay()
        torch.testing.assert_close(
            graph_output, fused_attention(*padded_args), atol=0, rtol=0
        )
        saved_native_map = native_map.clone()
        native_map.fill_(-1)
        decode_lens[1] = 0
        offsets[2] = 1
        graph.replay()
        torch.testing.assert_close(
            graph_output, fused_attention(*padded_args), atol=0, rtol=0
        )
        assert graph_output[1].count_nonzero().item() == 0
        native_map.copy_(saved_native_map)
    if not selected_pages:
        packed_args = (query, packed, None, None, *args[4:])
        predicted = fused_attention(*packed_args, num_splits=4)
        torch.testing.assert_close(predicted, expected, atol=0.008, rtol=0.016)
    if len(selected_pages) == 4:
        decode_queries = query[[0, 6]].contiguous()
        decoded = torch.empty_like(decode_queries)
        native_decode(
            decode_queries, native_kv, native_map, table, seq_lens, scale, 4, decoded
        )
        torch.testing.assert_close(decoded, expected[[0, 6]], atol=0.008, rtol=0.016)
    restored = restored_attention(
        *args, max_seq_len=35, max_query_len=6, tile_tokens=16
    )
    torch.testing.assert_close(fused, expected, atol=0.008, rtol=0.016)
    torch.testing.assert_close(restored, expected, atol=0.008, rtol=0.016)

    from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available

    if is_flash_attn_varlen_func_available():
        flash = flash_restored_attention(
            *args[:5],
            args[6],
            *args[8:],
            plan_restoration([0, 1, 7], [21, 35], 16, device),
            16,
        )
        torch.testing.assert_close(flash, expected, atol=0.008, rtol=0.016)
        if head_dim == 128 and selected_pages == (2, 3):
            buffers = tuple(
                keys.new_empty((2, 16, kv_heads, head_dim)) for _ in range(2)
            )
            reused = flash_restored_attention(
                *args[:5],
                args[6],
                *args[8:],
                plan_restoration([0, 1, 7], [21, 35], 16, device),
                16,
                kv_workspace=buffers,
            )
            torch.testing.assert_close(reused, flash, atol=0, rtol=0)

    if head_dim == 128 and selected_pages == (2, 3):
        # The same captured addresses must observe new page choices on replay.
        graph_output = torch.empty_like(query)
        fused_attention(*args, num_splits=4, output=graph_output)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_attention(*args, num_splits=4, output=graph_output)
        graph.replay()
        torch.testing.assert_close(graph_output, expected, atol=0.008, rtol=0.016)
        native_map.fill_(-1)
        query.mul_(-1)
        packed_args = (query, packed, None, None, *args[4:])
        packed_only = fused_attention(*packed_args, num_splits=4)
        graph.replay()
        torch.testing.assert_close(graph_output, packed_only, atol=0.008, rtol=0.016)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Triton GPU")
@pytest.mark.parametrize("first", [True, False])
def test_restore_merge_updates_ragged_token_indices(first):
    from vllm.v1.attention.ops.rocm_mixed_kv.restore import _merge_restore_partial
    from vllm.v1.attention.ops.triton_merge_attn_states import merge_attn_states

    device = torch.device("cuda")
    heads, dim, rows = 8, 128, 4
    indices = torch.tensor([0, 3, 7], device=device, dtype=torch.long)
    running = torch.randn(9, heads, dim, dtype=torch.bfloat16, device=device)
    running_lse = torch.randn(heads, 9, dtype=torch.float32, device=device)
    partial = torch.randn(3, heads, dim, dtype=running.dtype, device=device)
    partial_lse = torch.randn(3, heads, device=device).T
    partial_lse[0, 1] = running_lse[0, 3] = -torch.inf
    expected, expected_lse = running.clone(), running_lse.clone()

    prefix = torch.zeros_like(partial) if first else running[indices]
    prefix_lse = (
        torch.full_like(partial_lse, -torch.inf)
        if first
        else running_lse[:, indices].contiguous()
    )
    values, lse = torch.empty_like(partial), torch.empty_like(prefix_lse)
    merge_attn_states(values, prefix, prefix_lse, partial, partial_lse, output_lse=lse)
    expected[indices], expected_lse[:, indices] = values, lse

    _merge_restore_partial[(6,)](
        running,
        running_lse,
        partial,
        partial_lse,
        indices,
        3,
        0,
        *partial.stride()[:2],
        *partial_lse.stride(),
        running_lse.stride(0),
        HEADS=heads,
        HEAD_DIM=dim,
        ROWS=rows,
        INDEXED=True,
        FIRST=first,
        num_warps=4,
    )
    torch.testing.assert_close(running, expected, atol=0.008, rtol=0.016)
    torch.testing.assert_close(running_lse, expected_lse, atol=1e-6, rtol=0)
