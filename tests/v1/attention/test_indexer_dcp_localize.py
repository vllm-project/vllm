# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mla.indexer import build_prefill_chunk_metadata
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.attention.ops.dcp import CPTritonContext, correct_attn_out

DEVICE_TYPE = current_platform.device_type

requires_accelerator = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="This test requires CUDA, ROCm or XPU",
)


def _local_count(length: int, rank: int, world: int, interleave: int) -> int:
    return sum(1 for pos in range(length) if (pos // interleave) % world == rank)


def _global_to_local_indices(
    global_indices: torch.Tensor,
    rank: int,
    world: int,
    interleave: int,
) -> torch.Tensor:
    valid = global_indices >= 0
    global_i64 = global_indices.to(torch.int64).clamp_min(0)
    owner = (global_i64 // interleave) % world
    local = (global_i64 // (world * interleave)) * interleave + global_i64 % interleave
    return torch.where(valid & (owner == rank), local, -1).to(torch.int64)


def _local_to_global_indices(
    local_indices: torch.Tensor,
    rank: int,
    world: int,
    interleave: int,
) -> torch.Tensor:
    valid = local_indices >= 0
    local = local_indices.to(torch.int64).clamp_min(0)
    global_indices = (
        (local // interleave) * (world * interleave)
        + rank * interleave
        + local % interleave
    )
    return torch.where(valid, global_indices, -1).to(torch.int64)


def _ref_stable_topk_from_candidates_fp64(
    candidate_scores: torch.Tensor,
    candidate_token_ids: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Pure-PyTorch reference for the CuteDSL stable-topk selector order
    (score desc, then lowest global token id). Selects the same SET as the
    kernel; only the set is compared in tests."""
    num_rows, num_candidates = candidate_scores.shape
    device = candidate_scores.device
    select_k = min(k, num_candidates)
    valid = candidate_token_ids >= 0
    bits = (
        candidate_scores.to(torch.float32).view(torch.int32).to(torch.int64)
        & 0xFFFFFFFF
    )
    sign = (bits >> 31) & 1
    score_key = (
        torch.where(sign.bool(), bits ^ 0xFFFFFFFF, bits ^ 0x80000000) & 0xFFFFFFFF
    )
    id_key = (~candidate_token_ids.to(torch.int64)) & 0xFFFFFFFF
    key = (score_key << 32) | id_key
    key = torch.where(valid, key, torch.zeros_like(key))
    topk_key = key ^ torch.iinfo(torch.int64).min
    _, topk_pos = topk_key.topk(select_k, dim=-1)

    selected = candidate_token_ids.gather(1, topk_pos).to(torch.int32)
    selected_valid = valid.gather(1, topk_pos)
    selected = torch.where(selected_valid, selected, selected.new_full((), -1))
    if select_k == k:
        return selected
    pad = torch.full((num_rows, k - select_k), -1, dtype=torch.int32, device=device)
    return torch.cat((selected, pad), dim=1)


def _attention_from_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = indices >= 0
    safe_indices = indices.clamp_min(0)
    selected_k = k[safe_indices]
    selected_v = v[safe_indices]
    scores = torch.einsum("td,tkd->tk", q, selected_k)
    scores = scores.masked_fill(~valid, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1).masked_fill(~valid, 0.0)
    out = torch.einsum("tk,tkd->td", probs, selected_v)
    empty_rows = ~valid.any(dim=-1)
    out[empty_rows] = 0
    lse[empty_rows] = float("-inf")
    return out, lse


def _dcp_lse_merge(
    local_outs: list[torch.Tensor],
    local_lses: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    outs = torch.stack(local_outs, dim=0)
    lses = torch.stack(local_lses, dim=0)
    merged_lse = torch.logsumexp(lses, dim=0)
    weights = torch.exp(lses - merged_lse.unsqueeze(0))
    weights = torch.where(torch.isfinite(weights), weights, torch.zeros_like(weights))
    merged_out = (outs * weights.unsqueeze(-1)).sum(dim=0)
    return merged_out, merged_lse


class _FakeDCPGroup(GroupCoordinator):
    """Single-process stand-in: `all_gather` returns the pre-built dim-0
    concatenation of every rank's packed `(score, global_id)` candidates,
    mirroring the one packed all-gather the merge issues.

    `GroupCoordinator.__init__` is never run, so no process group exists."""

    def __init__(self, gathered_packed: torch.Tensor) -> None:
        self.gathered_packed = gathered_packed

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert dim == 0
        return self.gathered_packed.clone()


def _run_decode_topk(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    next_n: int,
    topk: int,
) -> torch.Tensor:
    indices = torch.empty(
        (logits.shape[0], topk), dtype=torch.int32, device=logits.device
    )
    torch.ops._C.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        logits.shape[0],
        logits.stride(0),
        logits.stride(1),
        topk,
    )
    return indices


def _run_persistent_topk(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int,
    max_seq_len: int,
) -> torch.Tensor:
    indices = torch.empty(
        (logits.shape[0], topk), dtype=torch.int32, device=logits.device
    )
    workspace = torch.empty(1024 * 1024, dtype=torch.uint8, device=logits.device)
    torch.ops._C.persistent_topk(
        logits,
        seq_lens,
        indices,
        workspace,
        topk,
        max_seq_len,
    )
    return indices


def _dcp_attention_from_local_topks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    local_topks: list[torch.Tensor],
    world: int,
    interleave: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    local_outs = []
    local_lses = []
    for rank, local_topk in enumerate(local_topks):
        owned = [
            pos for pos in range(k.shape[0]) if (pos // interleave) % world == rank
        ]
        local_out, local_lse = _attention_from_indices(
            q, k[owned], v[owned], local_topk.to(torch.int64)
        )
        local_outs.append(local_out)
        local_lses.append(local_lse)
    return _dcp_lse_merge(local_outs, local_lses)


def _merge_local_topks_global_with_fake_dcp(
    local_logits: list[torch.Tensor],
    local_topks: list[torch.Tensor],
    topk: int,
    world: int,
    interleave: int,
    row_starts: list[torch.Tensor | None] | None = None,
) -> list[torch.Tensor]:
    """Run `_merge_dcp_topk_global` for every rank against a faked
    all-gather and return each rank's global-index result (all ranks should
    agree). The fake pre-builds the packed candidate concatenation the merge's
    single `all_gather` would return."""
    # The merge is now CuteDSL-only (no PyTorch fallback), so it runs the real
    # Triton pack + CuteDSL selector kernels even behind the faked all-gather.
    if not current_platform.is_cuda() or not has_cutedsl():
        pytest.skip("DCP merge requires CUDA and CuteDSL")
    packed_per_rank = []
    for rank, (logits, indices) in enumerate(zip(local_logits, local_topks)):
        score_indices = indices.clamp_min(0).to(torch.long)
        if row_starts is not None:
            rs = row_starts[rank]
            assert rs is not None
            score_indices = score_indices + rs.to(torch.long).view(-1, 1)
        if logits.shape[1] == 0:
            scores = torch.full_like(indices, float("-inf"), dtype=torch.float32)
        else:
            score_indices = score_indices.clamp_max(logits.shape[1] - 1)
            scores = logits.gather(1, score_indices).masked_fill(
                indices < 0, float("-inf")
            )
        global_ids = _local_to_global_indices(indices, rank, world, interleave)
        packed_per_rank.append(
            torch.stack((scores.float(), global_ids.to(torch.float32)), dim=-1)
        )

    fake_group = _FakeDCPGroup(torch.cat(packed_per_rank, dim=0).contiguous())
    original_get_dcp_group = sparse_indexer.get_dcp_group
    sparse_indexer.get_dcp_group = lambda: fake_group
    try:
        merged = []
        for rank, (logits, indices) in enumerate(zip(local_logits, local_topks)):
            rank_indices = indices.clone()
            # in-place merge; the None return is asserted below
            result = sparse_indexer._merge_dcp_topk_global(  # type: ignore[func-returns-value]
                logits,
                rank_indices,
                topk,
                rank,
                world,
                interleave,
                row_starts=None if row_starts is None else row_starts[rank],
            )
            assert result is None
            merged.append(rank_indices)
        return merged
    finally:
        sparse_indexer.get_dcp_group = original_get_dcp_group


@pytest.mark.parametrize("world", [1, 2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 16, 64])
@pytest.mark.parametrize("max_model_len", [1, 127, 100_003])
def test_decode_logits_width_covers_local_contexts(
    world: int, interleave: int, max_model_len: int
):
    """The allocation covers every KV shard, including partial interleaves."""
    width = sparse_indexer.dcp_decode_logits_width(max_model_len, world, interleave)
    seq_lens = torch.arange(max_model_len + 1, dtype=torch.int32)
    local_max = max(
        int(get_dcp_local_seq_lens(seq_lens, world, rank, interleave).max())
        for rank in range(world)
    )
    assert local_max <= width
    assert width - local_max < interleave
    if world == 1:
        assert width == max_model_len
    elif max_model_len >= world * interleave:
        assert width < max_model_len


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("interleave", [1, 2, 4])
def test_get_dcp_local_seq_lens_matches_naive(world: int, interleave: int):
    seq_lens = torch.arange(0, 33, dtype=torch.int32)

    for rank in range(world):
        actual = get_dcp_local_seq_lens(seq_lens, world, rank, interleave)
        expected = torch.tensor(
            [
                _local_count(int(seq_len), rank, world, interleave)
                for seq_len in seq_lens
            ],
            dtype=torch.int32,
        )
        torch.testing.assert_close(actual, expected)


def test_get_dcp_local_seq_lens_can_localize_per_token_bounds():
    seq_lens = torch.tensor([0, 1, 2, 3, 4, 7, 8, 17], dtype=torch.int32)
    world = 4
    interleave = 2

    for rank in range(world):
        actual = get_dcp_local_seq_lens(seq_lens, world, rank, interleave)
        expected = torch.tensor(
            [
                _local_count(int(seq_len), rank, world, interleave)
                for seq_len in seq_lens
            ],
            dtype=torch.int32,
        )
        torch.testing.assert_close(actual, expected)


def test_get_dcp_local_seq_lens_preserves_mtp_bounds_shape():
    seq_lens = torch.tensor([[8, 9, 10], [11, 12, 13]], dtype=torch.int32)
    world = 2
    rank = 1
    interleave = 1

    actual = get_dcp_local_seq_lens(seq_lens, world, rank, interleave)
    expected = torch.tensor(
        [
            [_local_count(int(seq_len), rank, world, interleave) for seq_len in row]
            for row in seq_lens
        ],
        dtype=torch.int32,
    )

    assert actual.shape == seq_lens.shape
    torch.testing.assert_close(actual, expected)


def test_get_dcp_local_seq_lens_reuses_device_rank_tensor(monkeypatch):
    seq_lens = torch.tensor([0, 1, 7, 8, 17], dtype=torch.int32)
    world = 4
    rank = 2
    rank_tensor = torch.tensor(rank, dtype=torch.int32)
    expected = get_dcp_local_seq_lens(seq_lens, world, rank, 2)

    def fail_tensor_construction(*args, **kwargs):
        raise AssertionError("rank tensor must be reused")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "tensor", fail_tensor_construction)
        actual = get_dcp_local_seq_lens(seq_lens, world, rank_tensor, 2)

    torch.testing.assert_close(actual, expected)


def test_get_dcp_local_seq_lens_must_run_after_decode_expansion():
    world = 2
    rank = 1
    interleave = 1
    expanded_bounds = torch.tensor([8, 9, 10], dtype=torch.int32)

    localized_after_expansion = get_dcp_local_seq_lens(
        expanded_bounds, world, rank, interleave
    )
    localized_request_len_minus_offsets = get_dcp_local_seq_lens(
        torch.tensor([10], dtype=torch.int32), world, rank
    ) - torch.tensor([2, 1, 0], dtype=torch.int32)

    assert not torch.equal(
        localized_after_expansion, localized_request_len_minus_offsets
    )
    torch.testing.assert_close(
        localized_after_expansion, torch.tensor([4, 4, 5], dtype=torch.int32)
    )


@pytest.mark.parametrize("interleave", [1, 2])
def test_sparse_dcp_attention_matches_global_topk_attention(interleave: int):
    torch.manual_seed(0)
    world = 2
    topk = 3
    num_queries = 4
    max_seq_len = 13
    head_dim = 8

    q = torch.randn(num_queries, head_dim)
    k = torch.randn(max_seq_len, head_dim)
    v = torch.randn(max_seq_len, head_dim)
    seq_lens = torch.tensor([6, 8, 11, 13], dtype=torch.int64)

    scores = q @ k.T
    global_topk = torch.full((num_queries, topk), -1, dtype=torch.int64)
    for row, seq_len in enumerate(seq_lens.tolist()):
        global_topk[row, :topk] = scores[row, :seq_len].topk(topk).indices

    ref_out, ref_lse = _attention_from_indices(q, k, v, global_topk)

    local_outs = []
    local_lses = []
    local_topks = []
    for rank in range(world):
        owned = [
            pos for pos in range(max_seq_len) if (pos // interleave) % world == rank
        ]
        k_local = k[owned]
        v_local = v[owned]
        local_topk = _global_to_local_indices(global_topk, rank, world, interleave)
        local_topks.append(local_topk)
        local_out, local_lse = _attention_from_indices(q, k_local, v_local, local_topk)
        local_outs.append(local_out)
        local_lses.append(local_lse)

    dcp_out, dcp_lse = _dcp_lse_merge(local_outs, local_lses)

    torch.testing.assert_close(dcp_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dcp_lse, ref_lse, atol=1e-5, rtol=1e-5)

    gathered_global = torch.cat(
        [
            _local_to_global_indices(local_topks[rank], rank, world, interleave)
            for rank in range(world)
        ],
        dim=1,
    )
    assert set(gathered_global[gathered_global >= 0].tolist()) == set(
        global_topk.flatten().tolist()
    )


def test_local_topk_union_is_not_equivalent_to_global_topk_attention():
    world = 2
    interleave = 1
    topk = 2
    q = torch.tensor([[1.0]])
    k = torch.tensor(
        [
            [1.00],
            [0.90],
            [0.95],
            [0.85],
        ]
    )
    v = torch.tensor([[0.0], [1000.0], [0.0], [1000.0]])

    scores = q @ k.T
    global_topk = scores.topk(topk, dim=-1).indices
    ref_out, ref_lse = _attention_from_indices(q, k, v, global_topk)

    local_topks = []
    for rank in range(world):
        owned = [
            pos for pos in range(k.shape[0]) if (pos // interleave) % world == rank
        ]
        local_topks.append(scores[:, owned].topk(topk, dim=-1).indices)

    local_union_out, local_union_lse = _dcp_attention_from_local_topks(
        q, k, v, local_topks, world, interleave
    )

    assert not torch.allclose(local_union_out, ref_out)
    assert not torch.allclose(local_union_lse, ref_lse)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
def test_sparse_decode_dcp_persistent_topk_matches_non_dcp():
    torch.manual_seed(3)
    device = torch.device(DEVICE_TYPE)
    world = 2
    interleave = 1
    topk = 512
    num_rows = 2
    max_seq_len = 1025
    head_dim = 16

    q = torch.randn(num_rows, head_dim, device=device)
    k = torch.randn(max_seq_len, head_dim, device=device)
    v = torch.randn(max_seq_len, head_dim, device=device)
    logits = q @ k.T
    seq_lens = torch.tensor([[1024], [1025]], dtype=torch.int32, device=device)

    non_dcp_topk = torch.empty((num_rows, topk), dtype=torch.int64, device=device)
    for row, seq_len in enumerate(seq_lens.flatten().tolist()):
        non_dcp_topk[row] = logits[row, :seq_len].topk(topk).indices
    ref_out, ref_lse = _attention_from_indices(q, k, v, non_dcp_topk)

    local_logits = []
    local_topks = []
    for rank in range(world):
        owned = [
            pos for pos in range(max_seq_len) if (pos // interleave) % world == rank
        ]
        rank_logits = logits[:, owned].contiguous()
        rank_seq_lens = get_dcp_local_seq_lens(
            seq_lens, world, rank, interleave
        ).contiguous()
        local_logits.append(rank_logits)
        local_topks.append(
            _run_persistent_topk(
                rank_logits,
                rank_seq_lens,
                topk,
                max_seq_len=rank_logits.shape[1],
            )
        )

    merged_global_topks = _merge_local_topks_global_with_fake_dcp(
        local_logits, local_topks, topk, world, interleave
    )
    # The radix top-K kernel selects a deterministic SET but writes it in
    # nondeterministic (atomicAdd) order; the production path is permutation-
    # invariant (compaction + softmax), so all ranks must agree on the set, not
    # the array order. (The fp64 fallback happens to return sorted order.)
    ref_topk = merged_global_topks[0]
    for rank_topk in merged_global_topks[1:]:
        for row in range(rank_topk.shape[0]):
            assert set(rank_topk[row].tolist()) == set(ref_topk[row].tolist())

    local_outs = []
    local_lses = []
    for rank, global_topk in enumerate(merged_global_topks):
        owned = [
            pos for pos in range(max_seq_len) if (pos // interleave) % world == rank
        ]
        local_topk = _global_to_local_indices(
            global_topk.to(torch.int64),
            rank,
            world,
            interleave,
        )
        local_out, local_lse = _attention_from_indices(
            q, k[owned], v[owned], local_topk
        )
        local_outs.append(local_out)
        local_lses.append(local_lse)

    dcp_out, dcp_lse = _dcp_lse_merge(local_outs, local_lses)
    torch.testing.assert_close(dcp_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dcp_lse, ref_lse, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_cutedsl(),
    reason="This test requires CUDA and CuteDSL",
)
@pytest.mark.parametrize("use_row_starts", [False, True])
def test_cutedsl_dcp_candidate_pack_and_select_matches_reference(
    use_row_starts: bool,
):
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    torch.manual_seed(13)
    device = torch.device(DEVICE_TYPE)
    rows = 4
    valid_width = 1024
    width = valid_width + (8 if use_row_starts else 0)
    topk = 512
    world = 2
    row_starts = (
        torch.tensor([0, 2, 4, 1], device=device, dtype=torch.int32)
        if use_row_starts
        else None
    )
    row_offsets = (
        row_starts
        if row_starts is not None
        else torch.zeros(rows, device=device, dtype=torch.int32)
    )

    packed_by_rank = []
    for rank in range(world):
        logits = torch.randn((rows, width), device=device, dtype=torch.float32)
        local_topks = []
        for row in range(rows):
            start = int(row_offsets[row].item())
            local_topks.append(
                logits[row, start : start + valid_width].topk(topk).indices
            )
        topk_indices = torch.stack(local_topks).to(torch.int32)

        packed = torch.empty((rows, topk, 2), device=device, dtype=torch.float32)
        pack_dcp_topk_candidates_cutedsl(
            logits,
            topk_indices,
            packed,
            rank,
            world,
            1,
            row_starts,
        )

        expected_scores = logits.gather(
            1, topk_indices.to(torch.long) + row_offsets.to(torch.long).view(-1, 1)
        )
        expected_ids = (topk_indices * world + rank).to(torch.float32)
        torch.testing.assert_close(packed[..., 0], expected_scores)
        torch.testing.assert_close(packed[..., 1], expected_ids)
        packed_by_rank.append(packed)

    # Rank-major [world, rows, topk, 2], as a dim-0 all-gather produces.
    gathered = torch.stack(packed_by_rank)
    actual = torch.empty((rows, topk), device=device, dtype=torch.int32)
    returned = stable_topk_from_gathered_candidates_cutedsl(gathered, topk, out=actual)
    assert returned is actual
    all_candidates = torch.cat(packed_by_rank, dim=1)
    expected = _ref_stable_topk_from_candidates_fp64(
        all_candidates[..., 0],
        all_candidates[..., 1].to(torch.int32),
        topk,
    )

    for row in range(rows):
        assert set(actual[row].cpu().tolist()) == set(expected[row].cpu().tolist())


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_cutedsl(),
    reason="This test requires CUDA and CuteDSL",
)
@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_positions", [16384, 131072, 1 << 20])
def test_cutedsl_gathered_select_compact_keys_match_reference(
    num_positions: int, logits_dtype: torch.dtype
):
    """Scores at the logits dtype (upcast BF16 SM100 MQA logits tie at the
    top-k boundary) keyed only by their high score bits and the id bits below
    `num_positions` must select the same set as the full 64-bit key."""
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        dcp_topk_score_bits,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    torch.manual_seed(7)
    device = torch.device("cuda")
    rows, world, topk = 5, 8, 2048
    num_candidates = world * topk
    scores = torch.randn((rows, num_candidates), device=device)
    # Row 1: 64 distinct values, so the boundary tie spans hundreds of ids.
    scores[1] = (scores[1] * 8).round().clamp(-32, 31)
    # Row 2: all negative. Row 3: padding mixed in. Row 4: all tied.
    scores[2] = -scores[2].abs()
    scores[4] = 0.5
    scores = scores.to(logits_dtype).float()
    ids = torch.stack(
        [
            torch.randperm(num_positions, device=device)[:num_candidates]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    # Largest id first, swapped into place so ids stay unique even when
    # num_candidates == num_positions.
    largest = num_positions - 1
    at = (ids == largest).int().argmax(dim=1)
    ids[torch.arange(rows, device=device), at] = ids[:, 0]
    ids[:, 0] = largest
    ids[3, ::3] = -1
    # Rank-major [world, rows, topk, 2], as a dim-0 all-gather produces.
    gathered = (
        torch.stack((scores, ids.float()), dim=-1)
        .view(rows, world, topk, 2)
        .transpose(0, 1)
        .contiguous()
    )

    expected = _ref_stable_topk_from_candidates_fp64(scores, ids, topk)
    full = torch.empty((rows, topk), device=device, dtype=torch.int32)
    stable_topk_from_gathered_candidates_cutedsl(gathered, topk, out=full)
    compact = torch.empty_like(full)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered,
        topk,
        out=compact,
        score_bits=dcp_topk_score_bits(logits_dtype),
        id_bits=dcp_topk_id_bits(num_positions),
    )
    for row in range(rows):
        want = sorted(expected[row].tolist())
        assert sorted(full[row].tolist()) == want
        assert sorted(compact[row].tolist()) == want


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_cutedsl(),
    reason="This test requires CUDA and CuteDSL",
)
@pytest.mark.parametrize("rows", [512, 1000])
def test_cutedsl_gathered_select_is_deterministic(rows: int):
    """The DCP top-k merge feeds the order-sensitive sparse MLA, so the
    selector must emit the same ids in the same order on every call (an atomic
    slot counter made DCP8 prefill steps without ShardQ non-reproducible),
    and still select the exact top-k."""
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    torch.manual_seed(11)
    device = torch.device("cuda")
    world, topk, num_positions = 8, 2048, 1 << 20
    num_candidates = world * topk
    scores = torch.randn((rows, num_candidates), device=device)
    scores[::2, : num_candidates // 2] = 0.0  # zero-KV ties across the cutoff
    scores = scores.bfloat16().float()
    ids = torch.stack(
        [
            torch.randperm(num_positions, device=device)[:num_candidates]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    ids[1::3, ::5] = -1  # padding
    # Rank-major [world, rows, topk, 2], as a dim-0 all-gather produces.
    gathered = (
        torch.stack((scores, ids.float()), dim=-1)
        .view(rows, world, topk, 2)
        .transpose(0, 1)
        .contiguous()
    )
    outs = []
    for score_bits, id_bits in ((16, dcp_topk_id_bits(num_positions)), (32, 32)):
        for _ in range(4):
            out = torch.full((rows, topk), -7, device=device, dtype=torch.int32)
            stable_topk_from_gathered_candidates_cutedsl(
                gathered, topk, out=out, score_bits=score_bits, id_bits=id_bits
            )
            outs.append(out)
        torch.accelerator.synchronize()
        for out in outs[1:]:
            assert torch.equal(out, outs[0]), (
                f"{int((out != outs[0]).any(1).sum())} of {rows} rows differ "
                f"between calls (score_bits={score_bits})"
            )
        outs = []
    out = torch.empty((rows, topk), device=device, dtype=torch.int32)
    stable_topk_from_gathered_candidates_cutedsl(gathered, topk, out=out)
    expected = _ref_stable_topk_from_candidates_fp64(scores, ids, topk)
    for row in range(0, rows, 37):
        assert sorted(out[row].tolist()) == sorted(expected[row].tolist())


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_cutedsl(),
    reason="This test requires CUDA and CuteDSL",
)
@pytest.mark.parametrize("score_bits,id_bits", [(32, 32), (16, 14), (16, 20)])
def test_cutedsl_pingpong_select_is_deterministic(score_bits: int, id_bits: int):
    """The direct-exchange (ping-pong inbox) selector of the DCP decode top-k
    emits the same ids in the same order on every call, boundary ties and
    padding included: the sparse MLA sums in key order."""
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl import (  # noqa: E501
        stable_topk_from_pingpong_candidates_cutedsl,
    )

    torch.manual_seed(13)
    device = torch.device("cuda")
    world, topk, max_rows = 8, 2048, 8
    num_candidates = world * topk
    gathered = torch.empty((max_rows, num_candidates, 2), device=device)
    gathered[..., 0] = torch.randn((max_rows, num_candidates), device=device)
    # Unique ids per row below 2**14 (every id_bits case holds them).
    gathered[..., 1] = torch.stack(
        [torch.randperm(num_candidates, device=device) for _ in range(max_rows)]
    ).float()
    # Row 1: coarse scores, so ties straddle the top-k boundary.
    gathered[1, :, 0] = torch.randint(0, 64, (num_candidates,), device=device).float()
    # Row 2: fewer valid candidates than topk (no radix pass).
    gathered[2, 1000:, 1] = -1
    # Row 4: negative scores and padding mixed in.
    gathered[4, :, 0] = -gathered[4, :, 0].abs()
    gathered[4, ::3, 1] = -1
    # Row 5: half of the scores tied at zero across the cutoff.
    gathered[5, : num_candidates // 2, 0] = 0.0
    if score_bits == 16:
        gathered[..., 0] = gathered[..., 0].bfloat16().float()
    inboxes = torch.full((2, max_rows, num_candidates, 2), float("nan"), device=device)
    inboxes[0] = gathered
    write_seq = torch.tensor([1], device=device, dtype=torch.int64)
    outs = []
    for _ in range(4):
        out = torch.full((max_rows, topk), -7, device=device, dtype=torch.int32)
        stable_topk_from_pingpong_candidates_cutedsl(
            inboxes,
            write_seq,
            topk,
            out=out,
            use_pdl=False,
            score_bits=score_bits,
            id_bits=id_bits,
        )
        outs.append(out)
    torch.accelerator.synchronize()
    for out in outs[1:]:
        assert torch.equal(out, outs[0]), (
            f"{int((out != outs[0]).any(1).sum())} of {max_rows} rows differ "
            "between calls"
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("interleave", [1, 64])
def test_sparse_prefill_dcp_metadata_host_extents_without_sync(
    world: int, interleave: int
):
    """The DCP chunk extents come from the CPU lengths, without a device sync,
    and equal the device-side per-rank KV lengths."""
    device = torch.device("cuda")
    # (context, query) per request: no prefix, long prefix hits, page tails.
    lens = [(0, 37), (200_000, 1), (4097, 599), (63, 64), (0, 1), (129_001, 300)]
    for trial, (start, end) in enumerate([(0, 6), (1, 4), (5, 6)]):
        context = torch.tensor([c for c, _ in lens])
        query_lens = torch.tensor([q for _, q in lens])
        seq_lens_cpu = (context + query_lens).to(torch.int32)
        query_start_loc_cpu = torch.zeros(len(lens) + 1, dtype=torch.int32)
        query_start_loc_cpu[1:] = torch.cumsum(query_lens, 0)
        query_start_loc = query_start_loc_cpu.to(device)
        seq_lens = seq_lens_cpu.to(device)
        block_table = torch.zeros((len(lens), 1), dtype=torch.int32, device=device)
        kwargs = dict(
            start_idx=start,
            end_idx=end,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            uncompressed_seq_lens=seq_lens,
            compressed_seq_lens=seq_lens,
            compressed_seq_lens_cpu=seq_lens_cpu,
            block_table=block_table,
            compress_ratio=1,
            dcp_world_size=world,
            cp_kv_cache_interleave_size=interleave,
        )

        if trial == 0:
            # JIT-compiles the metadata kernel outside the sync check.
            build_prefill_chunk_metadata(dcp_rank=0, **kwargs)
        for rank in range(world):
            torch.accelerator.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                chunk = build_prefill_chunk_metadata(dcp_rank=rank, **kwargs)
            finally:
                torch.cuda.set_sync_debug_mode(0)
            assert chunk is not None
            local = get_dcp_local_seq_lens(seq_lens[start:end], world, None, interleave)
            assert chunk.local_total_seq_lens == int(local[:, rank].sum()), trial
            assert chunk.max_local_total_seq_lens == int(local.sum(0).max()), trial
            assert chunk.local_cu_seq_lens is not None
            assert int(chunk.local_cu_seq_lens[-1]) == chunk.local_total_seq_lens


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_cutedsl(),
    reason="This test requires CUDA and CuteDSL",
)
@pytest.mark.parametrize("epoch", [1, 2])
# 14 id bits fit the spare score bits; 20 leave 4 for the token-id passes.
@pytest.mark.parametrize("score_bits,id_bits", [(32, 32), (16, 14), (16, 20)])
def test_cutedsl_pingpong_select_matches_gathered_select(
    epoch: int, score_bits: int, id_bits: int
):
    """The direct-exchange selector (32-bit score keys, token-id pass only for
    boundary ties, no radix when the valid candidates fit) selects the same set
    as the all-gather selector, reading the inbox slot of the published epoch.
    Upcast BF16 scores rank on their high 16 bits and the ids on the bits they
    need, in both selectors."""
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        stable_topk_from_gathered_candidates_cutedsl,
    )
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl import (  # noqa: E501
        stable_topk_from_pingpong_candidates_cutedsl,
    )

    torch.manual_seed(7)
    device = torch.device("cuda")
    world, topk, max_rows = 8, 2048, 8
    num_candidates = world * topk
    gathered = torch.empty((max_rows, num_candidates, 2), device=device)
    gathered[..., 0] = torch.randn((max_rows, num_candidates), device=device)
    gathered[..., 1] = torch.randperm(num_candidates, device=device).float()
    # Row 1: coarse scores, so ties straddle the top-k boundary.
    gathered[1, :, 0] = torch.randint(0, 64, (num_candidates,), device=device).float()
    # Row 2: fewer valid candidates than topk.
    gathered[2, 1000:, 1] = -1
    # Row 3: no valid candidate.
    gathered[3, :, 1] = -1
    # Row 4: negative scores and padding mixed in.
    gathered[4, :, 0] = -gathered[4, :, 0].abs()
    gathered[4, ::3, 1] = -1
    if score_bits == 16:
        gathered[..., 0] = gathered[..., 0].bfloat16().float()

    inboxes = torch.full((2, max_rows, num_candidates, 2), float("nan"), device=device)
    inboxes[(epoch - 1) & 1] = gathered
    write_seq = torch.tensor([epoch], device=device, dtype=torch.int64)

    rows = 6
    # The all-gather selector reads the rank-major [world, rows, topk, 2]
    # layout; the ping-pong inbox is row-major.
    rank_major = gathered[:rows].view(rows, world, topk, 2).transpose(0, 1).contiguous()
    expected = torch.empty((rows, topk), device=device, dtype=torch.int32)
    stable_topk_from_gathered_candidates_cutedsl(rank_major, topk, out=expected)
    compact = torch.empty_like(expected)
    stable_topk_from_gathered_candidates_cutedsl(
        rank_major,
        topk,
        out=compact,
        score_bits=score_bits,
        id_bits=id_bits,
    )
    for row in range(rows):
        assert sorted(compact[row].tolist()) == sorted(expected[row].tolist())
    for use_pdl in (False, True):
        actual = torch.full((rows, topk), -7, device=device, dtype=torch.int32)
        stable_topk_from_pingpong_candidates_cutedsl(
            inboxes,
            write_seq,
            topk,
            out=actual,
            use_pdl=use_pdl,
            score_bits=score_bits,
            id_bits=id_bits,
        )
        for row in range(rows):
            got = actual[row].cpu().tolist()
            want = expected[row].cpu().tolist()
            assert sorted(got) == sorted(want), f"row {row}"


@requires_accelerator
def test_sparse_prefill_dcp_metadata_localizes_causal_bounds():
    device = torch.device(DEVICE_TYPE)
    seq_len = 8

    query_start_loc = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    query_start_loc_cpu = torch.tensor([0, seq_len], dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    seq_lens_cpu = torch.tensor([seq_len], dtype=torch.int32)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)

    def build(dcp_world_size, dcp_rank, interleave=1):
        chunk = build_prefill_chunk_metadata(
            start_idx=0,
            end_idx=1,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            uncompressed_seq_lens=seq_lens,
            compressed_seq_lens=seq_lens,
            compressed_seq_lens_cpu=seq_lens_cpu,
            block_table=block_table,
            compress_ratio=1,
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=interleave,
        )
        assert chunk is not None
        torch.accelerator.synchronize()
        return chunk

    # Non-DCP: local_cu_seq_lens aliases the global cu_seq_lens, and
    # cu_seqlen_ks/ke carry the global causal bounds.
    chunk = build(dcp_world_size=1, dcp_rank=0)
    assert chunk.local_cu_seq_lens is chunk.cu_seq_lens
    torch.testing.assert_close(
        chunk.cu_seqlen_ks.cpu(),
        torch.zeros(seq_len, dtype=torch.int32),
    )
    torch.testing.assert_close(
        chunk.cu_seqlen_ke.cpu(),
        torch.arange(1, seq_len + 1, dtype=torch.int32),
    )

    # DCP: cu_seqlen_ks/ke are localized in place to this rank's shard.
    chunk = build(dcp_world_size=4, dcp_rank=0)
    assert chunk.local_cu_seq_lens is not None
    torch.testing.assert_close(
        chunk.local_cu_seq_lens.cpu(),
        torch.tensor([0, 2], dtype=torch.int32),
    )
    torch.testing.assert_close(
        chunk.cu_seqlen_ks.cpu(),
        torch.zeros(seq_len, dtype=torch.int32),
    )
    torch.testing.assert_close(
        chunk.cu_seqlen_ke.cpu(),
        torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int32),
    )

    # DCP with interleave=2: per-token causal bounds localize differently from
    # interleave=1 (groups of 2 consecutive tokens are owned together). For
    # world=4, rank=0, K=2, per-token global len L=1..8 -> local len
    # [1,2,2,2,2,2,2,2] (matches get_dcp_local_seq_lens).
    chunk = build(dcp_world_size=4, dcp_rank=0, interleave=2)
    assert chunk.local_cu_seq_lens is not None
    torch.testing.assert_close(
        chunk.cu_seqlen_ks.cpu(),
        torch.zeros(seq_len, dtype=torch.int32),
    )
    torch.testing.assert_close(
        chunk.cu_seqlen_ke.cpu(),
        torch.tensor([1, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int32),
    )


@requires_accelerator
@pytest.mark.parametrize("block_stride_rows", [None, 12])
def test_dcp_filter_compacts_valid_slots_for_sparse_kernel(
    block_stride_rows: int | None,
):
    block_size = 4
    num_topk = 128
    dcp_size = 2
    req_id = torch.zeros(1, dtype=torch.int32, device=DEVICE_TYPE)
    token_indices = torch.full((1, num_topk), -1, dtype=torch.int32, device=DEVICE_TYPE)
    token_indices[0, :8] = torch.arange(8, dtype=torch.int32, device=DEVICE_TYPE)
    block_table = torch.tensor([[10]], dtype=torch.int32, device=DEVICE_TYPE)

    out, valid_counts = triton_filter_and_convert_dcp_index(
        req_id,
        block_table,
        token_indices,
        dcp_size=dcp_size,
        dcp_rank=0,
        BLOCK_SIZE=block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=num_topk,
        return_valid_counts=True,
    )

    valid = int(valid_counts.item())
    assert valid == 4
    assert (out[0, :valid] >= 0).all()
    assert (out[0, valid:] == -1).all()
    # In-kernel compaction packs valid slots to the front; prefix order is
    # unspecified, so compare as a set.
    block_stride_rows = block_stride_rows or block_size
    expected_base = 10 * block_stride_rows
    assert set(out[0, :valid].cpu().tolist()) == set(
        range(expected_base, expected_base + block_size)
    )


@requires_accelerator
@pytest.mark.parametrize("interleave", [1, 2])
@pytest.mark.parametrize("dcp_rank", [0, 1])
# Include padded single-tile compaction and the multi-tile atomic fallback.
@pytest.mark.parametrize("num_topk", [1024, 2176, 4224])
def test_dcp_filter_compaction_matches_reference(
    interleave: int, dcp_rank: int, num_topk: int
):
    """In-kernel compaction must, for every row, produce exactly the rank-owned
    physical slots packed into [0, valid_count) with -1 in the tail -- the same
    SET a reference filter + sort/gather produces. Uses wide rows (> BLOCK_N
    valid slots), with interior -1 gaps."""
    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(7)
    dcp_size = 2
    block_size = 8
    num_rows = 5
    max_blocks = 64
    seq = max_blocks * block_size

    req_id = torch.randint(0, 3, (num_rows,), dtype=torch.int32, device=device)
    block_table = torch.randint(
        0, 1000, (3, max_blocks), dtype=torch.int32, device=device
    )
    # Each row: a dense valid prefix of distinct global token ids, then -1 pad.
    token_indices = torch.full(
        (num_rows, num_topk), -1, dtype=torch.int32, device=device
    )
    for r in range(num_rows):
        # Ids are distinct, so a row holds at most `seq` valid entries.
        hi = min(num_topk * 3 // 4, seq)
        n_valid = int(torch.randint(hi // 3, hi, (1,)).item())
        perm = torch.randperm(seq, device=device)[:n_valid].to(torch.int32)
        token_indices[r, :n_valid] = perm

    out, valid_counts = triton_filter_and_convert_dcp_index(
        req_id,
        block_table,
        token_indices,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        cp_kv_cache_interleave_size=interleave,
        BLOCK_SIZE=block_size,
        NUM_TOPK_TOKENS=num_topk,
        return_valid_counts=True,
    )

    for r in range(num_rows):
        toks = token_indices[r]
        toks = toks[toks >= 0]
        owner = (toks // interleave) % dcp_size
        owned = toks[owner == dcp_rank]
        local = (owned // (dcp_size * interleave)) * interleave + owned % interleave
        blk = local // block_size
        off = local % block_size
        expected = (
            block_table[int(req_id[r].item()), blk].to(torch.int64) * block_size + off
        )
        n = int(valid_counts[r].item())
        assert n == owned.numel()
        assert (out[r, :n] >= 0).all()
        assert (out[r, n:] == -1).all()
        assert set(out[r, :n].cpu().tolist()) == set(expected.cpu().tolist())


@requires_accelerator
@pytest.mark.parametrize("interleave", [1, 2, 4])
def test_dcp_global_topk_physical_attention_matches_non_dcp(interleave: int):
    torch.manual_seed(2)
    device = torch.device(DEVICE_TYPE)
    dcp_size = 2
    block_size = 4
    num_topk = 128
    selected_k = 8
    seq_len = 16
    head_dim = 16
    num_queries = 3

    q = torch.randn(num_queries, head_dim, device=device)
    k_global = torch.randn(seq_len, head_dim, device=device)
    v_global = torch.randn(seq_len, head_dim, device=device)
    scores = q @ k_global.T
    global_topk = torch.full(
        (num_queries, num_topk), -1, dtype=torch.int32, device=device
    )
    global_topk[:, :selected_k] = scores.topk(selected_k, dim=-1).indices.to(
        torch.int32
    )

    ref_out, ref_lse = _attention_from_indices(
        q, k_global, v_global, global_topk[:, :selected_k].to(torch.int64)
    )

    local_outs = []
    local_lses = []
    for rank in range(dcp_size):
        block_ids = torch.tensor(
            [[rank * 10 + 1, rank * 10 + 2]], dtype=torch.int32, device=device
        )
        num_slots = int((block_ids.max().item() + 1) * block_size)
        k_cache = torch.zeros(num_slots, head_dim, device=device)
        v_cache = torch.zeros(num_slots, head_dim, device=device)
        for global_idx in range(seq_len):
            if (global_idx // interleave) % dcp_size != rank:
                continue
            local_idx = (
                global_idx // (dcp_size * interleave)
            ) * interleave + global_idx % interleave
            block = local_idx // block_size
            offset = local_idx % block_size
            slot = int(block_ids[0, block].item()) * block_size + offset
            k_cache[slot] = k_global[global_idx]
            v_cache[slot] = v_global[global_idx]

        slots, valid_counts = triton_filter_and_convert_dcp_index(
            torch.zeros(num_queries, dtype=torch.int32, device=device),
            block_ids,
            global_topk,
            dcp_size=dcp_size,
            dcp_rank=rank,
            cp_kv_cache_interleave_size=interleave,
            BLOCK_SIZE=block_size,
            NUM_TOPK_TOKENS=num_topk,
            return_valid_counts=True,
        )
        row_ids = torch.arange(num_queries, device=device)
        assert (slots[row_ids, valid_counts] == -1).all()
        local_out, local_lse = _attention_from_indices(
            q, k_cache, v_cache, slots.to(torch.int64)
        )
        local_outs.append(local_out)
        local_lses.append(local_lse)

    dcp_out, dcp_lse = _dcp_lse_merge(local_outs, local_lses)
    torch.testing.assert_close(dcp_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dcp_lse, ref_lse, atol=1e-5, rtol=1e-5)


@requires_accelerator
@pytest.mark.parametrize("is_lse_base_on_e", [True, False])
def test_correct_attn_out_zeroes_empty_nan_partial(is_lse_base_on_e: bool):
    out = torch.full((1, 1, 4), float("nan"), device=DEVICE_TYPE)
    lses = torch.tensor(
        [[[0.0]], [[float("-inf")]]],
        dtype=torch.float32,
        device=DEVICE_TYPE,
    )

    corrected, final_lse = correct_attn_out(
        out,
        lses,
        cp_rank=1,
        ctx=CPTritonContext(),
        is_lse_base_on_e=is_lse_base_on_e,
    )
    torch.accelerator.synchronize()

    torch.testing.assert_close(corrected, torch.zeros_like(corrected))
    torch.testing.assert_close(final_lse, torch.zeros_like(final_lse))


@requires_accelerator
def test_decode_topk_pads_surplus_with_negative_one():
    """When a row's valid length < topk the top-k kernel must pad the surplus
    slots with -1: the DCP merge (`topk_indices >= 0`) and
    `triton_filter_and_convert_dcp_index` (`tok < 0`) both treat <0 as invalid,
    so a non-(-1) pad would be silently attended. This is the common case under
    DCP, where each rank's local seq_len = global / world is usually << topk.
    Checked on the *set* of valid indices (the kernel may order them by score,
    not position)."""
    torch.manual_seed(0)
    device = torch.device(DEVICE_TYPE)
    topk = 8
    next_n = 1
    seq_lens_list = [0, 3, 5, 8]
    num_rows = len(seq_lens_list)
    logits = torch.randn(num_rows, 16, device=device)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device).view(
        num_rows, next_n
    )
    idx = _run_decode_topk(logits, seq_lens, next_n, topk)
    for r, sl in enumerate(seq_lens_list):
        valid = idx[r][idx[r] >= 0]
        # seq_len <= topk, so top-k selects exactly the whole valid range.
        assert valid.numel() == min(sl, topk)
        assert set(valid.tolist()) == set(range(sl))
        assert (idx[r] == -1).sum().item() == topk - min(sl, topk)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
def test_persistent_topk_pads_surplus_with_negative_one():
    """Same surplus=-1 invariant for the persistent_topk kernel (k>=512)."""
    torch.manual_seed(0)
    device = torch.device(DEVICE_TYPE)
    topk = 512  # persistent_topk requires k in {512, 1024, 2048}
    seq_lens_list = [100, 300, 512]
    num_rows = len(seq_lens_list)
    max_seq_len = 600
    logits = torch.randn(num_rows, max_seq_len, device=device)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device).view(
        num_rows, 1
    )
    idx = _run_persistent_topk(logits, seq_lens, topk, max_seq_len)
    for r, sl in enumerate(seq_lens_list):
        valid = idx[r][idx[r] >= 0]
        assert valid.numel() == min(sl, topk)
        assert set(valid.tolist()) == set(range(sl))
        assert (idx[r] == -1).sum().item() == topk - min(sl, topk)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
def test_sparse_decode_dcp_short_context_matches_non_dcp():
    """End-to-end DCP decode where the global seq_len < topk (so every rank's
    local top-k is surplus-padded). Exercises the kernel surplus -> merge mask
    -> global top-k -> physical localize -> LSE merge chain for the common
    short-context decode case, vs the non-DCP reference."""
    torch.manual_seed(4)
    device = torch.device(DEVICE_TYPE)
    world = 2
    interleave = 1
    topk = 512
    num_rows = 2
    max_seq_len = 300  # < topk -> surplus everywhere
    head_dim = 16

    q = torch.randn(num_rows, head_dim, device=device)
    k = torch.randn(max_seq_len, head_dim, device=device)
    v = torch.randn(max_seq_len, head_dim, device=device)
    logits = q @ k.T
    seq_lens = torch.tensor([[250], [300]], dtype=torch.int32, device=device)

    non_dcp_topk = torch.empty((num_rows, topk), dtype=torch.int64, device=device)
    for row, seq_len in enumerate(seq_lens.flatten().tolist()):
        sel = logits[row, :seq_len].topk(min(topk, seq_len)).indices
        non_dcp_topk[row, : sel.numel()] = sel
        non_dcp_topk[row, sel.numel() :] = -1
    ref_out, ref_lse = _attention_from_indices(q, k, v, non_dcp_topk)

    local_logits = []
    local_topks = []
    for rank in range(world):
        owned = [p for p in range(max_seq_len) if (p // interleave) % world == rank]
        rank_logits = logits[:, owned].contiguous()
        rank_seq_lens = get_dcp_local_seq_lens(seq_lens, world, rank, interleave)
        local_logits.append(rank_logits)
        local_topks.append(
            _run_persistent_topk(
                rank_logits,
                rank_seq_lens.contiguous(),
                topk,
                max_seq_len=rank_logits.shape[1],
            )
        )

    merged_global_topks = _merge_local_topks_global_with_fake_dcp(
        local_logits, local_topks, topk, world, interleave
    )
    # The radix top-K kernel selects a deterministic SET but writes it in
    # nondeterministic (atomicAdd) order; the production path is permutation-
    # invariant (compaction + softmax), so all ranks must agree on the set, not
    # the array order. (The fp64 fallback happens to return sorted order.)
    ref_topk = merged_global_topks[0]
    for rank_topk in merged_global_topks[1:]:
        for row in range(rank_topk.shape[0]):
            assert set(rank_topk[row].tolist()) == set(ref_topk[row].tolist())

    local_outs = []
    local_lses = []
    for rank, global_topk in enumerate(merged_global_topks):
        owned = [p for p in range(max_seq_len) if (p // interleave) % world == rank]
        local_topk = _global_to_local_indices(
            global_topk.to(torch.int64), rank, world, interleave
        )
        local_out, local_lse = _attention_from_indices(
            q, k[owned], v[owned], local_topk
        )
        local_outs.append(local_out)
        local_lses.append(local_lse)

    dcp_out, dcp_lse = _dcp_lse_merge(local_outs, local_lses)
    torch.testing.assert_close(dcp_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dcp_lse, ref_lse, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dcp_world_size", [2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 64])
@pytest.mark.parametrize("rows_per_req", [1, 2])
@pytest.mark.parametrize(
    "req_lens", [[7], [8, 8], [1, 9], [63, 64, 65], [255, 256, 257], [256, 1, 2730]]
)
def test_pcp_plan_deinterleave_restores_global_order(
    monkeypatch, dcp_world_size, interleave, rows_per_req, req_lens
):
    """Gathering block-interleaved shards must restore each request's token order."""
    from vllm.v1.attention.backends.mla.indexer import build_pcp_global_chunk_plan

    monkeypatch.setattr("vllm.v1.attention.backends.mla.indexer.PIN_MEMORY", False)
    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.indexer.async_tensor_h2d",
        lambda x, device: x.to(device),
    )
    scheduled = np.array(req_lens, dtype=np.int64)
    shard_rows = np.array(
        [
            max(
                _local_count(g, r, dcp_world_size, interleave)
                for r in range(dcp_world_size)
            )
            for g in req_lens
        ]
    )
    rows = np.repeat(np.arange(len(scheduled)), rows_per_req)
    plan = build_pcp_global_chunk_plan(
        rows, shard_rows[rows], dcp_world_size, torch.device("cpu"), interleave
    )

    starts = np.concatenate([[0], np.cumsum(scheduled)])

    # Build each rank's padded shard exactly as the cache gather would.
    padded_cu = plan.padded_local_cu[::rows_per_req].tolist()
    shards = torch.zeros(dcp_world_size, plan.padded_local_total, 1)
    for r in range(dcp_world_size):
        for i, g in enumerate(req_lens):
            owned = [t for t in range(g) if (t // interleave) % dcp_world_size == r]
            for local, t in enumerate(owned):
                shards[r, padded_cu[i] + local, 0] = starts[i] + t

    gathered = shards.reshape(dcp_world_size * plan.padded_local_total, 1)
    restored = gathered[plan.deinterleave_idx]
    # The layout is padded per request; only the real positions are read.
    row_start = plan.row_start_cu.tolist()
    for row, i in enumerate(rows):
        g = req_lens[i]
        torch.testing.assert_close(
            restored[row_start[row] : row_start[row] + g, 0],
            torch.arange(starts[i], starts[i] + g, dtype=torch.float32),
        )


def _stable_topk_ids(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Highest score first; a tie keeps the lower position."""
    n = scores.shape[0]
    key = -scores.double() * (2 * n) + torch.arange(
        n, device=scores.device, dtype=torch.float64
    )
    return key.argsort()[: min(topk, n)]


def _merge_rocm_dcp_topk(
    monkeypatch, local_logits, local_topks, row_starts, world, il, topk
):
    """Run every rank's ROCm `_merge_dcp_topk_global` against one all-gather.
    A first pass records what each rank sends."""
    import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer

    sent: list[torch.Tensor] = []
    gathered: list[torch.Tensor] = []

    class _Group:
        def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            assert dim == 1
            if gathered:
                return gathered[0].clone()
            sent.append(input_.clone())
            return input_.repeat(1, world)

    def run() -> list[torch.Tensor]:
        monkeypatch.setattr(sparse_indexer, "get_dcp_group", _Group)
        merged = []
        for rank in range(world):
            indices = local_topks[rank].clone()
            sparse_indexer._merge_dcp_topk_global(
                local_logits[rank], indices, topk, rank, world, il, row_starts[rank]
            )
            merged.append(indices)
        return merged

    run()
    gathered.append(torch.cat(sent, dim=1))
    return run()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm indexer merge")
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("interleave", [1, 16])
@pytest.mark.parametrize("use_row_starts", [False, True])
def test_rocm_dcp_topk_merge_matches_global_topk(
    monkeypatch, world, interleave, use_row_starts
):
    """Every rank's merged top-k must be the global top-k, including ranks that
    own none of a request's tokens."""
    set_random_seed(0)
    topk = 128
    seq_lens = [3, 100, 3000]
    num_rows = len(seq_lens)
    # Integer scores make ties common, so the tie rule is tested too.
    logits = torch.randint(-20, 20, (num_rows, max(seq_lens)), device="cuda").float()
    shift = 5 if use_row_starts else 0

    local_logits, local_topks, row_starts = [], [], []
    for rank in range(world):
        owned = [
            [t for t in range(n) if (t // interleave) % world == rank] for n in seq_lens
        ]
        width = max(len(o) for o in owned)
        # Row `r` reads its logits from column `r * shift`, like a prefill chunk.
        rank_logits = torch.full(
            (num_rows, width + shift * num_rows), 99.0, device="cuda"
        )
        rank_topk = torch.full((num_rows, topk), -1, dtype=torch.int32, device="cuda")
        for row, tokens in enumerate(owned):
            if tokens:
                scores = logits[row, tokens]
                rank_logits[row, row * shift : row * shift + len(tokens)] = scores
                sel = _stable_topk_ids(scores, topk)
                rank_topk[row, : sel.numel()] = sel.to(torch.int32)
        local_logits.append(rank_logits)
        local_topks.append(rank_topk)
        row_starts.append(
            torch.arange(num_rows, dtype=torch.int32, device="cuda") * shift
            if use_row_starts
            else None
        )

    merged = _merge_rocm_dcp_topk(
        monkeypatch, local_logits, local_topks, row_starts, world, interleave, topk
    )
    for row, n in enumerate(seq_lens):
        expected = set(_stable_topk_ids(logits[row, :n], topk).tolist())
        for rank_merged in merged:
            got = rank_merged[row]
            assert set(got[got >= 0].tolist()) == expected
            assert int((got >= 0).sum()) == len(expected)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm sparse MLA")
@pytest.mark.parametrize(
    "kv_dtype,num_heads",
    [("bf16", 16), ("bf16", 64), ("bf16", 128), ("fp8", 128)],
)
@pytest.mark.parametrize(("world", "interleave"), [(2, 16), (4, 1)])
@torch.inference_mode()
def test_rocm_sparse_mla_dcp_shards_merge_to_full_attention(
    kv_dtype, num_heads, world, interleave
):
    """Each DCP rank attends its owned slots of the global top-k; the LSE merge
    must equal attention over the whole selection. The 3-token request leaves
    ranks with no keys."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
    )

    set_random_seed(0)
    nope, d = 512, 576
    scale = d**-0.5
    topk, block_size = 512, 64
    seq_lens = [3, 67, 268, 1500]
    n = len(seq_lens)
    fp8 = kv_dtype == "fp8"
    dtype = current_platform.fp8_dtype() if fp8 else torch.bfloat16

    kv = [(torch.randn(s, d, device="cuda") * 0.5).to(dtype) for s in seq_lens]
    q = (torch.randn(n, num_heads, d, device="cuda") * 0.5).to(dtype)
    topk_buf = torch.full((n, topk), -1, dtype=torch.int32, device="cuda")
    selected = []
    for row, s in enumerate(seq_lens):
        sel = torch.randperm(s, device="cuda")[: min(s, topk)]
        topk_buf[row, : sel.numel()] = sel.to(torch.int32)
        selected.append(sel)

    max_blocks = -(-max(seq_lens) // block_size)
    block_table = (
        torch.randperm(n * max_blocks, device="cuda")
        .to(torch.int32)
        .view(n, max_blocks)
    )
    metadata = SimpleNamespace(
        attn_out_dtype=torch.bfloat16,
        num_prefills=0,
        num_decodes=n,
        num_decode_tokens=n,
        max_query_len=1,
        max_seq_len=max(seq_lens),
        block_size=block_size,
        topk_tokens=topk,
        req_id_per_token=torch.arange(n, dtype=torch.int32, device="cuda"),
        block_table=block_table,
        cp_kv_cache_interleave_size=interleave,
        qo_indptr=torch.arange(n + 1, dtype=torch.int32, device="cuda"),
        paged_kv_last_page_len=torch.ones(n, dtype=torch.int32, device="cuda"),
        pcp_dcp_prefill_chunks=None,
    )
    one = torch.ones((), device="cuda")
    layer = SimpleNamespace(_q_scale=one, _k_scale=one)

    impl = object.__new__(ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads // world
    impl.kv_lora_rank = nope
    impl.kv_cache_dtype = "fp8" if fp8 else "auto"
    impl.scale = scale
    impl.sinks = None
    impl.topk_indices_buffer = topk_buf
    impl.dcp_world_size = world
    impl.pcp_dcp_kv_gather = False

    outs, lses = [], []
    for rank in range(world):
        # FP8 values are exact in BF16.
        cache = torch.zeros(
            n * max_blocks, block_size, d, device="cuda", dtype=torch.bfloat16
        )
        for row, s in enumerate(seq_lens):
            tokens = torch.arange(s, device="cuda")
            tokens = tokens[(tokens // interleave) % world == rank]
            local = (tokens // (world * interleave)) * interleave + tokens % interleave
            blocks = block_table[row, local // block_size].long()
            cache[blocks, local % block_size] = kv[row][tokens].to(cache.dtype)
        impl.dcp_rank = rank
        out, lse = impl.forward_mqa(q, cache.to(dtype), metadata, layer)
        outs.append(out.float())
        lses.append(lse)
    merged_out, merged_lse = _dcp_lse_merge(outs, lses)

    # The FP8 kernels round the probabilities to FP8.
    tol = 5e-2 if fp8 else 2e-2
    for row in range(n):
        keys = kv[row][selected[row]].float()
        scores = q[row].float() @ keys.T * scale
        torch.testing.assert_close(
            merged_lse[row], scores.logsumexp(-1), atol=2e-2, rtol=0
        )
        torch.testing.assert_close(
            merged_out[row], scores.softmax(-1) @ keys[:, :nope], atol=tol, rtol=tol
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm sparse MLA")
@pytest.mark.parametrize(
    "gfx942,num_heads,need_lse,dispatched_heads",
    [
        (True, 32, False, 32),
        (True, 64, False, 128),
        (True, 64, True, 128),
        (False, 32, False, 32),
        (False, 64, False, 64),
        (False, 64, True, 64),
    ],
)
@torch.inference_mode()
def test_rocm_sparse_mla_dcp_bf16_head_bucket(
    monkeypatch, gfx942, num_heads, need_lse, dispatched_heads
):
    """gfx942 has no BF16 64-head split-KV MLA kernel, so DCP pads 64 heads to
    128 there; 32 heads and gfx950 run unpadded."""
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as backend

    monkeypatch.setattr("vllm.platforms.rocm.on_gfx942", lambda: gfx942)
    monkeypatch.setattr("vllm.platforms.rocm.on_mi3xx", lambda: True)
    seen_heads = []

    def mla_decode_fwd(q, kv, out, *args, **kwargs):
        seen_heads.append(q.shape[1])

    def mla_decode_fwd_lse(q, kv, out, *args, **kwargs):
        seen_heads.append(q.shape[1])
        return q.new_zeros(q.shape[:2], dtype=torch.float32)

    monkeypatch.setattr(backend.rocm_aiter_ops, "mla_decode_fwd", mla_decode_fwd)
    monkeypatch.setattr(
        backend.rocm_aiter_ops, "mla_decode_fwd_lse", mla_decode_fwd_lse
    )

    n, d = 2, 576
    impl = object.__new__(backend.ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = 512
    impl.kv_cache_dtype = "auto"
    impl.scale = d**-0.5
    impl.sinks = None
    metadata = SimpleNamespace(
        attn_out_dtype=torch.bfloat16,
        num_prefills=0,
        num_decodes=n,
        num_decode_tokens=n,
        max_query_len=1,
        qo_indptr=torch.arange(n + 1, dtype=torch.int32, device="cuda"),
        paged_kv_last_page_len=torch.ones(n, dtype=torch.int32, device="cuda"),
        work_meta_data=None,
    )
    q = torch.zeros(n, num_heads, d, dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros(4, 1, d, dtype=torch.bfloat16, device="cuda")
    out, _ = impl._forward_mla(
        SimpleNamespace(_q_scale=None, _k_scale=None),
        q,
        kv,
        metadata,
        kv_indptr=torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"),
        kv_indices=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        num_heads=num_heads,
        need_lse=need_lse,
    )
    assert seen_heads == [dispatched_heads]
    assert out.shape == (n, num_heads, impl.kv_lora_rank)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm sparse MLA")
@pytest.mark.parametrize(("world", "interleave"), [(2, 16), (4, 1)])
@torch.inference_mode()
def test_rocm_sparse_mla_pcp_dcp_mixed_batch_matches_full_attention(
    monkeypatch, world, interleave
):
    """PCP+DCP mixed batch: decode rows merge the ranks' partials by LSE, and
    prefill rows attend the all-gather of every rank's KV shard."""
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as backend
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
        ROCMAiterMLASparsePCPDCPPrefillChunk,
    )

    set_random_seed(0)
    nope, d, num_heads = 512, 576, 32
    scale = d**-0.5
    topk, block_size = 512, 64
    fp8 = current_platform.fp8_dtype()
    # Two decode requests, then two prefill requests with 3 and 2 query rows.
    seq_lens = [5, 900, 300, 1300]
    req_of_row = [0, 1, 2, 2, 2, 3, 3]
    pos_of_row = [4, 899, 297, 298, 299, 1298, 1299]
    num_decodes, n = 2, len(req_of_row)

    kv = [(torch.randn(s, d, device="cuda") * 0.5).to(fp8) for s in seq_lens]
    q = (torch.randn(n, num_heads, d, device="cuda") * 0.5).to(fp8)
    topk_buf = torch.full((n, topk), -1, dtype=torch.int32, device="cuda")
    selected = []
    for row, pos in enumerate(pos_of_row):
        sel = torch.randperm(pos + 1, device="cuda")[: min(pos + 1, topk)]
        topk_buf[row, : sel.numel()] = sel.to(torch.int32)
        selected.append(sel)

    max_blocks = -(-max(seq_lens) // block_size)
    block_table = (
        torch.randperm(len(seq_lens) * max_blocks, device="cuda")
        .to(torch.int32)
        .view(len(seq_lens), max_blocks)
    )
    shard_rows = [-(-s // (world * interleave)) * interleave for s in seq_lens[2:]]
    chunk = ROCMAiterMLASparsePCPDCPPrefillChunk(
        tokens=slice(num_decodes, n),
        block_table=block_table[2:],
        cu_shard_rows=torch.tensor(
            [0, shard_rows[0], sum(shard_rows)], dtype=torch.int32, device="cuda"
        ),
        entry_ids=torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32, device="cuda"),
        shard_rows=sum(shard_rows),
    )
    metadata = SimpleNamespace(
        attn_out_dtype=torch.bfloat16,
        num_prefills=2,
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        max_query_len=3,
        max_seq_len=max(seq_lens),
        block_size=block_size,
        topk_tokens=topk,
        req_id_per_token=torch.tensor(req_of_row, dtype=torch.int32, device="cuda"),
        block_table=block_table,
        cp_kv_cache_interleave_size=interleave,
        qo_indptr=torch.arange(n + 1, dtype=torch.int32, device="cuda"),
        paged_kv_last_page_len=torch.ones(n, dtype=torch.int32, device="cuda"),
        work_meta_data=None,
        pcp_dcp_prefill_chunks=[chunk],
    )
    one = torch.ones((), device="cuda")
    layer = SimpleNamespace(_q_scale=one, _k_scale=one)

    impl = object.__new__(ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = nope
    impl.kv_cache_dtype = "fp8"
    impl.scale = scale
    impl.sinks = None
    impl.topk_indices_buffer = topk_buf
    impl.dcp_world_size = world
    impl.pcp_dcp_kv_gather = True
    impl.pcp_dcp_workspace_specs = (
        ((chunk.shard_rows, d), torch.uint8),
        ((world * chunk.shard_rows, d), torch.uint8),
    )

    caches = []
    for rank in range(world):
        cache = torch.zeros(
            block_table.numel(), block_size, d, device="cuda", dtype=torch.bfloat16
        )
        for req, s in enumerate(seq_lens):
            tokens = torch.arange(s, device="cuda")
            tokens = tokens[(tokens // interleave) % world == rank]
            local = (tokens // (world * interleave)) * interleave + tokens % interleave
            blocks = block_table[req, local // block_size].long()
            cache[blocks, local % block_size] = kv[req][tokens].to(cache.dtype)
        caches.append(cache.to(fp8))

    # One process plays every rank: the first pass records each rank's KV
    # shard, the second all-gathers them.
    shards: list[torch.Tensor] = []

    def all_gather_into_tensor(out, shard, group=None):
        if len(shards) < world:
            shards.append(shard.clone())
        else:
            out.copy_(torch.cat(shards))

    monkeypatch.setattr(backend.dist, "all_gather_into_tensor", all_gather_into_tensor)
    monkeypatch.setattr(
        backend, "get_dcp_group", lambda: SimpleNamespace(device_group=None)
    )
    monkeypatch.setattr(
        backend,
        "current_workspace_manager",
        lambda: SimpleNamespace(
            get_simultaneous=lambda *specs: [
                torch.empty(shape, dtype=dt, device="cuda") for shape, dt in specs
            ]
        ),
    )
    for rank in range(world):
        impl.dcp_rank = rank
        impl.forward_mqa(q, caches[rank], metadata, layer)

    outs, lses = [], []
    for rank in range(world):
        impl.dcp_rank = rank
        out, lse = impl.forward_mqa(q, caches[rank], metadata, layer)
        # Only the decode rows carry an LSE for the merge.
        assert lse is not None and lse.shape[0] == num_decodes
        outs.append(out.float())
        lses.append(lse)
    decode_out, _ = _dcp_lse_merge([o[:num_decodes] for o in outs], lses)

    for row in range(n):
        keys = kv[req_of_row[row]][selected[row]].float()
        expected = (q[row].float() @ keys.T * scale).softmax(-1) @ keys[:, :nope]
        actual = [decode_out[row]] if row < num_decodes else [o[row] for o in outs]
        for got in actual:
            # The FP8 kernels round the probabilities to FP8.
            torch.testing.assert_close(got, expected, atol=5e-2, rtol=5e-2)


def _run_decode_metadata_kernel(
    outputs, qsl, seq_lens, block_table, num_tokens, dcp=None, write_global=False
):
    from vllm.v1.attention.ops.metadata import _indexer_decode_metadata_kernel

    out_seq, out_bt, out_lens, indices, per_req, global_seq = outputs
    num_reqs = block_table.shape[0]
    capacity = out_seq.numel()
    localize = dcp is not None
    world, rank, interleave = dcp if localize else (1, 0, 1)
    _indexer_decode_metadata_kernel[
        (max(num_reqs, num_tokens + (capacity - num_tokens + 255) // 256),)
    ](
        qsl,
        seq_lens,
        block_table,
        out_seq,
        out_bt,
        out_lens,
        indices,
        per_req,
        num_reqs,
        num_tokens,
        capacity,
        block_table.stride(0),
        out_bt.stride(0),
        BLOCK_COLS=block_table.shape[1],
        global_seq_lens=global_seq if write_global else None,
        dcp_size=world,
        dcp_rank=rank,
        interleave=interleave,
        DCP_LOCALIZE=localize,
        WRITE_GLOBAL=write_global,
        num_warps=4,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("interleave", [1, 1024])
def test_indexer_decode_metadata_kernel_localizes_like_torch(world, interleave):
    """The decode metadata kernel's DCP localization equals the unlocalized
    kernel followed by get_dcp_local_seq_lens, bit for bit and on every rank:
    graph padding and negative bounds (a sequence shorter than its query)
    included; the global bounds land where the old copy put them."""
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(world + interleave)
    query_lens = [8, 8, 3, 8, 1, 8, 8, 0, 0]
    seq_lens = [1_100_000, 1, 7, 1024 * world + 5, 1, 9, 65536, 0, 0]
    qsl = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    qsl[1:] = torch.tensor(query_lens).cumsum(0)
    num_tokens = int(qsl[-1]) + 5
    qsl = qsl.to(device)
    seq = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    block_table = torch.randint(
        0, 1 << 20, (len(query_lens), 72), generator=gen, dtype=torch.int32
    ).to(device)[:, :65]
    capacity = 600

    def outputs():
        torch.manual_seed(0)
        return [
            torch.randint(-(1 << 30), 1 << 30, shape, dtype=torch.int32, device=device)
            for shape in [
                (capacity,),
                (num_tokens, 69),
                (capacity,),
                (capacity,),
                (capacity,),
                (capacity,),
            ]
        ]

    for rank in range(world):
        for write_global in (False, True):
            fused, ref = outputs(), outputs()
            _run_decode_metadata_kernel(
                fused,
                qsl,
                seq,
                block_table,
                num_tokens,
                (world, rank, interleave),
                write_global,
            )
            _run_decode_metadata_kernel(ref, qsl, seq, block_table, num_tokens)
            ref_seq = ref[0][:num_tokens]
            assert (ref_seq < 0).any()
            if write_global:
                ref[5][:num_tokens].copy_(ref_seq)
            ref_seq.copy_(
                get_dcp_local_seq_lens(
                    ref_seq,
                    world,
                    torch.tensor(rank, dtype=torch.int32, device=device),
                    interleave,
                )
            )
            for got, want in zip(fused, ref):
                assert torch.equal(got, want)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and has_cutedsl()),
    reason="requires CUDA and CuTe DSL",
)
@pytest.mark.parametrize("has_row_starts", [False, True])
def test_dcp_candidate_pack_of_bf16_logits_matches_fp32_copy(has_row_starts):
    """The "deep_select" top-k keeps BF16 logits under DCP and the merge packs
    them directly: the packed candidates equal those of their exact FP32 copy,
    so the merged top-k is the same."""
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        pack_dcp_topk_candidates_cutedsl,
    )

    torch.manual_seed(0)
    rows, width, topk, world, rank = 6, 8192, 2048, 4, 1
    logits = torch.randn(rows, width, device="cuda").to(torch.bfloat16)
    row_starts = (
        torch.randint(0, 64, (rows,), dtype=torch.int32, device="cuda")
        if has_row_starts
        else None
    )
    topk_indices = torch.randint(
        -1, width - 64, (rows, topk), dtype=torch.int32, device="cuda"
    )
    packed = []
    for scores in (logits, logits.float()):
        out = torch.empty((rows, topk, 2), dtype=torch.float32, device="cuda")
        pack_dcp_topk_candidates_cutedsl(
            scores, topk_indices, out, rank, world, 1, row_starts
        )
        packed.append(out)
    assert torch.equal(packed[0], packed[1])
