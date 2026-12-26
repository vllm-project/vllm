# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The empty-shard mask fused into the DCP A2A pack kernel must be bit-exact
with the eager `mask_dcp_empty_shards_` pass it replaces."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.dcp import (
    CPTritonContext,
    _dcp_a2a_lse_pack_dim,
    _dcp_a2a_pack_send,
    _dcp_a2a_unpack_combine,
    _lse_weighted_combine,
    correct_attn_out,
    mask_dcp_empty_shards_,
)

requires_accelerator = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs a CUDA, ROCm or XPU device for the Triton pack kernel",
)


def _pack(out, lse, world_size, h_per_rank, head_dim, seq_lens, query_start_loc):
    lse_pack_dim = _dcp_a2a_lse_pack_dim(out.dtype)
    send = torch.zeros(
        (world_size, out.shape[0], h_per_rank, head_dim + lse_pack_dim),
        device=out.device,
        dtype=out.dtype,
    )
    _dcp_a2a_pack_send(
        out,
        lse,
        send,
        seq_lens,
        query_start_loc,
        has_mask=seq_lens is not None,
        world_size=world_size,
        h_per_rank=h_per_rank,
        head_dim=head_dim,
        lse_pack_dim=lse_pack_dim,
    )
    return send


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("world_size,h_per_rank", [(8, 2), (8, 16), (4, 4), (2, 1)])
@pytest.mark.parametrize("tokens_per_req", [1, 2, 3])
@pytest.mark.parametrize("num_pad_rows", [0, 2])
@requires_accelerator
@pytest.mark.parametrize(
    "seq_lens_list",
    [
        [16, 16, 16, 16],  # no empty shards (the long-context decode case)
        [16, 0, 16, 0],  # interior empty shards
        [0, 0, 0, 0],  # every shard empty
        [16, 16, 0, 0],  # trailing empty shards, i.e. cudagraph padding
        [0, 16, 16, 16],  # leading empty shard
        [16] * 52,  # the profiled conc-52 decode batch
        [7],  # single request
    ],
)
def test_fused_mask_matches_eager(
    dtype, world_size, h_per_rank, tokens_per_req, num_pad_rows, seq_lens_list
):
    torch.manual_seed(0)
    device = current_platform.device_type
    head_dim = 512
    num_seqs = len(seq_lens_list)
    # tokens_per_req > 1 is the MTP / multi-token-verify shape.
    num_rows = num_seqs * tokens_per_req + num_pad_rows
    num_heads = world_size * h_per_rank

    out = torch.randn(num_rows, num_heads, head_dim, device=device, dtype=dtype)
    lse = torch.randn(num_rows, num_heads, device=device, dtype=torch.float32)
    seq_lens = torch.tensor(seq_lens_list, device=device, dtype=torch.int32)
    query_start_loc = torch.arange(
        0,
        (num_seqs + 1) * tokens_per_req,
        tokens_per_req,
        device=device,
        dtype=torch.int32,
    )  # rows past query_start_loc[-1] are cudagraph padding

    # Reference: mask eagerly, then pack with masking disabled.
    ref_lse = lse.clone()
    mask_dcp_empty_shards_(ref_lse, seq_lens, query_start_loc)
    expected = _pack(out, ref_lse, world_size, h_per_rank, head_dim, None, None)

    # Under test: pack with the mask fused in.
    actual = _pack(
        out, lse.clone(), world_size, h_per_rank, head_dim, seq_lens, query_start_loc
    )

    # The packed LSE slots hold halves of an fp32, not meaningful floats, so
    # compare the send buffers bitwise: -inf's high half is a NaN in fp16.
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
        "fused mask is not bit-exact with the eager mask"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seed", range(8))
@requires_accelerator
def test_fused_mask_matches_eager_ragged(dtype, seed):
    """Non-uniform per-request query lengths.

    The uniform-stride cases above never exercise an unequal gap between
    consecutive `query_start_loc` entries, which is what the in-kernel
    boundary search has to get right. MTP with partial acceptance produces
    exactly this: some requests contribute one row, others several, in the
    same batch.
    """
    torch.manual_seed(seed)
    device = current_platform.device_type
    world_size, h_per_rank, head_dim = 8, 2, 512
    num_seqs = 17

    query_lens = torch.randint(1, 5, (num_seqs,), dtype=torch.int32)
    query_start_loc = torch.zeros(num_seqs + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(query_lens, 0)
    # Mix real, empty, and (via padding rows) out-of-range shards.
    seq_lens = torch.randint(0, 2, (num_seqs,), dtype=torch.int32) * 16
    num_rows = int(query_start_loc[-1]) + 3

    query_start_loc = query_start_loc.to(device)
    seq_lens = seq_lens.to(device)
    num_heads = world_size * h_per_rank
    out = torch.randn(num_rows, num_heads, head_dim, device=device, dtype=dtype)
    lse = torch.randn(num_rows, num_heads, device=device, dtype=torch.float32)

    ref_lse = lse.clone()
    mask_dcp_empty_shards_(ref_lse, seq_lens, query_start_loc)
    expected = _pack(out, ref_lse, world_size, h_per_rank, head_dim, None, None)
    actual = _pack(
        out, lse.clone(), world_size, h_per_rank, head_dim, seq_lens, query_start_loc
    )

    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
        f"ragged query_start_loc mismatch: query_lens={query_lens.tolist()}, "
        f"seq_lens={seq_lens.tolist()}"
    )


@requires_accelerator
def test_mask_disabled_is_unmasked():
    """Passing no seq_lens/query_start_loc must leave the LSE untouched."""
    torch.manual_seed(0)
    device = current_platform.device_type
    world_size, h_per_rank, head_dim = 8, 2, 512
    out = torch.randn(
        4, world_size * h_per_rank, head_dim, device=device, dtype=torch.bfloat16
    )
    lse = torch.randn(4, world_size * h_per_rank, device=device, dtype=torch.float32)

    packed = _pack(out, lse, world_size, h_per_rank, head_dim, None, None)
    assert torch.isfinite(packed.float()).all()


def test_eager_mask_handles_rank_with_no_local_sequences():
    """Padded graph rows are all empty when a DCP rank has no sequences."""
    lse = torch.randn(8, 4, dtype=torch.float32)
    seq_lens = torch.empty(0, dtype=torch.int32)
    query_start_loc = torch.tensor([0], dtype=torch.int32)

    mask_dcp_empty_shards_(lse, seq_lens, query_start_loc)

    assert torch.isneginf(lse).all()


@pytest.mark.parametrize("world_size,head_dim", [(3, 64), (2, 192), (3, 80), (6, 96)])
@pytest.mark.parametrize("is_lse_base_on_e", [True, False])
@requires_accelerator
def test_correct_attn_out_non_power_of_two_shapes(
    world_size, head_dim, is_lse_base_on_e
):
    """correct_attn_out must support non-power-of-two DCP world sizes and head dims."""
    import math

    torch.manual_seed(17)
    device = current_platform.device_type
    num_tokens, num_heads = 4, 6

    outputs = torch.randn(
        world_size, num_tokens, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    lses = torch.randn(
        world_size, num_tokens, num_heads, device=device, dtype=torch.float32
    )
    # Row 1 has an empty shard with NaN output; row 2 is completely empty.
    lses[0, 1] = float("-inf")
    outputs[0, 1] = float("nan")
    lses[:, 2] = float("-inf")
    outputs[:, 2] = float("nan")

    # Use one CPTritonContext per rank (preserving Triton specialization on
    # lse_idx=0, 1, and >=2) and call each twice to exercise cached replay.
    combined = torch.zeros(
        num_tokens, num_heads, head_dim, device=device, dtype=torch.float32
    )
    last_lse = None
    for rank in range(world_size):
        ctx = CPTritonContext()
        first_out, first_lse = correct_attn_out(
            outputs[rank].clone(),
            lses,
            cp_rank=rank,
            ctx=ctx,
            is_lse_base_on_e=is_lse_base_on_e,
        )
        replay_out, replay_lse = correct_attn_out(
            outputs[rank].clone(),
            lses,
            cp_rank=rank,
            ctx=ctx,
            is_lse_base_on_e=is_lse_base_on_e,
        )
        assert torch.equal(first_out, replay_out)
        assert torch.equal(first_lse, replay_lse)
        combined += replay_out.float()
        last_lse = replay_lse

    # Exact reference on valid rows (row 0, row 3) and row 1 (skipping rank 0).
    expected_rows_0_3 = _lse_weighted_combine(
        outputs[:, [0, 3]].float(),
        lses[:, [0, 3]],
        is_lse_base_on_e=is_lse_base_on_e,
    )
    torch.testing.assert_close(
        combined[[0, 3]], expected_rows_0_3, atol=2e-2, rtol=2e-2
    )
    expected_row_1 = _lse_weighted_combine(
        outputs[1:, [1]].float(),
        lses[1:, [1]],
        is_lse_base_on_e=is_lse_base_on_e,
    )
    torch.testing.assert_close(combined[[1]], expected_row_1, atol=2e-2, rtol=2e-2)
    assert torch.equal(combined[2], torch.zeros_like(combined[2]))

    # Check returned combined LSE against torch.logsumexp and -inf on all-empty row.
    expected_lse_0_3 = (
        torch.logsumexp(lses[:, [0, 3]], dim=0)
        if is_lse_base_on_e
        else torch.logsumexp(lses[:, [0, 3]] * math.log(2.0), dim=0) / math.log(2.0)
    )
    assert last_lse is not None
    torch.testing.assert_close(
        last_lse[[0, 3]], expected_lse_0_3, atol=1e-4, rtol=1e-4
    )
    assert torch.isneginf(last_lse[2]).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("world_size,head_dim", [(2, 192), (3, 80), (4, 96)])
@pytest.mark.parametrize("is_lse_base_on_e", [True, False])
@requires_accelerator
def test_a2a_pack_and_unpack_combine_non_power_of_two_head_dim(
    dtype, world_size, head_dim, is_lse_base_on_e
):
    """DCP A2A pack and unpack-combine kernels must support non-power-of-two D."""
    import math

    torch.manual_seed(23)
    device = current_platform.device_type
    num_tokens, h_per_rank = 4, 3
    num_heads = world_size * h_per_rank
    lse_pack_dim = _dcp_a2a_lse_pack_dim(dtype)

    # Simulate per-rank partial outputs and LSEs, then pack -> A2A -> unpack.
    rank_outs = torch.randn(
        world_size, num_tokens, num_heads, head_dim, device=device, dtype=dtype
    )
    rank_lses = torch.randn(
        world_size, num_tokens, num_heads, device=device, dtype=torch.float32
    )
    # Empty shard on rank 0 for row 1 (with NaN partial) and all-empty row 2.
    rank_lses[0, 1] = float("-inf")
    rank_outs[0, 1] = float("nan")
    rank_lses[:, 2] = float("-inf")
    rank_outs[:, 2] = float("nan")

    packed = [
        _pack(
            rank_outs[r], rank_lses[r], world_size, h_per_rank, head_dim, None, None
        )
        for r in range(world_size)
    ]
    # Rank 0 receives slice [0] from every sender rank.
    recv = torch.stack([p[0] for p in packed], dim=0).contiguous()
    out = torch.empty(
        (num_tokens, h_per_rank, head_dim), device=device, dtype=dtype
    )
    out_lse = torch.empty(
        (num_tokens, h_per_rank), device=device, dtype=torch.float32
    )
    _dcp_a2a_unpack_combine(
        recv,
        out,
        out_lse,
        head_dim=head_dim,
        lse_pack_dim=lse_pack_dim,
        return_lse=True,
        is_lse_base_on_e=is_lse_base_on_e,
    )

    h_slice = slice(0, h_per_rank)
    expected_0_3 = _lse_weighted_combine(
        rank_outs[:, [0, 3], h_slice].float(),
        rank_lses[:, [0, 3], h_slice],
        is_lse_base_on_e=is_lse_base_on_e,
    )
    torch.testing.assert_close(
        out[[0, 3]].float(), expected_0_3, atol=2e-2, rtol=2e-2
    )
    expected_1 = _lse_weighted_combine(
        rank_outs[1:, [1], h_slice].float(),
        rank_lses[1:, [1], h_slice],
        is_lse_base_on_e=is_lse_base_on_e,
    )
    torch.testing.assert_close(out[[1]].float(), expected_1, atol=2e-2, rtol=2e-2)
    assert torch.equal(out[2], torch.zeros_like(out[2]))

    expected_lse_0_3 = (
        torch.logsumexp(rank_lses[:, [0, 3], h_slice], dim=0)
        if is_lse_base_on_e
        else torch.logsumexp(rank_lses[:, [0, 3], h_slice] * math.log(2.0), dim=0)
        / math.log(2.0)
    )
    torch.testing.assert_close(out_lse[[0, 3]], expected_lse_0_3, atol=1e-4, rtol=1e-4)
    assert torch.isneginf(out_lse[2]).all()
