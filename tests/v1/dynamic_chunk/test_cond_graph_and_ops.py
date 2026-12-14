# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU tests for dual-clock compaction, KV metadata gather, and conditional graphs."""

import pytest
import torch

from vllm.v1.worker.gpu.dynamic_chunk.cond_graph import ConditionalMacroGraph
from vllm.v1.worker.gpu.dynamic_chunk.ops import (
    age_priority_compact,
    fused_exact_rmsnorm,
    fused_qk_neox_rope,
    gather_group_kv_metadata,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton/graph tests"
)


def test_age_priority_compact_orders_oldest_stalled_first() -> None:
    device = torch.device("cuda")
    b_bkt, cap, block_size, max_blks = 8, 2, 16, 4
    active_slots = torch.tensor(
        [0, 1, 2, 3, 4, 5, -1, -1], device=device, dtype=torch.int32
    )
    stalled = torch.tensor(
        [False, True, True, True, False, True, False, False], device=device
    )
    wait_age = torch.tensor([0, 2, 7, 5, 0, 7, 0, 0], device=device, dtype=torch.int32)
    chunk_lens = torch.tensor(
        [0, 10, 20, 30, 0, 40, 0, 0], device=device, dtype=torch.int32
    )
    src_bt = torch.arange(8 * max_blks, device=device, dtype=torch.int32).view(
        8, max_blks
    )

    out_slots = torch.full((cap,), -1, device=device, dtype=torch.int32)
    out_pos = torch.zeros((cap,), device=device, dtype=torch.int32)
    out_seq = torch.zeros((cap,), device=device, dtype=torch.int32)
    out_smap = torch.full((cap,), -1, device=device, dtype=torch.int64)
    out_bt = torch.zeros((cap, max_blks), device=device, dtype=torch.int32)
    due_count = torch.zeros((1,), device=device, dtype=torch.int32)

    age_priority_compact(
        active_slots,
        b_bkt,
        stalled,
        wait_age,
        chunk_lens,
        src_bt,
        block_size,
        cap,
        out_slots,
        out_pos,
        out_seq,
        out_smap,
        out_bt,
        due_count,
        use_age_priority=True,
    )

    assert int(due_count.item()) == 4
    # Slots 2 and 5 both have max age 7; ties break by lower batch index (2 before 5).
    assert out_slots.tolist() == [2, 5]
    assert out_pos.tolist() == [20, 40]
    assert out_seq.tolist() == [21, 41]
    assert bool(stalled[2].item()) is False
    assert bool(stalled[5].item()) is False
    assert bool(stalled[1].item()) is True
    assert bool(stalled[3].item()) is True
    assert int(chunk_lens[2].item()) == 21
    assert int(chunk_lens[5].item()) == 41
    assert int(wait_age[1].item()) == 3
    assert int(wait_age[3].item()) == 6

    # Verify secondary KV group gather matches expected physical slots.
    src_bt2 = src_bt + 100
    out_smap2 = torch.full((cap,), -1, device=device, dtype=torch.int64)
    out_bt2 = torch.zeros((cap, max_blks), device=device, dtype=torch.int32)
    gather_group_kv_metadata(
        out_slots, out_pos, out_seq, src_bt2, out_smap2, out_bt2, block_size
    )
    # Only the active block prefix ceil(seqlen / block_size) is gathered per row.
    torch.testing.assert_close(out_bt2[0, :2], src_bt2[2, :2])
    torch.testing.assert_close(out_bt2[1, :3], src_bt2[5, :3])
    expected_smap2 = torch.tensor(
        [
            int(src_bt2[2, 20 // block_size].item()) * block_size + (20 % block_size),
            int(src_bt2[5, 40 // block_size].item()) * block_size + (40 % block_size),
        ],
        device=device,
        dtype=torch.int64,
    )
    torch.testing.assert_close(out_smap2, expected_smap2)


def test_fused_exact_rmsnorm_and_qk_neox_rope_match_reference() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn((16, 128), device=device, dtype=torch.bfloat16)
    w = torch.randn((128,), device=device, dtype=torch.bfloat16)
    eps = 1e-6

    out = fused_exact_rmsnorm(x, w, eps)
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    q = torch.randn((8, 4, 64), device=device, dtype=torch.bfloat16)
    k = torch.randn((8, 2, 64), device=device, dtype=torch.bfloat16)
    pos = torch.tensor([0, 3, 5, 1, 7, 2, 4, 6], device=device, dtype=torch.int32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device).float() / 64.0))
    angles = torch.arange(16, device=device).float()[:, None] * inv_freq[None, :]
    cos = torch.cos(angles).to(torch.float32)
    sin = torch.sin(angles).to(torch.float32)

    q_out, k_out = fused_qk_neox_rope(
        q.clone(), k.clone(), cos[pos.long()], sin[pos.long()], ro_half=32
    )

    def _ref_rope(t: torch.Tensor) -> torch.Tensor:
        c = cos[pos.long()][:, None, :]
        s = sin[pos.long()][:, None, :]
        t1, t2 = t[..., :32].float(), t[..., 32:].float()
        return torch.cat([t1 * c - t2 * s, t2 * c + t1 * s], dim=-1).to(t.dtype)

    torch.testing.assert_close(q_out, _ref_rope(q), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, _ref_rope(k), atol=2e-2, rtol=2e-2)


def test_conditional_macro_graph_while_and_if_dispatch() -> None:
    if not hasattr(torch.cuda.CUDAGraph, "begin_capture_to_while_node"):
        pytest.skip("PyTorch CUDA graph conditional-node API not available")

    device = torch.device("cuda")
    b_bkt = 4
    active_slots = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)
    step_out_counts = torch.zeros((b_bkt,), device=device, dtype=torch.int32)
    stalled = torch.zeros((b_bkt,), device=device, dtype=torch.bool)
    finished = torch.zeros((b_bkt,), device=device, dtype=torch.bool)
    wait_age = torch.zeros((b_bkt,), device=device, dtype=torch.int32)

    tick_counter = torch.zeros((1,), device=device, dtype=torch.int32)
    branch_hits = torch.zeros((2,), device=device, dtype=torch.int32)

    def _local_tick() -> None:
        tick_counter.add_(1)
        # Mark slot 0 stalled on tick 2 and slot 1 stalled on tick 3.
        stalled[0] = stalled[0] | (tick_counter[0] >= 2)
        stalled[1] = stalled[1] | (tick_counter[0] >= 3)

    def _global_branch(cap: int) -> None:
        idx = 0 if cap == 2 else 1
        branch_hits[idx].add_(1)
        stalled.zero_()

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle()
    cg = ConditionalMacroGraph(
        b_bkt=b_bkt,
        branch_caps=(2, 4),
        active_slots_buf=active_slots,
        step_out_counts=step_out_counts,
        stalled=stalled,
        finished=finished,
        wait_age=wait_age,
        local_tick_fn=_local_tick,
        global_branch_fn=_global_branch,
        graph_pool=graph_pool,
        stream=stream,
        use_while=True,
    )

    # Reset state and replay with K=2, tau_max=6: should run 3 local ticks then hit
    # branch cap=2.
    tick_counter.zero_()
    branch_hits.zero_()
    stalled.zero_()
    wait_age.zero_()
    with torch.cuda.stream(stream):
        cg.replay(k_thr=2, tau_max=6, age_max=12, cap_max=4, flush_on_tau=False)
    torch.accelerator.synchronize()

    assert int(tick_counter.item()) == 3
    assert branch_hits.tolist() == [1, 0]
    assert not bool(stalled.any().item())
