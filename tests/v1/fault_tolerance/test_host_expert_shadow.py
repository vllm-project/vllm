# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for `HostExpertShadow` zero-disk-reload FT expert recovery."""

from __future__ import annotations

import multiprocessing as mp
import socket
from types import SimpleNamespace

import torch

from vllm.distributed import (
    stateless_destroy_torch_distributed_process_group,
    stateless_init_torch_distributed_process_group,
)
from vllm.v1.worker.sentinel.eplb_redistribute import (
    mark_dead_expert_slots_inplace,
    redistribute_expert_placement,
)
from vllm.v1.worker.sentinel.gpu_worker_sentinel import WorkerSentinel
from vllm.v1.worker.sentinel.host_expert_shadow import (
    HostExpertShadow,
    compute_local_reassigned_slots,
    partner_rank_for,
)


def _make_fake_nvfp4_model_weights(
    num_layers: int,
    num_logical: int,
    p2l: torch.Tensor,
    ep_rank: int,
    num_local: int,
) -> tuple[list[list[torch.Tensor]], dict[tuple[int, int], list[torch.Tensor]]]:
    """Build deterministic multi-dtype (uint8 FP4x2 + uint8 scale + fp32 alpha)
    per-expert tensors matching `model.expert_weights` layout."""
    truth: dict[tuple[int, int], list[torch.Tensor]] = {}
    for layer_idx in range(num_layers):
        for expert_id in range(num_logical):
            gen = torch.Generator().manual_seed(layer_idx * 10000 + expert_id)
            w13 = torch.randint(0, 255, (16, 32), dtype=torch.uint8, generator=gen)
            w13_s = torch.randint(1, 250, (16, 4), dtype=torch.uint8, generator=gen)
            alpha = torch.randn((1,), dtype=torch.float32, generator=gen)
            truth[(layer_idx, expert_id)] = [w13, w13_s, alpha]

    start = ep_rank * num_local
    end = start + num_local
    local_weights: list[list[torch.Tensor]] = []
    for layer_idx in range(num_layers):
        slots = p2l[layer_idx, start:end].tolist()
        w13_l = torch.stack([truth[(layer_idx, e)][0].clone() for e in slots], dim=0)
        w13s_l = torch.stack([truth[(layer_idx, e)][1].clone() for e in slots], dim=0)
        alpha_l = torch.stack([truth[(layer_idx, e)][2].clone() for e in slots], dim=0)
        local_weights.append([w13_l, w13s_l, alpha_l])
    return local_weights, truth


def test_partner_rank_crosses_half_boundary():
    assert [partner_rank_for(r, 8) for r in range(8)] == [4, 5, 6, 7, 0, 1, 2, 3]
    assert [partner_rank_for(r, 4) for r in range(4)] == [2, 3, 0, 1]
    assert partner_rank_for(0, 1) == 0


def test_local_shadow_bit_exact_restore_after_redistribute():
    """Kill rank 3 in EP4, run real `eplb_redistribute`, and verify local H2D
    restores every reassigned slot bit-exactly with zero uncovered pairs."""
    num_layers, num_logical, ep_world, num_local = 4, 8, 4, 3
    base_row = [0, 1, 0, 2, 3, 1, 4, 5, 2, 6, 7, 3]
    p2l = torch.tensor([base_row[:] for _ in range(num_layers)], dtype=torch.int64)

    all_rank_weights = []
    truth: dict[tuple[int, int], list[torch.Tensor]] = {}
    for rank in range(ep_world):
        lw, truth = _make_fake_nvfp4_model_weights(
            num_layers, num_logical, p2l, rank, num_local
        )
        all_rank_weights.append(lw)

    shadow_r0 = HostExpertShadow(ep_rank=0, ep_world_size=ep_world, pin_memory=False)
    for src_rank in range(ep_world):
        shadow_r0.capture_local_experts(
            all_rank_weights[src_rank], p2l, source_ep_rank=src_rank
        )
    assert shadow_r0.is_captured
    assert shadow_r0.total_bytes > 0

    mark_dead_expert_slots_inplace(p2l, dead_ep_ranks={3}, num_local_experts=num_local)
    reassignments = redistribute_expert_placement(p2l, num_logical, num_local)
    assert len(reassignments) == num_layers * 2

    uncovered, stats = shadow_r0.restore_reassigned_experts(
        all_rank_weights[0], p2l, reassignments
    )
    assert uncovered == set()
    assert stats.restored_local_h2d > 0

    for layer_idx in range(num_layers):
        for slot in range(num_local):
            lid = int(p2l[layer_idx, slot].item())
            for t_idx in range(3):
                assert torch.equal(
                    all_rank_weights[0][layer_idx][t_idx][slot],
                    truth[(layer_idx, lid)][t_idx],
                )


def test_partial_shadow_fails_closed_to_disk_fallback():
    """Tight host RAM cap must return uncovered pairs for fail-closed disk fallback."""
    num_layers, num_logical, ep_world, num_local = 2, 8, 4, 3
    base_row = [0, 1, 0, 2, 3, 1, 4, 5, 2, 6, 7, 3]
    p2l = torch.tensor([base_row[:] for _ in range(num_layers)], dtype=torch.int64)

    r0_w, _ = _make_fake_nvfp4_model_weights(num_layers, num_logical, p2l, 0, num_local)
    r3_w, _ = _make_fake_nvfp4_model_weights(num_layers, num_logical, p2l, 3, num_local)

    one_exp_bytes = sum((t.numel() // t.shape[0]) * t.element_size() for t in r3_w[0])
    shadow = HostExpertShadow(
        ep_rank=0,
        ep_world_size=ep_world,
        pin_memory=False,
        max_bytes_per_worker=one_exp_bytes,
    )
    assert shadow.capture_local_experts(r3_w, p2l, source_ep_rank=3) == 1

    mark_dead_expert_slots_inplace(p2l, dead_ep_ranks={3}, num_local_experts=num_local)
    reassignments = redistribute_expert_placement(p2l, num_logical, num_local)
    targets_r0 = compute_local_reassigned_slots(p2l, reassignments, 0, num_local)
    uncovered, stats = shadow.restore_reassigned_experts(r0_w, p2l, reassignments)

    assert stats.restored_local_h2d + stats.uncovered_disk_fallback == len(targets_r0)
    assert len(uncovered) > 0


def test_eplb_rebalance_invariance_and_invalidation():
    """Shadow remains valid across EPLB slot permutations and clears cleanly on
    weight updates."""
    num_layers, num_logical, ep_world, num_local = 2, 8, 4, 3
    p2l_init = torch.tensor(
        [[0, 1, 0, 2, 3, 1, 4, 5, 2, 6, 7, 3]] * num_layers, dtype=torch.int64
    )
    r3_w, truth = _make_fake_nvfp4_model_weights(
        num_layers, num_logical, p2l_init, 3, num_local
    )
    shadow = HostExpertShadow(ep_rank=0, ep_world_size=ep_world, pin_memory=False)
    shadow.capture_local_experts(r3_w, p2l_init, source_ep_rank=3)

    p2l_post = torch.tensor(
        [[1, 0, 6, 2, 3, 1, 4, 5, 2, -1, -1, -1]] * num_layers, dtype=torch.int64
    )
    r0_w, _ = _make_fake_nvfp4_model_weights(
        num_layers, num_logical, p2l_init, 0, num_local
    )
    uncovered, stats = shadow.restore_reassigned_experts(
        r0_w, p2l_post, {(0, 6), (1, 6)}
    )
    assert uncovered == set()
    assert stats.restored_local_h2d == 2
    for layer_idx in range(num_layers):
        for t_idx in range(3):
            assert torch.equal(r0_w[layer_idx][t_idx][2], truth[(layer_idx, 6)][t_idx])

    sentinel = WorkerSentinel.__new__(WorkerSentinel)
    sentinel.host_expert_shadow = shadow
    sentinel.invalidate_host_expert_shadow()
    assert sentinel.host_expert_shadow is None
    assert not shadow.is_captured
    assert shadow.total_bytes == 0


def test_tp_gt_1_skips_host_shadow_capture():
    """TP > 1 must skip shadow capture cleanly and fall back to disk reload."""
    sentinel = WorkerSentinel.__new__(WorkerSentinel)
    sentinel.host_expert_shadow = None
    sentinel.worker = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2)
    )
    assert sentinel.capture_host_expert_shadow() == 0
    assert sentinel.host_expert_shadow is None


def _gloo_peer_restore_worker(
    surv_idx: int,
    ep_rank: int,
    port: int,
    result_queue: mp.Queue,
) -> None:
    """Surviving worker (ranks 0, 1, 2 after rank 3 dies) running real stateless
    Gloo peer-shadow restore: rank 1 holds dead rank 3's partner shadow and
    transfers reassigned slices to ranks 0 and 2."""
    num_layers, num_logical, ep_world, num_local = 3, 8, 4, 3
    base_row = [0, 1, 0, 2, 3, 1, 4, 5, 2, 6, 7, 3]
    p2l_init = torch.tensor([base_row[:] for _ in range(num_layers)], dtype=torch.int64)

    my_weights, truth = _make_fake_nvfp4_model_weights(
        num_layers, num_logical, p2l_init, ep_rank, num_local
    )
    partner = partner_rank_for(ep_rank, ep_world)
    partner_weights, _ = _make_fake_nvfp4_model_weights(
        num_layers, num_logical, p2l_init, partner, num_local
    )

    # Each rank shadows ONLY its cross-half partner (rank 1 shadows dead rank 3!).
    shadow = HostExpertShadow(ep_rank=ep_rank, ep_world_size=ep_world, pin_memory=False)
    shadow.capture_local_experts(partner_weights, p2l_init, source_ep_rank=partner)

    p2l = p2l_init.clone()
    mark_dead_expert_slots_inplace(p2l, dead_ep_ranks={3}, num_local_experts=num_local)
    reassignments = redistribute_expert_placement(p2l, num_logical, num_local)

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, surv_idx, 3, backend="gloo"
    )
    try:
        uncovered, stats = shadow.restore_reassigned_experts(
            my_weights,
            p2l,
            reassignments,
            surviving_ep_cpu_group=pg,
            alive_ep_ranks=[0, 1, 2],
        )
        start = ep_rank * num_local
        all_exact = True
        for layer_idx in range(num_layers):
            for slot in range(num_local):
                lid = int(p2l[layer_idx, start + slot].item())
                for t_idx in range(3):
                    if not torch.equal(
                        my_weights[layer_idx][t_idx][slot],
                        truth[(layer_idx, lid)][t_idx],
                    ):
                        all_exact = False
        result_queue.put(
            (
                ep_rank,
                len(uncovered),
                stats.restored_local_h2d,
                stats.restored_peer_p2p,
                all_exact,
            )
        )
    finally:
        stateless_destroy_torch_distributed_process_group(pg)


def test_multiprocess_gloo_peer_restore_after_rank_loss():
    """End-to-end 3-process stateless-Gloo peer restore after rank 3 dies:
    rank 1 (partner of dead rank 3) serves reassigned weights to ranks 0 and 2."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_gloo_peer_restore_worker, args=(idx, ep_r, port, q))
        for idx, ep_r in enumerate([0, 1, 2])
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"

    results = dict((r[0], r[1:]) for r in [q.get(timeout=5) for _ in range(3)])
    assert set(results.keys()) == {0, 1, 2}
    total_peer = 0
    for ep_rank, (n_uncov, _n_local, n_peer, all_exact) in results.items():
        assert n_uncov == 0, f"rank {ep_rank} had {n_uncov} uncovered experts"
        assert all_exact, f"rank {ep_rank} restored weights were not bit-exact"
        total_peer += n_peer
    assert total_peer > 0, "Expected cross-rank peer transfers from partner rank 1"
