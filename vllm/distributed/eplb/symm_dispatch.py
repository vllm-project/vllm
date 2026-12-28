# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Symmetric-memory split routing for MegaMoE prefill."""

import torch

import vllm.envs as envs
from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
from vllm.platforms import current_platform


def pack_split_route_cfg(
    pairs: torch.Tensor,
    num_ranks: int,
    rank_idx: int,
    max_splits: int,
    *,
    min_tile_gain: int = 0,
) -> torch.Tensor:
    """Pack identical routes and primary-first split metadata on every rank."""
    routes, edges = [], []
    free = set(range(len(pairs) + max_splits))
    for primary, spare in pairs.tolist():
        free.remove(primary)
        if spare < 0:
            routes.append(primary | (primary << 9))
        else:
            free.remove(spare)
            left, right = sorted((primary, spare))
            edge = left | (right << 9)
            # Routes carry a one-based split index, edges the primary side.
            routes.append(edge | ((len(edges) + 1) << 18))
            edges.append(edge | ((primary == right) << 18))
    edges.extend(slot | (511 << 9) for slot in sorted(free))
    edges[0] |= min_tile_gain << 24
    return torch.tensor(routes + edges, device="cpu", dtype=torch.uint32).view(
        torch.int32
    )


class SymmSplitDispatch:
    """One stream and alternating pair of peer mailboxes shared across layers."""

    @classmethod
    def create(cls, rank: int, device: torch.device) -> "SymmSplitDispatch | None":
        from vllm.utils.deep_gemm import get_num_sms

        ep = get_ep_group()
        ops = torch.ops._moe_C
        supported = (
            device.type == "cuda"
            and device.index == rank == ep.rank_in_group
            and (get_dp_group().world_size, ep.world_size, get_tp_group().world_size)
            == (8, 8, 1)
            and envs.VLLM_MOE_SKIP_PADDING
            and current_platform.is_device_capability(100, device_id=rank)
            and hasattr(ops, "eplb_symm_split_dispatch")
            and hasattr(ops, "eplb_symm_split_check_peers")
            and get_num_sms() == 148
            and ops.eplb_symm_split_check_peers()
        )
        # A partial bind would strand other ranks in rendezvous or polling.
        votes = torch.tensor([int(supported)], device="cpu", dtype=torch.int32)
        ep.cpu_all_reduce_(votes)
        return cls(rank, device) if votes.item() == ep.world_size else None

    def __init__(self, rank: int, device: torch.device):
        import torch.distributed._symmetric_memory as symm

        ep = get_ep_group()
        self.rank = rank
        self.buf = symm.empty(12416, device=device, dtype=torch.uint8)
        self.handle = symm.rendezvous(self.buf, ep.device_group)
        self.peers = torch.tensor(
            self.handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.seq = torch.zeros(1, dtype=torch.uint64, device=device)
        self.scratch = torch.zeros(58288, dtype=torch.int32, device=device)
        self.private_ids = torch.empty((8192, 6), dtype=torch.int64, device=device)
        self.side = torch.cuda.Stream(priority=-1)
        self.fork = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.buf.zero_()
        torch.cuda.current_stream().synchronize()
        torch.distributed.barrier(group=ep.cpu_group)

    def dispatch(
        self,
        ids: torch.Tensor,
        is_padding: torch.Tensor,
        cfg: torch.Tensor,
        out_ids: torch.Tensor,
    ) -> torch.cuda.Stream:
        main = torch.cuda.current_stream()
        self.fork.record(main)
        with torch.cuda.stream(self.side):
            self.side.wait_event(self.fork)
            torch.ops._moe_C.eplb_symm_split_dispatch(
                ids,
                is_padding,
                cfg,
                out_ids,
                self.peers,
                self.seq,
                self.scratch,
                self.rank,
            )
            self.done.record(self.side)
        return main
