# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert parallelism load balancer (EPLB) for vLLM.

This module implements the core rearrangement algorithm.

The rearrangement algorithm is adapted from
[DeepSeek EPLB](https://github.com/deepseek-ai/eplb).

Please find at [#12](https://github.com/deepseek-ai/EPLB/issues/12) an example
on how the EPLB algorithm works.
"""

import os

import numpy as np
import torch

from .abstract import AbstractEplbPolicy

# Packing form. The vectorized form is exact (equals the
# per-layer Python loop bitwise; tests/distributed/test_eplb_sync_fast.py).
# Default: the loop (previous path) unless VLLM_EPLB_SYNC_PATH(_CYCLE) selects
# gpu_ordered; VLLM_EPLB_REFERENCE_POLICY=1/0 forces loop/vectorized.
def _reference_packing_default() -> bool:
    forced = os.environ.get("VLLM_EPLB_REFERENCE_POLICY")
    if forced is not None:
        return forced == "1"
    paths = os.environ.get("VLLM_EPLB_SYNC_PATH", "") + "," + os.environ.get(
        "VLLM_EPLB_SYNC_PATH_CYCLE", ""
    )
    return "gpu_ordered" not in paths


REFERENCE_PACKING = _reference_packing_default()


class DefaultEplbPolicy(AbstractEplbPolicy):
    @classmethod
    def balanced_packing(
        cls, weight: np.ndarray, num_packs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack n weighted objects to m packs, such that each bin contains exactly
        n/m objects and the weights of all packs are as balanced as possible.

        Args:
            weight: [X, n], the weight of each item
            num_packs: number of packs

        Returns:
            pack_index: [X, n], the pack index of each item
            rank_in_pack: [X, n], the rank of the item in the pack

        """
        num_layers, num_groups = weight.shape
        assert num_groups % num_packs == 0
        groups_per_pack = num_groups // num_packs

        if groups_per_pack == 1:
            pack_index = np.tile(np.arange(num_groups, dtype=np.int64), (num_layers, 1))
            rank_in_pack = np.zeros_like(pack_index, dtype=np.int64)
            return pack_index, rank_in_pack

        # Sort and get indices in descending order
        indices = np.argsort(-weight, axis=-1)
        if not REFERENCE_PACKING:
            return cls._balanced_packing_layers(weight, indices, num_packs)

        pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
        rank_in_pack = np.full((num_layers, num_groups), -1, dtype=np.int64)

        pack_weights = np.zeros((num_layers, num_packs), dtype=np.float64)
        pack_items = np.zeros((num_layers, num_packs), dtype=np.int64)

        # Run the packing algorithm
        for layer_idx in range(num_layers):
            weights_row = pack_weights[layer_idx]
            items_row = pack_items[layer_idx]

            for group in indices[layer_idx]:
                # Pick the lightest pack; full packs are masked out by inf.
                pack = int(np.argmin(weights_row))

                pack_index[layer_idx, group] = pack
                rank_in_pack[layer_idx, group] = items_row[pack]
                weights_row[pack] += weight[layer_idx, group]
                items_row[pack] += 1
                if items_row[pack] == groups_per_pack:
                    # Mark as unavailable for future selections.
                    weights_row[pack] = np.inf

        return pack_index, rank_in_pack

    @staticmethod
    def _balanced_packing_layers(
        weight: np.ndarray, indices: np.ndarray, num_packs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """`balanced_packing` with the greedy step for every layer at once:
        item position k of every layer is placed in one numpy step. Each layer
        sees the same item order (`indices`), the same float64 pack-weight sums
        in the same order and the same first-minimum tie break, so the result
        equals the per-layer loop exactly."""
        num_layers, num_groups = weight.shape
        groups_per_pack = num_groups // num_packs
        rows = np.arange(num_layers)
        pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
        rank_in_pack = np.full((num_layers, num_groups), -1, dtype=np.int64)
        pack_weights = np.zeros((num_layers, num_packs), dtype=np.float64)
        pack_items = np.zeros((num_layers, num_packs), dtype=np.int64)
        for k in range(num_groups):
            group = indices[:, k]
            pack = np.argmin(pack_weights, axis=1)
            pack_index[rows, group] = pack
            rank_in_pack[rows, group] = pack_items[rows, pack]
            pack_weights[rows, pack] += weight[rows, group]
            pack_items[rows, pack] += 1
            full = pack_items[rows, pack] == groups_per_pack
            if full.any():
                pack_weights[rows[full], pack[full]] = np.inf
        return pack_index, rank_in_pack

    @classmethod
    def replicate_experts(
        cls, weight: np.ndarray, num_phy: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replicate `num_log` experts to `num_phy` replicas, such that the maximum
        load of all replicas is minimized.

        Args:
            weight: [X, num_log]
            num_phy: total number of experts after replication

        Returns:
            phy2log: [X, num_phy], logical expert id of each physical expert
            logcnt: [X, num_log], number of replicas for each logical expert

        """
        n, num_log = weight.shape
        num_redundant = num_phy - num_log
        assert num_redundant >= 0
        phy2log = np.tile(np.arange(num_phy, dtype=np.int64), (n, 1))
        logcnt = np.ones((n, num_log), dtype=np.int64)
        arangen = np.arange(n, dtype=np.int64)
        for i in range(num_log, num_phy):
            redundant_indices = np.argmax(weight / logcnt, axis=-1)
            phy2log[:, i] = redundant_indices
            logcnt[arangen, redundant_indices] += 1
        return phy2log, logcnt

    @classmethod
    def rebalance_experts_hierarchical(
        cls,
        weight: np.ndarray,
        num_physical_experts: int,
        num_groups: int,
        num_nodes: int,
        num_gpus: int,
    ) -> np.ndarray:
        """Parameters
            weight: [num_moe_layers, num_logical_experts]
            num_physical_experts: number of physical experts after replication
            num_groups: number of expert groups
            num_nodes: number of server nodes, where the intra-node network
                (e.g, NVLink) is faster
            num_gpus: number of GPUs, must be a multiple of `num_nodes`

        Returns:
            phy2log: [layers, num_replicas], the expert
                index of each replica

        """
        num_layers, num_logical_experts = weight.shape
        assert num_logical_experts % num_groups == 0
        group_size = num_logical_experts // num_groups
        assert num_groups % num_nodes == 0
        groups_per_node = num_groups // num_nodes
        assert num_gpus % num_nodes == 0
        assert num_physical_experts % num_gpus == 0
        phy_experts_per_gpu = num_physical_experts // num_gpus

        def inverse(perm: np.ndarray) -> np.ndarray:
            inv = np.empty_like(perm)
            row_idx = np.arange(perm.shape[0])[:, None]
            col_idx = np.arange(perm.shape[1], dtype=np.int64)
            inv[row_idx, perm] = col_idx
            return inv

        # Step 1: pack groups to nodes
        tokens_per_group = weight.reshape(num_layers, num_groups, group_size).sum(
            axis=-1
        )
        group_pack_index, group_rank_in_pack = cls.balanced_packing(
            tokens_per_group, num_nodes
        )
        # Map each logical expert into a node-local ordering based on packed groups.
        log2mlog = (
            (
                (group_pack_index * groups_per_node + group_rank_in_pack)[..., None]
                * group_size
            )
            + np.arange(group_size, dtype=np.int64)
        ).reshape(num_layers, num_logical_experts)
        mlog2log = inverse(log2mlog)

        # Step 2: construct redundant experts within nodes
        # Reorder weights into the node-local layout so replication is done per node.
        tokens_per_mlog = np.take_along_axis(weight, mlog2log, axis=1).reshape(
            -1, num_logical_experts // num_nodes
        )
        phy2mlog, mlogcnt = cls.replicate_experts(
            tokens_per_mlog, num_physical_experts // num_nodes
        )

        # Step 3: pack physical_experts to GPUs
        # Effective per-physical load = logical load divided by replica count.
        tokens_per_phy = np.take_along_axis(tokens_per_mlog / mlogcnt, phy2mlog, axis=1)
        pack_index, rank_in_pack = cls.balanced_packing(
            tokens_per_phy, num_gpus // num_nodes
        )
        phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
        pphy2phy = inverse(phy2pphy)

        # Reorder node-local logical indices into the post-packing physical order.
        pphy2mlog = np.take_along_axis(phy2mlog, pphy2phy, axis=1)
        pphy2mlog = (
            pphy2mlog.reshape(num_layers, num_nodes, -1)
            + np.arange(
                0,
                num_logical_experts,
                num_logical_experts // num_nodes,
                dtype=np.int64,
            )[None, :, None]
        ).reshape(num_layers, -1)
        # Map node-local logical indices back to global logical expert ids.
        pphy2log = np.take_along_axis(mlog2log, pphy2mlog, axis=1)
        return pphy2log

    @classmethod
    def preserve_intragpu_slots(
        cls,
        phy2log: np.ndarray,
        num_ranks: int,
        old_phy2log: np.ndarray,
    ) -> np.ndarray:
        """Reorder the new mapping per GPU so that experts that remain on the same GPU
        keep their previous slot positions when possible. Incoming experts to that GPU
        fill any remaining available slots. This is applied only when the number of GPUs
        is unchanged and the slots per GPU remain the same between
        the old and new mappings.
        """
        num_phy_experts = phy2log.shape[1]
        if num_ranks <= 0 or num_phy_experts % num_ranks != 0:
            return phy2log

        # Move to CPU and convert to NumPy for processing
        slots_per_gpu = num_phy_experts // num_ranks
        num_layers = phy2log.shape[0]

        post_phy2log = phy2log.copy()

        for gpu_idx in range(num_ranks):
            start = gpu_idx * slots_per_gpu
            end = start + slots_per_gpu
            # Experts across all layers for this GPU
            old_local = old_phy2log[:, start:end]  # [layers, slots]
            new_local = phy2log[:, start:end]  # [layers, slots]

            used_new_indices = np.zeros((num_layers, slots_per_gpu), dtype=bool)
            preserved_positions = np.zeros((num_layers, slots_per_gpu), dtype=bool)

            # First pass: preserve same-logical experts in their previous slots
            for slot_idx in range(slots_per_gpu):
                # matches: [layers, slots], True where new local experts have
                # the same logical value as the old from 'slot_idx' and not checked yet
                matches = (new_local == old_local[:, slot_idx][:, None]) & (
                    ~used_new_indices
                )
                has_any = matches.any(axis=1)
                if np.any(has_any):
                    first_idx = np.argmax(matches, axis=1)
                    layer_indices = np.nonzero(has_any)[0]
                    matched_new_positions = first_idx[layer_indices]
                    post_phy2log[layer_indices, start + slot_idx] = new_local[
                        layer_indices, matched_new_positions
                    ]
                    used_new_indices[layer_indices, matched_new_positions] = True
                    preserved_positions[layer_indices, slot_idx] = True

            # Second pass: fill remaining slots with remaining new experts
            remaining_mask = ~used_new_indices  # [layers, slots]
            fill_mask = ~preserved_positions  # [layers, slots]
            if remaining_mask.any() and fill_mask.any():
                idx_base = np.tile(np.arange(slots_per_gpu), (num_layers, 1))
                # Sentinel value for unavailable positions.
                large = slots_per_gpu + 1
                # Priorities: keep original index for available spots, set sentinel
                # for unavailable; lower is earlier.
                remaining_priority = np.where(remaining_mask, idx_base, large)
                fill_priority = np.where(fill_mask, idx_base, large)
                # Sort to get ordered indices of available src/dst positions per layer.
                remaining_indices = np.argsort(remaining_priority, axis=1)
                fill_indices = np.argsort(fill_priority, axis=1)
                # Fill count per layer (cannot exceed either side).
                remaining_counts = remaining_mask.sum(axis=1)
                fill_counts = fill_mask.sum(axis=1)
                take_counts = np.minimum(remaining_counts, fill_counts)
                # Assign remaining new experts to remaining slots per layer.
                for layer_idx in range(num_layers):
                    k = int(take_counts[layer_idx])
                    if k <= 0:
                        continue
                    src_pos = remaining_indices[layer_idx, :k]
                    dst_pos = fill_indices[layer_idx, :k]
                    post_phy2log[layer_idx, start + dst_pos] = new_local[
                        layer_idx, src_pos
                    ]

        return post_phy2log

    @staticmethod
    def bounded_moves(
        p2l: np.ndarray,
        load: np.ndarray,
        num_ranks: int,
        budget: int,
        target: float = 0.99,
    ) -> np.ndarray:
        """Migration-bounded rebalance of one layer: start from the current
        placement and repeatedly pair the most- and least-loaded ranks, then
        either swap one expert between them or overwrite a spare replica
        (count >= 2) on the cold rank with the hot rank's hottest expert,
        whichever balances the pair best. At most `budget` physical slots
        change; stops at `target` balancedness (mean / max rank load) or when
        no move helps. Every logical expert keeps at least one replica."""
        p = p2l.astype(np.int64).copy()
        slots = len(p) // num_ranks
        n = len(load)
        changed: set[int] = set()
        while True:
            cnt = np.bincount(p, minlength=n)
            w = load[p] / cnt[p]
            r = w.reshape(num_ranks, slots).sum(1)
            if r.max() <= 0 or r.mean() / r.max() >= target:
                break
            h, c = int(r.argmax()), int(r.argmin())
            hs = slice(h * slots, (h + 1) * slots)
            cs = slice(c * slots, (c + 1) * slots)
            wh, wc = w[hs], w[cs]
            m = np.maximum(
                r[h] - wh[:, None] + wc[None, :], r[c] - wc[None, :] + wh[:, None]
            )
            m[p[hs][:, None] == p[cs][None, :]] = np.inf
            a, b = np.unravel_index(int(np.argmin(m)), m.shape)
            best, move = m[a, b], ("swap", h * slots + int(a), c * slots + int(b))
            hot = h * slots + int(np.argmax(wh))
            for s in range(c * slots, (c + 1) * slots):
                if cnt[p[s]] >= 2 and p[s] != p[hot]:
                    q = p.copy()
                    q[s] = p[hot]
                    cq = np.bincount(q, minlength=n)
                    rq = (load[q] / cq[q]).reshape(num_ranks, slots).sum(1)
                    if max(rq[h], rq[c]) < best and rq.max() <= r.max():
                        best, move = max(rq[h], rq[c]), ("rep", s, hot)
            if not best < r[h]:
                break
            touched = {move[1], move[2]} if move[0] == "swap" else {move[1]}
            if len(changed | touched) > budget:
                break
            changed |= touched
            if move[0] == "swap":
                p[move[1]], p[move[2]] = p[move[2]], p[move[1]]
            else:
                p[move[1]] = p[move[2]]
        return p

    @classmethod
    def rebalance_experts(
        cls,
        weight: torch.Tensor,
        num_replicas: int,
        num_groups: int,
        num_nodes: int,
        num_ranks: int,
        old_global_expert_indices: torch.Tensor | None = None,
        move_budget: int = 0,
    ) -> torch.Tensor:
        """Entry point for expert-parallelism load balancer.

        ``move_budget`` > 0: rebalance incrementally from
        ``old_global_expert_indices``, changing at most this many physical slots
        per layer (``EPLBConfig.resolved_move_budget``).

        Args:
            weight: [layers, num_logical_experts], the load statistics for all
                logical experts
            num_replicas: number of physical experts, must be a multiple of
                `num_gpus`
            num_groups: number of expert groups
            num_nodes: number of server nodes, where the intra-node network
                (e.g, NVLink) is faster
            num_ranks: number of ranks, must be a multiple of `num_nodes`
            old_global_expert_indices: [layers, num_logical_experts], the old global
                expert indices. Used to avoid unnecessary weight copying
                for experts moving within one rank.

        Returns:
        -------
            phy2log: [layers, num_replicas], the expert
                index of each replica

        """
        weight_np = weight.float().cpu().numpy()
        old_phy2log_np = (
            old_global_expert_indices.cpu().numpy()
            if old_global_expert_indices is not None
            else None
        )
        if (
            move_budget > 0
            and old_phy2log_np is not None
            and old_phy2log_np.shape[1] == num_replicas
            and (old_phy2log_np >= 0).all()
        ):
            return torch.from_numpy(
                np.stack(
                    [
                        cls.bounded_moves(o, w, num_ranks, move_budget)
                        for o, w in zip(old_phy2log_np, weight_np)
                    ]
                )
            )

        if num_groups % num_nodes == 0:
            # use hierarchical load-balance policy
            phy2log_np = cls.rebalance_experts_hierarchical(
                weight_np, num_replicas, num_groups, num_nodes, num_ranks
            )
        else:
            # use global load-balance policy
            phy2log_np = cls.rebalance_experts_hierarchical(
                weight_np, num_replicas, 1, 1, num_ranks
            )

        # Optional postprocessing to preserve slots for experts moving
        # within the same GPU
        # Only apply when the number of GPUs and slots per GPU remain unchanged.
        # Helps to avoid unnecessary weight copying when experts move
        # within the same GPU.
        if old_phy2log_np is not None:
            phy2log_np = cls.preserve_intragpu_slots(
                phy2log_np, num_ranks, old_phy2log_np
            )

        phy2log = torch.from_numpy(phy2log_np)
        return phy2log
