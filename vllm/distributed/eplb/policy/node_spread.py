# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB policy that spreads the replicas of each expert over nodes."""

import numpy as np
import torch

from .abstract import EplbStats
from .default import DefaultEplbPolicy


class NodeSpreadEplbPolicy(DefaultEplbPolicy):
    """Default replica counts, with each expert's replicas spread over nodes.

    Meant for `replica_locality="node"`, where tokens use a replica on their
    own node when there is one. No node gets a second replica of an expert
    before every node has one, and replicas are packed by the load they get
    under node-local routing. Expert groups are not kept on one node. Nodes
    are assumed to hold contiguous ranks, as in the default policy.
    """

    @classmethod
    def spread_replicas(
        cls,
        weight: np.ndarray,
        num_replicas: int,
        num_nodes: int,
        num_gpus: int,
    ) -> np.ndarray:
        """Place `num_replicas` replicas of the `weight` experts on GPUs.

        Args:
            weight: `[layers, num_logical_experts]`
            num_replicas: number of physical experts
            num_nodes: number of nodes
            num_gpus: number of GPUs, a multiple of `num_nodes`

        Returns:
            phy2log: `[layers, num_replicas]`, the expert index of each replica

        """
        num_layers, num_logical = weight.shape
        slots_per_node = num_replicas // num_nodes
        gpus_per_node = num_gpus // num_nodes
        slots_per_gpu = num_replicas // num_gpus
        _, logcnt = cls.replicate_experts(weight, num_replicas)
        layers = np.arange(num_layers)
        # Lexicographic costs: count first, then load (at most the row total).
        scale = weight.sum(axis=1, keepdims=True) + 1.0

        # Step 1: assign replicas to nodes, hottest expert first. Each new
        # replica goes to the node holding the fewest replicas of the expert,
        # then the least loaded one.
        node_load = np.zeros((num_layers, num_nodes))
        node_fill = np.zeros((num_layers, num_nodes), dtype=np.int64)
        rep_expert = np.empty((num_layers, num_replicas), dtype=np.int64)
        rep_node = np.empty((num_layers, num_replicas), dtype=np.int64)
        rep_load = np.empty((num_layers, num_replicas))
        cursor = np.zeros(num_layers, dtype=np.int64)
        for expert in np.argsort(-weight, axis=1, kind="stable").T:
            cnt = logcnt[layers, expert]
            w = weight[layers, expert]
            holders = np.zeros((num_layers, num_nodes), dtype=np.int64)
            first = cursor.copy()
            for r in range(int(cnt.max())):
                active = layers[cnt > r]
                cost = holders * scale + node_load
                cost[node_fill >= slots_per_node] = np.inf
                node = np.argmin(cost, axis=1)[active]
                holders[active, node] += 1
                node_fill[active, node] += 1
                rep_expert[active, cursor[active]] = expert[active]
                rep_node[active, cursor[active]] = node
                cursor[active] += 1
            # Tokens of a node without a replica hash over all replicas.
            uncovered = w * (holders == 0).sum(axis=1) / num_nodes / cnt
            per_rep = w[:, None] / num_nodes / np.maximum(holders, 1)
            per_rep = np.where(holders > 0, per_rep + uncovered[:, None], 0.0)
            node_load += per_rep * holders
            for r in range(int(cnt.max())):
                active = layers[cnt > r]
                idx = first[active] + r
                rep_load[active, idx] = per_rep[active, rep_node[active, idx]]

        # Step 2: within each node, pack its replicas onto GPUs, heaviest
        # first, onto the least loaded GPU that lacks the expert if possible.
        order = np.lexsort((-rep_load, rep_node), axis=-1)
        rows = num_layers * num_nodes
        experts = np.take_along_axis(rep_expert, order, axis=1).reshape(rows, -1)
        loads = np.take_along_axis(rep_load, order, axis=1).reshape(rows, -1)
        row_scale = np.repeat(scale, num_nodes, axis=0)
        row_idx = np.arange(rows)
        gpu_load = np.zeros((rows, gpus_per_node))
        gpu_fill = np.zeros((rows, gpus_per_node), dtype=np.int64)
        gpu_has = np.zeros((rows, gpus_per_node, num_logical), dtype=bool)
        node_phy2log = np.empty((rows, slots_per_node), dtype=np.int64)
        for i in range(slots_per_node):
            expert = experts[:, i]
            cost = gpu_has[row_idx, :, expert] * row_scale + gpu_load
            cost[gpu_fill >= slots_per_gpu] = np.inf
            gpu = np.argmin(cost, axis=1)
            node_phy2log[row_idx, gpu * slots_per_gpu + gpu_fill[row_idx, gpu]] = expert
            gpu_load[row_idx, gpu] += loads[:, i]
            gpu_fill[row_idx, gpu] += 1
            gpu_has[row_idx, gpu, expert] = True
        return node_phy2log.reshape(num_layers, num_replicas)

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Spread replicas over nodes and preserve local slots."""
        if stats.num_nodes <= 1:
            return super().rebalance_experts(stats, old_global_expert_indices)
        phy2log = self.spread_replicas(
            stats.global_expert_load_window.float().cpu().numpy(),
            stats.num_replicas,
            stats.num_nodes,
            stats.num_gpus,
        )
        if old_global_expert_indices is not None:
            phy2log = self.preserve_intragpu_slots(
                phy2log, stats.num_gpus, old_global_expert_indices.cpu().numpy()
            )
        return torch.from_numpy(phy2log)
