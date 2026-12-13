# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import threading
from collections import defaultdict
from collections.abc import Callable, Generator
from dataclasses import replace
from functools import partial

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def should_split(node: torch.fx.Node, splitting_ops: list[str]) -> bool:
    """Check if a node should be split for dynamo graph partition.
    It operates on dynamo graph, so the node.target can be anything.
    We need to check and split only on OpOverload and OpOverloadPacket.
    """
    if node.op != "call_function":
        return False

    target = node.target

    if isinstance(target, torch._ops.OpOverloadPacket):
        # Example: "aten::add"
        return target._qualified_op_name in splitting_ops

    if isinstance(target, torch._ops.OpOverload):
        # Example: "aten::add"
        packet_name = target.name()

        # Example: "aten::add.default"
        op_overload_name = f"{packet_name}.{target._overloadname}"
        return op_overload_name in splitting_ops or packet_name in splitting_ops

    return False


def _group_nodes_within_graph_partitions(
    scheduler: torch._inductor.scheduler.Scheduler,
    orig_group_fn: Callable[
        [torch._inductor.scheduler.Scheduler],
        list[list[torch._inductor.scheduler.BaseSchedulerNode]],
    ],
) -> list[list[torch._inductor.scheduler.BaseSchedulerNode]]:
    """Split Inductor's combo groups at the scheduler's partition boundaries."""
    from torch._inductor import config

    groups = orig_group_fn(scheduler)
    if not config.graph_partition or not groups:
        return groups

    node_to_partition = {}
    skip_cudagraph = True
    partition_id = 0
    for idx, node in enumerate(scheduler.nodes):
        node_should_partition = scheduler.should_partition(node) is not None
        if idx > 0 and skip_cudagraph != node_should_partition:
            partition_id += 1
        skip_cudagraph = node_should_partition
        node_to_partition[node] = partition_id

    if partition_id == 0:
        return groups

    result = []
    for group in groups:
        subgroups = defaultdict(list)
        for node in group:
            subgroups[node_to_partition.get(node, ("unmapped", id(node)))].append(node)
        result.extend(subgroups.values())
    return result


def _unwrap_non_owning_owner(
    scheduler: torch._inductor.scheduler.Scheduler, buf_name: str
) -> str | None:
    """Resolve a NonOwningLayout output to its backing buffer name."""
    from torch._inductor import ir

    cur = buf_name
    seen = {cur}
    while True:
        sbuf = scheduler.name_to_buf.get(cur)
        if sbuf is None or sbuf.node is None:
            break
        layout = sbuf.node.get_output_spec()
        if not isinstance(layout, ir.NonOwningLayout):
            break
        target = layout.view
        while isinstance(target, (ir.BaseView, ir.MutableBox)):
            target = (
                target.unwrap_view() if isinstance(target, ir.BaseView) else target.data
            )
        if not isinstance(target, ir.Buffer):
            break
        target_name = target.get_name()
        next_name = scheduler.mutation_real_name.get(target_name, target_name)
        if next_name in seen:
            break
        seen.add(next_name)
        cur = next_name

    return cur if cur != buf_name else None


def _propagate_cross_partition_non_owning_owners(
    scheduler: torch._inductor.scheduler.Scheduler,
    partitions: list[torch._inductor.scheduler.PartitionType],
    signatures: list[torch._inductor.ir.GraphPartitionSignature],
) -> list[torch._inductor.ir.GraphPartitionSignature]:
    """Pass shared backing buffers between partitions that touch them."""
    from torch._inductor import ir
    from torch._inductor.dependencies import WeakDep
    from torch._inductor.virtualized import V

    if len(partitions) <= 1:
        return signatures

    name_to_node = scheduler.get_name_to_nodes()
    graph_inputs = set(V.graph.graph_inputs)
    constants = set(V.graph.constants)
    removed = set(V.graph.removed_buffers)
    partition_outputs = [
        [name for node in partition for name in node.outputs_by_name]
        for partition in partitions
    ]
    view_to_owner = {}
    for out_names in partition_outputs:
        for name in out_names:
            if name in removed:
                continue
            owner = _unwrap_non_owning_owner(scheduler, name)
            if (
                owner is not None
                and owner not in graph_inputs
                and owner not in constants
                and owner not in removed
                and owner in name_to_node
                and not isinstance(name_to_node[owner].get_output_spec(), ir.NoneLayout)
            ):
                view_to_owner[name] = owner

    non_owning_owners = set(view_to_owner.values())
    if not non_owning_owners:
        return signatures

    allocating_parts: dict[str, list[int]] = defaultdict(list)
    touching_parts: dict[str, list[int]] = defaultdict(list)
    real_names = scheduler.mutation_real_name
    for idx, partition in enumerate(partitions):
        out_names = partition_outputs[idx]
        allocated = non_owning_owners.intersection(out_names)
        allocated.update(
            view_to_owner[name] for name in out_names if name in view_to_owner
        )
        for owner in allocated:
            allocating_parts[owner].append(idx)

        touched = allocated | {
            real_names.get(name, name) for name in signatures[idx].input_nodes
        }
        for node in partition:
            touched.update(real_names.get(name, name) for name in node.last_usage)
            touched.update(
                real_names.get(dep.name, dep.name)
                for dep in node.read_writes.reads | node.read_writes.writes
                if not isinstance(dep, WeakDep)
            )
        for owner in sorted(non_owning_owners & touched):
            touching_parts[owner].append(idx)

    graph_outputs = {real_names.get(name, name) for name in V.graph.get_output_names()}
    output_names = [
        {node.get_name() for node in sig.output_nodes} for sig in signatures
    ]
    updated_inputs = set()
    for owner, parts in touching_parts.items():
        if not allocating_parts[owner]:
            continue
        first = allocating_parts[owner][0]
        later = [idx for idx in parts if idx > first]
        if not later:
            continue

        owner_node = name_to_node[owner]
        last_part = later[-1]
        for idx in (first, *later):
            sig = signatures[idx]
            needed_after = idx < last_part or owner in graph_outputs

            for node in partitions[idx]:
                last_usage = node.last_usage
                if any(real_names.get(name, name) == owner for name in last_usage):
                    node.last_usage = type(last_usage)(
                        name
                        for name in last_usage
                        if real_names.get(name, name) != owner
                    )

            if idx != first:
                if owner not in sig.input_nodes:
                    updated_inputs.add(idx)
                sig.input_nodes[owner] = owner_node
                sig.input_deallocation[owner] = not needed_after

            if needed_after:
                if owner not in output_names[idx]:
                    sig.output_nodes.append(owner_node)
                    output_names[idx].add(owner)
            else:
                dead_outputs = {
                    name
                    for name in output_names[idx]
                    if name == owner or real_names.get(name, name) == owner
                }
                if dead_outputs:
                    sig.output_nodes[:] = [
                        node
                        for node in sig.output_nodes
                        if node.get_name() not in dead_outputs
                    ]
                    output_names[idx].difference_update(dead_outputs)

    for idx in sorted(updated_inputs):
        sig = signatures[idx]
        signatures[idx] = replace(
            sig,
            symbol_inputs=scheduler.get_graph_partition_symbol_inputs(
                partitions[idx], sig.input_nodes
            ),
        )
    return signatures


_PATCH_LOCK = threading.Lock()
_ACTIVE_PATCH_DEPTH = 0
_ORIG_GROUP_FN = None
_ORIG_GROUP_ATTR = None
_ORIG_GET_PARTITION_SIGNATURE = None


@contextlib.contextmanager
def inductor_partition_rule_context(
    splitting_ops: list[str] | None,
) -> Generator[None, None, None]:
    """Context manager to temporarily register Inductor partition rules.

    Registers custom partition rules for specified operators, forcing the
    Inductor scheduler to partition the graph at these operators. The rules
    are automatically restored to their previous state on exit.

    Args:
        splitting_ops: List of operator names to partition on.

    """
    if not splitting_ops:
        logger.debug("No partition ops provided; skipping rule registration.")
        yield
        return

    from torch._inductor import config
    from torch._inductor.scheduler import ForeachKernelSchedulerNode, Scheduler

    global _ACTIVE_PATCH_DEPTH, _ORIG_GROUP_FN, _ORIG_GROUP_ATTR
    global _ORIG_GET_PARTITION_SIGNATURE

    with config.patch(custom_should_partition_ops=splitting_ops):
        with _PATCH_LOCK:
            if _ACTIVE_PATCH_DEPTH == 0:
                _ORIG_GROUP_FN = (
                    ForeachKernelSchedulerNode.group_algorithm_for_combo_kernels
                )
                _ORIG_GROUP_ATTR = vars(ForeachKernelSchedulerNode)[
                    "group_algorithm_for_combo_kernels"
                ]
                orig_signature = Scheduler.get_graph_partition_signature
                _ORIG_GET_PARTITION_SIGNATURE = vars(Scheduler)[
                    "get_graph_partition_signature"
                ]

                def get_graph_partition_signature(
                    self: Scheduler,
                    partitions: list[torch._inductor.scheduler.PartitionType],
                    skip_cudagraphs: list[bool],
                ) -> list[torch._inductor.ir.GraphPartitionSignature]:
                    signatures = orig_signature(self, partitions, skip_cudagraphs)
                    return _propagate_cross_partition_non_owning_owners(
                        self, partitions, signatures
                    )

                ForeachKernelSchedulerNode.set_group_algorithm_for_combo_kernels(
                    partial(
                        _group_nodes_within_graph_partitions,
                        orig_group_fn=_ORIG_GROUP_FN,
                    )
                )
                Scheduler.get_graph_partition_signature = get_graph_partition_signature
            _ACTIVE_PATCH_DEPTH += 1

        try:
            logger.debug(
                "Registered inductor partition rules for %d operators",
                len(splitting_ops),
            )
            yield
        finally:
            with _PATCH_LOCK:
                _ACTIVE_PATCH_DEPTH -= 1
                if _ACTIVE_PATCH_DEPTH == 0:
                    ForeachKernelSchedulerNode.group_algorithm_for_combo_kernels = (
                        _ORIG_GROUP_ATTR
                    )
                    Scheduler.get_graph_partition_signature = (
                        _ORIG_GET_PARTITION_SIGNATURE
                    )
                    _ORIG_GROUP_FN = _ORIG_GROUP_ATTR = (
                        _ORIG_GET_PARTITION_SIGNATURE
                    ) = None
