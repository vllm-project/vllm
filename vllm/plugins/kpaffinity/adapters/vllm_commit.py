# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Atomic vLLM NUMA node transactions and inherited-marker validation."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

from vllm.plugins.kpaffinity.core.errors import AffinityDiscoveryError

TRANSACTION_MARKER = "_kpaffinity_transaction"

_COMMIT_LOCK = threading.RLock()


def _invalid_transaction(
    message: str,
    *,
    code: str = "INHERITED_RESULT_INVALID",
) -> AffinityDiscoveryError:
    return AffinityDiscoveryError(message, code=code)


@dataclass
class VllmConfigCommit:
    """A node write that restores only values still owned by the plugin."""

    parallel_config: Any
    nodes: list[int]
    previous_nodes: Any
    had_nodes_attribute: bool
    wrote_nodes: bool

    def rollback(self) -> None:
        if not self.wrote_nodes:
            return
        with _COMMIT_LOCK:
            marker = getattr(self.parallel_config, TRANSACTION_MARKER, None)
            if getattr(self.parallel_config, "numa_bind_nodes", None) == self.nodes:
                if self.had_nodes_attribute:
                    self.parallel_config.numa_bind_nodes = self.previous_nodes
                else:
                    delattr(self.parallel_config, "numa_bind_nodes")
            if isinstance(marker, dict) and marker.get("nodes") == self.nodes:
                delattr(self.parallel_config, TRANSACTION_MARKER)
            self.wrote_nodes = False


def commit_vllm_nodes(parallel_config: Any, nodes: list[int]) -> VllmConfigCommit:
    """Compare and write the plugin-owned NUMA node list as one transaction."""
    candidate = list(nodes)
    with _COMMIT_LOCK:
        had_nodes = hasattr(parallel_config, "numa_bind_nodes")
        previous_nodes = getattr(parallel_config, "numa_bind_nodes", None)
        if previous_nodes is not None and previous_nodes != candidate:
            raise AffinityDiscoveryError(
                f"NUMA nodes changed concurrently from resolved {candidate} "
                f"to {previous_nodes}",
                code="CONCURRENT_CONFIG_CONFLICT",
            )

        commit = VllmConfigCommit(
            parallel_config=parallel_config,
            nodes=candidate,
            previous_nodes=previous_nodes,
            had_nodes_attribute=had_nodes,
            wrote_nodes=previous_nodes is None,
        )
        if not commit.wrote_nodes:
            return commit

        marker = {
            "owner_pid": os.getpid(),
            "nodes": list(candidate),
            "previous_nodes": previous_nodes,
            "previous_nodes_present": had_nodes,
        }
        try:
            setattr(parallel_config, TRANSACTION_MARKER, marker)
            parallel_config.numa_bind_nodes = list(candidate)
        except (AttributeError, TypeError, ValueError) as exc:
            commit.rollback()
            raise AffinityDiscoveryError(
                f"cannot commit NUMA nodes to vLLM configuration: {exc}",
                code="CONFIG_COMMIT_FAILED",
            ) from exc
        return commit


def release_invalid_vllm_transaction(parallel_config: Any) -> None:
    """Release a marker and restore its node field only when ownership is proven."""
    marker = getattr(parallel_config, TRANSACTION_MARKER, None)
    if marker is None:
        return
    if isinstance(marker, dict):
        nodes = marker.get("nodes")
        if (
            isinstance(nodes, list)
            and getattr(parallel_config, "numa_bind_nodes", None) == nodes
        ):
            if marker.get("previous_nodes_present"):
                parallel_config.numa_bind_nodes = marker.get("previous_nodes")
            elif hasattr(parallel_config, "numa_bind_nodes"):
                delattr(parallel_config, "numa_bind_nodes")
    delattr(parallel_config, TRANSACTION_MARKER)


@dataclass(frozen=True)
class CommittedVllmMarker:
    owner_pid: int
    nodes: tuple[int, ...]
    previous_nodes: Any
    previous_nodes_present: bool


def read_committed_vllm_marker(
    parallel_config: Any,
) -> CommittedVllmMarker | None:
    marker = getattr(parallel_config, TRANSACTION_MARKER, None)
    if marker is None:
        return None
    if not isinstance(marker, dict):
        raise _invalid_transaction("vLLM affinity transaction marker is not a mapping")

    owner_pid = marker.get("owner_pid")
    if not isinstance(owner_pid, int) or isinstance(owner_pid, bool):
        raise _invalid_transaction("vLLM affinity transaction has no owner PID")

    nodes = marker.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise _invalid_transaction("vLLM affinity transaction has no NUMA nodes")
    if not all(
        isinstance(node, int) and not isinstance(node, bool) and node >= 0
        for node in nodes
    ):
        raise _invalid_transaction("vLLM affinity transaction has invalid NUMA nodes")
    if getattr(parallel_config, "numa_bind_nodes", None) != nodes:
        raise _invalid_transaction(
            "vLLM affinity transaction field numa_bind_nodes was modified externally"
        )

    return CommittedVllmMarker(
        owner_pid=owner_pid,
        nodes=tuple(nodes),
        previous_nodes=marker.get("previous_nodes"),
        previous_nodes_present=bool(marker.get("previous_nodes_present", False)),
    )


def validate_inherited_vllm_transaction(
    parallel_config: Any,
    *,
    local_rank: int | None = None,
    **_: Any,
) -> None:
    """Accept a committed marker only when it fits the child's visible rank."""
    marker = read_committed_vllm_marker(parallel_config)
    if marker is None or marker.owner_pid == os.getpid():
        return
    if local_rank is not None and not 0 <= local_rank < len(marker.nodes):
        raise _invalid_transaction(
            f"inherited vLLM NUMA nodes do not cover local rank {local_rank}"
        )
