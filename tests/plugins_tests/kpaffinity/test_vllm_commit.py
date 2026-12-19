# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import os
import types
import unittest

from vllm.plugins.kpaffinity.adapters.vllm_commit import (
    commit_vllm_nodes,
    read_committed_vllm_marker,
    release_invalid_vllm_transaction,
    validate_inherited_vllm_transaction,
)
from vllm.plugins.kpaffinity.core.errors import AffinityDiscoveryError


class VllmConfigCommitTest(unittest.TestCase):
    def test_commits_and_rolls_back_plugin_owned_nodes(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=None)

        commit = commit_vllm_nodes(config, [1, 2])
        self.assertEqual(config.numa_bind_nodes, [1, 2])
        self.assertEqual(config._kpaffinity_transaction["nodes"], [1, 2])
        commit.rollback()

        self.assertIsNone(config.numa_bind_nodes)
        self.assertFalse(hasattr(config, "_kpaffinity_transaction"))

    def test_reuses_equivalent_concurrent_commit(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=[1])

        commit = commit_vllm_nodes(config, [1])
        commit.rollback()

        self.assertEqual(config.numa_bind_nodes, [1])

    def test_rejects_conflicting_concurrent_commit(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=[2])

        with self.assertRaisesRegex(
            AffinityDiscoveryError, "changed concurrently"
        ) as captured:
            commit_vllm_nodes(config, [1])

        self.assertEqual(captured.exception.code, "CONCURRENT_CONFIG_CONFLICT")
        self.assertEqual(config.numa_bind_nodes, [2])

    def test_commit_failure_restores_nodes(self) -> None:
        class UnwritableConfig:
            numa_bind_nodes: list[int] | None

            def __init__(self) -> None:
                object.__setattr__(self, "numa_bind_nodes", None)

            def __setattr__(self, name, value) -> None:
                if name == "numa_bind_nodes" and value is not None:
                    raise AttributeError("read-only configuration")
                object.__setattr__(self, name, value)

        config = UnwritableConfig()

        with self.assertRaisesRegex(
            AffinityDiscoveryError, "cannot commit NUMA nodes"
        ) as captured:
            commit_vllm_nodes(config, [1])

        self.assertEqual(captured.exception.code, "CONFIG_COMMIT_FAILED")
        self.assertIsNone(config.numa_bind_nodes)

    def test_release_restores_previous_nodes_only_when_owned(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=None)
        commit_vllm_nodes(config, [1])

        release_invalid_vllm_transaction(config)

        self.assertIsNone(config.numa_bind_nodes)
        self.assertFalse(hasattr(config, "_kpaffinity_transaction"))

    def test_rollback_does_not_overwrite_later_configuration(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=None)
        commit = commit_vllm_nodes(config, [1])
        config.numa_bind_nodes = [3]

        commit.rollback()

        self.assertEqual(config.numa_bind_nodes, [3])


class InheritedTransactionTest(unittest.TestCase):
    def commit(self, nodes=(1, 2)):
        config = types.SimpleNamespace(numa_bind_nodes=None)
        commit_vllm_nodes(config, list(nodes))
        config._kpaffinity_transaction["owner_pid"] = os.getpid() + 1
        return config

    def test_accepts_same_process_marker(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=None)
        commit_vllm_nodes(config, [1])

        validate_inherited_vllm_transaction(config, local_rank=0)

        self.assertEqual(read_committed_vllm_marker(config).nodes, (1,))

    def test_accepts_inherited_marker_covering_local_rank(self) -> None:
        config = self.commit(nodes=(1, 2))

        validate_inherited_vllm_transaction(config, local_rank=1)

        self.assertEqual(config.numa_bind_nodes, [1, 2])

    def test_rejects_inherited_marker_outside_local_rank(self) -> None:
        config = self.commit(nodes=(1,))

        with self.assertRaisesRegex(
            AffinityDiscoveryError, "do not cover local rank"
        ) as captured:
            validate_inherited_vllm_transaction(config, local_rank=1)

        self.assertEqual(captured.exception.code, "INHERITED_RESULT_INVALID")

    def test_rejects_marker_when_nodes_were_modified(self) -> None:
        config = self.commit(nodes=(1, 2))
        config.numa_bind_nodes = [3]

        with self.assertRaisesRegex(AffinityDiscoveryError, "modified externally"):
            read_committed_vllm_marker(config)

    def test_rollback_removes_nodes_written_without_previous_attribute(self) -> None:
        config = types.SimpleNamespace()

        commit = commit_vllm_nodes(config, [1])
        commit.rollback()

        self.assertFalse(hasattr(config, "numa_bind_nodes"))
        self.assertFalse(hasattr(config, "_kpaffinity_transaction"))

    def test_release_drops_plugin_nodes_without_previous_values(self) -> None:
        config = types.SimpleNamespace(
            numa_bind_nodes=[1],
            _kpaffinity_transaction={
                "nodes": [1],
                "previous_nodes_present": False,
            },
        )

        release_invalid_vllm_transaction(config)

        self.assertFalse(hasattr(config, "numa_bind_nodes"))
        self.assertFalse(hasattr(config, "_kpaffinity_transaction"))

    def test_absent_marker_is_reported_as_none(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=[1])

        self.assertIsNone(read_committed_vllm_marker(config))

    def test_release_without_marker_is_a_noop(self) -> None:
        config = types.SimpleNamespace(numa_bind_nodes=[1])

        release_invalid_vllm_transaction(config)

        self.assertEqual(config.numa_bind_nodes, [1])

    def test_marker_must_be_a_mapping(self) -> None:
        config = types.SimpleNamespace(
            numa_bind_nodes=[1],
            _kpaffinity_transaction="not-a-marker",
        )

        with self.assertRaises(AffinityDiscoveryError) as captured:
            read_committed_vllm_marker(config)

        self.assertEqual(captured.exception.code, "INHERITED_RESULT_INVALID")

    def test_marker_requires_owner_pid(self) -> None:
        config = types.SimpleNamespace(
            numa_bind_nodes=[1],
            _kpaffinity_transaction={"nodes": [1]},
        )

        with self.assertRaisesRegex(AffinityDiscoveryError, "owner PID"):
            read_committed_vllm_marker(config)

    def test_marker_requires_nodes(self) -> None:
        config = types.SimpleNamespace(
            numa_bind_nodes=[1],
            _kpaffinity_transaction={"owner_pid": os.getpid(), "nodes": []},
        )

        with self.assertRaisesRegex(AffinityDiscoveryError, "no NUMA nodes"):
            read_committed_vllm_marker(config)

    def test_marker_rejects_invalid_node_values(self) -> None:
        config = types.SimpleNamespace(
            numa_bind_nodes=[True],
            _kpaffinity_transaction={"owner_pid": os.getpid(), "nodes": [True]},
        )

        with self.assertRaisesRegex(AffinityDiscoveryError, "invalid NUMA nodes"):
            read_committed_vllm_marker(config)


if __name__ == "__main__":
    unittest.main()
