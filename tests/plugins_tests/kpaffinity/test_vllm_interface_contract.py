# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that the vLLM integration keeps its expected public interfaces."""

from __future__ import annotations

import unittest

from vllm.plugins.kpaffinity import config, vllm_plugin
from vllm.plugins.kpaffinity.adapters import (
    vllm_adapter,
    vllm_commit,
    vllm_lifecycle,
    vllm_native,
    vllm_resolution,
)
from vllm.plugins.kpaffinity.core import identity, models
from vllm.plugins.kpaffinity.policy import batch
from vllm.plugins.kpaffinity.providers import (
    base,
    iluvatar_runtime,
    registry,
    vllm_platform,
)
from vllm.plugins.kpaffinity.topology import analyzer
from vllm.plugins.kpaffinity.topology import models as topology_models


class VllmInterfaceContractTest(unittest.TestCase):
    def test_required_vllm_interfaces_exist(self) -> None:
        interfaces = {
            config: ("load_plugin_mode", "load_plugin_config"),
            vllm_plugin: ("register",),
            vllm_adapter: ("install",),
            vllm_lifecycle: ("should_resolve", "VllmAffinityAdapter"),
            vllm_native: ("classify_vllm_native_result",),
            vllm_resolution: (
                "resolve_automatic_nodes",
                "resolve_vllm_visibility_fingerprint",
                "resolve_vllm_generic_affinity",
            ),
            vllm_commit: (
                "commit_vllm_nodes",
                "VllmConfigCommit",
                "read_committed_vllm_marker",
                "validate_inherited_vllm_transaction",
            ),
            base: ("DeviceMapper",),
            registry: ("ProviderRegistry",),
            batch: ("GenericAffinityProvider",),
            analyzer: ("analyze_bdf",),
            iluvatar_runtime: ("IluvatarRuntimeProvider",),
            vllm_platform: ("VllmPlatformProvider",),
            models: ("DeviceContext", "DeviceMapping", "BatchAffinityResult"),
            topology_models: ("PciPathNode", "AffinityResult"),
            identity: ("mapping_fingerprint", "affinity_fingerprint"),
        }

        missing = [
            f"{module.__name__}.{name}"
            for module, names in interfaces.items()
            for name in names
            if not hasattr(module, name)
        ]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
