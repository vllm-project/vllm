# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import contextlib
import logging
import sys
import tempfile
import types
import unittest
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vllm.plugins.kpaffinity.adapters import (
    vllm_adapter,
    vllm_lifecycle,
    vllm_resolution,
)
from vllm.plugins.kpaffinity.adapters.vllm_native import (
    classify_vllm_native_result,
)
from vllm.plugins.kpaffinity.adapters.vllm_resolution import (
    AutomaticAffinityResolution,
    _nodes_from_generic_batch,
    check_vllm_generic_eligibility,
    resolve_automatic_nodes,
    resolve_generic_nodes,
    revalidate_visibility,
)
from vllm.plugins.kpaffinity.config import PluginMode
from vllm.plugins.kpaffinity.core.errors import (
    AffinityDiscoveryError,
    AffinityIntegrationError,
    NativeContractError,
)
from vllm.plugins.kpaffinity.core.models import NativeStatus


class _Platform:
    def __init__(self, count: int = 1) -> None:
        self._count = count

    def device_count(self) -> int:
        return self._count


class _FailingCountPlatform:
    def device_count(self) -> int:
        raise RuntimeError("device count unavailable")


def _native(numa_utils: object) -> SimpleNamespace:
    return SimpleNamespace(get_auto_numa_nodes=numa_utils)


def _batch(
    *,
    committable: bool = True,
    fingerprint: str | None = "fingerprint",
    status: str = "committable",
    failures: tuple[str, ...] = (),
) -> SimpleNamespace:
    result = SimpleNamespace(
        committable=committable,
        visibility_fingerprint=fingerprint,
        failure_summary=failures,
        ordered_results=(),
        status=SimpleNamespace(value=status),
    )
    return result


class NativeClassificationTest(unittest.TestCase):
    def test_missing_native_query_allows_generic_fallback(self) -> None:
        outcome = classify_vllm_native_result(SimpleNamespace(), _Platform())

        self.assertIs(outcome.status, NativeStatus.FALLBACK_ALLOWED)
        self.assertEqual(outcome.failure_code, "NATIVE_QUERY_UNAVAILABLE")

    def test_native_query_exception_is_an_error(self) -> None:
        def query() -> None:
            raise RuntimeError("native query failed")

        outcome = classify_vllm_native_result(_native(query), _Platform())

        self.assertIs(outcome.status, NativeStatus.ERROR)
        self.assertEqual(outcome.failure_code, "NATIVE_QUERY_FAILED")

    def test_non_list_native_result_is_invalid(self) -> None:
        outcome = classify_vllm_native_result(_native(lambda: (0,)), _Platform())

        self.assertIs(outcome.status, NativeStatus.INVALID)
        self.assertEqual(outcome.failure_code, "NATIVE_RESULT_INVALID")

    def test_device_count_mismatch_is_invalid(self) -> None:
        outcome = classify_vllm_native_result(_native(lambda: [0]), _Platform(2))

        self.assertIs(outcome.status, NativeStatus.INVALID)
        self.assertEqual(outcome.failure_code, "DEVICE_COUNT_MISMATCH")

    def test_invalid_native_node_is_invalid(self) -> None:
        outcome = classify_vllm_native_result(_native(lambda: [-1]), _Platform())

        self.assertIs(outcome.status, NativeStatus.INVALID)
        self.assertEqual(outcome.failure_code, "NATIVE_RESULT_INVALID")

    def test_device_count_query_failure_is_an_error(self) -> None:
        outcome = classify_vllm_native_result(
            _native(lambda: [0]), _FailingCountPlatform()
        )

        self.assertIs(outcome.status, NativeStatus.ERROR)
        self.assertEqual(outcome.failure_code, "PROVIDER_UNAVAILABLE")


class GenericEligibilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.addCleanup(self.tempdir.cleanup)

    def _node(self, name: str) -> None:
        path = self.root / "devices/system/node" / name
        path.mkdir(parents=True)
        (path / "cpulist").write_text("0-1", encoding="ascii")

    def test_single_numa_node_is_rejected(self) -> None:
        self._node("node0")
        numa_utils = SimpleNamespace(_get_mempolicy=lambda: 0)

        with self.assertRaises(AffinityDiscoveryError) as captured:
            check_vllm_generic_eligibility(numa_utils, sysfs_root=self.root)

        self.assertEqual(captured.exception.code, "NUMA_NOT_AVAILABLE")

    def test_missing_numactl_is_rejected(self) -> None:
        self._node("node0")
        self._node("node1")
        numa_utils = SimpleNamespace(_get_mempolicy=lambda: 0)

        with (
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution.shutil.which",
                return_value=None,
            ),
            self.assertRaises(AffinityDiscoveryError) as captured,
        ):
            check_vllm_generic_eligibility(numa_utils, sysfs_root=self.root)

        self.assertEqual(captured.exception.code, "BIND_EXECUTOR_MISSING")

    def test_result_without_node_is_rejected(self) -> None:
        batch = SimpleNamespace(
            ordered_results=(SimpleNamespace(affinity=SimpleNamespace(numa_node=None)),)
        )

        with self.assertRaises(AffinityDiscoveryError) as captured:
            _nodes_from_generic_batch(batch)

        self.assertEqual(captured.exception.code, "NUMA_UNKNOWN")


class GenericResolutionWrapperTest(unittest.TestCase):
    def _resolve(self) -> AutomaticAffinityResolution:
        platform = _Platform()
        return resolve_generic_nodes(
            SimpleNamespace(_get_mempolicy=lambda: 0),
            platform,
            object(),
            requested_provider=None,
            process_kind="worker",
            local_rank=0,
            dp_local_rank=None,
            sysfs_root=Path("/sys"),
        )

    def test_non_committable_batch_is_rejected(self) -> None:
        with (
            patch.object(
                vllm_resolution,
                "check_vllm_generic_eligibility",
            ),
            patch.object(
                vllm_resolution,
                "resolve_vllm_generic_affinity",
                return_value=_batch(committable=False, status="cpuset_invalid"),
            ),
            self.assertRaises(AffinityDiscoveryError) as captured,
        ):
            self._resolve()

        self.assertEqual(captured.exception.code, "CPUSET_INVALID")

    def test_missing_fingerprint_is_rejected(self) -> None:
        with (
            patch.object(
                vllm_resolution,
                "check_vllm_generic_eligibility",
            ),
            patch.object(
                vllm_resolution,
                "resolve_vllm_generic_affinity",
                return_value=_batch(fingerprint=None),
            ),
            self.assertRaises(AffinityDiscoveryError) as captured,
        ):
            self._resolve()

        self.assertEqual(captured.exception.code, "VISIBILITY_UNAVAILABLE")

    def test_successful_wrapper_returns_ordered_resolution(self) -> None:
        results = (
            SimpleNamespace(affinity=SimpleNamespace(numa_node=1)),
            SimpleNamespace(affinity=SimpleNamespace(numa_node=1)),
        )
        batch = _batch()
        batch.ordered_results = results

        with (
            patch.object(
                vllm_resolution,
                "check_vllm_generic_eligibility",
            ),
            patch.object(
                vllm_resolution,
                "resolve_vllm_generic_affinity",
                return_value=batch,
            ),
        ):
            resolution = self._resolve()

        self.assertEqual(resolution.nodes, (1, 1))
        self.assertEqual(resolution.source, "generic")
        self.assertEqual(resolution.visibility_fingerprint, "fingerprint")


class AutomaticNodeSelectionTest(unittest.TestCase):
    def test_invalid_native_contract_is_fatal(self) -> None:
        with self.assertRaises(NativeContractError) as captured:
            resolve_automatic_nodes(
                _native(lambda: (0,)),
                _Platform(),
                force_generic=False,
            )

        self.assertEqual(captured.exception.code, "NATIVE_RESULT_INVALID")


class RevalidationTest(unittest.TestCase):
    def _resolution(self) -> AutomaticAffinityResolution:
        return AutomaticAffinityResolution(
            nodes=(3,),
            source="generic",
            visibility_fingerprint="expected",
            registry=None,
        )

    def test_missing_fingerprint_skips_revalidation(self) -> None:
        resolution = AutomaticAffinityResolution(
            nodes=(3,),
            source="generic",
            visibility_fingerprint=None,
            registry=None,
        )

        revalidate_visibility(
            resolution,
            _Platform(),
            process_kind="worker",
            local_rank=0,
            dp_local_rank=None,
        )

    def test_changed_fingerprint_is_rejected(self) -> None:
        with (
            patch.object(
                vllm_resolution,
                "resolve_vllm_visibility_fingerprint",
                return_value="changed",
            ),
            self.assertRaises(AffinityDiscoveryError) as captured,
        ):
            revalidate_visibility(
                self._resolution(),
                _Platform(),
                process_kind="worker",
                local_rank=0,
                dp_local_rank=None,
            )

        self.assertEqual(captured.exception.code, "VISIBILITY_CHANGED")


if __name__ == "__main__":
    unittest.main()


class VisibilityFingerprintTest(unittest.TestCase):
    def test_non_committable_topology_snapshot_is_rejected(self) -> None:
        batch = _batch(committable=False, fingerprint="x", failures=("no node",))
        registry = SimpleNamespace(select=lambda *args, **kwargs: object())

        with (
            patch.object(
                vllm_resolution,
                "build_vllm_device_contexts",
                return_value=(),
            ),
            patch.object(
                vllm_resolution,
                "create_vllm_provider_registry",
                return_value=registry,
            ),
            patch.object(
                vllm_resolution,
                "GenericAffinityProvider",
            ) as provider,
        ):
            provider.return_value.resolve_all.return_value = batch
            with self.assertRaises(AffinityDiscoveryError) as captured:
                vllm_resolution.resolve_vllm_visibility_fingerprint(
                    _Platform(), include_topology=True
                )

        self.assertEqual(captured.exception.code, "SNAPSHOT_CHANGED")

    def test_committable_topology_snapshot_returns_fingerprint(self) -> None:
        registry = SimpleNamespace(select=lambda *args, **kwargs: object())
        batch = _batch()
        contexts = (SimpleNamespace(logical_device_id=0),)

        with (
            patch.object(
                vllm_resolution,
                "build_vllm_device_contexts",
                return_value=contexts,
            ),
            patch.object(
                vllm_resolution,
                "create_vllm_provider_registry",
                return_value=registry,
            ),
            patch.object(
                vllm_resolution,
                "GenericAffinityProvider",
            ) as provider,
        ):
            provider.return_value.resolve_all.return_value = batch
            fingerprint = vllm_resolution.resolve_vllm_visibility_fingerprint(
                _Platform(), include_topology=True
            )

        self.assertEqual(fingerprint, "fingerprint")


class AdapterHelperTest(unittest.TestCase):
    def test_missing_vllm_metadata_reports_unknown(self) -> None:
        with patch(
            "vllm.plugins.kpaffinity.adapters.vllm_adapter.version",
            side_effect=PackageNotFoundError("vllm"),
        ):
            self.assertEqual(vllm_adapter._vllm_version(), "unknown")

    def test_current_platform_is_imported_lazily(self) -> None:
        fake_module = types.ModuleType("vllm.platforms")
        fake_module.current_platform = object()
        fake_package = types.ModuleType("vllm")

        with patch.dict(
            sys.modules,
            {"vllm": fake_package, "vllm.platforms": fake_module},
        ):
            platform = vllm_adapter._current_platform()

        self.assertIs(platform, fake_module.current_platform)


def _raise_inherited_error(*args: object, **kwargs: object) -> None:
    raise AffinityDiscoveryError("invalid transaction", code="INHERITED_RESULT_INVALID")


class InheritedTransactionTest(unittest.TestCase):
    def _adapter(self, mode: PluginMode, released: list[object]) -> object:
        return vllm_lifecycle.VllmAffinityAdapter(
            current=lambda *args, **kwargs: contextlib.nullcontext(),
            numa_utils=object(),
            mode=mode,
            force_generic=False,
            requested_provider=None,
            detected_version="0.23.0",
            platform_factory=lambda: None,
            resolver=lambda *args, **kwargs: None,
            visibility_validator=lambda *args, **kwargs: None,
            commit_nodes=lambda *args, **kwargs: None,
            inherited_validator=_raise_inherited_error,
            release_transaction=released.append,
            logger=logging.getLogger("kpaffinity-test"),
        )

    def _run(self, adapter: object) -> None:
        parallel_config = SimpleNamespace(
            _kpaffinity_transaction={"nodes": [3]},
            numa_bind_nodes=[3],
        )
        with adapter.configure_subprocess(
            SimpleNamespace(parallel_config=parallel_config),
            local_rank=0,
            dp_local_rank=None,
            process_kind="worker",
        ):
            pass

    def test_auto_mode_releases_inherited_transaction(self) -> None:
        released: list[object] = []
        self._run(self._adapter(PluginMode.AUTO, released))
        self.assertEqual(len(released), 1)

    def test_strict_mode_fails_on_inherited_transaction(self) -> None:
        released: list[object] = []
        with self.assertRaises(AffinityIntegrationError) as captured:
            self._run(self._adapter(PluginMode.STRICT, released))

        self.assertEqual(captured.exception.code, "INHERITED_RESULT_INVALID")
        self.assertEqual(released, [])


class CommitContextFailureTest(unittest.TestCase):
    def test_failure_inside_committed_scope_restores_nodes(self) -> None:
        parallel_config = SimpleNamespace(numa_bind=True)
        resolution = SimpleNamespace(source="generic", nodes=(3,))
        commit = SimpleNamespace(rollback=lambda: None)

        exits: list[tuple[object, ...]] = []

        class _Manager:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *exc_info: object) -> bool:
                exits.append(exc_info)
                return False

        def commit_nodes(config: object, nodes: list[int]) -> object:
            config.numa_bind_nodes = nodes
            return commit

        with (
            self.assertRaises(RuntimeError),
            vllm_lifecycle.automatic_affinity_context(
                current=lambda *args, **kwargs: _Manager(),
                numa_utils=object(),
                mode=PluginMode.AUTO,
                force_generic=True,
                requested_provider=None,
                call=vllm_lifecycle.VllmCall(
                    args=(),
                    kwargs={},
                    parallel_config=parallel_config,
                    process_kind="worker",
                    local_rank=0,
                    dp_local_rank=None,
                ),
                platform_factory=lambda: object(),
                resolver=lambda *args, **kwargs: resolution,
                visibility_validator=lambda *args, **kwargs: None,
                commit_nodes=commit_nodes,
                logger=logging.getLogger("kpaffinity-test"),
            ),
        ):
            raise RuntimeError("body failed")

        self.assertEqual(len(exits), 1)
        self.assertEqual(exits[0][0], RuntimeError)
        self.assertEqual(parallel_config.numa_bind_nodes, [3])
