# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import os
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

from vllm.plugins.kpaffinity.adapters import vllm_adapter as vllm_plugin
from vllm.plugins.kpaffinity.adapters.vllm_lifecycle import (
    VllmCall,
    automatic_affinity_context,
)
from vllm.plugins.kpaffinity.adapters.vllm_resolution import (
    AutomaticAffinityResolution,
    resolve_automatic_nodes,
)
from vllm.plugins.kpaffinity.core.errors import (
    AffinityDiscoveryError,
    AffinityIntegrationError,
)
from vllm.plugins.kpaffinity.core.models import NativeOutcome, NativeStatus


class VllmPluginTest(unittest.TestCase):
    def setUp(self) -> None:
        self.calls: list[tuple[object, int, int | None, str]] = []
        self.logger_handlers = list(vllm_plugin.logger.handlers)
        self.logger_level = vllm_plugin.logger.level
        self.logger_propagate = vllm_plugin.logger.propagate
        self.environment = patch.dict(
            os.environ,
            {
                "KPAFFINITY_CONFIG": "",
                "KPAFFINITY_MODE": "auto",
                "KPAFFINITY_PROVIDER": "auto",
                "KPAFFINITY_CPU_POLICY": "node",
                "KPAFFINITY_DIAGNOSTIC_LEVEL": "summary",
                "KPAFFINITY_VLLM_FORCE_GENERIC": "",
            },
        )
        self.environment.start()

        @contextmanager
        def original(
            vllm_config,
            local_rank,
            dp_local_rank=None,
            process_kind="worker",
        ):
            self.calls.append((vllm_config, local_rank, dp_local_rank, process_kind))
            yield

        self.numa_utils = types.ModuleType("vllm.utils.numa_utils")
        self.numa_utils.configure_subprocess = original  # type: ignore[attr-defined]
        self.vllm = types.ModuleType("vllm")
        self.utils = types.ModuleType("vllm.utils")
        self.utils.numa_utils = self.numa_utils  # type: ignore[attr-defined]

        self.modules = patch.dict(
            sys.modules,
            {
                "vllm": self.vllm,
                "vllm.utils": self.utils,
                "vllm.utils.numa_utils": self.numa_utils,
            },
        )
        self.modules.start()

    def tearDown(self) -> None:
        self.modules.stop()
        self.environment.stop()
        vllm_plugin.logger.handlers.clear()
        vllm_plugin.logger.handlers.extend(self.logger_handlers)
        vllm_plugin.logger.setLevel(self.logger_level)
        vllm_plugin.logger.propagate = self.logger_propagate

    @staticmethod
    def resolution(nodes, source, fingerprint=None):
        return AutomaticAffinityResolution(
            nodes=tuple(nodes),
            source=source,
            visibility_fingerprint=fingerprint,
            registry=None,
        )

    def test_vllm_call_binds_positional_arguments_by_signature_name(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(numa_bind=True)
        )

        call = VllmCall.from_invocation(
            (config, 4, 2),
            {"process_kind": "EngineCore"},
            ("vllm_config", "dp_local_rank", "local_rank", "process_kind"),
        )

        self.assertEqual(call.local_rank, 2)
        self.assertEqual(call.dp_local_rank, 4)
        self.assertEqual(call.process_kind, "EngineCore")

    def test_native_context_entry_failure_rolls_back(self) -> None:
        events = []

        @contextmanager
        def original(*args, **kwargs):
            events.append("entered")
            raise RuntimeError("numactl unavailable")
            yield

        commit = types.SimpleNamespace(
            rollback=Mock(side_effect=lambda: events.append("rolled-back")),
        )
        parallel_config = types.SimpleNamespace(numa_bind_cpus=None)

        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                return_value=self.resolution([3], "generic", "candidate"),
            ),
            patch.object(vllm_plugin, "revalidate_visibility"),
            patch.object(vllm_plugin, "commit_vllm_nodes", return_value=commit),
            self.assertRaisesRegex(RuntimeError, "numactl unavailable"),
            automatic_affinity_context(
                current=original,
                numa_utils=self.numa_utils,
                mode=vllm_plugin.PluginMode.AUTO,
                force_generic=False,
                requested_provider=None,
                call=VllmCall(
                    args=(),
                    kwargs={},
                    parallel_config=parallel_config,
                    process_kind="worker",
                    local_rank=0,
                    dp_local_rank=None,
                ),
                platform_factory=vllm_plugin._current_platform,
                resolver=vllm_plugin.resolve_automatic_nodes,
                visibility_validator=vllm_plugin.revalidate_visibility,
                commit_nodes=vllm_plugin.commit_vllm_nodes,
                logger=vllm_plugin.logger,
            ),
        ):
            pass

        self.assertEqual(events, ["entered", "rolled-back"])
        commit.rollback.assert_called_once_with()

    def test_vendor_local_version_installs_hook(self) -> None:
        with patch.object(
            vllm_plugin,
            "_vllm_version",
            return_value="0.23.0+corex.5.0.0",
        ):
            vllm_plugin.install()

        self.assertTrue(
            hasattr(
                self.numa_utils.configure_subprocess,
                "__kpaffinity_original__",
            )
        )

    def test_register_is_idempotent(self) -> None:
        with patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"):
            vllm_plugin.install()
            first_wrapper = self.numa_utils.configure_subprocess
            vllm_plugin.install()

        self.assertIs(self.numa_utils.configure_subprocess, first_wrapper)

    def test_incompatible_signature_strict_mode_fails(self) -> None:
        @contextmanager
        def incompatible(vllm_config, local_rank):
            yield

        self.numa_utils.configure_subprocess = incompatible  # type: ignore[attr-defined]
        with (
            patch.dict(os.environ, {"KPAFFINITY_MODE": "strict"}),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
            self.assertRaisesRegex(
                AffinityIntegrationError,
                "missing parameters",
            ),
        ):
            vllm_plugin.install()

    def test_reordered_signature_auto_mode_does_not_install(self) -> None:
        @contextmanager
        def reordered(vllm_config, dp_local_rank, local_rank, process_kind):
            yield

        self.numa_utils.configure_subprocess = reordered  # type: ignore[attr-defined]
        with (
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
            self.assertLogs(vllm_plugin.logger, level="WARNING") as captured,
        ):
            vllm_plugin.install()

        self.assertIs(self.numa_utils.configure_subprocess, reordered)
        self.assertIn("parameter order", "\n".join(captured.output))

    def test_forced_generic_path_commits_nodes_before_delegating(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
            )
        )
        with (
            patch.dict(
                os.environ,
                {"KPAFFINITY_VLLM_FORCE_GENERIC": "1"},
            ),
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                return_value=self.resolution([3], "generic"),
            ) as resolver,
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0, dp_local_rank=2):
                pass

        self.assertEqual(config.parallel_config.numa_bind_nodes, [3])
        self.assertEqual(self.calls, [(config, 0, 2, "worker")])
        resolver.assert_called_once()
        self.assertTrue(resolver.call_args.kwargs["force_generic"])
        self.assertEqual(resolver.call_args.kwargs["dp_local_rank"], 2)

    def test_forced_generic_path_preserves_explicit_nodes(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=[2],
            )
        )
        with (
            patch.dict(
                os.environ,
                {"KPAFFINITY_VLLM_FORCE_GENERIC": "true"},
            ),
            patch.object(vllm_plugin, "resolve_automatic_nodes") as resolver,
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        resolver.assert_not_called()
        self.assertEqual(config.parallel_config.numa_bind_nodes, [2])

    def test_forced_generic_path_respects_disabled_numa_bind(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=False,
                numa_bind_nodes=None,
            )
        )
        with (
            patch.dict(
                os.environ,
                {"KPAFFINITY_VLLM_FORCE_GENERIC": "yes"},
            ),
            patch.object(vllm_plugin, "resolve_automatic_nodes") as resolver,
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        resolver.assert_not_called()
        self.assertIsNone(config.parallel_config.numa_bind_nodes)

    def test_forced_generic_failure_is_strict(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
            )
        )
        with (
            patch.dict(
                os.environ,
                {"KPAFFINITY_VLLM_FORCE_GENERIC": "on"},
            ),
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                side_effect=AffinityDiscoveryError(
                    "generic failed",
                    code="DEVICE_MAPPING_MISSING",
                ),
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with (
                self.assertRaisesRegex(
                    AffinityIntegrationError,
                    "DEVICE_MAPPING_MISSING",
                ),
                self.numa_utils.configure_subprocess(config, 0),
            ):
                pass

        self.assertIsNone(config.parallel_config.numa_bind_nodes)
        self.assertEqual(self.calls, [])

    def test_native_success_is_delegated(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
                numa_bind_cpus=None,
            )
        )
        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                return_value=self.resolution([1], "native"),
            ) as resolver,
            patch.object(vllm_plugin, "commit_vllm_nodes") as commit_nodes,
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        self.assertIsNone(config.parallel_config.numa_bind_nodes)
        self.assertEqual(self.calls, [(config, 0, None, "worker")])
        self.assertFalse(resolver.call_args.kwargs["force_generic"])
        commit_nodes.assert_not_called()

    def test_committed_nodes_are_reused_without_resolving_again(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
                numa_bind_cpus=None,
            )
        )
        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                return_value=self.resolution([1], "generic", "test-fingerprint"),
            ) as resolver,
            patch.object(vllm_plugin, "revalidate_visibility"),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        resolver.assert_called_once()
        self.assertEqual(config.parallel_config.numa_bind_nodes, [1])
        self.assertEqual(config.parallel_config._kpaffinity_transaction["nodes"], [1])

    def test_unknown_provider_is_rejected_before_hook_installation(self) -> None:
        original = self.numa_utils.configure_subprocess
        with (
            patch.dict(
                os.environ,
                {"KPAFFINITY_PROVIDER": "not-registered-provider"},
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
            self.assertRaisesRegex(AffinityIntegrationError, "not registered for vLLM"),
        ):
            vllm_plugin.install()

        self.assertIs(self.numa_utils.configure_subprocess, original)

    def test_native_capability_gap_falls_back_to_generic(self) -> None:
        classifier = Mock(
            return_value=NativeOutcome(
                status=NativeStatus.FALLBACK_ALLOWED,
                failure_code="NATIVE_QUERY_UNAVAILABLE",
            )
        )
        generic = Mock(return_value=self.resolution([3], "generic"))
        with (
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution.classify_vllm_native_result",
                classifier,
            ),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution."
                "create_vllm_provider_registry",
                return_value=object(),
            ),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution.resolve_generic_nodes",
                generic,
            ),
        ):
            resolution = resolve_automatic_nodes(
                self.numa_utils,
                object(),
                force_generic=False,
                dp_local_rank=3,
            )

        self.assertEqual(resolution.nodes, (3,))
        self.assertEqual(resolution.source, "generic")
        generic.assert_called_once()
        self.assertEqual(generic.call_args.kwargs["dp_local_rank"], 3)

    def test_native_exception_is_not_converted_to_generic_fallback(self) -> None:
        native_error = RuntimeError("native query failed")
        classifier = Mock(
            return_value=NativeOutcome(
                status=NativeStatus.ERROR,
                original_error=native_error,
                failure_code="NATIVE_QUERY_FAILED",
            )
        )
        generic = Mock()
        with (
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution.classify_vllm_native_result",
                classifier,
            ),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution.resolve_generic_nodes",
                generic,
            ),
            self.assertRaises(RuntimeError) as captured,
        ):
            resolve_automatic_nodes(
                self.numa_utils,
                object(),
                force_generic=False,
            )

        self.assertIs(captured.exception, native_error)
        generic.assert_not_called()

    def test_auto_failure_skips_binding_and_continues(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
                numa_bind_cpus=None,
            )
        )
        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                side_effect=AffinityDiscoveryError(
                    "no trusted BDF",
                    code="DEVICE_MAPPING_MISSING",
                ),
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with (
                self.assertLogs(vllm_plugin.logger, level="WARNING") as captured,
                self.numa_utils.configure_subprocess(config, 0),
            ):
                pass

        self.assertIsNone(config.parallel_config.numa_bind_nodes)
        self.assertEqual(self.calls, [])
        self.assertIn(
            "decision=skip source=generic generic_attempted=true fallback=none",
            "\n".join(captured.output),
        )
        self.assertIn(
            "launching without additional binding", "\n".join(captured.output)
        )

    def test_auto_failure_preserves_explicit_cpu_policy_through_native_context(
        self,
    ) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
                numa_bind_cpus=["4-7"],
            )
        )
        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                side_effect=AffinityDiscoveryError(
                    "no trusted BDF", code="DEVICE_MAPPING_MISSING"
                ),
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with (
                self.assertLogs(vllm_plugin.logger, level="WARNING") as captured,
                self.numa_utils.configure_subprocess(config, 0),
            ):
                pass

        self.assertEqual(self.calls, [(config, 0, None, "worker")])
        self.assertEqual(config.parallel_config.numa_bind_cpus, ["4-7"])
        self.assertIn(
            "decision=fallback source=generic generic_attempted=true "
            "fallback=framework_cpu",
            "\n".join(captured.output),
        )

    def test_visibility_change_skips_commit_in_auto_mode(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
            )
        )
        resolution = AutomaticAffinityResolution(
            nodes=(1,),
            source="generic",
            visibility_fingerprint="before",
            registry=object(),
        )
        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                return_value=resolution,
            ),
            patch.object(
                vllm_plugin,
                "revalidate_visibility",
                side_effect=AffinityDiscoveryError(
                    "visibility changed",
                    code="VISIBILITY_CHANGED",
                ),
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        self.assertIsNone(config.parallel_config.numa_bind_nodes)
        self.assertEqual(self.calls, [])

    def test_strict_failure_stops_before_delegating(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
            )
        )
        with (
            patch.dict(os.environ, {"KPAFFINITY_MODE": "strict"}),
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                side_effect=AffinityDiscoveryError(
                    "topology unknown",
                    code="NUMA_UNKNOWN",
                ),
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with (
                self.assertRaisesRegex(AffinityIntegrationError, "NUMA_UNKNOWN"),
                self.numa_utils.configure_subprocess(config, 0),
            ):
                pass

        self.assertIsNone(config.parallel_config.numa_bind_nodes)
        self.assertEqual(self.calls, [])

    def test_off_mode_preserves_vllm_native_behavior(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
            )
        )
        original = self.numa_utils.configure_subprocess
        with (
            patch.dict(os.environ, {"KPAFFINITY_MODE": "off"}),
            patch.object(vllm_plugin, "resolve_automatic_nodes") as resolver,
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        resolver.assert_not_called()
        self.assertIs(self.numa_utils.configure_subprocess, original)
        self.assertEqual(self.calls, [(config, 0, None, "worker")])

    def test_off_mode_is_not_overridden_by_force_generic(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
            )
        )
        original = self.numa_utils.configure_subprocess
        with (
            patch.dict(
                os.environ,
                {
                    "KPAFFINITY_MODE": "off",
                    "KPAFFINITY_VLLM_FORCE_GENERIC": "1",
                },
            ),
            patch.object(vllm_plugin, "resolve_automatic_nodes") as resolver,
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        resolver.assert_not_called()
        self.assertIs(self.numa_utils.configure_subprocess, original)
        self.assertIsNone(config.parallel_config.numa_bind_nodes)
        self.assertEqual(self.calls, [(config, 0, None, "worker")])

    def test_explicit_cpus_are_preserved_when_nodes_are_resolved(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
                numa_bind_cpus=["4-7"],
            )
        )
        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                return_value=self.resolution([1], "generic"),
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with self.numa_utils.configure_subprocess(config, 0):
                pass

        self.assertEqual(config.parallel_config.numa_bind_nodes, [1])
        self.assertEqual(config.parallel_config.numa_bind_cpus, ["4-7"])

    def test_framework_binding_error_is_not_swallowed(self) -> None:
        config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                numa_bind=True,
                numa_bind_nodes=None,
                numa_bind_cpus=None,
            )
        )

        @contextmanager
        def failing_original(
            vllm_config,
            local_rank,
            dp_local_rank=None,
            process_kind="worker",
        ):
            raise RuntimeError("numactl execution failed")

        self.numa_utils.configure_subprocess = failing_original  # type: ignore[attr-defined]
        with (
            patch.object(vllm_plugin, "_current_platform", return_value=object()),
            patch.object(
                vllm_plugin,
                "resolve_automatic_nodes",
                return_value=self.resolution([1], "generic"),
            ),
            patch.object(vllm_plugin, "_vllm_version", return_value="0.23.0"),
        ):
            vllm_plugin.install()
            with (
                self.assertRaisesRegex(RuntimeError, "numactl execution failed"),
                self.numa_utils.configure_subprocess(config, 0),
            ):
                pass

        self.assertIsNone(config.parallel_config.numa_bind_nodes)

    def test_exact_cpu_policy_is_rejected_before_hook_installation(self) -> None:
        original = self.numa_utils.configure_subprocess
        with (
            patch.dict(os.environ, {"KPAFFINITY_CPU_POLICY": "exact"}),
            self.assertRaisesRegex(AffinityIntegrationError, "exact CPU policy"),
        ):
            vllm_plugin.install()

        self.assertIs(self.numa_utils.configure_subprocess, original)


if __name__ == "__main__":
    unittest.main()
