# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import builtins
import logging
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import pytest
import torch

from vllm.platforms import (
    _is_amd_zen_cpu,
    cpu_platform_plugin,
    resolve_current_platform_cls_qualname,
)


def test_is_amd_zen_cpu_detects_amd_with_avx512():
    cpuinfo = "vendor_id: AuthenticAMD\nflags: avx avx2 avx512f avx512bw"
    with (
        patch("os.path.exists", return_value=True),
        patch("builtins.open", mock_open(read_data=cpuinfo)),
    ):
        assert _is_amd_zen_cpu()


def test_is_amd_zen_cpu_returns_false_for_amd_without_avx512():
    cpuinfo = "vendor_id: AuthenticAMD\nflags: avx avx2"
    with (
        patch("os.path.exists", return_value=True),
        patch("builtins.open", mock_open(read_data=cpuinfo)),
    ):
        assert not _is_amd_zen_cpu()


def test_is_amd_zen_cpu_returns_false_for_intel_with_avx512():
    cpuinfo = "vendor_id: GenuineIntel\nflags: avx avx2 avx512f"
    with (
        patch("os.path.exists", return_value=True),
        patch("builtins.open", mock_open(read_data=cpuinfo)),
    ):
        assert not _is_amd_zen_cpu()


def test_is_amd_zen_cpu_returns_false_when_cpuinfo_missing():
    with patch("os.path.exists", return_value=False):
        assert not _is_amd_zen_cpu()


def test_cpu_target_selects_cpu_platform_from_non_cpu_wheel(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")

    with (
        patch("vllm.platforms.vllm_version_matches_substr") as version_matches,
        patch("vllm.platforms._is_amd_zen_cpu", return_value=False),
        patch("vllm.platforms.rocm_platform_plugin") as rocm_plugin,
    ):
        assert (
            resolve_current_platform_cls_qualname() == "vllm.platforms.cpu.CpuPlatform"
        )

    # An explicit target does not depend on the installed wheel's version
    # suffix or host accelerators (a native CI job can reuse a ROCm wheel).
    version_matches.assert_not_called()
    rocm_plugin.assert_not_called()


def test_broken_zentorch_falls_back_to_cpu_platform(caplog_vllm):
    original_import = builtins.__import__

    def import_with_broken_zentorch(name, *args, **kwargs):
        if name == "zentorch":
            raise OSError("incompatible shared library")
        return original_import(name, *args, **kwargs)

    with (
        patch("vllm.platforms.envs.VLLM_TARGET_DEVICE", "cuda"),
        patch.dict(
            "vllm.platforms.builtin_platform_plugins",
            {"cpu": cpu_platform_plugin},
            clear=True,
        ),
        patch("vllm.platforms.load_plugins_by_group", return_value={}),
        patch("vllm.platforms.vllm_version_matches_substr", return_value=True),
        patch("vllm.platforms._is_amd_zen_cpu", return_value=True),
        patch.object(builtins, "__import__", side_effect=import_with_broken_zentorch),
        caplog_vllm.at_level(logging.DEBUG, logger="vllm.platforms"),
    ):
        platform = resolve_current_platform_cls_qualname()

    assert platform == "vllm.platforms.cpu.CpuPlatform"
    assert "zentorch failed to import" in caplog_vllm.text
    assert "OSError: incompatible shared library" in caplog_vllm.text


def test_zentorch_failure_other_than_oserror_is_not_recovered(caplog_vllm):
    original_import = builtins.__import__

    def import_with_broken_zentorch(name, *args, **kwargs):
        if name == "zentorch":
            raise RuntimeError("unknown zentorch failure")
        return original_import(name, *args, **kwargs)

    with (
        patch("vllm.platforms.envs.VLLM_TARGET_DEVICE", "cuda"),
        patch.dict(
            "vllm.platforms.builtin_platform_plugins",
            {"cpu": cpu_platform_plugin},
            clear=True,
        ),
        patch("vllm.platforms.load_plugins_by_group", return_value={}),
        patch("vllm.platforms.vllm_version_matches_substr", return_value=True),
        patch("vllm.platforms._is_amd_zen_cpu", return_value=True),
        patch.object(builtins, "__import__", side_effect=import_with_broken_zentorch),
        caplog_vllm.at_level(logging.DEBUG, logger="vllm.platforms"),
    ):
        platform = resolve_current_platform_cls_qualname()

    assert platform == "vllm.platforms.interface.UnspecifiedPlatform"
    assert "RuntimeError: unknown zentorch failure" in caplog_vllm.text


def test_platform_plugin_failure_is_logged(caplog_vllm):
    def failing_plugin():
        raise RuntimeError("plugin exploded")

    with (
        patch("vllm.platforms.envs.VLLM_TARGET_DEVICE", "cuda"),
        patch.dict(
            "vllm.platforms.builtin_platform_plugins",
            {"cpu": failing_plugin},
            clear=True,
        ),
        patch("vllm.platforms.load_plugins_by_group", return_value={}),
        caplog_vllm.at_level(logging.DEBUG, logger="vllm.platforms"),
    ):
        platform = resolve_current_platform_cls_qualname()

    assert platform == "vllm.platforms.interface.UnspecifiedPlatform"
    assert "Platform plugin cpu failed during detection" in caplog_vllm.text
    assert "RuntimeError: plugin exploded" in caplog_vllm.text


@pytest.mark.parametrize("fp16_supported", [True, False])
def test_zen_cpu_supported_dtypes_track_fp16_capability(fp16_supported):
    from vllm.platforms.zen_cpu import ZenCpuPlatform

    # zentorch is absent on most CI hosts, so torch.ops.zentorch has to be
    # stood up rather than patched in place.
    zentorch_ops = SimpleNamespace(zentorch_is_fp16_supported=lambda: fp16_supported)
    with patch.object(torch.ops, "zentorch", zentorch_ops, create=True):
        dtypes = ZenCpuPlatform().supported_dtypes

    # bf16 stays first so `--dtype auto` resolves to it on every Zen part.
    assert dtypes[0] is torch.bfloat16
    assert (torch.float16 in dtypes) is fp16_supported


def test_zen_host_with_zentorch_resolves_zen_platform():
    """On a Zen host with zentorch, vLLM must not fall back to CpuPlatform."""
    pytest.importorskip("zentorch")
    if not hasattr(torch.ops.zentorch, "zentorch_is_fp16_supported"):
        pytest.skip("zentorch is importable but registers no ops")
    if not _is_amd_zen_cpu():
        pytest.skip("not an AMD Zen CPU with AVX-512")
    from vllm.platforms.zen_cpu import ZenCpuPlatform

    assert (
        resolve_current_platform_cls_qualname()
        == "vllm.platforms.zen_cpu.ZenCpuPlatform"
    )
    dtypes = ZenCpuPlatform().supported_dtypes
    assert dtypes[0] is torch.bfloat16
    fp16_supported = bool(torch.ops.zentorch.zentorch_is_fp16_supported())
    assert (torch.float16 in dtypes) is fp16_supported
