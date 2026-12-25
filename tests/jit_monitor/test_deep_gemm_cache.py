# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-CPU unit tests for the DeepGEMM JIT cache monitor."""

from unittest import mock

import pytest

from vllm.utils import jit_monitor

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _only_deep_gemm_monitor(monkeypatch):
    """Keep DeepGEMM tests off the other runtimes' process-global hooks."""

    def noop() -> None:
        return None

    for name in (
        "_setup_triton_autotuning_print",
        "_setup_triton_jit_hook",
        "_setup_cutedsl_jit_hook",
        "_setup_flydsl_jit_hook",
        "_setup_tilelang_jit_hook",
    ):
        monkeypatch.setattr(jit_monitor, name, noop)


def _set_cache_dir(monkeypatch, path) -> None:
    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(path))


def test_new_deep_gemm_artifact_warns(tmp_path, monkeypatch):
    cache_dir = tmp_path / "deep_gemm"
    cache_dir.mkdir()
    _set_cache_dir(monkeypatch, cache_dir)
    jit_monitor.activate()

    artifact = cache_dir / "kernel_abc" / "kernel.cubin"
    artifact.parent.mkdir()
    artifact.write_bytes(b"cubin")

    with mock.patch.object(jit_monitor.logger, "warning_once") as warning_once:
        new_artifacts = jit_monitor.check_deep_gemm_jit_cache()

    assert new_artifacts == ["kernel_abc/kernel.cubin"]
    warning_once.assert_called_once()
    msg = warning_once.call_args[0][0] % warning_once.call_args[0][1:]
    assert "DeepGEMM JIT compilation during inference" in msg
    assert "kernel_abc/kernel.cubin" in msg


def test_new_deep_gemm_artifact_raises_in_error_mode(tmp_path, monkeypatch):
    cache_dir = tmp_path / "deep_gemm"
    cache_dir.mkdir()
    _set_cache_dir(monkeypatch, cache_dir)
    jit_monitor.activate(mode="error")

    (cache_dir / "new_kernel.cubin").write_bytes(b"cubin")

    with pytest.raises(RuntimeError, match="DeepGEMM JIT compilation"):
        jit_monitor.check_deep_gemm_jit_cache()


def test_preexisting_deep_gemm_artifacts_are_not_reported(tmp_path, monkeypatch):
    cache_dir = tmp_path / "deep_gemm"
    artifact = cache_dir / "warm" / "kernel.cubin"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"cubin")
    _set_cache_dir(monkeypatch, cache_dir)
    jit_monitor.activate(mode="error")

    with mock.patch.object(jit_monitor.logger, "warning_once") as warning_once:
        new_artifacts = jit_monitor.check_deep_gemm_jit_cache()

    assert new_artifacts == []
    warning_once.assert_not_called()


def test_deep_gemm_check_reports_only_new_artifacts(tmp_path, monkeypatch):
    cache_dir = tmp_path / "deep_gemm"
    (cache_dir / "warm").mkdir(parents=True)
    (cache_dir / "warm" / "kernel.cubin").write_bytes(b"cubin")
    _set_cache_dir(monkeypatch, cache_dir)
    jit_monitor.activate()

    (cache_dir / "cold").mkdir()
    (cache_dir / "cold" / "kernel.cubin").write_bytes(b"cubin")

    with mock.patch.object(jit_monitor.logger, "warning_once") as warning_once:
        first = jit_monitor.check_deep_gemm_jit_cache()
        second = jit_monitor.check_deep_gemm_jit_cache()

    assert first == ["cold/kernel.cubin"]
    assert second == []
    warning_once.assert_called_once()


def test_deep_gemm_unset_cache_dir_is_noop(monkeypatch):
    monkeypatch.delenv("DG_JIT_CACHE_DIR", raising=False)
    jit_monitor.activate(mode="error")

    with mock.patch.object(jit_monitor.logger, "warning_once") as warning_once:
        assert jit_monitor.check_deep_gemm_jit_cache() == []

    warning_once.assert_not_called()


def test_deep_gemm_nonexistent_cache_dir_is_noop(tmp_path, monkeypatch):
    _set_cache_dir(monkeypatch, tmp_path / "missing")
    jit_monitor.activate(mode="error")

    with mock.patch.object(jit_monitor.logger, "warning_once") as warning_once:
        assert jit_monitor.check_deep_gemm_jit_cache() == []

    warning_once.assert_not_called()


def test_deep_gemm_check_is_noop_after_deactivate(tmp_path, monkeypatch):
    cache_dir = tmp_path / "deep_gemm"
    cache_dir.mkdir()
    _set_cache_dir(monkeypatch, cache_dir)
    jit_monitor.activate(mode="error")
    jit_monitor.deactivate()
    assert not jit_monitor.is_active()

    (cache_dir / "late_kernel.cubin").write_bytes(b"cubin")
    with mock.patch.object(jit_monitor.logger, "warning_once") as warning_once:
        assert jit_monitor.check_deep_gemm_jit_cache() == []

    warning_once.assert_not_called()
