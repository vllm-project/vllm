# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.model_executor.warmup import jit_warmup_cutedsl_helper
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    DEFAULT_CUTEDSL_COMPILE_OPTIONS,
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)


class _TestCuTeDSLKernel(VllmCuTeDSLJitKernel["_TestCuTeDSLKernel.CompileKey"]):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        variant: int

    @staticmethod
    def kernel(compile_key: CompileKey) -> tuple[str, int]:
        return "entry", compile_key.variant

    def dispatch(self, *, variant: int) -> CompileKey:
        return self.CompileKey(variant=variant)

    def get_warmup_keys(self) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(variant=(1, 2))

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        return (f"fake-{compile_key.variant}",)

    @kernel_launcher
    def __call__(
        self,
        payload: str,
        *,
        variant: int,
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        compile_key = self.dispatch(variant=variant)
        return compile_key, (payload,)


class _CustomOptionsCuTeDSLKernel(_TestCuTeDSLKernel):
    compile_options = f"{DEFAULT_CUTEDSL_COMPILE_OPTIONS} --opt-level 2"


def test_cutedsl_launcher_reuses_compiled_executor(monkeypatch) -> None:
    compile_calls: list[tuple[Any, tuple[Any, ...]]] = []
    launch_calls: list[tuple[int, tuple[Any, ...]]] = []

    def compile_cutedsl(entry: tuple[str, int], *args: Any) -> Any:
        compile_calls.append((entry, args))
        variant = entry[1]

        def executor(*runtime_args: Any) -> tuple[int, tuple[Any, ...]]:
            launch_calls.append((variant, runtime_args))
            return variant, runtime_args

        return executor

    monkeypatch.setattr(
        jit_warmup_cutedsl_helper,
        "compile_cutedsl",
        compile_cutedsl,
    )
    kernel = _TestCuTeDSLKernel()
    compile_key = kernel.CompileKey(variant=1)

    kernel.compile(compile_key)
    kernel.compile(compile_key)
    assert compile_calls == [(("entry", 1), ("fake-1",))]

    assert kernel("runtime", variant=1) == (1, ("runtime",))
    assert kernel("other", variant=2) == (2, ("other",))
    assert compile_calls == [
        (("entry", 1), ("fake-1",)),
        (("entry", 2), ("fake-2",)),
    ]
    assert launch_calls == [(1, ("runtime",)), (2, ("other",))]


def test_cutedsl_launcher_runs_post_launch_finalizer(monkeypatch) -> None:
    events: list[str] = []

    def compile_cutedsl(entry: tuple[str, int], *args: Any) -> Any:
        def executor(*runtime_args: Any) -> None:
            events.append("launch")

        return executor

    class FinalizedKernel(_TestCuTeDSLKernel):
        @kernel_launcher
        def __call__(
            self,
            payload: str,
            *,
            variant: int,
        ) -> CuTeDSLLaunchSpec[_TestCuTeDSLKernel.CompileKey]:
            compile_key = self.dispatch(variant=variant)

            def finalize() -> str:
                events.append("finalize")
                return "output"

            return compile_key, (payload,), "unused", finalize

    monkeypatch.setattr(
        jit_warmup_cutedsl_helper,
        "compile_cutedsl",
        compile_cutedsl,
    )

    assert FinalizedKernel()("runtime", variant=1) == "output"
    assert events == ["launch", "finalize"]


class _ExportableExecutor:
    def __init__(self, variant: int) -> None:
        self.variant = variant

    def export_to_c(self, path: str, *, function_name: str) -> None:
        Path(path).write_text(f"{function_name}:{self.variant}", encoding="utf-8")

    def __call__(self, *args: Any) -> tuple[str, int, tuple[Any, ...]]:
        return "compiled", self.variant, args


def test_cutedsl_disk_cache_persists_and_reloads(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")

    compile_calls: list[int] = []
    load_calls: list[Path] = []

    def fake_compile(entry: tuple[str, int], *args: Any) -> _ExportableExecutor:
        compile_calls.append(entry[1])
        return _ExportableExecutor(entry[1])

    def fake_load(path: Path) -> Any:
        load_calls.append(path)
        payload = path.read_text(encoding="utf-8")
        return lambda *args: ("reloaded", payload, args)

    monkeypatch.setattr(jit_warmup_cutedsl_helper, "compile_cutedsl", fake_compile)
    monkeypatch.setattr(jit_warmup_cutedsl_helper, "load_cutedsl_from_disk", fake_load)

    k1 = _TestCuTeDSLKernel()
    assert k1("x", variant=7) == ("compiled", 7, ("x",))
    assert compile_calls == [7]
    assert load_calls == []

    # Fresh kernel instance simulates a restarted process hitting disk cache.
    k2 = _TestCuTeDSLKernel()
    assert k2("y", variant=7) == ("reloaded", "vllm_cutedsl_kernel:7", ("y",))
    assert compile_calls == [7]
    assert len(load_calls) == 1
    assert load_calls[0].suffix == ".o"


def test_cutedsl_disk_cache_honors_disable_env_and_recovers_corrupt_file(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    assert (
        jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
            _TestCuTeDSLKernel, _TestCuTeDSLKernel.CompileKey(variant=1)
        )
        is None
    )

    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    cache_path = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _TestCuTeDSLKernel, _TestCuTeDSLKernel.CompileKey(variant=3)
    )
    assert cache_path is not None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(b"corrupt")

    compile_calls: list[int] = []

    def fake_compile(entry: tuple[str, int], *args: Any) -> _ExportableExecutor:
        compile_calls.append(entry[1])
        return _ExportableExecutor(entry[1])

    def failing_load(path: Path) -> Any:
        raise RuntimeError("bad object file")

    monkeypatch.setattr(jit_warmup_cutedsl_helper, "compile_cutedsl", fake_compile)
    monkeypatch.setattr(
        jit_warmup_cutedsl_helper, "load_cutedsl_from_disk", failing_load
    )

    k = _TestCuTeDSLKernel()
    assert k("z", variant=3) == ("compiled", 3, ("z",))
    assert compile_calls == [3]
    assert cache_path.read_text(encoding="utf-8") == "vllm_cutedsl_kernel:3"


def test_cutedsl_save_cleans_up_temp_file_on_export_failure(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")

    class _FailingExportExecutor:
        def export_to_c(self, path: str, *, function_name: str) -> None:
            Path(path).write_bytes(b"partial")
            raise RuntimeError("export failed")

        def __call__(self, *args: Any) -> str:
            return "ok"

    monkeypatch.setattr(
        jit_warmup_cutedsl_helper,
        "compile_cutedsl",
        lambda entry, *args: _FailingExportExecutor(),
    )

    cache_path = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _TestCuTeDSLKernel, _TestCuTeDSLKernel.CompileKey(variant=9)
    )
    assert cache_path is not None

    k = _TestCuTeDSLKernel()
    assert k("arg", variant=9) == "ok"
    assert not cache_path.exists()
    assert list(cache_path.parent.glob("*")) == []


def test_cutedsl_disk_cache_invalidates_on_source_device_and_options_change(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")

    # Custom compile_options must produce a distinct cache path and pass through.
    seen_options: list[str] = []

    def fake_compile(
        entry: tuple[str, int], *args: Any, options: str = ""
    ) -> _ExportableExecutor:
        seen_options.append(options)
        return _ExportableExecutor(entry[1])

    monkeypatch.setattr(jit_warmup_cutedsl_helper, "compile_cutedsl", fake_compile)
    p_default = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _CustomOptionsCuTeDSLKernel,
        _CustomOptionsCuTeDSLKernel.CompileKey(variant=1),
        options=DEFAULT_CUTEDSL_COMPILE_OPTIONS,
    )
    p_custom = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _CustomOptionsCuTeDSLKernel,
        _CustomOptionsCuTeDSLKernel.CompileKey(variant=1),
        options=_CustomOptionsCuTeDSLKernel.compile_options,
    )
    assert p_default is not None and p_custom is not None
    assert p_default != p_custom
    _CustomOptionsCuTeDSLKernel().compile(
        _CustomOptionsCuTeDSLKernel.CompileKey(variant=1)
    )
    assert seen_options == [_CustomOptionsCuTeDSLKernel.compile_options]

    mod_path = tmp_path / "dynamic_cutedsl_kernel.py"
    mod_code = """
from dataclasses import dataclass
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import VllmCuTeDSLJitKernel

class DynKernel(VllmCuTeDSLJitKernel["DynKernel.CompileKey"]):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        x: int

    @staticmethod
    def kernel(compile_key):
        return compile_key.x

    def get_warmup_keys(self):
        return [self.CompileKey(x=1)]

    def warmup_inputs(self, compile_key):
        return ()
"""
    mod_path.write_text(mod_code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_dyn_cutedsl_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        key = mod.DynKernel.CompileKey(x=1)
        p1 = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(mod.DynKernel, key)
        assert p1 is not None

        # Editing the kernel source file must invalidate both the stat cache
        # and the resulting disk cache path.
        mod_path.write_text(mod_code + "\n# modified kernel\n", encoding="utf-8")
        p2 = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(mod.DynKernel, key)
        assert p2 is not None
        assert p2 != p1

        # Changing GPU SKU (same sm_90, different SM count) must also change path.
        monkeypatch.setattr(
            jit_warmup_cutedsl_helper.current_platform, "is_cuda", lambda: True
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: SimpleNamespace(
                major=9,
                minor=0,
                name="NVIDIA H100 80GB HBM3",
                multi_processor_count=132,
            ),
        )
        p_sxm = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(mod.DynKernel, key)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: SimpleNamespace(
                major=9, minor=0, name="NVIDIA H100 PCIe", multi_processor_count=114
            ),
        )
        p_pcie = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(mod.DynKernel, key)
        assert p_sxm is not None and p_pcie is not None
        assert p_sxm != p_pcie
    finally:
        sys.modules.pop(spec.name, None)


def test_cutedsl_disk_cache_key_handles_dtypes_dicts_special_floats_and_unsupported(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")

    @dataclass(frozen=True)
    class _Key:
        dtype: torch.dtype
        dims: tuple[int, ...]

    p1 = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _TestCuTeDSLKernel, _Key(dtype=torch.bfloat16, dims=(128, 64))
    )
    p2 = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _TestCuTeDSLKernel, _Key(dtype=torch.float8_e4m3fn, dims=(128, 64))
    )
    assert p1 is not None and p2 is not None and p1 != p2

    # Mixed / non-orderable dict keys and special floats must hash cleanly.
    d1 = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _TestCuTeDSLKernel, {torch.bfloat16: 1, torch.float16: 2, 3: "x"}
    )
    d2 = jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(
        _TestCuTeDSLKernel, {3: "x", torch.float16: 2, torch.bfloat16: 1}
    )
    assert d1 is not None and d1 == d2

    special_paths = {
        jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(_TestCuTeDSLKernel, x)
        for x in (float("nan"), float("inf"), float("-inf"))
    }
    assert None not in special_paths and len(special_paths) == 3

    # Unsupported key types must gracefully fall back to in-memory-only caching.
    assert (
        jit_warmup_cutedsl_helper._cutedsl_disk_cache_path(_TestCuTeDSLKernel, object())
        is None
    )


def test_cutedsl_save_handles_unwritable_cache_dir_and_load_failure_no_leak(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "ro_cache"))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")

    def fail_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    monkeypatch.setattr(
        jit_warmup_cutedsl_helper,
        "compile_cutedsl",
        lambda entry, *args: _ExportableExecutor(entry[1]),
    )

    # Read-only cache directory must not break in-memory compilation/execution.
    k = _TestCuTeDSLKernel()
    assert k("arg", variant=11) == ("compiled", 11, ("arg",))

    # A loaded module missing the exported symbol must not leak into
    # _LOADED_CUTEDSL_MODULES.
    fake_cute = SimpleNamespace(
        runtime=SimpleNamespace(load_module=lambda _path, **_kw: SimpleNamespace())
    )
    fake_cutlass = SimpleNamespace(cute=fake_cute)
    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)

    before_len = len(jit_warmup_cutedsl_helper._LOADED_CUTEDSL_MODULES)
    with pytest.raises(AttributeError):
        jit_warmup_cutedsl_helper.load_cutedsl_from_disk(tmp_path / "bad.o")
    assert len(jit_warmup_cutedsl_helper._LOADED_CUTEDSL_MODULES) == before_len
