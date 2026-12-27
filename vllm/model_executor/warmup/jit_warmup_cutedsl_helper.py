# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import importlib.metadata
import inspect
import os
import sys
import threading
import uuid
from abc import abstractmethod
from collections.abc import Callable, Mapping
from contextlib import suppress
from functools import cache
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeAlias, TypeVar

import torch

import vllm.envs as envs
from vllm.config.utils import hash_factors, normalize_value
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)

DEFAULT_CUTEDSL_COMPILE_OPTIONS = "--enable-tvm-ffi"
_CUTEDSL_DISK_CACHE_VERSION = "v1"
_CUTEDSL_EXPORT_SYMBOL = "vllm_cutedsl_kernel"

# Keep loaded ExternalBinaryModule wrappers alive for the process lifetime so
# GC never unloads the underlying TVM-FFI shared/object module.
_LOADED_CUTEDSL_MODULES: list[Any] = []
_FILE_HASH_CACHE: dict[Path, tuple[int, int, str]] = {}

CompileKeyT = TypeVar("CompileKeyT")
CuTeDSLLaunchSpec: TypeAlias = (
    tuple[CompileKeyT, tuple[Any, ...]]
    | tuple[CompileKeyT, tuple[Any, ...], Any]
    | tuple[
        CompileKeyT,
        tuple[Any, ...],
        Any,
        Callable[[], Any],
    ]
)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


@cache
def _cutedsl_static_env_fingerprint() -> dict[str, str]:
    return {
        "schema": _CUTEDSL_DISK_CACHE_VERSION,
        "vllm": VLLM_VERSION,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "",
        "nvidia_cutlass_dsl": _pkg_version("nvidia-cutlass-dsl"),
        "nvidia_cutlass_dsl_libs": _pkg_version("nvidia-cutlass-dsl-libs-base"),
        "apache_tvm_ffi": _pkg_version("apache-tvm-ffi"),
    }


def _cutedsl_device_fingerprint() -> dict[str, str | int]:
    if current_platform.is_cuda() and torch.cuda.is_available():
        dev = (
            torch.accelerator.current_device_index()
            if torch.cuda.is_initialized()
            else 0
        )
        props = torch.cuda.get_device_properties(dev)
        return {
            "arch": f"sm_{props.major}{props.minor}",
            "device_name": props.name,
            "sm_count": props.multi_processor_count,
        }
    cap = current_platform.get_device_capability()
    arch = f"sm_{cap[0]}{cap[1]}" if cap is not None else "unknown"
    return {"arch": arch, "device_name": "", "sm_count": 0}


def _file_sha256(path: Path) -> str:
    st = path.stat()
    cached = _FILE_HASH_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    _FILE_HASH_CACHE[path] = (st.st_mtime_ns, st.st_size, digest)
    return digest


def _source_file(obj: Any) -> Path | None:
    if obj is None:
        return None
    with suppress(TypeError):
        src = inspect.getsourcefile(obj)
        if src:
            p = Path(src).resolve()
            if p.is_file():
                return p
    return None


def _kernel_source_hashes(kernel_cls: type[Any]) -> list[tuple[str, str]] | None:
    # Require an on-disk subclass source file so dynamic/REPL classes never collide.
    cls_path = _source_file(kernel_cls)
    if cls_path is None:
        return None
    paths = {cls_path}
    for obj in (getattr(kernel_cls, "kernel", None), VllmCuTeDSLJitKernel):
        if (p := _source_file(obj)) is not None:
            paths.add(p)
    return [(p.name, _file_sha256(p)) for p in sorted(paths)]


def _cutedsl_disk_cache_path(
    kernel_cls: type[Any],
    compile_key: Any,
    *,
    options: str = DEFAULT_CUTEDSL_COMPILE_OPTIONS,
) -> Path | None:
    if envs.VLLM_DISABLE_COMPILE_CACHE:
        return None
    if (source_hashes := _kernel_source_hashes(kernel_cls)) is None:
        return None
    try:
        canonical_key = normalize_value(compile_key)
    except TypeError:
        return None
    env_fp = {
        **_cutedsl_static_env_fingerprint(),
        **_cutedsl_device_fingerprint(),
        "options": options,
    }
    digest = hash_factors(
        {
            "env": env_fp,
            "kernel": f"{kernel_cls.__module__}.{kernel_cls.__qualname__}",
            "sources": source_hashes,
            "compile_key": canonical_key,
        }
    )[:32]
    return (
        Path(envs.VLLM_CACHE_ROOT)
        / "cutedsl_cache"
        / str(env_fp["arch"])
        / kernel_cls.__name__
        / f"{digest}.o"
    )


def load_cutedsl_from_disk(object_path: Path) -> Any:
    import cutlass.cute as cute

    module = cute.runtime.load_module(str(object_path), enable_tvm_ffi=True)
    fn = getattr(module, _CUTEDSL_EXPORT_SYMBOL)
    _LOADED_CUTEDSL_MODULES.append(module)
    return fn


def save_cutedsl_to_disk(compiled: Any, object_path: Path) -> bool:
    export_to_c = getattr(compiled, "export_to_c", None)
    if not callable(export_to_c):
        return False
    tmp_path = object_path.with_name(
        f"{object_path.stem}.tmp.{os.getpid()}.{threading.get_ident()}"
        f".{uuid.uuid4().hex[:8]}.o"
    )
    try:
        object_path.parent.mkdir(parents=True, exist_ok=True)
        export_to_c(str(tmp_path), function_name=_CUTEDSL_EXPORT_SYMBOL)
        os.replace(tmp_path, object_path)
        return True
    except Exception:
        logger.warning(
            "Failed to persist CuTeDSL kernel artifact to %s.",
            object_path,
            exc_info=True,
        )
        return False
    finally:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)


def cutedsl_fake_stream(*, use_tvm_ffi_env_stream: bool = True) -> Any:
    import cutlass.cute as cute

    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=use_tvm_ffi_env_stream)


def compile_cutedsl(
    entry: Callable[..., Any],
    *args: Any,
    options: str = DEFAULT_CUTEDSL_COMPILE_OPTIONS,
    use_tvm_ffi_env_stream: bool = True,
) -> Any:
    import cutlass.cute as cute

    return cute.compile(
        entry,
        *args,
        cutedsl_fake_stream(use_tvm_ffi_env_stream=use_tvm_ffi_env_stream),
        options=options,
    )


class VllmCuTeDSLJitKernel(VllmJitKernel[CompileKeyT], Generic[CompileKeyT]):
    """CuTeDSL owner whose compiled executor is shared by warmup and runtime."""

    kernel: ClassVar[Any]
    compile_options: ClassVar[str] = DEFAULT_CUTEDSL_COMPILE_OPTIONS
    bind_launch_inputs = False

    @abstractmethod
    def warmup_inputs(self, compile_key: CompileKeyT) -> tuple[Any, ...]:
        """Return fake arguments that compile one executor specialization."""
        raise NotImplementedError

    def compile(self, compile_key: CompileKeyT) -> None:
        if compile_key in self._compiled_cache:
            return
        cache_path = _cutedsl_disk_cache_path(
            type(self), compile_key, options=self.compile_options
        )
        if cache_path is not None and cache_path.is_file():
            try:
                self._compiled_cache[compile_key] = load_cutedsl_from_disk(cache_path)
                return
            except Exception:
                logger.warning(
                    "Failed to load cached CuTeDSL kernel from %s; recompiling.",
                    cache_path,
                    exc_info=True,
                )
                with suppress(OSError):
                    cache_path.unlink(missing_ok=True)
        compile_kwargs = (
            {"options": self.compile_options}
            if self.compile_options != DEFAULT_CUTEDSL_COMPILE_OPTIONS
            else {}
        )
        compiled = compile_cutedsl(
            self.kernel(compile_key),
            *self.warmup_inputs(compile_key),
            **compile_kwargs,
        )
        if cache_path is not None:
            save_cutedsl_to_disk(compiled, cache_path)
        self._compiled_cache[compile_key] = compiled

    def launch(
        self,
        launch_spec: CuTeDSLLaunchSpec[CompileKeyT],
        _inputs: Mapping[str, Any],
    ) -> Any:
        # (compile_key, args), optionally followed by output and epilogue.
        compile_key, launch_args = launch_spec[:2]
        executor = self._get_or_compile(compile_key)
        result = executor(*launch_args)
        if len(launch_spec) == 4:
            return launch_spec[3]()
        return launch_spec[2] if len(launch_spec) == 3 else result
