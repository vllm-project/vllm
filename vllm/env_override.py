# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
import importlib.util
import os


def _get_torch_root():
    """Locate the installed torch package without importing it."""
    spec = importlib.util.find_spec("torch")
    if not spec:
        return None
    if spec.origin:
        return os.path.dirname(spec.origin)
    if spec.submodule_search_locations:
        return spec.submodule_search_locations[0]
    return None


def _get_torch_version_attr(attr):
    """Read an attribute of torch.version without importing torch.

    PyTorch version must not be determined by importing directly
    because it will trigger the CUDA initialization, losing the
    chance to set the LD_LIBRARY_PATH beforehand.
    """
    try:
        torch_root = _get_torch_root()
        if not torch_root:
            return None
        version_path = os.path.join(torch_root, "version.py")
        if not os.path.exists(version_path):
            return None
        # Load the version module without importing torch
        ver_spec = importlib.util.spec_from_file_location("torch.version", version_path)
        if not ver_spec or not ver_spec.loader:
            return None
        module = importlib.util.module_from_spec(ver_spec)
        # Avoid registering in sys.modules to not confuse future imports
        ver_spec.loader.exec_module(module)
        return getattr(module, attr, None)
    except Exception:
        return None


def _get_torch_cuda_version():
    """Peripheral function to _maybe_set_cuda_compatibility_path()."""
    return _get_torch_version_attr("cuda")


def _maybe_set_cuda_compatibility_path():
    """Set LD_LIBRARY_PATH for CUDA forward compatibility if enabled.

    Must run before 'import torch' since torch loads CUDA shared libraries
    at import time and the dynamic linker only consults LD_LIBRARY_PATH when
    a library is first loaded.

    CUDA forward compatibility is only supported on select professional and
    datacenter NVIDIA GPUs. Consumer GPUs (GeForce, RTX) do not support it
    and will get Error 803 if compat libs are loaded.
    """
    enable = os.environ.get("VLLM_ENABLE_CUDA_COMPATIBILITY", "0").strip().lower() in (
        "1",
        "true",
    )
    if not enable:
        return

    cuda_compat_path = os.environ.get("VLLM_CUDA_COMPATIBILITY_PATH", "")
    if not cuda_compat_path or not os.path.isdir(cuda_compat_path):
        conda_prefix = os.environ.get("CONDA_PREFIX", "")
        conda_compat = os.path.join(conda_prefix, "cuda-compat")
        if conda_prefix and os.path.isdir(conda_compat):
            cuda_compat_path = conda_compat
    if not cuda_compat_path or not os.path.isdir(cuda_compat_path):
        torch_cuda_version = _get_torch_cuda_version()
        if torch_cuda_version:
            default_path = f"/usr/local/cuda-{torch_cuda_version}/compat"
            if os.path.isdir(default_path):
                cuda_compat_path = default_path
    if not cuda_compat_path or not os.path.isdir(cuda_compat_path):
        return

    norm_path = os.path.normpath(cuda_compat_path)
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    ld_paths = existing.split(os.pathsep) if existing else []

    if ld_paths and ld_paths[0] and os.path.normpath(ld_paths[0]) == norm_path:
        return  # Already at the front

    new_paths = [norm_path] + [
        p for p in ld_paths if not p or os.path.normpath(p) != norm_path
    ]
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(new_paths)


def _get_cgroup_cpu_quota():
    """Return the cgroup CPU limit (cores) when one is configured."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as f:
            quota, period = f.read().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) / int(period)) or 1)
    except (OSError, ValueError):
        pass
    try:
        with open(
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8"
        ) as quota_f, open(
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8"
        ) as period_f:
            quota = int(quota_f.read().strip())
            period = int(period_f.read().strip())
        if quota > 0 and period > 0:
            return max(1, int(quota / period) or 1)
    except (OSError, ValueError):
        pass
    return None


def _get_meminfo_available_bytes():
    """Return MemAvailable (bytes) from /proc/meminfo when available."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _get_cgroup_memory_available_bytes():
    """Return the memory left under the cgroup limit when one is configured."""
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            with open(limit_path, encoding="utf-8") as f:
                raw = f.read().strip()
            if not raw or raw == "max":
                continue
            limit = int(raw)
            # cgroup v1 reports a huge sentinel value when unlimited.
            if not (0 < limit < (1 << 60)):
                continue
        except (OSError, ValueError):
            continue
        try:
            with open(usage_path, encoding="utf-8") as f:
                usage = int(f.read().strip())
        except (OSError, ValueError):
            return limit
        return max(0, limit - usage)
    return None


def _get_available_memory_bytes():
    """Best-effort bytes still available to this process."""
    candidates = [
        value
        for value in (
            _get_meminfo_available_bytes(),
            _get_cgroup_memory_available_bytes(),
        )
        if value is not None
    ]
    if candidates:
        return min(candidates)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def _default_flashinfer_jit_max_jobs() -> int:
    """Pick a memory-safe ninja job count for FlashInfer JIT compilation.

    FlashInfer builds kernels with ninja/nvcc during first startup. Each
    nvcc/cicc process can allocate well over 1 GiB, so using every CPU in a
    container with a large host cpuset can exhaust the cgroup memory limit
    and kill EngineCore before the server becomes ready. Respect an explicit
    MAX_JOBS setting; otherwise cap parallelism based on the effective CPU
    quota and the memory still available to this process (roughly 8 GiB per
    compiler job).
    """
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_count = os.cpu_count() or 1
    quota = _get_cgroup_cpu_quota()
    if quota is not None:
        cpu_count = min(cpu_count, quota)
    jobs = max(1, cpu_count // 2)

    memory_bytes = _get_available_memory_bytes()
    if memory_bytes:
        jobs = min(jobs, max(1, memory_bytes // (8 * 1024**3)))
    return max(1, min(jobs, 8))


_maybe_set_cuda_compatibility_path()

# ROCm: a parent that used the GPU exports ROCPROFILER_REGISTER_LIBRARY, which
# makes rocprofiler-sdk initialize before torch's profiler can register with it.
if _get_torch_version_attr("hip") and not os.environ.get("ROCP_TOOL_LIBRARIES"):
    os.environ.setdefault("ROCPROFILER_REGISTER_FORCE_LOAD", "0")

import torch

from vllm.utils.torch_version import is_torch_equal_or_newer

# set some common config/environment variables that should be set
# for all processes created by vllm and all processes
# that interact with vllm workers.
# they are executed whenever `import vllm` is called.

# see https://github.com/vllm-project/vllm/pull/15951
# it avoids unintentional cuda initialization from torch.cuda.is_available()
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

# see https://github.com/vllm-project/vllm/issues/10480 and
# https://github.com/vllm-project/vllm/issues/10619.
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

# FlashInfer JIT compilation uses ninja and reads MAX_JOBS. On hybrid models
# such as Qwen3.8/Qwen4, a first launch on RTX PRO 6000 (SM120) can spawn
# dozens of nvcc/cicc jobs and get the engine killed by the cgroup memory
# limit. Provide a conservative default unless the user sets MAX_JOBS.
os.environ.setdefault("MAX_JOBS", str(_default_flashinfer_jit_max_jobs()))

# Enable Triton autotuning result caching to disk by default.
# Without this, Triton re-runs autotuning on every process restart,
# adding significant latency to the first inference request.
# This writes autotuning results to TRITON_CACHE_DIR.
# It can still be overridden by setting TRITON_CACHE_AUTOTUNING=0
# in the environment.
os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")

# When unset, TileLang routes JIT temp dirs through a world-shared
# /tmp/tvm-debug-mode-tempdirs/ whose ownership is pinned to whichever
# user compiled first, breaking every other user on a shared host.
# Opt into per-process tempdirs unless the user explicitly chose the
# debug layout (see https://github.com/vllm-project/vllm/issues/41410).
os.environ.setdefault("TILELANG_CLEANUP_TEMP_FILES", "1")

# ===================================================
# torch < 2.13 Inductor implicit-fallback log message
# ===================================================
# Before torch 2.13, GraphLowering.call_function builds
#   log.info("Creating implicit fallback for:\n%s",
#            error.operator_str(target, args, kwargs))
# eagerly, even when INFO logging is off. operator_str stringifies every IR
# argument and IRNode.__str__ has no depth or cycle protection, so deep IR
# with shared nodes can effectively hang compilation (see #42129, #43111).
# Only print the target for vllm ops. Remove once every platform pins
# torch >= 2.13.

_VLLM_FALLBACK_NAMESPACE_PREFIXES = ("vllm::", "vllm_aiter::")


def _apply_inductor_operator_str_patch() -> None:
    from torch._inductor.exc import OperatorIssue

    original = OperatorIssue.operator_str

    def operator_str(target, args, kwargs) -> str:
        name = target.name() if hasattr(target, "name") else str(target)
        if name.startswith(_VLLM_FALLBACK_NAMESPACE_PREFIXES):
            return f"  target: {target}"
        return original(target, args, kwargs)

    OperatorIssue.operator_str = staticmethod(operator_str)


def _patch_inductor_operator_str_if_needed():
    """Shorten the implicit-fallback message for vllm ops on torch < 2.13.

    Defers application until torch._inductor.exc is imported, so that
    importing vllm does not import torch._inductor.
    """
    if is_torch_equal_or_newer("2.13.0.dev"):
        return

    import sys

    target_name = "torch._inductor.exc"
    if target_name in sys.modules:
        _apply_inductor_operator_str_patch()
        return

    import importlib.abc

    class _OperatorStrPatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return None
            original_exec = spec.loader.exec_module

            def _exec_then_patch(module):
                original_exec(module)
                _apply_inductor_operator_str_patch()

            spec.loader.exec_module = _exec_then_patch  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _OperatorStrPatchFinder())


_patch_inductor_operator_str_if_needed()


def _apply_inductor_pattern_matcher_patch() -> None:
    """Allow custom ops and functionalization wrappers with unsupported dtypes."""
    from torch._inductor import pattern_matcher
    from torch._inductor.lowering import fallback_node_due_to_unsupported_type

    def fallback_for_builtin(node, allow_cpu_inputs=True):
        return (
            isinstance(node.target, torch._ops.OpOverload)
            and torch._library.utils.is_builtin(node.target)
            and fallback_node_due_to_unsupported_type(node, allow_cpu_inputs)
        )

    pattern_matcher.fallback_node_due_to_unsupported_type = fallback_for_builtin


def _patch_inductor_pattern_matcher() -> None:
    """Apply the backport when Inductor imports its pattern matcher."""
    import sys

    target_name = "torch._inductor.pattern_matcher"
    if target_name in sys.modules:
        _apply_inductor_pattern_matcher_patch()
        return

    import importlib.abc

    class _PatternMatcherPatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return None
            original_exec = spec.loader.exec_module

            def _exec_then_patch(module):
                original_exec(module)
                _apply_inductor_pattern_matcher_patch()

            spec.loader.exec_module = _exec_then_patch  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _PatternMatcherPatchFinder())


# Remove once the minimum supported torch includes
# https://github.com/pytorch/pytorch/pull/196013.
if not is_torch_equal_or_newer("2.16.0.dev"):
    _patch_inductor_pattern_matcher()
