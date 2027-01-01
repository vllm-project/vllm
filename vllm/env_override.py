# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
import importlib.util
import json
import os
import warnings


def _setup_atomgit_env() -> None:
    """Point Hugging Face Hub at AtomGit when VLLM_USE_ATOMGIT is set.

    Must run before `huggingface_hub` is imported: its endpoint is read once
    at import time. This mirrors the env setup the `atomgit` SDK performs on
    `import atomgit_hub`, so the rest of vLLM's Hugging Face download paths
    work against AtomGit unchanged.
    """
    if os.environ.get("VLLM_USE_ATOMGIT", "False").strip().lower() not in (
        "1",
        "true",
    ):
        return
    endpoint = "https://hub.atomgit.com"
    preset = os.environ.get("HF_ENDPOINT", "")
    if preset and preset.rstrip("/") != endpoint:
        warnings.warn(
            f"VLLM_USE_ATOMGIT is set: HF_ENDPOINT={preset} is replaced "
            f"with {endpoint}.",
            stacklevel=2,
        )
    # The flag also selects AtomGit repo ids, so it must decide the endpoint: a
    # preset HF_ENDPOINT (e.g. a Hugging Face mirror) does not have those repos.
    os.environ["HF_ENDPOINT"] = endpoint
    # AtomGit takes precedence; turning ModelScope off here covers every place
    # that checks it.
    os.environ["VLLM_USE_MODELSCOPE"] = "False"
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Use a dedicated cache: the HF cache is keyed by repo id, not endpoint, so
    # sharing it would let an AtomGit repo collide with a same-named repo pulled
    # from the real HF Hub. Only set when the user has not chosen their own.
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/atomgit"))
    # Reuse the token saved by `atomgit login` for private repositories.
    if "HF_TOKEN" not in os.environ:
        try:
            with open(os.path.expanduser("~/.atomgit/config.json")) as f:
                data = json.load(f)
            token = data.get("token") if isinstance(data, dict) else None
            if isinstance(token, str):
                os.environ["HF_TOKEN"] = token
        except (OSError, ValueError):
            pass


_setup_atomgit_env()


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
