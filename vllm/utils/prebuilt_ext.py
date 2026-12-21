# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load image-shipped (AOT) builds of in-tree torch C++/CUDA extensions.

The Kimi K3 kernels build ~15 ``torch.utils.cpp_extension`` modules on first
use (20-90 s each, serially per rank: a cold start spends minutes in nvcc).
A serving image can ship those builds: this module wraps ``load`` and
``load_inline`` so that, when a build with the same content key exists under
``VLLM_PREBUILT_EXT_DIR``, it is imported directly instead of compiled.

Content key (sha256): wrapper kind, module name, torch / CUDA versions, the
GPU's compute capability, ``TORCH_CUDA_ARCH_LIST``, every compile/link flag and
include path, ``functions``, module flags, the inline source texts (``load_inline``)
or, for ``load``, the bytes of every source file plus every C/C++/CUDA file
under each source's directory and each non-system include path. Any change to
sources, headers or flags therefore misses and falls back to the normal JIT
build, which stays the source of truth. Shipped builds are image content (like
FlashInfer's AOT jit-cache), not a persistent JIT cache.

Env:
  VLLM_PREBUILT_EXT_DIR     root of shipped builds (default /opt/k3/prebuilt_ext
                            when it exists). Layout: <root>/<sm>/<name>-<key16>/<name>.so
  VLLM_PREBUILT_EXT=0       disable lookups.
  VLLM_PREBUILT_EXT_RECORD  directory: after every real build, copy the .so
                            there under the same layout (used to make an image).
"""

import functools
import hashlib
import importlib
import json
import os
import shutil
import threading
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_installed = False
_lock = threading.Lock()
_DEFAULT_ROOT = "/opt/k3/prebuilt_ext"
_SRC_EXT = (".h", ".hh", ".hpp", ".hxx", ".cuh", ".cu", ".cpp", ".cc", ".cxx", ".c",
            ".inc", ".inl", ".ipp")
_SYSTEM_MARKERS = ("site-packages", "dist-packages", "/usr/", "/opt/k3/fi-")
_dir_digest_cache: dict[str, str] = {}
_stats = {"hit": 0, "miss": 0, "recorded": 0}


def _root() -> str | None:
    if os.environ.get("VLLM_PREBUILT_EXT", "1") == "0":
        return None
    root = os.environ.get("VLLM_PREBUILT_EXT_DIR")
    if root:
        return root
    return _DEFAULT_ROOT if os.path.isdir(_DEFAULT_ROOT) else None


def _sm_tag() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return f"sm{major}{minor}"
    except Exception:
        pass
    return "smNA"


def _is_system(path: str) -> bool:
    p = os.path.realpath(path)
    return any(m in p for m in _SYSTEM_MARKERS)


def _dir_digest(path: str) -> str:
    """Digest of every C/C++/CUDA file under ``path`` (recursive, sorted)."""
    path = os.path.realpath(path)
    cached = _dir_digest_cache.get(path)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    if os.path.isdir(path):
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            for fn in sorted(filenames):
                if not fn.endswith(_SRC_EXT):
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    with open(fp, "rb") as f:
                        data = f.read()
                except OSError:
                    continue
                h.update(os.path.relpath(fp, path).encode())
                h.update(hashlib.sha256(data).digest())
    d = h.hexdigest()
    _dir_digest_cache[path] = d
    return d


def _as_list(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, (str, bytes)):
        return [v]
    return list(v)


def _key(kind: str, args: tuple, kwargs: dict) -> tuple[str, str]:
    import torch

    kw = dict(kwargs)
    # Positional order of torch.utils.cpp_extension.load / load_inline.
    pos = (["name", "sources"] if kind == "load" else
           ["name", "cpp_sources", "cuda_sources"])
    for n, v in zip(pos, args):
        kw.setdefault(n, v)
    name = str(kw.get("name"))
    h = hashlib.sha256()

    def put(tag: str, val: Any) -> None:
        h.update(tag.encode())
        h.update(b"\0")
        h.update(json.dumps(val, sort_keys=True, default=str).encode())
        h.update(b"\1")

    # Per-run locations (cache roots, the build directory) appear in include
    # paths and flags; they say nothing about the build's content, so they are
    # replaced by placeholders (their content is hashed through the dir digests).
    subs = []
    for var in ("VLLM_CACHE_ROOT", "TORCH_EXTENSIONS_DIR", "K31_DCPX_BUILD_DIR",
                "K31_DSAC_BUILD_DIR", "NQ_BUILD"):
        v = os.environ.get(var)
        if v and len(v) > 1:
            subs.append((os.path.realpath(v), "<" + var + ">"))
            subs.append((v.rstrip("/"), "<" + var + ">"))
    bd = kw.get("build_directory")
    if bd:
        subs.append((os.path.realpath(bd), "<BUILD>"))
        subs.append((str(bd).rstrip("/"), "<BUILD>"))
    subs.sort(key=lambda s: -len(s[0]))

    def norm(x: Any) -> Any:
        if isinstance(x, str):
            for a, b in subs:
                x = x.replace(a, b)
        return x

    put("v", 2)
    put("kind", kind)
    put("name", name)
    put("torch", [torch.__version__, torch.version.cuda])
    put("sm", _sm_tag())
    put("arch_list", os.environ.get("TORCH_CUDA_ARCH_LIST", ""))
    for k in ("extra_cflags", "extra_cuda_cflags", "extra_ldflags", "extra_sycl_cflags",
              "functions"):
        v = kw.get(k)
        put(k, v if isinstance(v, dict) else [norm(x) for x in _as_list(v)])
    put("extra_include_paths", [
        inc if _is_system(inc) else "<dir>" for inc in _as_list(kw.get("extra_include_paths"))
    ])
    for k in ("with_cuda", "with_sycl", "is_python_module", "is_standalone",
              "with_pytorch_error_handling", "use_pch"):
        put(k, kw.get(k))
    dirs: list[str] = []
    if kind == "load_inline":
        put("cpp", _as_list(kw.get("cpp_sources")))
        put("cuda", _as_list(kw.get("cuda_sources")))
    else:
        for src in _as_list(kw.get("sources")):
            with open(src, "rb") as f:
                put("src:" + os.path.basename(src), hashlib.sha256(f.read()).hexdigest())
            dirs.append(os.path.dirname(os.path.abspath(src)))
    for inc in _as_list(kw.get("extra_include_paths")):
        if not _is_system(inc):
            dirs.append(inc)
    # Sorted by digest, not path: path order changes with the per-run build dir.
    put("dirs", sorted({_dir_digest(d) for d in set(os.path.realpath(x) for x in dirs)}))
    return name, h.hexdigest()[:16]


def _import_built(name: str, so_path: str, kwargs: dict) -> Any:
    import torch
    from torch.utils import cpp_extension

    if kwargs.get("is_python_module", True) is False:
        torch.ops.load_library(so_path)
        return so_path
    return cpp_extension._import_module_from_library(
        name, os.path.dirname(so_path), True)


def _so_of(result: Any, name: str, kwargs: dict) -> str | None:
    f = getattr(result, "__file__", None)
    if isinstance(f, str) and os.path.isfile(f):
        return f
    if isinstance(result, str) and os.path.isfile(result):
        return result
    bd = kwargs.get("build_directory")
    if bd:
        cand = os.path.join(bd, name + ".so")
        if os.path.isfile(cand):
            return cand
    return None


def _record(rec_root: str, name: str, key: str, so: str) -> None:
    dst_dir = os.path.join(rec_root, _sm_tag(), f"{name}-{key}")
    dst = os.path.join(dst_dir, name + ".so")
    if os.path.isfile(dst):
        return
    os.makedirs(dst_dir, exist_ok=True)
    tmp = f"{dst}.tmp.{os.getpid()}"
    shutil.copy2(so, tmp)
    os.replace(tmp, dst)
    _stats["recorded"] += 1
    logger.info("PREBUILT_EXT recorded %s -> %s", name, dst)


def _wrap(kind: str, original: Any) -> Any:
    @functools.wraps(original)
    def _load(*args: Any, **kwargs: Any) -> Any:
        root = _root()
        rec = os.environ.get("VLLM_PREBUILT_EXT_RECORD")
        if not root and not rec:
            return original(*args, **kwargs)
        try:
            name, key = _key(kind, args, kwargs)
        except Exception as e:  # never break a build over the key
            logger.warning("PREBUILT_EXT key failed (%s); building", e)
            return original(*args, **kwargs)
        if root:
            so = os.path.join(root, _sm_tag(), f"{name}-{key}", name + ".so")
            if os.path.isfile(so):
                try:
                    mod = _import_built(name, so, kwargs)
                    _stats["hit"] += 1
                    logger.info("PREBUILT_EXT hit %s (%s)", name, key)
                    return mod
                except Exception as e:
                    logger.warning("PREBUILT_EXT %s failed to load (%s); building", so, e)
            _stats["miss"] += 1
            logger.info("PREBUILT_EXT miss %s (%s): JIT build", name, key)
        result = original(*args, **kwargs)
        if rec:
            try:
                so = _so_of(result, name, kwargs)
                if so:
                    _record(rec, name, key, so)
            except Exception as e:
                logger.warning("PREBUILT_EXT record %s failed: %s", name, e)
        return result

    _load._vllm_prebuilt = True  # type: ignore[attr-defined]
    return _load


def install() -> None:
    """Wrap torch.utils.cpp_extension.load / load_inline (idempotent).

    Install before vllm.utils.jit_monitor's timing hook so its timing wraps
    this lookup (a shipped build then shows as a sub-second cached load)."""
    global _installed
    with _lock:
        if _installed:
            return
        if _root() is None and not os.environ.get("VLLM_PREBUILT_EXT_RECORD"):
            _installed = True
            return
        try:
            cpp_extension = importlib.import_module("torch.utils.cpp_extension")
        except Exception:
            return
        for kind in ("load", "load_inline"):
            original = getattr(cpp_extension, kind, None)
            if original is None or getattr(original, "_vllm_prebuilt", False):
                continue
            setattr(cpp_extension, kind, _wrap(kind, original))
        _installed = True
        logger.info("PREBUILT_EXT installed (root=%s record=%s sm=%s)", _root(),
                    os.environ.get("VLLM_PREBUILT_EXT_RECORD"), _sm_tag())


def stats() -> dict:
    return dict(_stats)
