# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile cache replication across peer engines over `SeedTransport` + RDMA."""

import contextlib
import getpass
import os
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

from vllm import envs
from vllm.logger import init_logger
from vllm.preload.transport import Seedable, SeedConfig, SeedTransport
from vllm.preload.warmup_cache.common import _bundle_with_count, _install
from vllm.preload.weight_seed.mooncake import (
    SharedMooncakeHandle,
    get_shared_mooncake_handle,
)

logger = init_logger(__name__)

MAX_FILE_BYTES = 1 << 30  # 1 GiB per file
MAX_PACK_BYTES = 8 << 30  # 8 GiB per pack


def cache_dirs(existing: bool = True) -> list[tuple[str, str]]:
    """Return `(env_name, realpath)` for compile cache dirs, deduplicating nesting."""
    home = os.path.expanduser("~")
    env = os.environ.get
    try:
        user = getpass.getuser()
    except Exception:
        user = str(os.getuid())
    fi_base = env("FLASHINFER_WORKSPACE_BASE") or home
    candidates = [
        ("VLLM_CACHE_ROOT", envs.VLLM_CACHE_ROOT),
        (
            "CUTE_DSL_CACHE_DIR",
            env("CUTE_DSL_CACHE_DIR") or f"{envs.VLLM_CACHE_ROOT}/cute_dsl",
        ),
        (
            "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
            env("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR") or "",
        ),
        ("DG_JIT_CACHE_DIR", env("DG_JIT_CACHE_DIR") or f"{home}/.deep_gemm"),
        ("TRITON_CACHE_DIR", env("TRITON_CACHE_DIR") or f"{home}/.triton/cache"),
        (
            "TORCH_EXTENSIONS_DIR",
            env("TORCH_EXTENSIONS_DIR") or f"{home}/.cache/torch_extensions",
        ),
        ("MINFER_FMHA_CACHE_DIR", env("MINFER_FMHA_CACHE_DIR") or ""),
        ("MM_SPARSE_ATTN_AOT_CACHE", env("MM_SPARSE_ATTN_AOT_CACHE") or ""),
        (
            "TORCHINDUCTOR_CACHE_DIR",
            env("TORCHINDUCTOR_CACHE_DIR")
            or f"{tempfile.gettempdir()}/torchinductor_{user}",
        ),
        ("TILELANG_CACHE_DIR", env("TILELANG_CACHE_DIR") or f"{home}/.tilelang/cache"),
        ("FLASHINFER_WORKSPACE_BASE", f"{fi_base}/.cache/flashinfer"),
        ("FLASHINFER_CUBIN_DIR", env("FLASHINFER_CUBIN_DIR") or ""),
        ("CUDA_CACHE_PATH", env("CUDA_CACHE_PATH") or f"{home}/.nv/ComputeCache"),
    ]
    found: list[tuple[str, str]] = []
    for name, path in candidates:
        if not path:
            continue
        path = os.path.realpath(path)
        if existing and not os.path.isdir(path):
            continue
        if any(path == p or path.startswith(p + os.sep) for _, p in found):
            continue
        found = [(n, p) for n, p in found if not p.startswith(path + os.sep)]
        found.append((name, path))
    return found


def pack_caches(
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_pack_bytes: int = MAX_PACK_BYTES,
) -> tuple[bytes, int]:
    """Pack compile caches into an in-memory PAX tar; return `(data, count)`."""
    return _bundle_with_count(
        cache_dirs(existing=True),
        max_file_bytes=max_file_bytes,
        max_bundle_bytes=max_pack_bytes,
        skip_oversized=True,
        ignore_os_errors=True,
        preserve_modes=True,
    )


def unpack_caches(
    data: memoryview | bytes,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_pack_bytes: int = MAX_PACK_BYTES,
) -> tuple[int, int]:
    """Extract missing cache files into local cache dirs; return `(files, bytes)`."""
    targets: list[tuple[str, str]] = []
    for name, path in cache_dirs(existing=False):
        with contextlib.suppress(OSError):
            os.makedirs(path, exist_ok=True)
        targets.append((name, path))
    return _install(
        data,
        targets,
        max_file_bytes=max_file_bytes,
        max_bundle_bytes=max_pack_bytes,
        overwrite=False,
        preserve_mtimes=True,
        preserve_modes=True,
        strict=False,
    )


class CompileCacheSeed(Seedable):
    """`Seedable` serving and fetching a single post-warmup compile-cache pack."""

    kind = "compile_caches"

    def __init__(
        self,
        *,
        enabled: bool = True,
        protocol: str | None = None,
        engine_getter: Callable[[], tuple[Any, str]] | None = None,
        pack_fn: Callable[[], tuple[bytes, int]] = pack_caches,
    ) -> None:
        self._enabled = enabled
        self._protocol = protocol
        self._engine_getter = engine_getter
        self._pack_fn = pack_fn
        self._state_lock = threading.Lock()
        self._pack_lock = threading.Lock()
        self._handle: SharedMooncakeHandle | None = None
        self._buf: Any = None
        self._seed: dict[str, Any] | None = None
        self._error: str | None = None
        self._packed = False
        self._closed = False

    def pack_in_background(self) -> threading.Thread:
        """Pack and register compile caches once on a daemon thread."""

        def _pack() -> None:
            with contextlib.suppress(Exception):
                self.get_seed()

        thread = threading.Thread(
            target=_pack, name="peer-weights-cache-pack", daemon=True
        )
        thread.start()
        return thread

    def _ready_seed_locked(self) -> tuple[bool, dict[str, Any] | None]:
        if self._closed:
            return True, None
        if self._packed:
            if self._seed is None:
                raise ValueError(self._error or "compile cache pack failed")
            return True, self._seed
        return False, None

    def get_seed(self) -> dict[str, Any] | None:
        """Pack once (lazily if not yet packed) and return the RDMA descriptor."""
        if not self._enabled:
            return None
        with self._state_lock:
            done, seed = self._ready_seed_locked()
            if done:
                return seed
        with self._pack_lock:
            with self._state_lock:
                done, seed = self._ready_seed_locked()
                if done:
                    return seed
            import torch

            started = time.perf_counter()
            try:
                data, files = self._pack_fn()
                buf = torch.frombuffer(bytearray(data or b"\0"), dtype=torch.uint8)
                handle = get_shared_mooncake_handle(
                    self._protocol, engine_getter=self._engine_getter
                )
                ptr = buf.data_ptr()
                session = handle.register_buffer(ptr, buf.numel())
            except Exception as e:
                logger.warning("Not sharing compile caches: %s", e)
                with self._state_lock:
                    self._error, self._packed = str(e), True
                raise ValueError(str(e)) from e

            with self._state_lock:
                if self._closed:
                    closed = True
                else:
                    closed = False
                    self._handle, self._buf, self._packed = handle, buf, True
                    self._seed = {
                        "session": session,
                        "region": [ptr, len(data)],
                        "files": files,
                    }
            if closed:
                with contextlib.suppress(Exception):
                    handle.unregister_buffer(ptr)
                return None
            logger.info(
                "Packed %d compile cache files (%.1f MiB) for peers in %.1f s",
                files,
                len(data) / 2**20,
                time.perf_counter() - started,
            )
            return self._seed

    def request_params(self, ctx: Any) -> dict[str, Any]:
        del ctx
        return {}

    def resolve(self, request: dict[str, Any]) -> dict[str, Any] | None:
        del request
        return self.get_seed()

    def validate_payload(self, payload: Any) -> dict[str, Any]:
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("session"), str)
            or not payload["session"]
            or not isinstance(payload.get("region"), list)
            or len(payload["region"]) != 2
        ):
            raise ValueError("Peer returned a malformed compile-cache RDMA region")
        return payload

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            handle, self._handle = self._handle, None
            buf, self._buf = self._buf, None
            self._seed = None
        if handle is not None and buf is not None:
            with contextlib.suppress(Exception):
                handle.unregister_buffer(buf.data_ptr())


def pull_caches_from_peer(
    host: str,
    port: int,
    *,
    token: str = "",
    timeout_s: float = 60.0,
    protocol: str | None = None,
    engine_getter: Callable[[], tuple[Any, str]] | None = None,
) -> str:
    """Pull packed compile caches from a peer's `SeedTransport` over RDMA and unpack."""
    import torch

    started = time.perf_counter()
    transport = SeedTransport(seed_config=SeedConfig(source=(host, port), token=token))
    payload = transport.fetch(
        CompileCacheSeed(enabled=False), None, timeout_s=timeout_s
    )
    if payload is None:
        raise RuntimeError("the source shares no compile caches")
    remote, nbytes = int(payload["region"][0]), int(payload["region"][1])
    if nbytes <= 0:
        raise RuntimeError("the source has no compile caches")
    if nbytes > MAX_PACK_BYTES:
        raise RuntimeError(f"compile cache pack ({nbytes} B) exceeds limit")
    buf = torch.empty(nbytes, dtype=torch.uint8)
    get_shared_mooncake_handle(protocol, engine_getter=engine_getter).read_buffer(
        payload["session"], buf.data_ptr(), remote, nbytes
    )
    read_s = time.perf_counter() - started
    t0 = time.perf_counter()
    added, unpacked_bytes = unpack_caches(buf.numpy().data)
    return (
        f"{payload.get('files', 0)} files, {nbytes / 2**20:.1f} MiB over RDMA in "
        f"{read_s:.2f} s; {added} files ({unpacked_bytes / 2**20:.1f} MiB) added in "
        f"{time.perf_counter() - t0:.1f} s"
    )
