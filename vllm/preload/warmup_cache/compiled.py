# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compiled runtime artifact warmup cache."""

import getpass
import hashlib
import importlib.metadata
import os
import tempfile
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import regex as re
import torch

import vllm.envs as envs
from vllm.config.utils import hash_factors
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.preload.artifact_store import STORE_BACKENDS, ArtifactStore, artifact_key
from vllm.preload.ipc_backends.base import StorageRecord
from vllm.preload.transport import Seedable
from vllm.preload.utils import is_draft_model_cacheable, warmup_runner
from vllm.preload.warmup_cache.base import WarmupCache
from vllm.preload.warmup_cache.common import (
    BUNDLE_LIMIT,
    _bundle,
    _install,
)
from vllm.preload.weight_seed.core import (
    MOONCAKE_BACKEND,
    WeightMover,
    get_mover,
    parse_seed_backend,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.preload.daemon import WeightCacheDaemon
    from vllm.preload.transport import SeedTransport

logger = init_logger(__name__)
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_BUNDLE_KEY_RE = re.compile(
    artifact_key("compile_cache", "[0-9a-f]{64}", r"bundle\.tar")
)


def _cache_roots() -> dict[str, Path]:
    variables = [
        ("flashinfer-cubins", "FLASHINFER_CUBIN_DIR"),
        ("flashinfer-workspace", "FLASHINFER_WORKSPACE_BASE"),
    ]
    if current_platform.is_rocm():
        # AITER compiles its Triton kernels here.
        variables.append(("triton-cache", "TRITON_CACHE_DIR"))
    return {
        name: Path(value).expanduser()
        for name, variable in variables
        if (value := os.environ.get(variable))
    }


def _package_versions(names: Iterable[str]) -> list[str]:
    versions = []
    for name in names:
        try:
            versions.append(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            versions.append("unknown")
    return versions


def _toolchain_factors(roots: dict[str, Path]) -> list[str]:
    """The toolchain versions that decide what the Triton root holds.

    Only that root depends on them, so a bump does not move keys without it.
    A source install carries no distribution metadata and stays on one key.
    """
    if "triton-cache" not in roots:
        return []
    return _package_versions(("triton", "amd_aiter"))


def _engine_cache_roots() -> dict[str, Path]:
    """Resolve the node's compile cache roots, including library defaults.

    Must be called before compilation/warmup so env vars later redirected by
    Inductor (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`) keep their initial
    paths.
    """
    home = Path.home()
    env = os.environ.get
    try:
        user = getpass.getuser()
    except Exception:
        user = str(os.getuid())

    roots: dict[str, Path] = {
        "vllm-cache": Path(envs.VLLM_CACHE_ROOT).expanduser(),
        "triton-cache": Path(
            env("TRITON_CACHE_DIR") or home / ".triton" / "cache"
        ).expanduser(),
        "inductor-cache": Path(
            env("TORCHINDUCTOR_CACHE_DIR")
            or Path(tempfile.gettempdir()) / f"torchinductor_{user}"
        ).expanduser(),
        "torch-extensions": Path(
            env("TORCH_EXTENSIONS_DIR") or home / ".cache" / "torch_extensions"
        ).expanduser(),
        "flashinfer-workspace": (
            Path(env("FLASHINFER_WORKSPACE_BASE") or home).expanduser()
            / ".cache"
            / "flashinfer"
        ),
        "deep-gemm": Path(env("DG_JIT_CACHE_DIR") or home / ".deep_gemm").expanduser(),
        "cuda-cache": Path(
            env("CUDA_CACHE_PATH") or home / ".nv" / "ComputeCache"
        ).expanduser(),
        "tilelang-cache": Path(
            env("TILELANG_CACHE_DIR") or home / ".tilelang" / "cache"
        ).expanduser(),
    }
    for name, variable in (
        ("cute-dsl", "CUTE_DSL_CACHE_DIR"),
        ("flashinfer-autotune", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"),
        ("flashinfer-cubins", "FLASHINFER_CUBIN_DIR"),
        ("minfer-fmha", "MINFER_FMHA_CACHE_DIR"),
        ("mm-sparse-attn-aot", "MM_SPARSE_ATTN_AOT_CACHE"),
    ):
        if value := env(variable):
            roots[name] = Path(value).expanduser()
    return roots


class CompileArtifactWarmupCache(WarmupCache):
    """Compiled runtime cache seeded as part of daemon warmup."""

    kind = "compile_cache"

    def __init__(self, store_names: Iterable[str] = ()) -> None:
        self.roots = _cache_roots()
        self._store_names = tuple(store_names)
        self._store_sources: list[ArtifactStore] | None = None
        self._payload: dict[str, Any] | None = None
        self._key: str | None = None

    @property
    def store_sources(self) -> list[ArtifactStore]:
        if self._store_sources is None:
            self._store_sources = [STORE_BACKENDS[name]() for name in self._store_names]
        return self._store_sources

    def adopt_before_load(
        self, daemon: "WeightCacheDaemon", transport: "SeedTransport"
    ) -> None:
        if not self.roots or not self.store_sources:
            return
        # Named before loading: loading and warmup mutate the config.
        self._key = self.bundle_key(daemon)
        # Shared stores come before D2D: they need no live source.
        if self.adopt_from_stores(self._key):
            return
        if daemon.seed_config.source is None:
            return
        deadline = time.monotonic() + 300.0
        while time.monotonic() < deadline:
            response = transport.request(
                {"kind": self.kind, **self.request_params(daemon)}
            )
            if response is not None and response.get("status") == "ok":
                try:
                    payload = self.validate_payload(response.get("payload"))
                    self.install(daemon, payload)
                except Exception as error:
                    logger.warning(
                        "Cannot install remote compile cache; using local loading: %s",
                        error,
                    )
                    return
                self._payload = payload
                logger.info("Adopted remote compile cache before model loading")
                return
            if response is not None and response.get("status") == "miss":
                return
            if response is not None and response.get("status") == "error":
                logger.warning(
                    "Source does not provide a compile cache; using local loading"
                )
                return
            time.sleep(1.0)
        logger.warning(
            "Timed out waiting for the source compile cache; using local loading"
        )

    def bundle_key(self, daemon: "WeightCacheDaemon") -> str:
        """The key naming this rank's bundle in every shared store.

        It covers what decides the compiled outputs, so a daemon that has
        compiled nothing yet can name the bundle of an earlier generation.
        """
        vllm_config = daemon.vllm_config
        factors = {
            "config": vllm_config.compile_factors(),
            # A bundle only installs into the roots it was published from.
            "roots": sorted(self.roots),
            "toolchain": _toolchain_factors(self.roots),
            "aiter_gemm_warmup": (
                vllm_config.kernel_config.enable_rocm_aiter_gemm_warmup
            ),
            "rank": daemon.global_rank,
            "is_draft": daemon.is_draft,
            "device": current_platform.get_device_name(daemon.device_index),
            "torch": torch.__version__,
        }
        return artifact_key(self.kind, hash_factors(factors), "bundle.tar")

    def adopt_from_stores(self, key: str) -> bool:
        """Install the bundle a shared store holds under `key`."""
        for store in self.store_sources:
            if (bundle := store.get(key)) is None:
                continue
            try:
                _install(bundle, self.roots)
            except Exception as error:
                logger.warning(
                    "Cannot install the shared compile cache %s; using local "
                    "loading: %s",
                    key,
                    error,
                )
                return False
            self._payload = self._descriptor(key, bundle)
            logger.info("Adopted the compile cache from a shared store: %s", key)
            return True
        return False

    def warmup(self, daemon: "WeightCacheDaemon", transport: "SeedTransport") -> None:
        if self._key is None:
            return
        # Every rank runs the warmup, adopted or not: its forwards are
        # collective. Over an adopted bundle they hit the cache.
        self._compile(daemon)
        if self._payload is None:
            self.prepare(self._key)

    def _compile(self, daemon: "WeightCacheDaemon") -> None:
        """Run the kernel warmups that compile into the cache roots.

        FlashInfer's outputs come from the preceding FlashInfer warmup.
        """
        vllm_config = daemon.vllm_config
        if (
            "triton-cache" not in self.roots
            or not vllm_config.kernel_config.enable_rocm_aiter_gemm_warmup
            or is_draft_model_cacheable(vllm_config.speculative_config)
        ):
            return
        from vllm.model_executor.warmup.kernel_warmup import rocm_aiter_gemm_warmup

        with warmup_runner(daemon) as runner:
            # The runner requires skip_attn when no KV cache exists
            rocm_aiter_gemm_warmup(runner, skip_attn=True)

    def prepare(self, key: str) -> None:
        """Bundle the cache roots and publish them under `key`."""
        self._payload = None
        stores = self.store_sources
        if not stores:
            return
        try:
            bundle = _bundle(self.roots)
            if bundle is None:
                return
            wrote = [store.put(key, bundle) for store in stores]
            if not all(wrote):
                # The key may hold another daemon's bundle, so advertising this
                # one's checksum would fail every target that fetched it.
                logger.info("A shared store did not take the compile cache: %s", key)
                return
        except Exception as error:
            logger.warning(
                "Cannot publish compile cache; continuing without it: %s", error
            )
            return
        self._payload = self._descriptor(key, bundle)
        logger.info("Published the compile cache: %s", key)

    @staticmethod
    def _descriptor(key: str, bundle: bytes) -> dict[str, Any]:
        return {
            "version": 1,
            "key": key,
            "bundle_size": len(bundle),
            "sha256": hashlib.sha256(bundle).hexdigest(),
        }

    def request_params(self, ctx: Any) -> dict[str, Any]:
        return {"version": 1}

    def resolve(self, request: dict[str, Any]) -> dict[str, Any] | None:
        if request.get("version") != 1:
            return None
        return self._payload

    def validate_payload(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("invalid compile cache descriptor")
        size = payload.get("bundle_size")
        key, digest = payload.get("key"), payload.get("sha256")
        if isinstance(size, int) and not isinstance(size, bool) and size > BUNDLE_LIMIT:
            raise ValueError("compiled cache bundle is too large")
        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size <= 0
            or not isinstance(digest, str)
            or not isinstance(key, str)
            or not _BUNDLE_KEY_RE.fullmatch(key)
        ):
            raise ValueError("invalid compile cache descriptor")
        return {
            "version": 1,
            "key": key,
            "bundle_size": size,
            "sha256": digest,
        }

    def install(self, ctx: Any, payload: dict[str, Any]) -> None:
        for store in self.store_sources:
            bundle = store.get(payload["key"])
            if bundle is None:
                continue
            if len(bundle) != payload["bundle_size"]:
                raise ValueError("compiled cache bundle size mismatch")
            if hashlib.sha256(bundle).hexdigest() != payload["sha256"]:
                raise ValueError("compiled cache bundle checksum mismatch")
            _install(bundle, self.roots)
            return
        raise RuntimeError("compiled cache bundle is missing from every shared store")


class EngineCompileCacheSeed(Seedable):
    """Engine-to-engine compile cache seeded over the weight mover data plane."""

    kind = "engine_compile_cache"

    def __init__(
        self,
        vllm_config: "VllmConfig",
        *,
        global_rank: int = 0,
        device_index: int | None = None,
        roots: dict[str, Path] | None = None,
    ) -> None:
        self.roots = dict(roots) if roots is not None else _engine_cache_roots()
        self.cache_key = self._compute_cache_key(vllm_config, global_rank, device_index)
        self._lock = threading.Lock()
        self._ready = False
        self._released = False
        self._packed = False
        self._buffer: torch.Tensor | None = None
        self._mover: WeightMover | None = None
        self._payload: dict[str, Any] | None = None
        self._pack_thread: threading.Thread | None = None

    def _compute_cache_key(
        self,
        vllm_config: "VllmConfig",
        global_rank: int,
        device_index: int | None,
    ) -> str:
        factors = {
            "config": vllm_config.compile_factors(),
            "roots": sorted(self.roots),
            "toolchain": _package_versions(
                ("triton", "amd_aiter", "flashinfer-python")
            ),
            "rank": global_rank,
            "device": current_platform.get_device_name(device_index or 0),
            "torch": torch.__version__,
        }
        return hash_factors(factors)

    def _lock_path(self) -> Path | None:
        if "vllm-cache" in self.roots:
            return self.roots["vllm-cache"] / ".model_share_compile_cache.lock"
        if self.roots:
            return next(iter(self.roots.values())) / ".model_share_compile_cache.lock"
        return None

    def publish(self, *, eager: bool = False) -> None:
        """Mark compile caches ready to serve after engine warmup finishes."""
        with self._lock:
            if self._released:
                return
            self._ready = True
            if eager and self._pack_thread is None and not self._packed:
                self._pack_thread = threading.Thread(
                    target=self._ensure_packed,
                    name="vllm-compile-cache-pack",
                    daemon=True,
                )
                self._pack_thread.start()

    def _ensure_packed(self) -> dict[str, Any] | None:
        with self._lock:
            if self._released or not self._ready:
                return None
            if self._packed:
                return self._payload
            self._packed = True
            try:
                bundle = _bundle(self.roots)
            except Exception as error:
                logger.warning(
                    "Cannot bundle compile caches for peers; skipping: %s",
                    error,
                )
                return None
            if bundle is None:
                return None
            buf = torch.frombuffer(bytearray(bundle), dtype=torch.uint8)
            mover = get_mover(MOONCAKE_BACKEND)
            try:
                record = StorageRecord(buf, buf.untyped_storage())
                seed = mover.prepare_seed([record])
            except Exception as error:
                logger.warning(
                    "Cannot register compile cache bundle for %s; skipping: %s",
                    MOONCAKE_BACKEND,
                    error,
                )
                return None
            self._buffer = buf
            self._mover = mover
            self._payload = {
                "version": 1,
                "cache_key": self.cache_key,
                "bundle_size": len(bundle),
                "sha256": hashlib.sha256(bundle).hexdigest(),
                "seed": seed,
            }
            logger.info(
                "Published compile cache bundle (%.1f MiB) for peers",
                len(bundle) / 2**20,
            )
            return self._payload

    def release(self) -> None:
        """Unregister packed buffers and stop serving compile caches."""
        with self._lock:
            self._released = True
            self._ready = False
            retained = False
            if self._mover is not None:
                try:
                    self._mover.release()
                except Exception as error:
                    retained = True
                    logger.warning(
                        "Failed to release compile cache %s mover: %s",
                        self._mover.name,
                        error,
                    )
            self._payload = None
            if not retained:
                self._mover = None
                self._buffer = None

    def validate_remote(self, request: dict[str, Any]) -> None:
        backend = parse_seed_backend(request.get("seed_backend", MOONCAKE_BACKEND))
        if backend != MOONCAKE_BACKEND:
            raise ValueError(
                f"Seed backend {backend!r} is not supported for engine compile caches"
            )

    def request_params(self, ctx: Any = None) -> dict[str, Any]:
        return {
            "version": 1,
            "cache_key": self.cache_key,
            "seed_backend": MOONCAKE_BACKEND,
        }

    def resolve(self, request: dict[str, Any]) -> dict[str, Any] | None:
        version = request.get("version")
        if isinstance(version, bool) or version != 1:
            raise ValueError("unsupported compile cache version")
        cache_key = request.get("cache_key")
        if not isinstance(cache_key, str) or not _HEX64_RE.fullmatch(cache_key):
            raise ValueError("invalid compile cache key")
        if (
            parse_seed_backend(request.get("seed_backend", MOONCAKE_BACKEND))
            != MOONCAKE_BACKEND
        ):
            raise ValueError("unsupported compile cache seed backend")
        if cache_key != self.cache_key:
            return None
        return self._ensure_packed()

    def validate_payload(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("invalid compile cache descriptor")
        version = payload.get("version")
        if isinstance(version, bool) or version != 1:
            raise ValueError("invalid compile cache descriptor")
        if payload.get("cache_key") != self.cache_key:
            raise ValueError("compile cache key mismatch")
        size = payload.get("bundle_size")
        if isinstance(size, int) and not isinstance(size, bool) and size > BUNDLE_LIMIT:
            raise ValueError("compiled cache bundle is too large")
        digest = payload.get("sha256")
        seed = payload.get("seed")
        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size <= 0
            or not isinstance(digest, str)
            or not _HEX64_RE.fullmatch(digest)
            or not isinstance(seed, dict)
        ):
            raise ValueError("invalid compile cache descriptor")
        if parse_seed_backend(seed.get("backend")) != MOONCAKE_BACKEND:
            raise ValueError("unsupported compile cache seed backend")
        regions = seed.get("regions")
        if (
            not isinstance(regions, list)
            or len(regions) != 1
            or not isinstance(regions[0], (list, tuple))
            or len(regions[0]) != 2
        ):
            raise ValueError("invalid compile cache seed regions")
        remote_ptr, region_size = regions[0]
        if (
            not isinstance(remote_ptr, int)
            or isinstance(remote_ptr, bool)
            or remote_ptr < 0
            or not isinstance(region_size, int)
            or isinstance(region_size, bool)
            or region_size != size
        ):
            raise ValueError("invalid compile cache seed region")
        session = seed.get("session")
        if not isinstance(session, str) or not session:
            raise ValueError("invalid compile cache seed session")
        return {
            "version": 1,
            "cache_key": self.cache_key,
            "bundle_size": size,
            "sha256": digest,
            "seed": seed,
        }

    def install(self, ctx: Any, payload: dict[str, Any]) -> None:
        size = payload["bundle_size"]
        seed = payload["seed"]
        backend = parse_seed_backend(seed["backend"])
        buf = torch.empty(size, dtype=torch.uint8)
        get_mover(backend).copy_into([{"device": "cpu", "nbytes": size}], seed, [buf])
        if hashlib.sha256(memoryview(buf.numpy())).hexdigest() != payload["sha256"]:
            raise ValueError("compiled cache bundle checksum mismatch")
        bundle = buf.numpy().tobytes()
        del buf
        installed = _install(
            bundle, self.roots, overwrite=False, lock_path=self._lock_path()
        )
        logger.info(
            "Installed %d compile cache file(s) (%.1f MiB) from peer",
            installed,
            size / 2**20,
        )
