# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compiled runtime artifact warmup cache."""

import hashlib
import importlib.metadata
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import regex as re
import torch

import vllm.envs as envs
from vllm.config.utils import hash_factors
from vllm.distributed.parallel_state import (
    get_world_group,
    model_parallel_is_initialized,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.preload.artifact_store import STORE_BACKENDS, ArtifactStore, artifact_key
from vllm.preload.utils import is_draft_model_cacheable, warmup_runner
from vllm.preload.warmup_cache.base import WarmupCache
from vllm.preload.warmup_cache.common import (
    BUNDLE_LIMIT,
    _bundle,
    _install,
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


def _engine_cache_roots() -> dict[str, Path]:
    """Resolve scoped engine compile-cache roots before compilation mutates env vars."""
    vllm_cache = Path(envs.VLLM_CACHE_ROOT).expanduser()
    env = os.environ.get
    roots: dict[str, Path] = {
        "torch-compile-cache": vllm_cache / "torch_compile_cache",
        "deep-gemm": Path(
            env("DG_JIT_CACHE_DIR") or vllm_cache / "deep_gemm"
        ).expanduser(),
    }
    for name, variable in (
        ("triton-cache", "TRITON_CACHE_DIR"),
        ("inductor-cache", "TORCHINDUCTOR_CACHE_DIR"),
        ("flashinfer-cubins", "FLASHINFER_CUBIN_DIR"),
        ("flashinfer-workspace", "FLASHINFER_WORKSPACE_BASE"),
        ("cute-dsl", "CUTE_DSL_CACHE_DIR"),
        ("tilelang-cache", "TILELANG_CACHE_DIR"),
    ):
        if value := env(variable):
            roots[name] = Path(value).expanduser()
    return roots


def _toolchain_factors(roots: dict[str, Path]) -> list[str]:
    """The toolchain versions that decide what the compiled roots hold.

    Only roots carrying Triton/FlashInfer artifacts depend on them, so a bump
    does not move keys without them. A source install carries no distribution
    metadata and stays on one key.
    """
    packages: list[str] = []
    if "triton-cache" in roots or "torch-compile-cache" in roots:
        packages.extend(("triton", "amd_aiter"))
    if "torch-compile-cache" in roots:
        packages.append("flashinfer-python")
    versions = []
    for name in packages:
        try:
            versions.append(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            versions.append("unknown")
    return versions


class CompileArtifactWarmupCache(WarmupCache):
    """Compiled runtime cache seeded via shared artifact stores."""

    kind = "compile_cache"

    def __init__(
        self,
        store_names: Iterable[str] = (),
        *,
        vllm_config: "VllmConfig | None" = None,
        global_rank: int = 0,
        device_index: int = 0,
        is_draft: bool = False,
        roots: dict[str, Path] | None = None,
        overwrite: bool = True,
        match_key: bool = False,
        is_node_leader: bool = True,
        adopt_timeout_s: float = 300.0,
    ) -> None:
        self._vllm_config = vllm_config
        self._global_rank = global_rank
        self._device_index = device_index
        self._is_draft = is_draft
        self.roots = dict(roots) if roots is not None else _cache_roots()
        self.overwrite = overwrite
        self._match_key = match_key
        self._is_node_leader = is_node_leader
        self._adopt_timeout_s = adopt_timeout_s
        self._store_names = tuple(store_names)
        self._store_sources: list[ArtifactStore] | None = None
        self._payload: dict[str, Any] | None = None
        self._key: str | None = None

    @property
    def store_sources(self) -> list[ArtifactStore]:
        if self._store_sources is None:
            self._store_sources = [STORE_BACKENDS[name]() for name in self._store_names]
        return self._store_sources

    def _barrier(self) -> None:
        if (
            self._store_names
            and self.roots
            and model_parallel_is_initialized()
            and get_world_group().world_size > 1
        ):
            get_world_group().barrier()

    def adopt(
        self,
        transport: "SeedTransport | None",
        *,
        model: torch.nn.Module | None = None,
    ) -> None:
        """Adopt cached artifacts from shared stores or a live peer."""
        if not self.roots or not self._store_names:
            return
        if self._is_node_leader and self._payload is None:
            if not self.store_sources:
                return
            # Named before warmup: loading/warmup may mutate config/env vars.
            self._key = self.bundle_key()
            # Shared stores come before peer D2D: they need no live source.
            if (
                not self.adopt_from_stores(self._key)
                and transport is not None
                and transport.source is not None
            ):
                self._adopt_from_peer(transport)
        self._barrier()

    def _adopt_from_peer(self, transport: "SeedTransport") -> None:
        if self._adopt_timeout_s <= 0:
            transport.adopt(self, None)
            return
        deadline = time.monotonic() + self._adopt_timeout_s
        while time.monotonic() < deadline:
            response = transport.request({"kind": self.kind, **self.request_params()})
            if response is not None and response.get("status") == "ok":
                try:
                    payload = self.validate_payload(response.get("payload"))
                    self.install(None, payload)
                except Exception as error:
                    logger.warning(
                        "Cannot install remote compile cache; using local loading: %s",
                        error,
                    )
                    return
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

    def bundle_key(self) -> str:
        """The key naming this rank's bundle in every shared store.

        It covers what decides the compiled outputs, so a peer that has
        compiled nothing yet can name the bundle of an earlier generation.
        """
        assert self._vllm_config is not None
        factors = {
            "config": self._vllm_config.compile_factors(),
            # A bundle only installs into the roots it was published from.
            "roots": sorted(self.roots),
            "toolchain": _toolchain_factors(self.roots),
            "aiter_gemm_warmup": (
                self._vllm_config.kernel_config.enable_rocm_aiter_gemm_warmup
            ),
            "rank": self._global_rank,
            "is_draft": self._is_draft,
            "device": current_platform.get_device_name(self._device_index),
            "torch": torch.__version__,
        }
        return artifact_key(self.kind, hash_factors(factors), "bundle.tar")

    def adopt_from_stores(self, key: str) -> bool:
        """Install the bundle a shared store holds under `key`."""
        for store in self.store_sources:
            try:
                bundle = store.get(key)
            except Exception as error:
                logger.warning(
                    "Cannot read the shared compile cache %s from %s; continuing: %s",
                    key,
                    store.name,
                    error,
                )
                continue
            if bundle is None:
                continue
            try:
                _install(bundle, self.roots, overwrite=self.overwrite)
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

    def publish(self, *, model: torch.nn.Module | None = None) -> None:
        """Synchronize ranks and publish the cache roots if not already adopted."""
        if not self.roots or not self._store_names:
            return
        self._barrier()
        if self._is_node_leader and self._payload is None:
            key = self._key or self.bundle_key()
            self._key = key
            self.prepare(key)

    def warmup(self, daemon: "WeightCacheDaemon", transport: "SeedTransport") -> None:
        if self._key is None:
            return
        # Every rank runs the warmup, adopted or not: its forwards are
        # collective. Over an adopted bundle they hit the cache.
        self._compile(daemon)
        self.publish()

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
                # The key may hold another peer's bundle, so advertising this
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

    def request_params(self, ctx: Any = None) -> dict[str, Any]:
        if self._match_key and self._key is not None:
            return {"version": 1, "key": self._key}
        return {"version": 1}

    def resolve(self, request: dict[str, Any]) -> dict[str, Any] | None:
        version = request.get("version")
        if isinstance(version, bool) or version != 1:
            return None
        key = request.get("key")
        if key is not None:
            if not isinstance(key, str) or not _BUNDLE_KEY_RE.fullmatch(key):
                raise ValueError("invalid compile cache key")
            if self._payload is None or self._payload.get("key") != key:
                return None
        return self._payload

    def validate_payload(self, payload: Any) -> dict[str, Any]:
        if (
            not isinstance(payload, dict)
            or isinstance(payload.get("version"), bool)
            or payload.get("version") != 1
        ):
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
            or not _HEX64_RE.fullmatch(digest)
            or not isinstance(key, str)
            or not _BUNDLE_KEY_RE.fullmatch(key)
        ):
            raise ValueError("invalid compile cache descriptor")
        if self._match_key and self._key is not None and key != self._key:
            raise ValueError("compile cache key mismatch")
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
            _install(bundle, self.roots, overwrite=self.overwrite)
            self._payload = payload
            return
        raise RuntimeError("compiled cache bundle is missing from every shared store")
