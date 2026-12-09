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

from vllm.config.utils import hash_factors
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_cache.artifact_store import (
    STORE_BACKENDS,
    ArtifactStore,
    artifact_key,
)
from vllm.model_executor.model_loader.weight_cache.utils import (
    is_draft_model_cacheable,
    warmup_runner,
)
from vllm.model_executor.model_loader.weight_cache.warmup_cache.base import WarmupCache
from vllm.model_executor.model_loader.weight_cache.warmup_cache.common import (
    BUNDLE_LIMIT,
    _bundle,
    _install,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.weight_cache.daemon import WeightCacheDaemon
    from vllm.model_executor.model_loader.weight_cache.transport import SeedTransport

logger = init_logger(__name__)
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


def _toolchain_factors(roots: dict[str, Path]) -> list[str]:
    """The toolchain versions that decide what the Triton root holds.

    Only that root depends on them, so a bump does not move keys without it.
    A source install carries no distribution metadata and stays on one key.
    """
    if "triton-cache" not in roots:
        return []
    versions = []
    for name in ("triton", "amd_aiter"):
        try:
            versions.append(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            versions.append("unknown")
    return versions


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
        # Mirrors the gate in the engine's kernel warmup.
        if (
            not current_platform.is_rocm()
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
                # The key holds another daemon's bundle, so advertising this
                # one's checksum would fail every target that fetched it.
                logger.info("A shared store already holds a compile cache: %s", key)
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
