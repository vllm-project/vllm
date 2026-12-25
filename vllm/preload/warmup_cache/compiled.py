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
from vllm.platforms import current_platform
from vllm.preload.artifact_store import STORE_BACKENDS, ArtifactStore, artifact_key
from vllm.preload.warmup_cache.base import WarmupCache
from vllm.preload.warmup_cache.common import (
    BUNDLE_LIMIT,
    _bundle,
    _install,
)
from vllm.version import __version__ as VLLM_VERSION

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.preload.transport import SeedTransport

logger = init_logger(__name__)
_BUNDLE_KEY_RE = re.compile(
    artifact_key("compile_cache", "[0-9a-f]{64}", r"bundle\.tar")
)


def _parse_cache_root(
    variable: str, value: str, *, allow_pathsep: bool = False
) -> Path | None:
    """Resolve one cache root from an environment variable.

    DeepGEMM (`DG_JIT_CACHE_DIR`) and TileLang (`TILELANG_CACHE_DIR`) accept
    `os.pathsep`-delimited search paths whose first entry is the writable
    cache directory; bundle and install target that writable root.
    """
    if allow_pathsep and os.pathsep in value:
        parts = value.split(os.pathsep)
        if any(not part for part in parts):
            logger.warning(
                "Ignoring malformed %s with empty path segment: %r",
                variable,
                value,
            )
            return None
        value = parts[0]
    return Path(value).expanduser()


def _cache_roots() -> dict[str, Path]:
    variables: list[tuple[str, str, bool]] = [
        ("flashinfer-cubins", "FLASHINFER_CUBIN_DIR", False),
        ("flashinfer-workspace", "FLASHINFER_WORKSPACE_BASE", False),
        ("triton-cache", "TRITON_CACHE_DIR", False),
    ]
    if current_platform.is_cuda():
        variables.extend(
            [
                ("deepgemm-cache", "DG_JIT_CACHE_DIR", True),
                ("tilelang-cache", "TILELANG_CACHE_DIR", True),
            ]
        )
    roots: dict[str, Path] = {}
    for name, variable, allow_pathsep in variables:
        value = os.environ.get(variable)
        if not value:
            continue
        root = _parse_cache_root(variable, value, allow_pathsep=allow_pathsep)
        if root is not None:
            roots[name] = root
    return roots


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _toolchain_factors(roots: dict[str, Path]) -> list[str]:
    """The toolchain versions that decide what the bundled roots hold.

    Only roots present in `roots` contribute, so a version bump does not move
    keys when that cache root is unset. A source install carries no
    distribution metadata and stays on one key.
    """
    versions: list[str] = []
    if "triton-cache" in roots:
        if current_platform.is_rocm():
            # Preserve the exact ROCm factor list for existing store keys.
            versions.extend([_package_version("triton"), _package_version("amd_aiter")])
        else:
            versions.extend(
                [
                    _package_version("triton"),
                    f"cuda={torch.version.cuda or 'unknown'}",
                ]
            )
    if "deepgemm-cache" in roots:
        versions.extend(
            [
                f"vllm={VLLM_VERSION}",
                f"deep_gemm={_package_version('deep_gemm')}",
                f"cuda={torch.version.cuda or 'unknown'}",
            ]
        )
    if "tilelang-cache" in roots:
        versions.extend(
            [
                f"tilelang={_package_version('tilelang')}",
                f"cuda={torch.version.cuda or 'unknown'}",
            ]
        )
    return versions


class CompileArtifactWarmupCache(WarmupCache):
    """Compiled runtime cache seeded as part of daemon warmup."""

    kind = "compile_cache"

    def __init__(
        self,
        store_names: Iterable[str] = (),
        *,
        vllm_config: "VllmConfig | None" = None,
        global_rank: int = 0,
        device_index: int = 0,
        is_draft: bool = False,
        adopt_timeout_s: float = 300.0,
    ) -> None:
        self._vllm_config = vllm_config
        self._global_rank = global_rank
        self._device_index = device_index
        self._is_draft = is_draft
        self._adopt_timeout_s = adopt_timeout_s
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

    def pull_before_load(self, transport: "SeedTransport | None") -> None:
        if not self.roots or not self.store_sources or self._vllm_config is None:
            return
        # Named before loading: loading and warmup mutate the config.
        self._key = self.bundle_key()
        # Shared stores come before D2D: they need no live source.
        if self.adopt_from_stores(self._key):
            return
        if transport is None or transport.source is None:
            return
        if self._adopt_timeout_s <= 0:
            transport.adopt(self, None)
            return
        deadline = time.monotonic() + self._adopt_timeout_s
        while time.monotonic() < deadline:
            response = transport.request(
                {"kind": self.kind, **self.request_params(None)}
            )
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
        vllm_config = self._vllm_config
        assert vllm_config is not None
        factors = {
            "config": vllm_config.compile_factors(),
            # A bundle only installs into the roots it was published from.
            "roots": sorted(self.roots),
            "toolchain": _toolchain_factors(self.roots),
            "aiter_gemm_warmup": (
                vllm_config.kernel_config.enable_rocm_aiter_gemm_warmup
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

    def push(self) -> None:
        if self._key is not None and self._payload is None:
            self.prepare(self._key)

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
            self._payload = payload
            return
        raise RuntimeError("compiled cache bundle is missing from every shared store")
