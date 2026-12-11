# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified engine for sharing and loading post-processed model weights."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import build_model_from_processed_weights
from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import StorageRecord
from vllm.preload.protocol import WeightCacheState, check_weight_cache_loader_support
from vllm.preload.transport import Seedable, SeedConfig, SeedTransport
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
)
from vllm.preload.weight_seed.core import acknowledge_lease, get_mover
from vllm.preload.weight_seed.seed import WeightShardSeed
from vllm.preload.weight_seed.utils import build_manifest
from vllm.tracing import instrument

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import IPCBackendBase

logger = init_logger(__name__)


def global_rank() -> int:
    tp_size = get_tensor_model_parallel_world_size()
    pp_group = get_pp_group()
    dp_pp_rank = (
        get_dp_group().rank_in_group * pp_group.world_size + pp_group.rank_in_group
    )
    return dp_pp_rank * tp_size + get_tensor_model_parallel_rank()


def _snapshot_model(model: torch.nn.Module) -> WeightCacheState | None:
    tensors, kinds, aliases = collect_tensors(model)
    manifest, storages = build_manifest(tensors, kinds)
    if any(storage.device.type not in ("cuda", "cpu") for storage in storages):
        logger.warning("Not sharing weights: unsupported storage device")
        return None
    if any(
        storage.device.type == "cpu" and storage.nbytes() and not storage.is_pinned()
        for storage in storages
    ):
        logger.warning("Not sharing weights: pageable host storages")
        return None
    records = [StorageRecord(storage, storage) for storage in storages]
    return WeightCacheState(manifest, records, aliases, export_model_attrs(model))


class ModelShareEngine:
    """High-level interface to share or load one rank's weights across peers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        seed_config: SeedConfig | None = None,
        *,
        is_draft: bool = False,
        global_rank: int = 0,
        role: str = "target",
        device_index: int | None = None,
        ipc_backend: "IPCBackendBase | None" = None,
        extra_seedables: Iterable[Seedable] = (),
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = model_config
        self.is_draft = is_draft
        self.cache_key = build_weight_cache_key(
            vllm_config, model_config, is_draft=is_draft
        )
        self.seed = WeightShardSeed(
            cache_key=self.cache_key,
            model_name=model_config.model,
            global_rank=global_rank,
            role=role,
            device_index=device_index,
            ipc_backend=ipc_backend,
        )
        self.transport = SeedTransport([*extra_seedables, self.seed], seed_config)
        self.seed.transport = self.transport

    @classmethod
    def from_config(
        cls,
        vllm_config: VllmConfig,
        model_config: ModelConfig | None = None,
    ) -> "ModelShareEngine | None":
        """Create a model share engine from `vllm_config.model_sharing_config`."""
        config = vllm_config.model_sharing_config
        if config is None:
            return None
        parallel_config = vllm_config.parallel_config
        rank = global_rank()
        device_index = (
            torch.accelerator.current_device_index()
            if torch.accelerator.is_available()
            else None
        )
        device_count = (
            max(1, torch.accelerator.device_count())
            if torch.accelerator.is_available()
            else 1
        )

        source: tuple[str, int] | None = None
        if config.peers:
            if parallel_config.enable_elastic_ep:
                if not config.fallback:
                    raise ValueError("model_sharing does not support elastic EP")
                logger.warning("Not loading peer weights: elastic EP unsupported")
            else:
                source = config.peer_address(rank, device_count)

        listen: tuple[str, int] | None = None
        if config.export:
            if parallel_config.enable_elastic_ep or parallel_config.enable_eplb:
                logger.warning("Not sharing weights: elastic EP / EPLB unsupported")
            else:
                listen = config.listen_address(rank, device_index or 0)

        if source is None and listen is None:
            return None

        try:
            token = config.resolve_token()
        except OSError as e:
            if source is not None and not config.fallback:
                raise
            logger.warning("Model sharing disabled: %s", e)
            return None
        if not token:
            if source is not None and not config.fallback:
                raise ValueError("model_sharing requires `token` or `token_file`")
            logger.warning("Model sharing disabled: no token configured")
            return None

        return cls(
            vllm_config,
            model_config or vllm_config.model_config,
            seed_config=SeedConfig(listen=listen, source=source, token=token),
            global_rank=rank,
            device_index=device_index,
        )

    def share(self, weights: torch.nn.Module | WeightCacheState) -> bool:
        """Register post-processed weights (live model or cached state) for sharing."""
        state = (
            weights
            if isinstance(weights, WeightCacheState)
            else _snapshot_model(weights)
        )
        if state is None:
            return False
        self.seed.state = state
        return True

    def start(self) -> tuple[str, int] | None:
        """Start serving shared weights over the configured seed listener."""
        try:
            bound = self.transport.start_listener()
        except OSError as e:
            logger.warning("Not sharing weights: %s", e)
            return None
        if bound is not None and self.seed.state is not None:
            logger.info(
                "Shared %d weight storage(s) for rank %d on port %d",
                len(self.seed.state.storages),
                self.seed.global_rank,
                bound[1],
            )
        return bound

    @instrument(span_name="Load model")
    def load_model(self, prefix: str = "") -> torch.nn.Module:
        """Fetch this rank's post-processed weights from the configured peer."""
        check_weight_cache_loader_support(
            self.vllm_config, self.model_config, is_draft=self.is_draft
        )
        payload = self.transport.fetch(self.seed, None)
        if payload is None:
            raise RuntimeError(f"Peer has no weights for rank {self.seed.global_rank}")
        manifest = payload["manifest"]
        mover = get_mover(payload["seed"]["backend"])
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        tensors = mover.fill(manifest, payload["seed"], device)
        acknowledge_lease(self.transport)
        model = build_model_from_processed_weights(
            self.vllm_config,
            self.model_config,
            prefix,
            tensors,
            manifest,
            aliases=dict(payload["aliases"]),
            attrs=dict(payload["attrs"]),
            load_config=self.vllm_config.load_config,
        )
        logger.info(
            "Loaded %d tensors from a peer over %s",
            len(tensors),
            payload["seed"]["backend"],
        )
        return model

    def shutdown(self) -> None:
        """Stop serving peers and release all mover registrations."""
        self.transport.close()
        self.seed.release()
