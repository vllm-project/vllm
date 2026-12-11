# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified engine for sharing and loading post-processed model weights."""

import time
from collections.abc import Callable, Iterable
from typing import Any

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_pp_group,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import build_model_from_processed_weights
from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord
from vllm.preload.protocol import WeightCacheState, check_weight_cache_loader_support
from vllm.preload.transport import Seedable, SeedConfig, SeedTransport
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
)
from vllm.preload.weight_seed.core import acknowledge_lease, get_mover
from vllm.preload.weight_seed.seed import WEIGHT_COPY_LEASE_TIMEOUT_S, WeightShardSeed
from vllm.preload.weight_seed.utils import build_manifest
from vllm.tracing import instrument

logger = init_logger(__name__)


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
        ipc_backend: IPCBackendBase | None = None,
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

    @property
    def seeds_weights(self) -> bool:
        return self.transport.seeds_weights

    def handle_request(self, request: Any) -> dict[str, Any]:
        return self.transport.handle_request(request)

    @classmethod
    def from_config(
        cls,
        vllm_config: VllmConfig,
        model_config: ModelConfig | None = None,
    ) -> "ModelShareEngine":
        """Create a model share engine from `vllm_config.model_share_config`."""
        config = vllm_config.model_share_config
        if config is None:
            raise ValueError("model_share requires `model_share_config`")
        parallel_config = vllm_config.parallel_config
        if parallel_config.enable_elastic_ep or parallel_config.enable_eplb:
            raise ValueError("model_share does not support elastic EP or EPLB")
        dp, pp, tp = get_dp_group(), get_pp_group(), get_tp_group()
        rank = (
            dp.rank_in_group * pp.world_size + pp.rank_in_group
        ) * tp.world_size + tp.rank_in_group
        device_index = torch.accelerator.current_device_index()
        device_count = torch.accelerator.device_count()
        source = config.peer_address(rank, device_count) if config.peers else None
        listen = config.listen_address(rank, device_index) if config.export else None
        seed_config = SeedConfig(
            listen=listen, source=source, token=config.resolve_token()
        )
        return cls(
            vllm_config,
            model_config or vllm_config.model_config,
            seed_config=seed_config,
            global_rank=rank,
            device_index=device_index,
        )

    def share(self, weights: torch.nn.Module | WeightCacheState) -> None:
        """Register post-processed weights (live model or cached state) for sharing."""
        if isinstance(weights, WeightCacheState):
            self.seed.state = weights
            return
        tensors, kinds, aliases = collect_tensors(weights)
        manifest, storages = build_manifest(tensors, kinds)
        if any(
            storage.device.type == "cpu"
            and storage.nbytes()
            and not storage.is_pinned()
            for storage in storages
        ):
            raise ValueError("Cannot share pageable host storages")
        records = [StorageRecord(storage, storage) for storage in storages]
        attrs = export_model_attrs(weights)
        self.seed.state = WeightCacheState(manifest, records, aliases, attrs)

    def start(self) -> tuple[str, int] | None:
        """Start serving shared weights over the configured seed listener."""
        bound = self.transport.start_listener()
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
        assert payload is not None
        manifest, seed = payload["manifest"], payload["seed"]
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        tensors = get_mover(seed["backend"]).fill(manifest, seed, device)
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
        logger.info("Loaded %d tensors from peer (%s)", len(tensors), seed["backend"])
        return model

    def shutdown(self, *, drain: Callable[[], None] | None = None) -> None:
        """Stop serving peers and release all mover registrations."""
        if drain is None:
            self.transport.close()
            self.seed.release()
            return
        try:
            self.seed.start_release()
            deadline = time.monotonic() + WEIGHT_COPY_LEASE_TIMEOUT_S
            while self.seed.active_copies and time.monotonic() < deadline:
                drain()
            self.seed.finish_release()
        finally:
            self.transport.close()
