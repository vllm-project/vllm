# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a daemon or engine's weights from a peer (`--load-format weight_sharing`)."""

from dataclasses import replace

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.config.weight_sharing import WeightSharingConfig, parse_peer_addresses
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import build_model_from_processed_weights
from vllm.platforms import current_platform
from vllm.preload.protocol import check_weight_cache_loader_support
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.utils import build_weight_cache_key
from vllm.preload.weight_seed.core import acknowledge_lease, get_mover
from vllm.preload.weight_seed.engine import global_rank
from vllm.preload.weight_seed.seed import WeightShard, WeightShardSeed
from vllm.preload.weight_seed.utils import WeightsSeedPayload
from vllm.tracing import instrument

logger = init_logger(__name__)


@instrument(span_name="Load model")
def load_peer_model(
    vllm_config: VllmConfig,
    model_config: ModelConfig,
    prefix: str = "",
    *,
    is_draft: bool = False,
    payload: WeightsSeedPayload,
    transport: SeedTransport,
) -> torch.nn.Module:
    """Load a model from a peer daemon or engine's weight seed payload."""
    check_weight_cache_loader_support(vllm_config, model_config, is_draft=is_draft)
    manifest = payload["manifest"]
    mover = get_mover(payload["seed"]["backend"])
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    tensors = mover.fill(manifest, payload["seed"], device)
    acknowledge_lease(transport)
    model = build_model_from_processed_weights(
        vllm_config,
        model_config,
        prefix,
        tensors,
        manifest,
        aliases=dict(payload["aliases"]),
        attrs=dict(payload["attrs"]),
        load_config=vllm_config.load_config,
    )
    logger.info(
        "Loaded %d tensors from a peer over %s",
        len(tensors),
        payload["seed"]["backend"],
    )
    return model


class WeightSharingLoader(BaseModelLoader):
    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("weight_sharing does not support weight reload")

    def _load_from_peer(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
        config: WeightSharingConfig,
    ) -> torch.nn.Module:
        if vllm_config.parallel_config.enable_elastic_ep:
            raise ValueError("weight_sharing does not support elastic EP")
        rank = global_rank()
        address = self._peer_address(rank, config)
        token = config.resolve_token()
        transport = SeedTransport(seed_config=SeedConfig(source=address, token=token))
        cache_key = build_weight_cache_key(vllm_config, model_config)
        shard = WeightShard(cache_key, model_config.model, d2d=transport)
        payload = transport.fetch(WeightShardSeed(shard), None)
        if payload is None:
            raise RuntimeError(f"peer has no weights for rank {rank}")
        return load_peer_model(
            vllm_config,
            model_config,
            prefix,
            payload=payload,
            transport=transport,
        )

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module:
        config = vllm_config.weight_sharing_config or WeightSharingConfig()
        try:
            return self._load_from_peer(vllm_config, model_config, prefix, config)
        except Exception as e:
            if not config.fallback:
                raise
            logger.warning("Peer weight copy failed (%s); loading from disk", e)
        fallback_load_config = replace(
            self.load_config,
            load_format="auto",
            model_loader_extra_config={},
        )
        return DefaultModelLoader(fallback_load_config).load_model(
            vllm_config, model_config, prefix
        )

    @staticmethod
    def _peer_address(rank: int, config: WeightSharingConfig) -> tuple[str, int]:
        addresses = parse_peer_addresses(config.peers)
        if not addresses:
            raise ValueError("weight_sharing requires static `peers`")
        device_count = (
            max(1, torch.accelerator.device_count())
            if torch.accelerator.is_available()
            else 1
        )
        ranks_per_node = config.ranks_per_node or device_count
        node_index = 0 if len(addresses) == 1 else rank // ranks_per_node
        if node_index >= len(addresses):
            raise ValueError(f"No static peer address for rank {rank}")
        host, base_port = addresses[node_index]
        return host, base_port + (rank % ranks_per_node)
