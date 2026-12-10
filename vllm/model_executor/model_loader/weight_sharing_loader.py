# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a daemon or engine's weights from a peer (`--load-format weight_sharing`)."""

import gc
from dataclasses import replace

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig, WeightSharingConfig, parse_peer_addresses
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import (
    _load_device,
    build_model_from_processed_weights,
)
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
    ignore_ack_errors: bool = False,
) -> torch.nn.Module:
    manifest = payload["manifest"]
    seed = payload["seed"]
    try:
        check_weight_cache_loader_support(vllm_config, model_config, is_draft=is_draft)
        load_device, device_index = _load_device(vllm_config.load_config, vllm_config)
        device = torch.device(load_device.type, device_index)
        tensors = get_mover(seed["backend"]).fill(manifest, seed, device)
    except BaseException:
        acknowledge_lease(transport, ignore_errors=True)
        raise
    acknowledge_lease(transport, ignore_errors=ignore_ack_errors)
    model = build_model_from_processed_weights(
        vllm_config,
        model_config,
        prefix,
        tensors,
        manifest,
        aliases=dict(payload.get("aliases") or {}),
        attrs=dict(payload.get("attrs") or {}),
        load_config=vllm_config.load_config,
    )
    logger.info("Loaded %d tensors from a peer over %s", len(tensors), seed["backend"])
    return model


class WeightSharingLoader(BaseModelLoader):
    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)
        self.config = load_config.weight_sharing_config or WeightSharingConfig()

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("weight_sharing does not support weight reload")

    def _load_from_peer(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
    ) -> torch.nn.Module:
        if vllm_config.parallel_config.enable_elastic_ep:
            raise ValueError("weight_sharing does not support elastic EP")
        rank = global_rank()
        address = self._peer_address(rank)
        token = self.config.resolve_token()
        transport = SeedTransport(seed_config=SeedConfig(None, address, token))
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
            ignore_ack_errors=True,
        )

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module:
        try:
            model: torch.nn.Module | None = self._load_from_peer(
                vllm_config, model_config, prefix
            )
            error: Exception | None = None
        except Exception as e:
            model, error = None, e

        failure = self._agree(error)
        if failure is None:
            assert model is not None
            return model
        if not self.config.fallback:
            raise error if error is not None else RuntimeError(failure)
        logger.warning("Peer weight copy failed (%s); loading from disk", failure)
        model = None
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.empty_cache()
        fallback_load_config = replace(
            self.load_config,
            load_format="auto",
            model_loader_extra_config={},
            weight_sharing_config=None,
        )
        fallback_loader = DefaultModelLoader(fallback_load_config)
        return fallback_loader.load_model(vllm_config, model_config, prefix)

    def _peer_address(self, rank: int) -> tuple[str, int]:
        addresses = parse_peer_addresses(self.config.peers)
        if not addresses:
            raise ValueError("weight_sharing requires static `peers`")
        device_count = (
            max(1, torch.accelerator.device_count())
            if torch.accelerator.is_available()
            else 1
        )
        ranks_per_node = self.config.ranks_per_node or device_count
        node_index = 0 if len(addresses) == 1 else rank // ranks_per_node
        if node_index >= len(addresses):
            raise ValueError(f"No static peer address for rank {rank}")
        host, base_port = addresses[node_index]
        return host, base_port + (rank % ranks_per_node)

    @staticmethod
    def _agree(error: Exception | None) -> str | None:
        world_group = get_world_group()
        if world_group.world_size <= 1:
            return (str(error) or repr(error)) if error is not None else None
        errors: list[str | None] = [None] * world_group.world_size
        torch.distributed.all_gather_object(
            errors, error and repr(error), world_group.cpu_group
        )
        failed = [
            f"{rank}: {message}"
            for rank, message in enumerate(errors)
            if message is not None
        ]
        if failed:
            return "peer copy failed on rank(s) " + "; ".join(failed)
        return None
