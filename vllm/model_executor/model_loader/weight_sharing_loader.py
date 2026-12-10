# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a daemon or engine's weights from a peer (`--load-format weight_sharing`)."""

import gc
from dataclasses import replace

import torch

from vllm.config import ModelConfig, VllmConfig, load
from vllm.logger import init_logger
from vllm.model_executor.model_loader import base_loader, default_loader, utils
from vllm.preload import utils as preload_utils
from vllm.preload.protocol import check_weight_cache_loader_support
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.weight_seed import core, engine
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
    device: torch.device | None = None,
    load_config: load.LoadConfig | None = None,
    ignore_ack_errors: bool = False,
) -> torch.nn.Module:
    manifest = payload["manifest"]
    seed = payload["seed"]
    effective_load_config = load_config or vllm_config.load_config
    try:
        check_weight_cache_loader_support(vllm_config, model_config, is_draft=is_draft)
        if device is None:
            load_device, device_index = utils._load_device(
                effective_load_config, vllm_config
            )
            device = torch.device(load_device.type, device_index)
        mover = core.get_mover(seed["backend"])
        tensors = mover.fill(manifest, seed, device)
    except BaseException:
        core.acknowledge_lease(transport, ignore_errors=True)
        raise
    core.acknowledge_lease(transport, ignore_errors=ignore_ack_errors)
    aliases = dict(payload.get("aliases") or {})
    attrs = dict(payload.get("attrs") or {})
    model = utils.build_model_from_processed_weights(
        vllm_config,
        model_config,
        prefix,
        tensors,
        manifest,
        aliases=aliases,
        attrs=attrs,
        load_config=effective_load_config,
    )
    logger.info("Loaded %d tensors from a peer over %s", len(tensors), seed["backend"])
    return model


class WeightSharingLoader(base_loader.BaseModelLoader):
    def __init__(self, load_config: load.LoadConfig) -> None:
        super().__init__(load_config)
        self.config = load_config.weight_sharing_config or load.WeightSharingConfig()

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
        rank = engine.global_rank()
        address = self._peer_address(rank)
        token = self.config.resolve_token()
        transport = SeedTransport(seed_config=SeedConfig(None, address, token))
        cache_key = preload_utils.build_weight_cache_key(vllm_config, model_config)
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
        self.config = vllm_config.load_config.weight_sharing_config or self.config
        model: torch.nn.Module | None = None
        error: Exception | None = None
        try:
            model = self._load_from_peer(vllm_config, model_config, prefix)
        except Exception as e:
            error = e
        try:
            self._agree(error)
            assert model is not None
            return model
        except Exception as e:
            if not self.config.fallback:
                raise
            logger.warning("Peer weight copy failed (%s); loading from disk", e)
        model = None
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.empty_cache()
        fallback_load_config = replace(
            self.load_config, load_format="auto", weight_sharing_config=None
        )
        fallback_load_config.model_loader_extra_config = {}
        fallback_loader = default_loader.DefaultModelLoader(fallback_load_config)
        return fallback_loader.load_model(vllm_config, model_config, prefix)

    def _peer_address(self, rank: int) -> tuple[str, int]:
        addresses = load.parse_peer_addresses(self.config.peers)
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
    def _agree(error: Exception | None) -> None:
        from vllm.distributed.parallel_state import get_world_group

        world_group = get_world_group()
        if world_group.world_size <= 1:
            if error is not None:
                raise error
            return
        errors: list[str | None] = [None] * world_group.world_size
        torch.distributed.all_gather_object(
            errors, error and repr(error), world_group.cpu_group
        )
        failed = [f"{r}: {e}" for r, e in enumerate(errors) if e is not None]
        if failed:
            raise RuntimeError("peer copy failed on rank(s) " + "; ".join(failed))
