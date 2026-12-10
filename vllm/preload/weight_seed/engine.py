# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker session exporting live engine weights via `WeightShardSeed`."""

import torch

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.preload.ipc_backends.base import StorageRecord
from vllm.preload.protocol import WeightCacheState
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
)
from vllm.preload.weight_seed.seed import WeightShard, WeightShardSeed
from vllm.preload.weight_seed.utils import build_manifest

logger = init_logger(__name__)


def global_rank() -> int:
    tp_size = get_tensor_model_parallel_world_size()
    pp_group = get_pp_group()
    dp_pp_rank = (
        get_dp_group().rank_in_group * pp_group.world_size + pp_group.rank_in_group
    )
    return dp_pp_rank * tp_size + get_tensor_model_parallel_rank()


class WeightSharingSession:
    transport: SeedTransport | None = None
    weight_seed: WeightShardSeed | None = None

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        weight_sharing_config = vllm_config.weight_sharing_config
        assert weight_sharing_config is not None
        self.config = weight_sharing_config
        self.cache_key = build_weight_cache_key(vllm_config, vllm_config.model_config)

    def share(self, model: torch.nn.Module) -> None:
        if self.transport is not None:
            return
        parallel_config = self.vllm_config.parallel_config
        if parallel_config.enable_elastic_ep or parallel_config.enable_eplb:
            logger.warning("Not sharing weights: elastic EP / EPLB unsupported")
            return
        try:
            token = self.config.resolve_token()
        except OSError as e:
            logger.warning("Not sharing weights: %s", e)
            return
        if not token:
            logger.warning("Not sharing weights: no token configured")
            return

        tensors, kinds, aliases = collect_tensors(model)
        manifest, storages = build_manifest(tensors, kinds)
        if any(storage.device.type not in ("cuda", "cpu") for storage in storages):
            logger.warning("Not sharing weights: unsupported storage device")
            return
        if any(
            storage.device.type == "cpu"
            and storage.nbytes()
            and not storage.is_pinned()
            for storage in storages
        ):
            logger.warning("Not sharing weights: pageable host storages")
            return

        records = [StorageRecord(storage, storage) for storage in storages]
        state = WeightCacheState(manifest, records, aliases, export_model_attrs(model))
        device_index = (
            torch.accelerator.current_device_index()
            if torch.accelerator.is_available()
            else None
        )
        rank = global_rank()
        ranks_per_node = self.config.ranks_per_node
        local_offset = (
            rank % ranks_per_node if ranks_per_node is not None else (device_index or 0)
        )
        port = self.config.port + local_offset
        shard = WeightShard(
            cache_key=self.cache_key,
            model=self.vllm_config.model_config.model,
            state=state,
            global_rank=rank,
            device_index=device_index,
        )
        weight_seed = WeightShardSeed(shard)
        transport = SeedTransport(
            [weight_seed],
            SeedConfig(listen=("0.0.0.0", port), token=token),
        )
        try:
            bound = transport.start_listener()
        except OSError as e:
            logger.warning("Not sharing weights: %s", e)
            return
        assert bound is not None
        self.transport = transport
        self.weight_seed = weight_seed
        logger.info(
            "Shared %d weight storage(s) for rank %d on port %d",
            len(storages),
            rank,
            bound[1],
        )

    def close(self) -> None:
        transport, self.transport = self.transport, None
        weight_seed, self.weight_seed = self.weight_seed, None
        if transport is not None:
            transport.close()
        if weight_seed is not None:
            weight_seed.close()
