# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker session exporting live engine weights via `WeightShardSeed`."""

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.preload import protocol, utils
from vllm.preload.ipc_backends.base import StorageRecord
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.weight_seed import seed
from vllm.preload.weight_seed.utils import build_manifest

logger = init_logger(__name__)


def global_rank() -> int:
    from vllm import distributed as dist

    tp_size = dist.get_tensor_model_parallel_world_size()
    pp_group = dist.get_pp_group()
    dp_pp_rank = (
        dist.get_dp_group().rank_in_group * pp_group.world_size + pp_group.rank_in_group
    )
    return dp_pp_rank * tp_size + dist.get_tensor_model_parallel_rank()


class WeightSharingSession:
    transport: SeedTransport | None = None
    weight_seed: seed.WeightShardSeed | None = None
    _model: torch.nn.Module | None = None

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        weight_sharing_config = vllm_config.load_config.weight_sharing_config
        assert weight_sharing_config is not None
        self.config = weight_sharing_config
        self.cache_key = utils.build_weight_cache_key(
            vllm_config, vllm_config.model_config
        )

    def after_load_model(self, model: torch.nn.Module) -> None:
        self._model = model

    def share_weights_when_ready(self) -> None:
        if self._model is None:
            return
        model, self._model = self._model, None
        try:
            parallel_config = self.vllm_config.parallel_config
            if parallel_config.enable_elastic_ep or parallel_config.enable_eplb:
                raise ValueError("elastic EP / EPLB unsupported")
            token = self.config.resolve_token()
            if not token:
                raise ValueError("no token configured")
            tensors, kinds, aliases = utils.collect_tensors(model)
            manifest, storages = build_manifest(tensors, kinds)
            if any(storage.device.type not in ("cuda", "cpu") for storage in storages):
                raise ValueError("unsupported storage device")
            cpu_storages = [
                storage
                for storage in storages
                if storage.device.type == "cpu" and storage.nbytes()
            ]
            if any(not storage.is_pinned() for storage in cpu_storages):
                raise ValueError("pageable host storages")
            records = [StorageRecord(storage, storage) for storage in storages]
            attrs = utils.export_model_attrs(model)
            state = protocol.WeightCacheState(manifest, records, aliases, attrs)
            device_index = (
                torch.accelerator.current_device_index()
                if torch.accelerator.is_available()
                else None
            )
            rank = global_rank()
            ranks_per_node = self.config.ranks_per_node
            local_offset = (
                rank % ranks_per_node
                if ranks_per_node is not None
                else (device_index or 0)
            )
            port = self.config.port + local_offset
            shard = seed.WeightShard(
                cache_key=self.cache_key,
                model=self.vllm_config.model_config.model,
                state=state,
                global_rank=rank,
                device_index=device_index,
            )
            weight_seed = seed.WeightShardSeed(shard)
            transport = SeedTransport(
                [weight_seed], SeedConfig(("0.0.0.0", port), token=token)
            )
            bound = transport.start_listener()
            assert bound is not None
        except (OSError, ValueError) as e:
            logger.warning("Not sharing weights: %s", e)
            return
        self.transport = transport
        self.weight_seed = weight_seed
        logger.info(
            "Shared %d weight storage(s) for rank %d on port %d",
            len(storages),
            rank,
            bound[1],
        )

    def close(self) -> None:
        self._model = None
        transport, self.transport = self.transport, None
        weight_seed, self.weight_seed = self.weight_seed, None
        if transport is not None:
            transport.close()
        if weight_seed is not None:
            weight_seed.close()
