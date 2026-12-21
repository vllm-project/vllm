# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified engine for sharing and loading post-processed model weights."""

from collections.abc import Callable, Iterable
from contextlib import ExitStack, suppress
from weakref import WeakKeyDictionary

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_pp_group,
    get_tp_group,
    get_world_group,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord
from vllm.preload.protocol import WeightCacheState, check_weight_cache_loader_support
from vllm.preload.transport import Seedable, SeedConfig, SeedTransport
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
)
from vllm.preload.warmup_cache.base import WarmupCache
from vllm.preload.warmup_cache.compiled import (
    CompileArtifactWarmupCache,
    _engine_cache_roots,
)
from vllm.preload.warmup_cache.flashinfer_autotune import FlashInferWarmupCache
from vllm.preload.weight_seed.core import acknowledge_lease, get_mover
from vllm.preload.weight_seed.seed import WeightShardSeed
from vllm.preload.weight_seed.utils import build_manifest
from vllm.tracing import instrument

logger = init_logger(__name__)

_WORKER_SHUTDOWN_TIMEOUT_S = 30.0

_PENDING_ASYNC_LOADS: WeakKeyDictionary[torch.nn.Module, Callable[[], None]] = (
    WeakKeyDictionary()
)


def _resolve_model_share_placement(
    vllm_config: VllmConfig,
    model_config: ModelConfig | None = None,
    *,
    require_weight_support: bool = True,
    export: bool = False,
):
    config = vllm_config.model_share_config
    if config is None:
        raise ValueError("model_share requires `model_share_config`")
    parallel_config = vllm_config.parallel_config
    if parallel_config.enable_elastic_ep or parallel_config.enable_eplb:
        raise ValueError("model_share does not support elastic EP or EPLB")
    target_model_config = model_config or vllm_config.model_config
    if require_weight_support:
        check_weight_cache_loader_support(
            vllm_config, target_model_config, is_draft=False
        )
    if export and target_model_config.enable_sleep_mode:
        raise ValueError("model_share export does not support sleep mode")
    dp, pp, tp = get_dp_group(), get_pp_group(), get_tp_group()
    rank = (
        dp.rank_in_group * pp.world_size + pp.rank_in_group
    ) * tp.world_size + tp.rank_in_group
    device_index = torch.accelerator.current_device_index()
    return config, target_model_config, rank, device_index


@instrument(span_name="Load model")
def _fetch_model(
    vllm_config: VllmConfig,
    model_config: ModelConfig,
    seed_obj: WeightShardSeed,
    transport: SeedTransport,
    *,
    prefix: str = "",
    is_draft: bool = False,
) -> torch.nn.Module:
    from vllm.model_executor.model_loader.utils import (
        build_model_from_processed_weights,
    )

    check_weight_cache_loader_support(vllm_config, model_config, is_draft=is_draft)
    payload = transport.fetch(seed_obj, None)
    assert payload is not None
    manifest, seed = payload["manifest"], payload["seed"]
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    mover = get_mover(seed["backend"])
    can_overlap = (
        vllm_config.speculative_config is None
        and not model_config.word_embeddings_untied_by_checkpoint
    )
    with ExitStack() as stack:
        if can_overlap:
            tensors, wait_copy = mover.fill_async(manifest, seed, device)
            stack.callback(acknowledge_lease, transport)
            stack.callback(wait_copy)
        else:
            tensors = mover.fill(manifest, seed, device)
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
        if can_overlap:
            _PENDING_ASYNC_LOADS[model] = stack.pop_all().close
    logger.info("Loaded %d tensors from peer (%s)", len(tensors), seed["backend"])
    return model


def load_model_from_peer(
    vllm_config: VllmConfig,
    model_config: ModelConfig,
    prefix: str = "",
) -> torch.nn.Module:
    """Fetch this rank's post-processed weights from the configured peer."""
    config, target_model_config, rank, device_index = _resolve_model_share_placement(
        vllm_config, model_config
    )
    seed_config = SeedConfig(
        source=config.peer_address(rank, torch.accelerator.device_count()),
        token=config.resolve_token(),
    )
    seed = WeightShardSeed(
        cache_key=build_weight_cache_key(
            vllm_config, target_model_config, is_draft=False
        ),
        model_name=target_model_config.model,
        global_rank=rank,
        device_index=device_index,
    )
    transport = SeedTransport([seed], seed_config)
    seed.transport = transport
    return _fetch_model(
        vllm_config, target_model_config, seed, transport, prefix=prefix
    )


def wait_for_async_model_load(model: torch.nn.Module | None) -> None:
    if model is not None and (finish := _PENDING_ASYNC_LOADS.pop(model, None)):
        finish()


def abort_async_model_load(model: torch.nn.Module | None) -> None:
    with suppress(Exception):
        wait_for_async_model_load(model)


class ModelShareEngine:
    """High-level interface to share or load one rank's weights across peers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        seed_config: SeedConfig | None = None,
        *,
        global_rank: int = 0,
        role: str = "target",
        device_index: int | None = None,
        is_draft: bool = False,
        ipc_backend: IPCBackendBase | None = None,
        extra_seedables: Iterable[Seedable] = (),
        warmup_caches: Iterable[WarmupCache] = (),
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = model_config
        self.is_draft = is_draft
        self._warmup_caches = list(warmup_caches)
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
        self.transport = SeedTransport(
            [*extra_seedables, *self._warmup_caches, self.seed], seed_config
        )
        self.seed.transport = self.transport

    @classmethod
    def from_config(
        cls,
        vllm_config: VllmConfig,
        model_config: ModelConfig | None = None,
    ) -> "ModelShareEngine":
        """Create a model share engine from `vllm_config.model_share_config`."""
        config = vllm_config.model_share_config
        export = config is not None and config.export
        config, target_model_config, rank, device_index = (
            _resolve_model_share_placement(
                vllm_config,
                model_config,
                require_weight_support=export,
                export=export,
            )
        )
        world = get_world_group()
        source = (
            config.peer_address(rank, torch.accelerator.device_count())
            if config.peers
            else None
        )
        listen = config.listen_address(rank, device_index) if export else None
        seed_config = SeedConfig(
            listen=listen, source=source, token=config.resolve_token()
        )
        warmup_caches: list[WarmupCache] = [
            FlashInferWarmupCache(config.warmup_cache_stores, vllm_config=vllm_config),
            CompileArtifactWarmupCache(
                config.warmup_cache_stores,
                vllm_config=vllm_config,
                global_rank=rank,
                device_index=device_index,
                roots=_engine_cache_roots(),
                overwrite=False,
                match_key=True,
                is_node_leader=world.local_rank == 0,
                adopt_timeout_s=0.0,
            ),
        ]
        return cls(
            vllm_config,
            target_model_config,
            seed_config,
            global_rank=rank,
            device_index=device_index,
            warmup_caches=warmup_caches,
        )

    def pull_warmup_caches(self, model: torch.nn.Module) -> None:
        """Pull warmup caches from shared stores or the configured peer."""
        for cache in self._warmup_caches:
            cache.adopt(self.transport, model=model)

    def push_warmup_caches(self, model: torch.nn.Module) -> None:
        """Push post-warmup caches to configured shared stores."""
        for cache in self._warmup_caches:
            cache.publish(model=model)

    def load_model(self, prefix: str = "") -> torch.nn.Module:
        """Fetch this rank's post-processed weights from the configured peer."""
        return _fetch_model(
            self.vllm_config,
            self.model_config,
            self.seed,
            self.transport,
            prefix=prefix,
            is_draft=self.is_draft,
        )

    def share(self, target: torch.nn.Module | WeightCacheState) -> None:
        """Register post-processed weights and start serving peers."""
        if isinstance(target, torch.nn.Module):
            wait_for_async_model_load(target)
        if isinstance(target, WeightCacheState):
            state = target
        else:
            tensors, kinds, aliases = collect_tensors(target)
            manifest, storages = build_manifest(tensors, kinds)
            records = [StorageRecord(storage, storage) for storage in storages]
            state = WeightCacheState(
                manifest, records, aliases, export_model_attrs(target)
            )
        self.seed.state = state
        bound = self.transport.start_listener()
        if bound is not None:
            logger.info(
                "Shared %d weight storage(s) for rank %d on port %d",
                len(state.storages),
                self.seed.global_rank,
                bound[1],
            )

    def shutdown(
        self,
        *,
        drain: Callable[[], None] | None = None,
        timeout_s: float = _WORKER_SHUTDOWN_TIMEOUT_S,
        raise_on_timeout: bool = False,
    ) -> None:
        """Drain active peer copies, unregister movers, and close listener."""
        try:
            self.seed.release(
                drain=drain, timeout_s=timeout_s, raise_on_timeout=raise_on_timeout
            )
        finally:
            self.transport.close()
