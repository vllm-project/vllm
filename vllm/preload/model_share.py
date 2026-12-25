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
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.preload.daemon import put_vault_entry, vault_target_from_config
from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord
from vllm.preload.ipc_backends.vmm_ipc import VmmIPCBackend
from vllm.preload.protocol import (
    VaultEntry,
    WeightCacheState,
    check_weight_cache_loader_support,
)
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
    exported_weight_bytes,
)
from vllm.preload.warmup_cache.base import WarmupCache
from vllm.preload.warmup_cache.compiled import CompileArtifactWarmupCache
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
        warmup_cache_stores: Iterable[str] = (),
        compile_cache_adopt_timeout_s: float = 0.0,
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = model_config
        self.is_draft = is_draft
        stores = tuple(warmup_cache_stores)
        self._warmup_caches: list[WarmupCache] = [
            FlashInferWarmupCache(stores, vllm_config=vllm_config, is_draft=is_draft),
            CompileArtifactWarmupCache(
                stores,
                vllm_config=vllm_config,
                global_rank=global_rank,
                device_index=0 if device_index is None else device_index,
                is_draft=is_draft,
                adopt_timeout_s=compile_cache_adopt_timeout_s,
            ),
        ]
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
        self.transport = SeedTransport([*self._warmup_caches, self.seed], seed_config)
        self.seed.transport = self.transport

    @classmethod
    def from_config(
        cls,
        vllm_config: VllmConfig,
        model_config: ModelConfig | None = None,
        *,
        export: bool = False,
    ) -> "ModelShareEngine":
        """Create a model share engine from `vllm_config.model_share_config`."""
        config = vllm_config.model_share_config
        if config is None:
            raise ValueError("model_share requires `model_share_config`")
        parallel_config = vllm_config.parallel_config
        if parallel_config.enable_elastic_ep or parallel_config.enable_eplb:
            raise ValueError("model_share does not support elastic EP or EPLB")
        target_model_config = model_config or vllm_config.model_config
        if export:
            check_weight_cache_loader_support(
                vllm_config, target_model_config, is_draft=False
            )
            if target_model_config.enable_sleep_mode:
                raise ValueError("model_share export does not support sleep mode")
        dp, pp, tp = get_dp_group(), get_pp_group(), get_tp_group()
        rank = (
            dp.rank_in_group * pp.world_size + pp.rank_in_group
        ) * tp.world_size + tp.rank_in_group
        device_index = torch.accelerator.current_device_index()
        source = (
            config.peer_address(rank, torch.accelerator.device_count())
            if config.peers
            else None
        )
        listen = config.listen_address(rank, device_index) if export else None
        seed_config = SeedConfig(
            listen=listen, source=source, token=config.resolve_token()
        )
        return cls(
            vllm_config,
            target_model_config,
            seed_config,
            global_rank=rank,
            device_index=device_index,
            warmup_cache_stores=config.warmup_cache_stores,
        )

    def pull_before_load(self) -> None:
        """Pull pre-load warmup caches (e.g. compiled artifacts)."""
        for cache in self._warmup_caches:
            cache.pull_before_load(self.transport)

    def pull_before_warmup(self, model: torch.nn.Module) -> None:
        """Pull post-load warmup caches (e.g. FlashInfer autotune tables)."""
        for cache in self._warmup_caches:
            cache.pull_before_warmup(self.transport, model)

    def push_warmup_caches(self) -> None:
        """Push post-warmup caches to configured shared stores."""
        for cache in self._warmup_caches:
            cache.push()

    @instrument(span_name="Load model")
    def load_model(self, prefix: str = "") -> torch.nn.Module:
        """Fetch this rank's post-processed weights from the configured peer."""
        from vllm.model_executor.model_loader.utils import (
            build_model_from_processed_weights,
        )

        check_weight_cache_loader_support(
            self.vllm_config, self.model_config, is_draft=self.is_draft
        )
        payload = self.transport.fetch(self.seed, None)
        assert payload is not None
        manifest, seed = payload["manifest"], payload["seed"]
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        mover = get_mover(seed["backend"])
        can_overlap = (
            self.vllm_config.speculative_config is None
            and not self.model_config.word_embeddings_untied_by_checkpoint
        )
        vault_target = vault_target_from_config(
            self.vllm_config, self.model_config, is_draft=self.is_draft
        )
        buffers: list[torch.Tensor] | None = None
        deposit_cb: Callable[[], None] | None = None
        if vault_target is not None:
            vmm_backend = VmmIPCBackend()
            buffers, records = vmm_backend.allocate_manifest(manifest, device)
            aliases = dict(payload["aliases"])
            attrs = dict(payload["attrs"])

            def _deposit() -> None:
                try:
                    entry = VaultEntry(
                        cache_key=vault_target.cache_key,
                        backend="vmm_ipc",
                        manifest=manifest,
                        storages=[vmm_backend.export_storage(r) for r in records],
                        aliases=aliases,
                        attrs=attrs,
                        memory_bytes=exported_weight_bytes(records),
                    )
                    put_vault_entry(vault_target, entry)
                except Exception as e:
                    logger.warning(
                        "Could not deposit peer-loaded model into weight vault (%s)", e
                    )

            deposit_cb = _deposit

        with ExitStack() as stack:
            if can_overlap:
                tensors, wait_copy = mover.fill_async(
                    manifest, seed, device, buffers=buffers
                )
                stack.callback(acknowledge_lease, self.transport)
                if deposit_cb is not None:
                    cb = deposit_cb

                    def _wait_and_deposit() -> None:
                        wait_copy()
                        cb()

                    stack.callback(_wait_and_deposit)
                else:
                    stack.callback(wait_copy)
            else:
                tensors = mover.fill(manifest, seed, device, buffers=buffers)
                acknowledge_lease(self.transport)
                if deposit_cb is not None:
                    deposit_cb()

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
            if can_overlap:
                _PENDING_ASYNC_LOADS[model] = stack.pop_all().close
        logger.info("Loaded %d tensors from peer (%s)", len(tensors), seed["backend"])
        return model

    # TODO(Isotr0py, liusy58): Refactor WeightCacheState and split share().
    def share(self, target: torch.nn.Module | WeightCacheState) -> None:
        """Register post-processed weights and start serving peers."""
        if isinstance(target, WeightCacheState):
            state = target
        else:
            if self.transport._seed_config.listen is None:
                return
            wait_for_async_model_load(target)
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
