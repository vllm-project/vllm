# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU weight loader backed by a local zero-CUDA WeightVault."""

import dataclasses
import gc
from copy import copy

import torch
import torch.nn as nn

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import (
    _load_device,
    build_model_from_processed_weights,
    get_draft_load_config,
    process_weights_after_loading,
)
from vllm.model_executor.utils import weights_already_processed
from vllm.preload.daemon import VaultTarget, deposit_to_vault, vault_rpc
from vllm.preload.ipc_backends.base import rebuild_entries, record_bytes
from vllm.preload.protocol import (
    CacheConfigMismatchError,
    VaultEntry,
    VaultRequest,
    WeightCacheKey,
    WeightCacheState,
    WeightCacheUnavailableError,
    check_weight_cache_loader_support,
    get_current_device_uuid,
    get_vault_socket_path,
)
from vllm.preload.utils import (
    build_weight_cache_key,
    format_daemon_role,
    is_draft_model_cacheable,
    record_external_weight_charge,
    record_external_weight_fallback,
)
from vllm.preload.weight_seed.utils import rebuild_tensors
from vllm.tracing import instrument

logger = init_logger(__name__)

_CONNECT_TIMEOUT_S = 5.0
_STATE_TIMEOUT_S = 300.0


class IpcWeightCacheLoader(BaseModelLoader):
    """Map post-processed VMM/memfd weights zero-copy from a local `WeightVault`."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        extra = copy(load_config.model_loader_extra_config or {})
        socket_path: str | None = extra.pop("socket_path", None)
        socket_dir: str | None = extra.pop("socket_dir", None)
        self.is_draft = bool(extra.pop("is_draft", False))
        self.fallback: bool = extra.pop("fallback", True)
        self.connect_timeout_s = float(
            extra.pop("connect_timeout_s", _CONNECT_TIMEOUT_S)
        )
        self.state_timeout_s = float(extra.pop("state_timeout_s", _STATE_TIMEOUT_S))
        if extra:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: {sorted(extra)}"
            )
        self._strict_perms = socket_path is None and socket_dir is None
        self.socket_path = socket_path or get_vault_socket_path(socket_dir)
        self.role = format_daemon_role(self.is_draft)
        self.charge_key = f"{self.socket_path}#{self.role}"

    def _default_loader(self) -> DefaultModelLoader:
        return DefaultModelLoader(
            dataclasses.replace(
                self.load_config, load_format="auto", model_loader_extra_config={}
            )
        )

    def get_external_weight_memory(self, vllm_config: VllmConfig) -> int:
        total = self._query_memory(vllm_config, vllm_config.model_config)
        spec = vllm_config.speculative_config
        if is_draft_model_cacheable(spec) and get_pp_group().is_last_rank:
            assert spec is not None and spec.draft_model_config is not None
            draft_cfg = get_draft_load_config(vllm_config)
            if draft_cfg is not None and draft_cfg.load_format == "ipc_cache":
                draft_loader = IpcWeightCacheLoader(draft_cfg)
                if draft_loader.is_draft:
                    total += draft_loader._query_memory(
                        vllm_config, spec.draft_model_config
                    )
        return total

    def download_model(self, model_config: ModelConfig) -> None:
        self._default_loader().download_model(model_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("ipc_cache does not support weight reload")

    @instrument(span_name="Load model")
    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        check_weight_cache_loader_support(
            vllm_config, model_config, is_draft=self.is_draft
        )
        cache_key = build_weight_cache_key(
            vllm_config, model_config, is_draft=self.is_draft
        )
        try:
            state = self._fetch_state(cache_key)
        except (WeightCacheUnavailableError, CacheConfigMismatchError) as e:
            if not self.fallback:
                raise
            logger.warning("Weight vault miss/unusable (%s); loading from disk", e)
            record_external_weight_fallback(self.charge_key)
            model = self._default_loader().load_model(vllm_config, model_config, prefix)
            if deposit_to_vault(
                model,
                VaultTarget(
                    socket_path=self.socket_path,
                    slot=(get_current_device_uuid(), self.role),
                    cache_key=cache_key,
                    strict_perms=self._strict_perms,
                    timeout_s=self.state_timeout_s,
                ),
            ):
                # Rebinding parameters into VMM storages via set_() leaves any
                # derived views or cached kernel state pointing at the old
                # allocations. Rebuild them against the rebound VMM storages
                # so the old CUDA memory can be reclaimed.
                target_device, _ = _load_device(self.load_config, vllm_config)
                with weights_already_processed():
                    process_weights_after_loading(model, model_config, target_device)
                gc.collect()
                torch.accelerator.empty_cache()
            return model

        model = build_model_from_processed_weights(
            vllm_config,
            model_config,
            prefix,
            self._rebuild_storages(state),
            state.manifest,
            aliases=state.aliases,
            attrs=state.attrs,
            load_config=self.load_config,
        )
        logger.info(
            "Mapped %d tensors from the weight vault via zero-copy sharing",
            len(state.manifest["tensors"]),
        )
        return model

    def _query_memory(self, vllm_config: VllmConfig, model_config: ModelConfig) -> int:
        cache_key = build_weight_cache_key(
            vllm_config, model_config, is_draft=self.is_draft
        )
        try:
            resp = vault_rpc(
                self.socket_path,
                VaultRequest(
                    "memory",
                    (get_current_device_uuid(), self.role),
                    cache_key=cache_key,
                    evict_on_mismatch=self.fallback,
                ),
                timeout=self.connect_timeout_s,
                strict_perms=self._strict_perms,
            )
        except WeightCacheUnavailableError as e:
            if not self.fallback:
                raise
            logger.warning(
                "Cannot query weight vault memory (%s); assuming 0 external bytes", e
            )
            return 0
        assert isinstance(resp, int)
        record_external_weight_charge(self.charge_key, resp)
        return resp

    def _fetch_state(self, cache_key: WeightCacheKey) -> WeightCacheState:
        resp = vault_rpc(
            self.socket_path,
            VaultRequest(
                "get",
                (get_current_device_uuid(), self.role),
                cache_key=cache_key,
            ),
            timeout=self.state_timeout_s,
            strict_perms=self._strict_perms,
        )
        if resp is None:
            raise WeightCacheUnavailableError("Weight vault has no cached weights")
        if isinstance(resp, WeightCacheKey):
            fields = resp.mismatched_fields(cache_key)
            raise CacheConfigMismatchError(f"WeightCacheKey mismatch: {fields}")
        assert isinstance(resp, VaultEntry)
        try:
            records = rebuild_entries(
                resp.storages, torch.accelerator.current_device_index()
            )
        except (OSError, ValueError) as e:
            raise WeightCacheUnavailableError(str(e)) from e
        return WeightCacheState(resp.manifest, records, resp.aliases, resp.attrs)

    def _rebuild_storages(self, state: WeightCacheState) -> dict[str, torch.Tensor]:
        buffers = [
            record_bytes(rec, storage["nbytes"])
            for rec, storage in zip(
                state.storages, state.manifest["storages"], strict=True
            )
        ]
        return rebuild_tensors(state.manifest, buffers)
