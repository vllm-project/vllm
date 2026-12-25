# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only GPU weight loader backed by a local zero-CUDA WeightVault."""

import dataclasses
from copy import copy

import torch
import torch.nn as nn

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.model_share_loader import ModelShareLoader
from vllm.model_executor.model_loader.utils import (
    build_model_from_processed_weights,
    get_draft_load_config,
)
from vllm.preload.daemon import VaultTarget, schedule_vault_deposit, vault_rpc
from vllm.preload.ipc_backends.base import rebuild_entries, record_bytes
from vllm.preload.protocol import (
    CacheConfigMismatchError,
    VaultEntry,
    VaultRequest,
    VaultSlot,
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
    """Map post-processed VMM/memfd weights zero-copy from a local `WeightVault`.

    On a vault miss (when `fallback=True`), falls back to `ModelShareLoader`
    (if `model_share_config.peers` is configured) or `DefaultModelLoader` and
    hands the vault target to the publisher path so the loaded weights are
    retained for subsequent restarts.
    """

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
        self._disk_loader = DefaultModelLoader(
            dataclasses.replace(
                load_config, load_format="auto", model_loader_extra_config={}
            )
        )

    def get_external_weight_memory(self, vllm_config: VllmConfig) -> int:
        total = self._query_memory()
        if (
            is_draft_model_cacheable(vllm_config.speculative_config)
            and get_pp_group().is_last_rank
        ):
            draft_config = get_draft_load_config(vllm_config)
            if draft_config is not None and draft_config.load_format == "ipc_cache":
                draft_loader = IpcWeightCacheLoader(draft_config)
                if draft_loader.is_draft:
                    total += draft_loader._query_memory()
        return total

    def download_model(self, model_config: ModelConfig) -> None:
        self._disk_loader.download_model(model_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        self._disk_loader.load_weights(model, model_config)

    def _fallback_load(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
        *,
        vault_target: VaultTarget | None = None,
    ) -> nn.Module:
        use_model_share = (
            not self.is_draft
            and vllm_config.model_share_config is not None
            and bool(vllm_config.model_share_config.peers)
        )
        if use_model_share:
            share_config = dataclasses.replace(
                self.load_config,
                load_format="model_share",
                model_loader_extra_config={},
            )
            return ModelShareLoader(share_config).load_model(
                vllm_config, model_config, prefix, vault_target=vault_target
            )
        model = self._disk_loader.load_model(
            vllm_config=vllm_config, model_config=model_config, prefix=prefix
        )
        if vault_target is not None:
            schedule_vault_deposit(model, vault_target)
        return model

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
        slot = self._slot()
        try:
            state = self._get_state(slot, cache_key)
        except (WeightCacheUnavailableError, CacheConfigMismatchError) as e:
            if not self.fallback:
                raise
            logger.warning("Weight vault unusable (%s); falling back", e)
            model = self._fallback_load(vllm_config, model_config, prefix)
            record_external_weight_fallback(self.charge_key)
            return model

        if state is None:
            if not self.fallback:
                raise WeightCacheUnavailableError(
                    f"Weight vault has no cached weights for {slot}"
                )
            target = VaultTarget(
                socket_path=self.socket_path,
                slot=slot,
                cache_key=cache_key,
                strict_perms=self._strict_perms,
                timeout_s=self.state_timeout_s,
            )
            return self._fallback_load(
                vllm_config, model_config, prefix, vault_target=target
            )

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

    def _slot(self) -> VaultSlot:
        return (get_current_device_uuid(), self.role)

    def _query_memory(self) -> int:
        try:
            resp = vault_rpc(
                self.socket_path,
                VaultRequest("memory", self._slot()),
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

    def _get_state(
        self, slot: VaultSlot, cache_key: WeightCacheKey
    ) -> WeightCacheState | None:
        resp = vault_rpc(
            self.socket_path,
            VaultRequest("get", slot, cache_key=cache_key),
            timeout=self.state_timeout_s,
            strict_perms=self._strict_perms,
        )
        if resp is None:
            return None
        if isinstance(resp, WeightCacheKey):
            fields = resp.mismatched_fields(cache_key)
            raise CacheConfigMismatchError(
                f"WeightCacheKey mismatch on fields: {fields}"
            )
        assert isinstance(resp, VaultEntry)
        try:
            records = rebuild_entries(
                resp.storages, torch.accelerator.current_device_index()
            )
        except (OSError, ValueError) as e:
            raise WeightCacheUnavailableError(str(e)) from e
        return WeightCacheState(
            manifest=resp.manifest,
            storages=records,
            aliases=resp.aliases,
            attrs=resp.attrs,
        )

    def _rebuild_storages(self, state: WeightCacheState) -> dict[str, torch.Tensor]:
        buffers = [
            record_bytes(rec, storage["nbytes"])
            for rec, storage in zip(
                state.storages, state.manifest["storages"], strict=True
            )
        ]
        return rebuild_tensors(state.manifest, buffers)
