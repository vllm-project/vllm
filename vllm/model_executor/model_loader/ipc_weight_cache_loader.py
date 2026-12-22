# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L1 read-through GPU weight cache backed by a local zero-CUDA WeightVault."""

import contextlib
import dataclasses
import gc
import socket
import threading
import time
from copy import copy
from typing import Any

import torch
import torch.nn as nn

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import (
    VAULT_EXTRA_CONFIG_KEYS,
    build_model_from_processed_weights,
    get_draft_load_config,
)
from vllm.preload.ipc_backends import IPC_BACKENDS
from vllm.preload.ipc_backends.base import StorageRecord, rebuild_entries, record_bytes
from vllm.preload.ipc_backends.memfd_storage import collect_shared_host_entries
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.ipc_backends.vmm_ipc import VmmIPCBackend
from vllm.preload.model_share import wait_for_async_model_load
from vllm.preload.protocol import (
    CacheConfigMismatchError,
    WeightCacheKey,
    WeightCacheState,
    WeightCacheUnavailableError,
    check_ipc_quant_support,
    check_weight_cache_loader_support,
    get_current_device_uuid,
    get_vault_socket_path,
    verify_socket_owner,
)
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
    exported_weight_bytes,
    format_daemon_role,
    is_draft_model_cacheable,
    record_external_weight_charge,
    record_external_weight_fallback,
)
from vllm.preload.weight_seed.utils import (
    build_manifest,
    manifest_dtype,
    rebuild_tensors,
)
from vllm.tracing import instrument

logger = init_logger(__name__)

_CONNECT_TIMEOUT_S = 5.0
_STATE_TIMEOUT_S = 300.0
_STARTUP_RETRY_INTERVAL_S = 0.5


def _materialize_for_vault(model: nn.Module) -> dict[str, Any]:
    """Move `model`'s weights into VMM/memfd storages, rebind in place, and export."""
    wait_for_async_model_load(model)
    check_ipc_quant_support(model)
    tensors, kinds, aliases = collect_tensors(model)
    manifest, source_storages = build_manifest(tensors, kinds)
    attrs = export_model_attrs(model)
    shared_entries = collect_shared_host_entries(tensors, manifest, source_storages)
    backend = VmmIPCBackend()
    try:
        for idx in shared_entries:
            source_storages[idx] = torch.UntypedStorage(0)
        records = backend.materialize(source_storages)
        for idx, entry in shared_entries.items():
            records[idx] = StorageRecord(owner=entry, storage=torch.UntypedStorage(0))
    except BaseException:
        for entry in shared_entries.values():
            entry.fd.close()
        raise

    buffers = [
        None if idx in shared_entries else record_bytes(rec, storage["nbytes"])
        for idx, (rec, storage) in enumerate(
            zip(records, manifest["storages"], strict=True)
        )
    ]
    with torch.no_grad():
        for name, view in manifest["tensors"].items():
            buf = buffers[view["storage"]]
            if buf is None:
                continue
            dtype = manifest_dtype(view["dtype"])
            offset = view["offset"] + buf.storage_offset() // dtype.itemsize
            tensors[name].set_(
                buf.untyped_storage(), offset, view["shape"], view["stride"]
            )

    return {
        "backend": "vmm_ipc",
        "memory_bytes": exported_weight_bytes(records),
        "storages": [backend.export_storage(rec) for rec in records],
        "manifest": manifest,
        "aliases": aliases,
        "attrs": attrs,
    }


class IpcWeightCacheLoader(BaseModelLoader):
    """L1 read-through GPU weight cache backed by a local `WeightVault`.

    Wraps an inner `BaseModelLoader`:
    - **Hit**: maps post-processed VMM/memfd weights zero-copy from the vault.
    - **Miss**: loads via `inner_loader`, materializes weights into VMM/memfd
      storages in place, and deposits the FDs into the vault for restarts.
    """

    @staticmethod
    def strip_vault_extra_config(load_config: LoadConfig) -> LoadConfig:
        """Return a copy of `load_config` with vault-only extra keys removed."""
        extra = load_config.model_loader_extra_config
        cleaned = (
            {k: v for k, v in extra.items() if k not in VAULT_EXTRA_CONFIG_KEYS}
            if isinstance(extra, dict)
            else extra
        )
        return dataclasses.replace(
            load_config,
            enable_weight_vault=False,
            model_loader_extra_config=cleaned,
        )

    def __init__(
        self,
        load_config: LoadConfig,
        inner_loader: BaseModelLoader | None = None,
    ):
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
        if inner_loader is None and extra:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: {sorted(extra)}"
            )
        self._strict_perms = socket_path is None and socket_dir is None
        self.socket_path = socket_path or get_vault_socket_path(socket_dir)
        self.role = format_daemon_role(self.is_draft)
        self.charge_key = f"{self.socket_path}#{self.role}"
        self.inner_loader: BaseModelLoader = inner_loader or DefaultModelLoader(
            dataclasses.replace(
                load_config,
                load_format="auto",
                enable_weight_vault=False,
                model_loader_extra_config={},
            )
        )

    def get_external_weight_memory(self, vllm_config: VllmConfig) -> int:
        total = self._query_memory()
        if (
            is_draft_model_cacheable(vllm_config.speculative_config)
            and get_pp_group().is_last_rank
        ):
            draft_config = get_draft_load_config(vllm_config)
            if draft_config is not None and (
                draft_config.load_format == "ipc_cache"
                or (
                    draft_config.enable_weight_vault
                    and draft_config.load_format != "dummy"
                )
            ):
                draft_loader = IpcWeightCacheLoader(draft_config)
                if draft_loader.is_draft:
                    total += draft_loader._query_memory()
        return total

    def download_model(self, model_config: ModelConfig) -> None:
        self.inner_loader.download_model(model_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        self.inner_loader.load_weights(model, model_config)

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
            state = self._get_state(cache_key)
        except (WeightCacheUnavailableError, CacheConfigMismatchError) as e:
            if not self.fallback:
                raise
            logger.warning(
                "Weight vault unusable (%s); falling back to inner loader", e
            )
            model = self.inner_loader.load_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )
            record_external_weight_fallback(self.charge_key)
            return model

        if state is None:
            model = self.inner_loader.load_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )
            try:
                self._put_model(model, cache_key)
            except Exception as e:
                logger.warning(
                    "Loaded via inner loader but could not deposit into weight "
                    "vault (%s); continuing without caching",
                    e,
                )
            return model

        model = self._build_model(vllm_config, model_config, prefix, state)
        self._watch_vault()
        logger.info(
            "Mapped %d tensors from the weight vault via zero-copy sharing",
            len(state.manifest["tensors"]),
        )
        return model

    def _query_memory(self) -> int:
        try:
            resp = self._rpc(
                "get_memory", timeout=self.connect_timeout_s, wait=not self.fallback
            )
        except (WeightCacheUnavailableError, ConnectionError, OSError) as e:
            if not self.fallback:
                raise
            logger.warning(
                "Cannot query weight vault memory (%s); assuming 0 external bytes", e
            )
            return 0
        if resp.get("status") != "ok":
            raise WeightCacheUnavailableError(
                f"Weight vault rejected memory query: {resp.get('message', resp)}"
            )
        memory_bytes = int(resp["memory_bytes"])
        record_external_weight_charge(self.charge_key, memory_bytes)
        return memory_bytes

    def _get_state(self, cache_key: WeightCacheKey) -> WeightCacheState | None:
        resp = self._rpc(
            "get_state",
            timeout=self.state_timeout_s,
            wait=not self.fallback,
            cache_key=cache_key,
        )
        status = resp.get("status")
        if status == "miss":
            return None
        if status == "mismatch":
            raise CacheConfigMismatchError(
                f"WeightCacheKey mismatch on fields: {resp['fields']}"
            )
        if status != "ok":
            raise WeightCacheUnavailableError(
                f"Weight vault error: {resp.get('message', resp)}"
            )
        local_uuid = get_current_device_uuid()
        if resp["gpu_uuid"] != local_uuid:
            raise CacheConfigMismatchError(
                f"Vault GPU {resp['gpu_uuid']} != engine GPU {local_uuid}"
            )
        if (backend := resp.get("backend")) not in IPC_BACKENDS:
            raise CacheConfigMismatchError(
                f"weight_cache_backend mismatch: unsupported backend {backend!r}"
            )
        try:
            records = rebuild_entries(
                resp["storages"], torch.accelerator.current_device_index()
            )
        except (OSError, ValueError) as e:
            raise WeightCacheUnavailableError(str(e)) from e
        return WeightCacheState(
            manifest=resp["manifest"],
            storages=records,
            aliases=resp["aliases"],
            attrs=resp["attrs"],
        )

    def _put_model(self, model: nn.Module, cache_key: WeightCacheKey) -> None:
        payload = _materialize_for_vault(model)
        resp = self._rpc(
            "put_state", timeout=self.state_timeout_s, cache_key=cache_key, **payload
        )
        if resp.get("status") != "ok":
            raise WeightCacheUnavailableError(
                f"Weight vault rejected put_state: {resp.get('message', resp)}"
            )
        memory_bytes = payload["memory_bytes"]
        num_tensors = len(payload["manifest"]["tensors"])
        del payload
        gc.collect()
        torch.accelerator.empty_cache()
        record_external_weight_charge(self.charge_key, memory_bytes)
        self._watch_vault()
        logger.info(
            "Deposited %d tensors into the weight vault via VMM read-through",
            num_tensors,
        )

    def _rebuild_storages(self, state: WeightCacheState) -> dict[str, torch.Tensor]:
        buffers = [
            record_bytes(rec, storage["nbytes"])
            for rec, storage in zip(
                state.storages, state.manifest["storages"], strict=True
            )
        ]
        return rebuild_tensors(state.manifest, buffers)

    def _build_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
        state: WeightCacheState,
    ) -> nn.Module:
        return build_model_from_processed_weights(
            vllm_config,
            model_config,
            prefix,
            self._rebuild_storages(state),
            state.manifest,
            aliases=state.aliases,
            attrs=state.attrs,
            load_config=self.load_config,
        )

    def _connect(self, timeout: float) -> socket.socket:
        try:
            verify_socket_owner(self.socket_path, strict_perms=self._strict_perms)
        except OSError as e:
            raise WeightCacheUnavailableError(
                f"Weight vault socket {self.socket_path} is unavailable: {e}"
            ) from e
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(self.socket_path)
        except OSError as e:
            sock.close()
            raise WeightCacheUnavailableError(
                f"Cannot connect to weight vault at {self.socket_path}: {e}"
            ) from e
        return sock

    def _rpc(
        self,
        cmd: str,
        *,
        timeout: float,
        wait: bool = False,
        **payload: Any,
    ) -> dict[str, Any]:
        request = {
            "cmd": cmd,
            "gpu_uuid": get_current_device_uuid(),
            "role": self.role,
            **payload,
        }
        deadline = time.monotonic() + self.state_timeout_s
        while True:
            try:
                with self._connect(timeout) as conn:
                    send_msg(conn, request)
                    return recv_msg(conn)
            except (WeightCacheUnavailableError, ConnectionError, OSError) as e:
                if not wait or time.monotonic() >= deadline:
                    raise WeightCacheUnavailableError(
                        f"Weight vault unreachable at {self.socket_path}: {e}"
                    ) from e
                logger.info_once(
                    "Waiting up to %.1fs for the weight vault to start",
                    self.state_timeout_s,
                )
                time.sleep(
                    max(
                        0.0, min(_STARTUP_RETRY_INTERVAL_S, deadline - time.monotonic())
                    )
                )

    def _watch_vault(self) -> threading.Thread | None:
        conn: socket.socket | None = None
        try:
            conn = self._connect(self.connect_timeout_s)
            send_msg(conn, {"cmd": "watch"})
            resp = recv_msg(conn)
            if resp.get("status") != "ok":
                raise WeightCacheUnavailableError(resp.get("message", resp))
        except Exception as e:
            if conn is not None:
                conn.close()
            logger.warning("Cannot watch weight vault at %s: %s", self.socket_path, e)
            return None
        conn.settimeout(None)

        def _wait() -> None:
            with conn, contextlib.suppress(OSError):
                while conn.recv(1):
                    pass
            logger.warning(
                "Weight vault at %s exited; mapped weights stay alive until "
                "this engine exits, but subsequent restarts will miss the cache.",
                self.socket_path,
            )

        thread = threading.Thread(target=_wait, daemon=True, name="WeightVaultWatch")
        thread.start()
        return thread
