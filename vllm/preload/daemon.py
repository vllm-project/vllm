# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CUDA WeightVault keepalive server for `vllm preload`."""

import errno
import fcntl
import gc
import os
import socket
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.preload.ipc_backends.base import StorageRecord, record_bytes
from vllm.preload.ipc_backends.memfd_storage import collect_shared_host_entries
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.ipc_backends.vmm_ipc import VmmIPCBackend
from vllm.preload.protocol import (
    VaultEntry,
    VaultRequest,
    VaultResponse,
    VaultSlot,
    WeightCacheKey,
    WeightCacheUnavailableError,
    check_ipc_quant_support,
    ensure_private_socket_dir,
    get_current_device_uuid,
    get_vault_socket_path,
    verify_peer_is_owner,
    verify_socket_owner,
)
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
    exported_weight_bytes,
    format_daemon_role,
)
from vllm.preload.weight_seed.utils import build_manifest, manifest_dtype

if TYPE_CHECKING:
    from vllm.config import LoadConfig, ModelConfig, VllmConfig

logger = init_logger(__name__)
_CLIENT_TIMEOUT_S = 10.0


class WeightVault:
    def __init__(
        self,
        socket_path: str | None = None,
        *,
        socket_dir: str | None = None,
        strict_perms: bool | None = None,
    ) -> None:
        raw = socket_path or get_vault_socket_path(socket_dir)
        self.socket_path = os.path.abspath(raw)
        auto = socket_path is None and socket_dir is None
        self.strict_perms = auto if strict_perms is None else strict_perms
        self.entries: dict[VaultSlot, VaultEntry] = {}
        self._handlers: dict[str, Callable[[VaultRequest], VaultResponse]] = {
            "put": self._put,
            "get": self._get,
            "memory": self._memory,
        }
        self._server: socket.socket | None = None
        self._lock_fd: int | None = None
        self._stopped = False

    def __enter__(self) -> "WeightVault":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def start(self) -> str:
        path = self.socket_path
        if self._server is not None:
            return path
        ensure_private_socket_dir(os.path.dirname(path), self.strict_perms)
        lock_fd = os.open(f"{path}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(lock_fd)
            raise WeightCacheUnavailableError(f"Vault locked: {path}") from exc
        self._lock_fd, self._stopped = lock_fd, False
        try:
            with suppress(FileNotFoundError):
                os.unlink(path)
            self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._server.bind(path)
            os.chmod(path, 0o600)
            self._server.listen(64)
            self._server.settimeout(0.5)
        except BaseException:
            self.close()
            raise
        return path

    def serve_forever(self) -> None:
        self.start()
        while not self._stopped and self._server is not None:
            try:
                conn, _ = self._server.accept()
            except OSError as exc:
                if self._stopped or exc.errno in (errno.EBADF, errno.EINVAL):
                    break
                if not isinstance(exc, TimeoutError):
                    logger.warning("Transient error accepting client: %s", exc)
            else:
                self.handle_connection(conn)

    def stop(self) -> None:
        self._stopped = True

    def close(self) -> None:
        self._stopped = True
        if self._server is not None:
            with suppress(OSError):
                self._server.close()
        while self.entries:
            self.entries.popitem()[1].close()
        if self._lock_fd is not None:
            with suppress(OSError):
                os.unlink(self.socket_path)
            with suppress(OSError):
                os.close(self._lock_fd)
        self._server = self._lock_fd = None

    def handle_connection(self, conn: socket.socket) -> None:
        req: VaultRequest | None = None
        with conn:
            try:
                conn.settimeout(_CLIENT_TIMEOUT_S)
                verify_peer_is_owner(conn)
                raw = recv_msg(conn)
                assert isinstance(raw, VaultRequest)
                req = raw
                send_msg(conn, self._handlers[req.op](req))
            except (ConnectionError, EOFError, TimeoutError):
                logger.warning("Weight vault client disconnected or timed out")
            except Exception as e:
                logger.exception("Error handling weight vault client; continuing")
                with suppress(OSError):
                    send_msg(conn, RuntimeError(str(e)))
            finally:
                if (
                    req is not None
                    and req.entry is not None
                    and self.entries.get(req.slot) is not req.entry
                ):
                    req.entry.close()

    def _put(self, req: VaultRequest) -> None:
        assert req.entry is not None
        if (old := self.entries.pop(req.slot, None)) is not None:
            old.close()
        self.entries[req.slot] = req.entry

    def _get(self, req: VaultRequest) -> VaultEntry | WeightCacheKey | None:
        entry = self.entries.get(req.slot)
        if entry is None:
            return None
        return entry if entry.cache_key == req.cache_key else entry.cache_key

    def _memory(self, req: VaultRequest) -> int:
        entry = self.entries.get(req.slot)
        return entry.memory_bytes if entry is not None else 0


@dataclass(frozen=True, slots=True)
class VaultTarget:
    """Connection and slot metadata for depositing a model into `WeightVault`."""

    socket_path: str
    slot: VaultSlot
    cache_key: WeightCacheKey
    strict_perms: bool = True
    timeout_s: float = 300.0


def vault_rpc(
    socket_path: str,
    req: VaultRequest,
    *,
    timeout: float,
    strict_perms: bool = True,
) -> VaultResponse:
    try:
        verify_socket_owner(socket_path, strict_perms=strict_perms)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(socket_path)
            send_msg(conn, req)
            resp = recv_msg(conn)
    except OSError as e:
        raise WeightCacheUnavailableError(
            f"Weight vault RPC {req.op!r} failed on {socket_path}: {e}"
        ) from e
    if isinstance(resp, Exception):
        raise WeightCacheUnavailableError(f"Weight vault rejected {req.op!r}: {resp}")
    return resp


def put_vault_entry(target: VaultTarget, entry: VaultEntry) -> None:
    try:
        vault_rpc(
            target.socket_path,
            VaultRequest("put", target.slot, entry=entry),
            timeout=target.timeout_s,
            strict_perms=target.strict_perms,
        )
    finally:
        entry.close()
    logger.info(
        "Deposited %d tensors into the weight vault",
        len(entry.manifest["tensors"]),
    )


def _materialize_for_vault(model: nn.Module, cache_key: WeightCacheKey) -> VaultEntry:
    """Move `model`'s weights into VMM/memfd storages, rebind in place, and export."""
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

    return VaultEntry(
        cache_key=cache_key,
        backend="vmm_ipc",
        manifest=manifest,
        storages=[backend.export_storage(rec) for rec in records],
        aliases=aliases,
        attrs=attrs,
        memory_bytes=exported_weight_bytes(records),
    )


def vault_target_from_config(
    vllm_config: "VllmConfig",
    model_config: "ModelConfig",
    *,
    is_draft: bool = False,
) -> VaultTarget | None:
    """Return a `VaultTarget` if `ipc_cache` is configured and a local vault exists."""
    from vllm.model_executor.model_loader.utils import get_draft_load_config

    load_config = (
        get_draft_load_config(vllm_config) if is_draft else vllm_config.load_config
    )
    if load_config is None or load_config.load_format != "ipc_cache":
        return None
    extra = load_config.model_loader_extra_config or {}
    socket_path: str | None = extra.get("socket_path")
    socket_dir: str | None = extra.get("socket_dir")
    path = socket_path or get_vault_socket_path(socket_dir)
    if not os.path.exists(path):
        return None
    return VaultTarget(
        socket_path=path,
        slot=(get_current_device_uuid(), format_daemon_role(is_draft)),
        cache_key=build_weight_cache_key(vllm_config, model_config, is_draft=is_draft),
        strict_perms=socket_path is None and socket_dir is None,
        timeout_s=float(extra.get("state_timeout_s", 300.0)),
    )


def deposit_if_vault_enabled(
    model: nn.Module,
    vllm_config: "VllmConfig",
    model_config: "ModelConfig",
    load_config: "LoadConfig",
) -> None:
    """Materialize a disk-loaded model into VMM/memfd and deposit into Vault."""
    is_draft = bool(
        (load_config.model_loader_extra_config or {}).get("is_draft", False)
    )
    target = vault_target_from_config(vllm_config, model_config, is_draft=is_draft)
    if target is None:
        return
    try:
        entry = _materialize_for_vault(model, target.cache_key)
        put_vault_entry(target, entry)
        del entry
        gc.collect()
        torch.accelerator.empty_cache()
    except Exception as e:
        logger.warning("Could not deposit model into weight vault (%s)", e)
