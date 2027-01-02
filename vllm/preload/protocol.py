# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Socket protocol for the weight vault.

The protocol uses pickle over a Unix domain socket and is only intended for
communication between trusted local processes owned by the same user. The
sockets live in a per-user private directory (mode 0700) and the vault
restricts the socket file permissions to the owner (0600). Both the vault and
the engine verify that the directory and socket are owned by the current user
and are not group/world accessible before trusting them, so a different local
user cannot pre-plant a malicious socket at a predictable path.
"""

import json
import os
import socket
import stat
import struct
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import torch

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.platforms import current_platform
from vllm.preload.fingerprint import WeightCacheKey
from vllm.preload.ipc_backends.base import StorageEntry, StorageRecord
from vllm.preload.ipc_backends.serial_utils import (
    _LEN_STRUCT,
    SharedFileDescriptor,
    _recv_exact,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

SOCKET_DIR_TEMPLATE = "vllm_weight_cache_{uid}"
VAULT_SOCKET_NAME = "vllm_weight_vault.sock"

# Bound for one JSON message on the remote D2D control plane. A remote peer
# is authenticated before any payload is decoded, so that plane must not be
# pickle: recv_msg would deserialize attacker-controlled bytes before the
# token is ever compared. JSON carries everything a cross-host seed needs:
# warmup cache tables, the cache-key dataclass, storage manifests, and
# an RDMA seed (a session string plus integer regions).
MAX_JSON_MSG_SIZE = 1 << 26


def _current_uid() -> int:
    getuid = getattr(os, "getuid", None)
    return getuid() if getuid is not None else -1


class WeightCacheUnavailableError(Exception):
    """Raised when no weight cache daemon is reachable or usable."""


class CacheConfigMismatchError(Exception):
    """Raised when the daemon's cached weights don't match the engine."""


class UnsupportedQuantForIPCError(Exception):
    """Raised when a quantization method is not verified for IPC weight sharing."""


class UnsupportedPlatformForIPCError(Exception):
    """Raised when the current platform cannot share CUDA IPC handles."""


def check_ipc_platform_support() -> None:
    """Hard-error unless the current platform can share CUDA IPC handles.

    Only CUDA/ROCm storages get a real IPC handle from `TensorEntry`; other
    platforms (e.g. XPU) would silently ship every storage by value instead.

    Raises:
        UnsupportedPlatformForIPCError: If the current platform is not
            CUDA/ROCm.

    """
    if current_platform.is_cuda_alike():
        return
    raise UnsupportedPlatformForIPCError(
        f"platform {current_platform.device_name!r} does not support CUDA IPC "
        "weight sharing; only CUDA and ROCm are supported. Use the default "
        "--load-format for this platform."
    )


def check_weight_cache_loader_support(
    vllm_config: "VllmConfig", model_config: "ModelConfig", *, is_draft: bool
) -> None:
    """Reject deployments a weight cache loader cannot serve (platform, EPLB, role)."""
    check_ipc_platform_support()
    if vllm_config.parallel_config.enable_eplb:
        raise ValueError("The weight cache loader does not support EPLB.")
    if (
        vllm_config.engram_config is not None
        and vllm_config.engram_config.peer_group_size > 0
    ):
        raise ValueError(
            "The weight cache loader does not support Engram peer_group_size."
        )
    spec = vllm_config.speculative_config
    inferred = spec is not None and model_config is spec.draft_model_config
    if inferred != is_draft:
        raise CacheConfigMismatchError(
            f"Weight cache role mismatch: loading "
            f"{'draft' if inferred else 'target'} model but the loader was "
            f"configured for the {'draft' if is_draft else 'target'} group"
        )


# The daemon transfers post processed weights directly
def check_ipc_quant_support(model: torch.nn.Module) -> None:
    """Hard-error unless every quant method supports pre-processed weights.

    Args:
        model: The model to inspect (weights need not be loaded).

    Raises:
        UnsupportedQuantForIPCError: If any quant method does not declare
            `supports_pre_processed_weights`.

    """
    for name, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if (
            isinstance(quant_method, QuantizeMethodBase)
            and not quant_method.supports_pre_processed_weights
        ):
            raise UnsupportedQuantForIPCError(
                f"layer {name or '<root>'}: {type(quant_method).__name__} "
                "does not support loading from pre-processed weights."
            )


def get_current_device_uuid() -> str:
    """UUID of the physical GPU backing the current accelerator device."""
    return current_platform.get_device_uuid(torch.accelerator.current_device_index())


def get_socket_dir(socket_dir: str | None = None) -> str:
    """Return the directory that holds the daemon sockets.

    When no explicit directory is given, use a per-user private directory
    under the system temp dir so its path is unpredictable to other users and
    can be locked down to mode 0700.
    """
    if socket_dir is not None:
        return socket_dir
    return os.path.join(
        tempfile.gettempdir(), SOCKET_DIR_TEMPLATE.format(uid=_current_uid())
    )


def get_vault_socket_path(socket_dir: str | None = None) -> str:
    """Return the Unix socket path for the local WeightVault."""
    return os.path.join(get_socket_dir(socket_dir), VAULT_SOCKET_NAME)


def ensure_private_socket_dir(directory: str, strict_perms: bool = True) -> None:
    """Create the socket directory (if needed) locked down to the owner.

    Called by the daemon before binding. Existing directories are re-checked
    and, for the auto-derived path, tightened so a pre-existing world-writable
    directory is rejected.
    """
    os.makedirs(directory, mode=0o700, exist_ok=True)
    if strict_perms:
        os.chmod(directory, 0o700)
    verify_private_dir(directory, strict_perms=strict_perms)


def verify_private_dir(directory: str, strict_perms: bool = True) -> None:
    """Verify a directory is a real dir owned by us and not world/group readable.

    When `strict_perms` is False the group/world permission bits are not
    checked; this is used for directories the operator explicitly configured
    (they own the trust decision), while the auto-derived per-user directory is
    always checked strictly.
    """
    info = os.lstat(directory)
    if stat.S_ISLNK(info.st_mode):
        raise WeightCacheUnavailableError(
            f"Refusing to use symlinked socket directory {directory}"
        )
    if not stat.S_ISDIR(info.st_mode):
        raise WeightCacheUnavailableError(f"{directory} is not a directory")
    uid = _current_uid()
    if uid != -1 and info.st_uid != uid:
        raise WeightCacheUnavailableError(
            f"Socket directory {directory} is not owned by the current user"
        )
    if strict_perms and info.st_mode & 0o077:
        raise WeightCacheUnavailableError(
            f"Socket directory {directory} is group/world accessible"
        )


def verify_socket_owner(socket_path: str, strict_perms: bool = True) -> None:
    """Verify the socket lives in a private dir and is owned by the current user.

    Called by the engine before connecting so it never talks to a socket a
    different user could have planted.
    """
    verify_private_dir(os.path.dirname(socket_path), strict_perms=strict_perms)
    info = os.lstat(socket_path)
    if stat.S_ISLNK(info.st_mode):
        raise WeightCacheUnavailableError(
            f"Refusing to connect to symlinked socket {socket_path}"
        )
    uid = _current_uid()
    if uid != -1 and info.st_uid != uid:
        raise WeightCacheUnavailableError(
            f"Socket {socket_path} is not owned by the current user"
        )


def verify_peer_is_owner(conn: socket.socket) -> None:
    """Best-effort check that the connecting peer runs as the current user.

    Uses SO_PEERCRED where available (Linux). Silently returns on platforms
    that do not expose peer credentials.
    """
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is None:
        return
    try:
        creds = conn.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
        _, peer_uid, _ = struct.unpack("3i", creds)
    except OSError:
        return
    uid = _current_uid()
    if uid != -1 and peer_uid != uid:
        raise PermissionError(f"Rejecting weight cache connection from uid {peer_uid}")


class WeightCacheState(NamedTuple):
    """Consumer-side DTO decoded from a daemon's get_state response."""

    manifest: dict
    """Logical tensor views over the imported storages."""
    storages: list[StorageRecord]
    """Storage records rebuilt on the consumer's device."""
    aliases: dict[str, str]
    """Duplicate (tied) weight names aliased to their canonical tensor."""
    attrs: dict[str, bool]
    """Python-side flags set by load_weights, e.g. EAGLE ownership flags."""


VaultSlot = tuple[str, str]


@dataclass(frozen=True, slots=True)
class VaultEntry:
    cache_key: WeightCacheKey
    manifest: dict[str, Any]
    storages: list[StorageEntry]
    aliases: dict[str, str]
    attrs: dict[str, bool]
    memory_bytes: int

    def close(self) -> None:
        for storage in self.storages:
            if isinstance(fd := getattr(storage, "fd", None), SharedFileDescriptor):
                with suppress(OSError):
                    fd.close()


@dataclass(frozen=True, slots=True)
class VaultRequest:
    op: Literal["put", "get", "memory"]
    slot: VaultSlot
    entry: VaultEntry | None = None
    cache_key: WeightCacheKey | None = None
    evict_on_mismatch: bool = False


VaultResponse = VaultEntry | WeightCacheKey | int | None | Exception


def send_json(sock: socket.socket, obj: Any) -> None:
    payload = json.dumps(obj).encode()
    if len(payload) > MAX_JSON_MSG_SIZE:
        raise ValueError("JSON message exceeds configured limit")
    sock.sendall(_LEN_STRUCT.pack(len(payload)))
    sock.sendall(payload)


def recv_json(
    sock: socket.socket,
    max_size: int = MAX_JSON_MSG_SIZE,
    deadline: float | None = None,
) -> Any:
    """Receive one JSON message.

    Args:
        sock: Connected socket.
        max_size: Largest payload accepted.
        deadline: `time.monotonic()` by which the whole message must have
            arrived; a per-read timeout alone lets a peer trickle bytes
            forever.

    """
    (length,) = _LEN_STRUCT.unpack(_recv_exact(sock, _LEN_STRUCT.size, deadline))
    if length > max_size:
        raise ValueError(f"Message size {length} exceeds limit {max_size}")
    return json.loads(_recv_exact(sock, length, deadline))
