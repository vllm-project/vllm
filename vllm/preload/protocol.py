# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WeightCacheKey fingerprinting and socket protocol for the weight vault.

The protocol uses pickle over a Unix domain socket and is only intended for
communication between trusted local processes owned by the same user. The
sockets live in a per-user private directory (mode 0700) and the vault
restricts the socket file permissions to the owner (0600). Both the vault and
the engine verify that the directory and socket are owned by the current user
and are not group/world accessible before trusting them, so a different local
user cannot pre-plant a malicious socket at a predictable path.
"""

import glob
import json
import os
import socket
import stat
import struct
import tempfile
from contextlib import suppress
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal, NamedTuple

import torch
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

import vllm.version
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    EngramConfig,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.config.utils import normalize_value
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import StorageEntry, StorageRecord
from vllm.preload.ipc_backends.serial_utils import (
    _LEN_STRUCT,
    SharedFileDescriptor,
    _recv_exact,
)
from vllm.preload.utils import get_engine_dp_placement
from vllm.utils.hashing import safe_hash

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
    vllm_config: VllmConfig, model_config: ModelConfig, *, is_draft: bool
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


def _hash_quant_config(quant_config: Any, runtime_quant_config: Any = None) -> str:
    if hasattr(quant_config, "to_dict"):
        quant_config = quant_config.to_dict()
    payload = json.dumps(
        {
            "checkpoint": quant_config,
            "runtime": normalize_value(runtime_quant_config),
        },
        sort_keys=True,
        default=str,
    )
    return safe_hash(payload.encode(), usedforsecurity=False).hexdigest()


def hash_rope_parameters(model_config: ModelConfig) -> str:
    """Fingerprint the text RoPE parameters used to construct cached buffers."""

    def normalize_numbers(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: normalize_numbers(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize_numbers(item) for item in value]
        # JSON distinguishes 10000 from 10000.0, but RoPE does not.
        return int(value) if isinstance(value, float) and value.is_integer() else value

    text_config = model_config.hf_text_config
    parameters = {
        "rope_parameters": getattr(text_config, "rope_parameters", None),
        "max_position_embeddings": getattr(
            text_config, "max_position_embeddings", None
        ),
    }
    payload = json.dumps(normalize_numbers(parameters), sort_keys=True)
    return safe_hash(payload.encode(), usedforsecurity=False).hexdigest()


def _safetensors_header(path: str) -> bytes:
    """Return the raw safetensors header (length prefix + JSON) of a file.

    The header carries tensor names, dtypes, shapes and byte offsets, so it is
    a content fingerprint of the shard without reading any weight bytes.
    """
    with open(path, "rb") as f:
        size_bytes = f.read(8)
        (header_len,) = struct.unpack("<Q", size_bytes)
        return size_bytes + f.read(header_len)


def hash_checkpoint(model: str) -> str | None:
    """Fingerprint checkpoint content from local safetensors metadata.

    Hashes each shard's safetensors header so a daemon and an engine pointing
    at identical weights in different directories produce the same key. Returns
    None when local safetensors files can't be located (e.g. an undownloaded
    Hugging Face repo id), leaving the caller to fall back to the model path.
    """
    if not os.path.isdir(model):
        return None
    files = glob.glob(os.path.join(model, "*.safetensors"))
    if os.path.isfile(os.path.join(model, SAFE_WEIGHTS_INDEX_NAME)):
        from vllm.model_executor.model_loader.weight_utils import (
            filter_duplicate_safetensors_files,
        )

        files = filter_duplicate_safetensors_files(
            files, model, SAFE_WEIGHTS_INDEX_NAME
        )
    if not files:
        return None
    hasher = safe_hash(b"", usedforsecurity=False)
    for path in sorted(files, key=os.path.basename):
        hasher.update(os.path.basename(path).encode())
        hasher.update(_safetensors_header(path))
    return hasher.hexdigest()


def resolve_checkpoint(model_config: ModelConfig) -> str:
    """Identify a checkpoint by its safetensors header hash or fallback path."""
    path = getattr(model_config, "model_weights", None) or model_config.model
    return hash_checkpoint(path) or path


@dataclass(frozen=True, slots=True)
class ModelKey:
    checkpoint: str = ""
    arch: str = ""
    revision: str | None = None
    dtype: str = ""
    quantization: str | None = None
    quant_config_hash: str = ""
    rope_parameters_hash: str = ""
    is_draft: bool = False
    language_model_only: bool = False
    mm_encoder_only: bool = False
    mm_disabled_modalities: tuple[str, ...] = ()

    @classmethod
    def from_config(
        cls, model_config: ModelConfig, *, is_draft: bool = False
    ) -> "ModelKey":
        hf_config = model_config.hf_config
        mm_config = model_config.multimodal_config
        mm_limits = mm_config.limit_per_prompt if mm_config else {}
        return cls(
            checkpoint=resolve_checkpoint(model_config),
            arch=",".join(getattr(hf_config, "architectures", None) or []),
            revision=model_config.revision,
            dtype=str(model_config.dtype),
            quantization=model_config.quantization,
            quant_config_hash=_hash_quant_config(
                quant_config=getattr(hf_config, "quantization_config", None),
                runtime_quant_config=model_config.quantization_config,
            ),
            rope_parameters_hash=hash_rope_parameters(model_config),
            is_draft=is_draft,
            language_model_only=bool(mm_config and mm_config.language_model_only),
            mm_encoder_only=bool(mm_config and mm_config.mm_encoder_only),
            mm_disabled_modalities=tuple(
                sorted(m for m, opts in mm_limits.items() if opts.count == 0)
            ),
        )


@dataclass(frozen=True, slots=True)
class ParallelKey:
    tp_size: int = 1
    tp_rank: int = 0
    pp_size: int = 1
    pp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    enable_expert_parallel: bool = False
    expert_placement_strategy: str = "linear"

    @classmethod
    def from_config(
        cls,
        parallel_config: ParallelConfig,
        *,
        dp_size: int | None = None,
        dp_rank: int | None = None,
        is_draft: bool = False,
    ) -> "ParallelKey":
        tp_size = parallel_config.tensor_parallel_size
        rank = parallel_config.rank
        return cls(
            tp_size=tp_size,
            tp_rank=rank % tp_size,
            pp_size=1 if is_draft else parallel_config.pipeline_parallel_size,
            pp_rank=0 if is_draft else rank // tp_size,
            dp_size=(
                parallel_config.data_parallel_size if dp_size is None else dp_size
            ),
            dp_rank=(
                parallel_config.data_parallel_rank if dp_rank is None else dp_rank
            ),
            enable_expert_parallel=parallel_config.enable_expert_parallel,
            expert_placement_strategy=parallel_config.expert_placement_strategy,
        )


@dataclass(frozen=True, slots=True)
class CacheKey:
    kv_cache_dtype: str = "auto"
    kv_cache_dtype_skip_layers: tuple[str, ...] = ()
    kv_cache_dtype_per_layer: tuple[tuple[int, str], ...] = ()
    sliding_window_cache_dtype: str | None = None
    indexer_kv_dtype: str = "auto"

    @classmethod
    def from_config(
        cls,
        cache_config: CacheConfig,
        attention_config: AttentionConfig | None = None,
    ) -> "CacheKey":
        return cls(
            kv_cache_dtype=cache_config.cache_dtype,
            kv_cache_dtype_skip_layers=tuple(
                sorted(set(cache_config.kv_cache_dtype_skip_layers))
            ),
            kv_cache_dtype_per_layer=tuple(
                sorted(cache_config.resolved_kv_cache_dtype_per_layer.items())
            ),
            sliding_window_cache_dtype=cache_config.sliding_window_cache_dtype,
            indexer_kv_dtype=(
                attention_config.indexer_kv_dtype
                if attention_config is not None
                else "auto"
            ),
        )


@dataclass(frozen=True, slots=True)
class KernelKey:
    """Kernel backends pick the processed weight layout (e.g. shuffled or
    repacked), so weights processed for one backend are wrong for another."""

    moe_backend: str = "auto"
    linear_backend: str = "auto"
    linear_backend_per_quant: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_config(cls, kernel_config: KernelConfig | None) -> "KernelKey":
        if kernel_config is None:
            return cls()
        return cls(
            moe_backend=kernel_config.moe_backend,
            linear_backend=kernel_config.linear_backend,
            linear_backend_per_quant=tuple(
                sorted((kernel_config.linear_backend_per_quant or {}).items())
            ),
        )


@dataclass(frozen=True, slots=True)
class EngramKey:
    cpu_offload: bool = False
    dp_shared_memory: bool = False
    embedding_across_dp: bool = False

    @classmethod
    def from_config(cls, engram_config: EngramConfig | None) -> "EngramKey":
        if engram_config is None:
            return cls()
        return cls(
            cpu_offload=bool(engram_config.cpu_offload),
            dp_shared_memory=bool(engram_config.dp_shared_memory),
            embedding_across_dp=bool(engram_config.embedding_across_dp),
        )


def _mismatched_fields(left: Any, right: Any, prefix: str = "") -> list[str]:
    mismatched: list[str] = []
    for f in fields(left):
        a, b = getattr(left, f.name), getattr(right, f.name)
        if a == b:
            continue
        path = f"{prefix}{f.name}"
        if is_dataclass(a) and is_dataclass(b):
            mismatched.extend(_mismatched_fields(a, b, f"{path}."))
        else:
            mismatched.append(path)
    return mismatched


@dataclass(frozen=True, slots=True)
class WeightCacheKey:
    """Fingerprint of the cached weights, grouped by owning config.

    Any mismatch between the daemon's and the engine's fingerprint means the
    cached weights cannot be reused and the engine must load from disk.
    """

    vllm_version: str = ""
    model: ModelKey = field(default_factory=ModelKey)
    parallel: ParallelKey = field(default_factory=ParallelKey)
    cache: CacheKey = field(default_factory=CacheKey)
    kernel: KernelKey = field(default_factory=KernelKey)
    engram: EngramKey = field(default_factory=EngramKey)

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        model_config: ModelConfig | None = None,
        *,
        is_draft: bool = False,
    ) -> "WeightCacheKey":
        """Build the fingerprint for this rank's shard from `vllm_config`.

        Must be called before weight loading: process_weights_after_loading
        may mutate hf_config.quantization_config, which would change the hash.
        """
        target_model_config = model_config or vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        dp_size, dp_rank = get_engine_dp_placement(
            vllm_config, parallel_config.data_parallel_rank
        )
        return cls(
            vllm_version=vllm.version.__version__,
            model=ModelKey.from_config(target_model_config, is_draft=is_draft),
            parallel=ParallelKey.from_config(
                parallel_config, dp_size=dp_size, dp_rank=dp_rank, is_draft=is_draft
            ),
            cache=CacheKey.from_config(
                vllm_config.cache_config, vllm_config.attention_config
            ),
            kernel=KernelKey.from_config(vllm_config.kernel_config),
            engram=EngramKey.from_config(vllm_config.engram_config),
        )

    def mismatched_fields(self, other: "WeightCacheKey") -> list[str]:
        return _mismatched_fields(self, other)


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
