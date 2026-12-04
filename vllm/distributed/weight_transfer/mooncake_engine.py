# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake RDMA/TCP one-sided P2P weight transfer engine.

Supports two weight synchronization topologies under a single backend
(`weight_transfer_config={"backend": "mooncake"}`) without custom
`worker_extension_cls` hooks or external metadata servers:

1. **Peer-to-Peer Replica Pull (`format="peer_kernel"`)**:
   A live vLLM replica exposes a lightweight peer lease endpoint
   (`peer_listen_port + worker_rank`) backed by reader-drain leases and
   version validation. Target replicas pull post-processed runtime weights
   directly via one-sided Mooncake RDMA Read without interrupting inference
   on the source replica or re-running post-load quantization.

2. **Trainer Push / Multi-Version CPU Offload Pull (`format="checkpoint"`)**:
   - `MooncakeTrainerWeightTransferEngine` implements the standard
     `TrainerWeightTransferEngine` interface over packed one-sided RDMA Read
     buckets, supporting both GPU and CPU-offloaded trainer parameters.
   - `MooncakeVersionStore` maintains multiple immutable checkpoint versions
     in host DRAM (ring buffer with reader-drain eviction) so standalone vLLM
     HTTP replicas (e.g. cold-started with `--load-format dummy`) can pull a
     specific `expected_version` on demand via `POST /update_weights`.
"""

import ctypes
import json
import math
import os
import socket
import socketserver
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

# IMPORTANT (ROCm 7.x): `import torch` must precede `mooncake.engine` to avoid
# duplicate LLVM command-line option registration (`spirv-expand-step`).
import torch

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.packed_tensor import dtype_name
from vllm.logger import init_logger
from vllm.model_executor.model_loader.reload.direct import loadable_tensors
from vllm.utils.import_utils import PlaceholderModule
from vllm.utils.network_utils import get_ip

if TYPE_CHECKING:
    from vllm.config import VllmConfig

try:
    from mooncake.engine import TransferEngine
except ImportError:
    TransferEngine = PlaceholderModule("mooncake.engine").placeholder_attr(
        "TransferEngine"
    )

logger = init_logger(__name__)

DEFAULT_MOONCAKE_BUCKET_BYTES = 64 * 1024 * 1024  # 64 MiB per RDMA bucket
_FALLBACK_BUCKET_SIZES = (
    64 * 1024 * 1024,
    32 * 1024 * 1024,
    16 * 1024 * 1024,
    8 * 1024 * 1024,
    4 * 1024 * 1024,
)
_PAGE_ALIGN = 4096
_TENSOR_ALIGN = 16

MooncakeProtocol = Literal["rdma", "tcp"]
MooncakeRegistrationMode = Literal["bucket", "direct"]


__all__ = [
    "MooncakeWeightTransferInitInfo",
    "MooncakeWeightTransferUpdateInfo",
    "MooncakeTrainerInitInfo",
    "MooncakeWeightTransferEngine",
    "MooncakeTrainerWeightTransferEngine",
    "MooncakeVersionStore",
]


class _PageAlignedHostBuffer:
    """Page-aligned host byte buffer registered with a Mooncake TransferEngine."""

    def __init__(self, nbytes: int) -> None:
        if nbytes <= 0:
            raise ValueError(f"Buffer size must be positive, got {nbytes}")
        reg_nbytes = ((nbytes + _PAGE_ALIGN - 1) // _PAGE_ALIGN) * _PAGE_ALIGN
        raw = (ctypes.c_ubyte * (reg_nbytes + _PAGE_ALIGN))()
        raw_addr = ctypes.addressof(raw)
        offset = (-raw_addr) % _PAGE_ALIGN
        self._raw = raw  # unref: ignore[unused-attribute]
        self.addr: int = raw_addr + offset
        self.nbytes: int = nbytes
        self.reg_nbytes: int = reg_nbytes
        full_view = torch.frombuffer(raw, dtype=torch.uint8)
        self.tensor: torch.Tensor = full_view[offset : offset + nbytes]


def _create_transfer_engine(
    local_hostname: str | None,
    protocol: str,
    device_name: str,
) -> tuple[Any, str]:
    host = local_hostname or os.environ.get("VLLM_MOONCAKE_HOST") or get_ip()
    resolved_dev = (
        device_name if device_name else os.environ.get("VLLM_MOONCAKE_DEVICE_NAME", "")
    )
    engine = TransferEngine()
    ret = engine.initialize(host, "P2PHANDSHAKE", protocol, resolved_dev)
    if ret != 0:
        raise RuntimeError(
            f"Mooncake TransferEngine.initialize(host={host!r}, "
            f"protocol={protocol!r}, device_name={resolved_dev!r}) "
            f"failed with code {ret}"
        )
    session_id = f"{host}:{engine.get_rpc_port()}"
    return engine, session_id


def _alloc_and_register_bucket(
    engine: Any, requested_bytes: int
) -> _PageAlignedHostBuffer:
    """Allocate a page-aligned host bucket and register it in Mooncake,
    stepping down gracefully when container RLIMIT_MEMLOCK is constrained."""
    candidates = [requested_bytes] + [
        s for s in _FALLBACK_BUCKET_SIZES if s < requested_bytes
    ]
    last_code = -1
    for size in candidates:
        buf = _PageAlignedHostBuffer(size)
        last_code = engine.register_memory(buf.addr, buf.reg_nbytes)
        if last_code == 0:
            if size < requested_bytes:
                logger.warning(
                    "Mooncake bucket stepped down from %d MiB to %d MiB "
                    "due to memory registration limits.",
                    requested_bytes // (1024 * 1024),
                    size // (1024 * 1024),
                )
            return buf
    raise RuntimeError(
        f"Mooncake failed to register host RDMA bucket "
        f"(tried sizes {candidates}, last error={last_code}). "
        "Check RLIMIT_MEMLOCK (`ulimit -l unlimited`) and RDMA NIC health."
    )


def _send_json_line(sock: socket.socket, payload: Mapping[str, Any]) -> None:
    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    sock.sendall(data)


def _recv_json_line(rfile: Any) -> dict[str, Any] | None:
    line = rfile.readline()
    if not line:
        return None
    parsed = json.loads(line.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object on control socket, got {type(parsed)}")
    return parsed


@dataclass(slots=True)
class _TensorStreamEntry:
    name: str
    dtype_str: str
    shape: list[int]
    nbytes: int
    stream_start: int
    stream_end: int
    tensor: torch.Tensor
    addr: int = 0


def _build_virtual_stream(
    items: Iterable[tuple[str, torch.Tensor]],
) -> tuple[list[_TensorStreamEntry], int]:
    entries: list[_TensorStreamEntry] = []
    cursor = 0
    for name, tensor in items:
        nbytes = tensor.numel() * tensor.element_size()
        entry = _TensorStreamEntry(
            name=name,
            dtype_str=dtype_name(tensor.dtype),
            shape=list(tensor.shape),
            nbytes=nbytes,
            stream_start=cursor,
            stream_end=cursor + nbytes,
            tensor=tensor,
            addr=tensor.data_ptr() if tensor.is_contiguous() else 0,
        )
        entries.append(entry)
        cursor += nbytes
    return entries, cursor


def _copy_stream_window_into_bucket(
    entries: list[_TensorStreamEntry],
    win_start: int,
    win_end: int,
    dst_bucket: torch.Tensor,
    copy_stream: torch.cuda.Stream | None = None,
) -> int:
    """Copy virtual byte window `[win_start, win_end)` from `entries` into a
    contiguous CPU uint8 `dst_bucket`."""
    if win_end <= win_start:
        return 0
    needed_sync = False
    # Binary search first entry with stream_end > win_start
    lo, hi = 0, len(entries)
    while lo < hi:
        mid = (lo + hi) // 2
        if entries[mid].stream_end <= win_start:
            lo = mid + 1
        else:
            hi = mid

    for idx in range(lo, len(entries)):
        entry = entries[idx]
        if entry.stream_start >= win_end:
            break
        if entry.nbytes == 0:
            continue
        ov_start = max(win_start, entry.stream_start)
        ov_end = min(win_end, entry.stream_end)
        local_s = ov_start - entry.stream_start
        local_e = ov_end - entry.stream_start
        buf_s = ov_start - win_start
        buf_e = ov_end - win_start

        src_t = entry.tensor.detach()
        if src_t.device.type == "cpu":
            contig = src_t if src_t.is_contiguous() else src_t.contiguous()
            flat = contig.reshape(-1).view(torch.uint8)
            dst_bucket[buf_s:buf_e].copy_(flat[local_s:local_e])
        else:
            needed_sync = True
            if copy_stream is not None:
                with torch.cuda.stream(copy_stream):
                    contig = src_t if src_t.is_contiguous() else src_t.contiguous()
                    flat = contig.reshape(-1).view(torch.uint8)
                    dst_bucket[buf_s:buf_e].copy_(
                        flat[local_s:local_e], non_blocking=True
                    )
            else:
                contig = src_t if src_t.is_contiguous() else src_t.contiguous()
                flat = contig.reshape(-1).view(torch.uint8)
                dst_bucket[buf_s:buf_e].copy_(flat[local_s:local_e])

    if needed_sync and copy_stream is not None:
        copy_stream.synchronize()
    return win_end - win_start


@dataclass
class MooncakeWeightTransferInitInfo(WeightTransferInitInfo):
    """Worker-side initialization config for Mooncake weight transfer."""

    protocol: MooncakeProtocol = "rdma"
    device_name: str = ""
    local_hostname: str | None = None
    bucket_size_bytes: int = DEFAULT_MOONCAKE_BUCKET_BYTES
    registration_mode: MooncakeRegistrationMode = "bucket"
    peer_listen_port: int | None = None
    """Optional base TCP port for serving peer weight pulls. When set, worker
    rank `r` listens on `peer_listen_port + r`."""
    num_serve_buckets: int = 2
    """Number of host RDMA buckets allocated for concurrent peer readers when
    `peer_listen_port` is enabled in `bucket` mode."""
    initial_weight_version: str | None = None
    """Optional initial weight version published to peer readers on startup."""
    reader_drain_timeout_s: float = 120.0
    lease_ttl_s: float = 300.0


@dataclass
class MooncakeTrainerInitInfo(TrainerInitInfo):
    """Trainer-side initialization config for Mooncake weight transfer."""

    backend: ClassVar[str] = "mooncake"
    protocol: MooncakeProtocol = "rdma"
    device_name: str = ""
    local_hostname: str | None = None
    bucket_size_bytes: int = DEFAULT_MOONCAKE_BUCKET_BYTES
    worker_peer_listen_port: int | None = None


@dataclass
class MooncakeWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """Per-update payload supporting both Peer/Store pull and inline Trainer
    packed-chunk RDMA pull."""

    # Mode 1: Pull from a live Peer Replica or MooncakeVersionStore
    source_peer_host: str | None = None
    source_peer_port: int | None = None
    source_peer_endpoints: list[str] | None = None
    source_port_per_rank: bool | None = None
    expected_version: str | None = None
    socket_timeout_s: float = 120.0

    # Mode 2: Inline packed chunk from MooncakeTrainerWeightTransferEngine
    source_session: str | None = None
    names: list[str] = field(default_factory=list)
    dtype_names: list[str] = field(default_factory=list)
    shapes: list[list[int]] = field(default_factory=list)
    remote_addr: int | None = None
    packed_nbytes: int | None = None
    piece_offsets: list[list[int]] | None = None
    """List of `[param_idx, byte_start, byte_end, buf_offset]` slices in this
    packed bucket."""

    # Version published on this replica's peer server upon `finish_weight_update`
    target_weight_version: str | None = None

    def __post_init__(self) -> None:
        has_peer = (
            self.source_peer_host is not None or self.source_peer_endpoints is not None
        )
        has_inline = self.source_session is not None
        if has_peer == has_inline:
            raise ValueError(
                "Specify exactly one of (`source_peer_host` / `source_peer_endpoints`) "
                "or `source_session` in MooncakeWeightTransferUpdateInfo."
            )
        if self.source_peer_host is not None and self.source_peer_port is None:
            raise ValueError(
                "`source_peer_port` is required when `source_peer_host` is set."
            )
        if has_inline:
            n = len(self.names)
            if len(self.dtype_names) != n or len(self.shapes) != n:
                raise ValueError(
                    "`names`, `dtype_names`, and `shapes` must have identical lengths."
                )
            if self.packed_nbytes is None or self.packed_nbytes < 0:
                raise ValueError("`packed_nbytes` must be non-negative in inline mode.")
            if self.packed_nbytes > 0 and (
                self.remote_addr is None or self.piece_offsets is None
            ):
                raise ValueError(
                    "`remote_addr` and `piece_offsets` are required when "
                    "`packed_nbytes > 0`."
                )


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class MooncakeWeightTransferEngine(
    WeightTransferEngine[
        MooncakeWeightTransferInitInfo, MooncakeWeightTransferUpdateInfo
    ]
):
    """Cross-platform one-sided RDMA/TCP weight transfer engine via Mooncake."""

    init_info_cls = MooncakeWeightTransferInitInfo
    update_info_cls = MooncakeWeightTransferUpdateInfo
    supports_draft_weight_update = True

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        self._engine: Any = None
        self._session_id: str | None = None
        self._recv_bucket: _PageAlignedHostBuffer | None = None
        self._serve_buckets: list[_PageAlignedHostBuffer] = []
        self._free_serve_buckets: list[_PageAlignedHostBuffer] = []
        self._serve_bucket_sem: threading.Semaphore | None = None
        self._direct_registered_ptrs: set[int] = set()
        self._init_info: MooncakeWeightTransferInitInfo | None = None

        # Track draft model once targeted so peer server can also serve draft
        self._draft_model: torch.nn.Module | None = None

        # Update session state
        self._session_mode: Literal["unset", "checkpoint", "peer"] = "unset"
        self._pending_version: str | None = None
        self._inline_assemblies: dict[
            str, tuple[torch.Tensor, list[int], torch.dtype]
        ] = {}

        # Peer server + Reader-Drain lease state
        self._lease_cv = threading.Condition()
        self._active_readers = 0
        self._draining_for_update = False
        self._update_in_progress = False
        self._poisoned = False
        self._published_version: str | None = None
        self._peer_server: _ThreadingTCPServer | None = None
        self._peer_thread: threading.Thread | None = None
        self._peer_port: int | None = None
        self._export_stream: torch.cuda.Stream | None = None

    def set_weight_update_target(
        self, model: torch.nn.Module, model_config: Any
    ) -> None:
        super().set_weight_update_target(model, model_config)
        if model is not self._default_model:
            self._draft_model = model

    @property
    def _worker_global_index(self) -> int:
        p = self.parallel_config
        return p.data_parallel_index * p.world_size + p.rank

    @property
    def peer_listen_port(self) -> int | None:
        return self._peer_port

    @property
    def published_weight_version(self) -> str | None:
        with self._lease_cv:
            return self._published_version

    def init_transfer_engine(self, init_info: MooncakeWeightTransferInitInfo) -> None:
        self.shutdown()
        raw_dev = init_info.device_name
        if "{" in raw_dev:
            local_rank = (
                self.device.index
                if self.device.index is not None
                else self.parallel_config.rank
            )
            raw_dev = raw_dev.format(
                rank=self.parallel_config.rank,
                local_rank=local_rank,
                global_rank=self._worker_global_index,
            )
        engine, session_id = _create_transfer_engine(
            init_info.local_hostname, init_info.protocol, raw_dev
        )
        try:
            recv_bucket = _alloc_and_register_bucket(
                engine, init_info.bucket_size_bytes
            )
            serve_buckets: list[_PageAlignedHostBuffer] = []
            if (
                init_info.peer_listen_port is not None
                and init_info.registration_mode == "bucket"
            ):
                count = max(1, init_info.num_serve_buckets)
                for _ in range(count):
                    try:
                        serve_buckets.append(
                            _alloc_and_register_bucket(engine, recv_bucket.nbytes)
                        )
                    except RuntimeError:
                        if not serve_buckets:
                            raise
                        break
        except BaseException:
            if self._recv_bucket is not None:
                engine.unregister_memory(self._recv_bucket.addr)
            raise

        self._engine = engine
        self._session_id = session_id
        self._recv_bucket = recv_bucket
        self._serve_buckets = serve_buckets
        self._free_serve_buckets = list(serve_buckets)
        self._serve_bucket_sem = (
            threading.Semaphore(len(serve_buckets)) if serve_buckets else None
        )
        self._init_info = init_info

        with self._lease_cv:
            self._active_readers = 0
            self._draining_for_update = False
            self._update_in_progress = False
            self._poisoned = (
                self.vllm_config.load_config.load_format == "dummy"
                and init_info.initial_weight_version is None
            )
            self._published_version = init_info.initial_weight_version

        if self.device.type == "cuda":
            self._export_stream = torch.cuda.Stream(device=self.device)

        if init_info.peer_listen_port is not None:
            if init_info.registration_mode == "direct":
                self._register_direct_model_storages(self._default_model)
            self._start_peer_server(init_info.peer_listen_port)

        logger.info(
            "Initialized MooncakeWeightTransferEngine (session=%s, protocol=%s, "
            "bucket=%d MiB, mode=%s, peer_port=%s)",
            self._session_id,
            init_info.protocol,
            recv_bucket.nbytes // (1024 * 1024),
            init_info.registration_mode,
            self._peer_port,
        )

    def _register_direct_model_storages(self, model: torch.nn.Module) -> None:
        assert self._engine is not None
        allocs: dict[int, int] = {}
        for _, t in loadable_tensors(model):
            st = t.untyped_storage()
            ptr, nbytes = st.data_ptr(), st.nbytes()
            if nbytes > 0 and ptr not in self._direct_registered_ptrs:
                allocs[ptr] = nbytes
        if not allocs:
            return
        ptrs, sizes = list(allocs.keys()), list(allocs.values())
        ret = self._engine.batch_register_memory(ptrs, sizes)
        if ret != 0:
            raise RuntimeError(
                f"Mooncake batch_register_memory failed for direct GPU storages "
                f"(code={ret}); use registration_mode='bucket' instead."
            )
        self._direct_registered_ptrs.update(ptrs)

    def _start_peer_server(self, base_port: int) -> None:
        listen_port = 0 if base_port == 0 else base_port + self._worker_global_index
        parent = self

        class _PeerHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                parent._handle_peer_connection(self.connection, self.rfile)

        srv = _ThreadingTCPServer(("0.0.0.0", listen_port), _PeerHandler)
        self._peer_port = srv.server_address[1]
        self._peer_thread = threading.Thread(
            target=srv.serve_forever,
            name=f"mooncake-wt-peer-{self._peer_port}",
            daemon=True,
        )
        self._peer_server = srv
        self._peer_thread.start()

    def _handle_peer_connection(self, conn: socket.socket, rfile: Any) -> None:
        assert self._init_info is not None
        conn.settimeout(self._init_info.lease_ttl_s)
        lease_acquired = False
        leased_bucket: _PageAlignedHostBuffer | None = None
        try:
            req = _recv_json_line(rfile)
            if req is None or req.get("op") != "acquire":
                return

            expected_ver = req.get("expected_version")
            is_draft = bool(req.get("is_draft", False))
            req_tp = req.get("tp_size")
            req_pp = req.get("pp_size")

            with self._lease_cv:
                if self._update_in_progress or self._draining_for_update:
                    _send_json_line(
                        conn,
                        {
                            "status": "error",
                            "code": "BUSY",
                            "error": "Source replica is currently updating weights.",
                        },
                    )
                    return
                if self._poisoned:
                    _send_json_line(
                        conn,
                        {
                            "status": "error",
                            "code": "POISONED",
                            "error": (
                                "Source replica holds uninitialized dummy or "
                                "incomplete weights."
                            ),
                        },
                    )
                    return
                if expected_ver is not None and self._published_version != expected_ver:
                    _send_json_line(
                        conn,
                        {
                            "status": "error",
                            "code": "VERSION_MISMATCH",
                            "error": (
                                f"Expected weight_version={expected_ver!r}, "
                                f"but source replica holds {self._published_version!r}."
                            ),
                        },
                    )
                    return

                p_cfg = self.parallel_config
                if (req_tp is not None and req_tp != p_cfg.tensor_parallel_size) or (
                    req_pp is not None and req_pp != p_cfg.pipeline_parallel_size
                ):
                    _send_json_line(
                        conn,
                        {
                            "status": "error",
                            "code": "PARALLELISM_MISMATCH",
                            "error": (
                                f"Source parallelism (tp={p_cfg.tensor_parallel_size}, "
                                f"pp={p_cfg.pipeline_parallel_size}) does not match "
                                f"target (tp={req_tp}, pp={req_pp})."
                            ),
                        },
                    )
                    return

                target_model = self._draft_model if is_draft else self._default_model
                if target_model is None:
                    _send_json_line(
                        conn,
                        {
                            "status": "error",
                            "code": "NO_DRAFT_MODEL",
                            "error": "Source replica has no registered draft model.",
                        },
                    )
                    return

                self._active_readers += 1
                lease_acquired = True
                cur_version = self._published_version

            entries, total_bytes = _build_virtual_stream(loadable_tensors(target_model))
            can_direct = self._init_info.registration_mode == "direct" and all(
                e.tensor.is_contiguous() for e in entries
            )
            if can_direct:
                self._register_direct_model_storages(target_model)
                _send_json_line(
                    conn,
                    {
                        "status": "ok",
                        "format": "peer_kernel",
                        "transfer_mode": "direct_mr",
                        "session_id": self._session_id,
                        "weight_version": cur_version,
                        "total_bytes": total_bytes,
                        "tensors": [
                            {
                                "name": e.name,
                                "dtype": e.dtype_str,
                                "shape": e.shape,
                                "nbytes": e.nbytes,
                                "addr": e.addr,
                            }
                            for e in entries
                        ],
                    },
                )
                # Hold reader lease until target completes its RDMA reads
                while True:
                    msg = _recv_json_line(rfile)
                    if msg is None or msg.get("op") == "release":
                        break
            else:
                assert self._serve_bucket_sem is not None
                self._serve_bucket_sem.acquire()
                with self._lease_cv:
                    leased_bucket = self._free_serve_buckets.pop()
                bucket_size = leased_bucket.nbytes
                _send_json_line(
                    conn,
                    {
                        "status": "ok",
                        "format": "peer_kernel",
                        "transfer_mode": "bucket_stream",
                        "session_id": self._session_id,
                        "weight_version": cur_version,
                        "total_bytes": total_bytes,
                        "bucket_size": bucket_size,
                        "bucket_addr": leased_bucket.addr,
                        "tensors": [
                            {
                                "name": e.name,
                                "dtype": e.dtype_str,
                                "shape": e.shape,
                                "nbytes": e.nbytes,
                            }
                            for e in entries
                        ],
                    },
                )
                while True:
                    msg = _recv_json_line(rfile)
                    if msg is None or msg.get("op") == "release":
                        break
                    if msg.get("op") == "fill":
                        chunk_idx = int(msg["chunk_idx"])
                        win_start = chunk_idx * bucket_size
                        win_end = min(total_bytes, win_start + bucket_size)
                        if win_start < 0 or win_start > total_bytes:
                            _send_json_line(
                                conn,
                                {
                                    "status": "error",
                                    "error": f"Invalid chunk_idx {chunk_idx}",
                                },
                            )
                            break
                        copied = _copy_stream_window_into_bucket(
                            entries,
                            win_start,
                            win_end,
                            leased_bucket.tensor,
                            copy_stream=self._export_stream,
                        )
                        _send_json_line(conn, {"status": "ok", "nbytes": copied})
        except Exception:
            logger.debug("Peer connection closed with error", exc_info=True)
        finally:
            if leased_bucket is not None:
                with self._lease_cv:
                    self._free_serve_buckets.append(leased_bucket)
                assert self._serve_bucket_sem is not None
                self._serve_bucket_sem.release()
            if lease_acquired:
                with self._lease_cv:
                    self._active_readers -= 1
                    if self._active_readers == 0:
                        self._lease_cv.notify_all()

    def start_weight_update(self) -> None:
        if self._engine is None or self._init_info is None:
            raise RuntimeError(
                "MooncakeWeightTransferEngine is not initialized. "
                "Call init_weight_transfer_engine() first."
            )
        timeout = self._init_info.reader_drain_timeout_s
        deadline = time.monotonic() + timeout
        with self._lease_cv:
            self._draining_for_update = True
            while self._active_readers > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._draining_for_update = False
                    raise TimeoutError(
                        f"Timed out after {timeout:.1f}s waiting for "
                        f"{self._active_readers} active Mooncake peer reader(s) "
                        "to drain before starting weight update."
                    )
                self._lease_cv.wait(timeout=remaining)
            self._update_in_progress = True
            self._poisoned = True
            if self.model is self._default_model:
                self._published_version = None

        self._session_mode = "unset"
        self._pending_version = None
        self._inline_assemblies.clear()

    def _ensure_checkpoint_reload_started(self) -> None:
        if self._session_mode == "peer":
            raise RuntimeError(
                "Cannot mix peer_kernel and checkpoint updates in one session."
            )
        if self._session_mode == "unset":
            from vllm.model_executor.model_loader.reload import start_reload

            start_reload(self.model)
            self._session_mode = "checkpoint"

    def receive_weights(self, update_info: MooncakeWeightTransferUpdateInfo) -> None:
        if self._engine is None or self._recv_bucket is None:
            raise RuntimeError("MooncakeWeightTransferEngine is not initialized.")
        try:
            if update_info.target_weight_version is not None:
                self._pending_version = update_info.target_weight_version

            if update_info.source_session is not None:
                self._receive_inline_chunk(update_info)
            else:
                self._receive_from_peer_or_store(update_info)
        except BaseException:
            self._inline_assemblies.clear()
            with self._lease_cv:
                self._update_in_progress = False
                self._draining_for_update = False
                self._poisoned = True
            raise

    def finish_weight_update(self) -> None:
        try:
            if self._inline_assemblies:
                pending = sorted(self._inline_assemblies.keys())
                self._inline_assemblies.clear()
                raise RuntimeError(
                    f"Incomplete Mooncake weight transfer: {len(pending)} "
                    f"tensors unfinished (e.g. {pending[:5]})."
                )
            if self._session_mode == "unset":
                raise RuntimeError(
                    "finish_weight_update called before any weights were received."
                )
            if self._session_mode == "checkpoint":
                from vllm.model_executor.model_loader.reload import finish_reload

                finish_reload(self.model, self.model_config, self.device)
                if torch.accelerator.is_available():
                    torch.accelerator.empty_cache()

            if (
                self._init_info is not None
                and self._init_info.peer_listen_port is not None
                and self._init_info.registration_mode == "direct"
            ):
                self._register_direct_model_storages(self.model)
        except BaseException:
            with self._lease_cv:
                self._update_in_progress = False
                self._draining_for_update = False
                self._poisoned = True
            raise

        with self._lease_cv:
            self._update_in_progress = False
            self._draining_for_update = False
            self._poisoned = False
            if self.model is self._default_model:
                self._published_version = self._pending_version
            self._lease_cv.notify_all()
        self._session_mode = "unset"

    # ---- Consumer data plane ----

    def _resolve_peer_candidates(
        self, update_info: MooncakeWeightTransferUpdateInfo
    ) -> list[tuple[str, int]]:
        idx = self._worker_global_index
        if update_info.source_peer_endpoints is not None:
            endpoints = update_info.source_peer_endpoints
            if len(endpoints) == 1:
                ep = endpoints[0]
            elif idx < len(endpoints):
                ep = endpoints[idx]
            else:
                raise ValueError(
                    f"Worker index {idx} out of range for "
                    f"source_peer_endpoints (len={len(endpoints)})."
                )
            host, port_str = ep.rsplit(":", 1)
            return [(host, int(port_str))]

        assert update_info.source_peer_host is not None
        assert update_info.source_peer_port is not None
        host = update_info.source_peer_host
        base_port = update_info.source_peer_port
        if update_info.source_port_per_rank is True or idx == 0:
            return [(host, base_port + idx)]
        if update_info.source_port_per_rank is False:
            return [(host, base_port)]
        # Auto mode: try per-rank peer port first, then shared store port
        return [(host, base_port + idx), (host, base_port)]

    def _connect_and_acquire(
        self, update_info: MooncakeWeightTransferUpdateInfo
    ) -> tuple[socket.socket, Any, dict[str, Any]]:
        candidates = self._resolve_peer_candidates(update_info)
        is_draft = self.model is not self._default_model
        p_cfg = self.parallel_config
        last_err: Exception | None = None

        for attempt_idx, (host, port) in enumerate(candidates):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(update_info.socket_timeout_s)
            try:
                sock.connect((host, port))
                rfile = sock.makefile("rb")
                _send_json_line(
                    sock,
                    {
                        "op": "acquire",
                        "expected_version": update_info.expected_version,
                        "is_draft": is_draft,
                        "tp_size": p_cfg.tensor_parallel_size,
                        "pp_size": p_cfg.pipeline_parallel_size,
                    },
                )
                resp = _recv_json_line(rfile)
                if resp is None:
                    raise RuntimeError(
                        f"Source {host}:{port} closed connection on acquire."
                    )
                if resp.get("status") != "ok":
                    raise ValueError(
                        f"Source {host}:{port} rejected weight pull "
                        f"[{resp.get('code', 'ERROR')}]: {resp.get('error')}"
                    )
                # If auto-fallback hit base_port on rank > 0, it MUST be a
                # rank-agnostic checkpoint store, never rank 0 of a TP peer!
                if attempt_idx > 0 and resp.get("format") != "checkpoint":
                    _send_json_line(sock, {"op": "release"})
                    raise ConnectionError(
                        f"Per-rank peer port {candidates[0][0]}:{candidates[0][1]} "
                        "was unreachable and base port serves sharded peer_kernel."
                    )
                return sock, rfile, resp
            except (ConnectionRefusedError, TimeoutError, OSError) as exc:
                last_err = exc
                sock.close()
                if attempt_idx + 1 < len(candidates):
                    continue
                raise RuntimeError(
                    f"Failed to connect to Mooncake weight source {host}:{port}: {exc}"
                ) from exc
            except BaseException:
                sock.close()
                raise
        raise RuntimeError(f"Unreachable Mooncake weight source: {last_err}")

    def _receive_from_peer_or_store(
        self, update_info: MooncakeWeightTransferUpdateInfo
    ) -> None:
        assert self._engine is not None
        assert self._recv_bucket is not None
        t0 = time.perf_counter()
        sock, rfile, manifest = self._connect_and_acquire(update_info)
        try:
            fmt = manifest["format"]
            transfer_mode = manifest["transfer_mode"]
            src_session = manifest["session_id"]
            total_bytes = int(manifest["total_bytes"])
            tensor_specs: list[dict[str, Any]] = manifest["tensors"]
            if (
                self._pending_version is None
                and manifest.get("weight_version") is not None
            ):
                self._pending_version = str(manifest["weight_version"])

            if fmt == "peer_kernel":
                if self._session_mode == "checkpoint":
                    raise RuntimeError("Cannot mix checkpoint and peer_kernel updates.")
                self._session_mode = "peer"
                self._pull_peer_kernel(
                    sock, rfile, manifest, src_session, transfer_mode, tensor_specs
                )
            elif fmt == "checkpoint":
                self._ensure_checkpoint_reload_started()
                self._pull_checkpoint_store(
                    sock, rfile, manifest, src_session, transfer_mode, tensor_specs
                )
            else:
                raise ValueError(f"Unsupported Mooncake source format: {fmt!r}")

            _send_json_line(sock, {"op": "release"})
            elapsed = time.perf_counter() - t0
            gib = total_bytes / (1024**3)
            logger.info(
                "Mooncake pulled %.3f GiB (%d tensors, format=%s, mode=%s, "
                "version=%s) from %s in %.3fs (%.2f GB/s)",
                gib,
                len(tensor_specs),
                fmt,
                transfer_mode,
                self._pending_version,
                src_session,
                elapsed,
                (total_bytes / 1e9) / max(elapsed, 1e-9),
            )
        finally:
            try:
                rfile.close()
            finally:
                sock.close()

    def _pull_peer_kernel(
        self,
        sock: socket.socket,
        rfile: Any,
        manifest: dict[str, Any],
        src_session: str,
        transfer_mode: str,
        tensor_specs: list[dict[str, Any]],
    ) -> None:
        assert self._engine is not None
        assert self._recv_bucket is not None

        local_tensors = list(loadable_tensors(self.model))
        if len(local_tensors) != len(tensor_specs):
            raise ValueError(
                f"Peer tensor count mismatch: target has {len(local_tensors)}, "
                f"source has {len(tensor_specs)}."
            )
        for (lname, lt), spec in zip(local_tensors, tensor_specs):
            expected_dtype = getattr(torch, spec["dtype"])
            if (
                lname != spec["name"]
                or lt.dtype != expected_dtype
                or list(lt.shape) != spec["shape"]
            ):
                raise ValueError(
                    f"Peer tensor mismatch at {lname!r}: target=({lt.dtype}, "
                    f"{list(lt.shape)}) vs source=({spec['name']!r}, "
                    f"{spec['dtype']}, {spec['shape']})."
                )

        if (
            transfer_mode == "direct_mr"
            and self._init_info is not None
            and self._init_info.registration_mode == "direct"
            and all(lt.is_contiguous() for _, lt in local_tensors)
        ):
            self._register_direct_model_storages(self.model)
            local_ptrs = [lt.data_ptr() for _, lt in local_tensors if lt.numel() > 0]
            remote_ptrs = [int(s["addr"]) for s in tensor_specs if int(s["nbytes"]) > 0]
            lengths = [int(s["nbytes"]) for s in tensor_specs if int(s["nbytes"]) > 0]
            if lengths:
                ret = self._engine.batch_transfer_sync_read(
                    src_session, local_ptrs, remote_ptrs, lengths
                )
                if ret != 0:
                    raise RuntimeError(
                        f"Mooncake direct batch_transfer_sync_read failed: {ret}"
                    )
            return

        if transfer_mode == "direct_mr":
            # Source has direct GPU MRs; read into our registered host bucket
            bucket = self._recv_bucket
            for (_, lt), spec in zip(local_tensors, tensor_specs):
                nbytes = int(spec["nbytes"])
                if nbytes == 0:
                    continue
                rem_base = int(spec["addr"])
                staging = (
                    None
                    if lt.is_contiguous()
                    else torch.empty(nbytes, dtype=torch.uint8, device="cpu")
                )
                offset = 0
                while offset < nbytes:
                    chunk_len = min(bucket.nbytes, nbytes - offset)
                    ret = self._engine.transfer_sync_read(
                        src_session, bucket.addr, rem_base + offset, chunk_len
                    )
                    if ret != 0:
                        raise RuntimeError(f"Mooncake transfer_sync_read failed: {ret}")
                    if staging is None:
                        lt.reshape(-1).view(torch.uint8)[
                            offset : offset + chunk_len
                        ].copy_(bucket.tensor[:chunk_len])
                    else:
                        staging[offset : offset + chunk_len].copy_(
                            bucket.tensor[:chunk_len]
                        )
                    offset += chunk_len
                if staging is not None:
                    lt.copy_(staging.view(lt.dtype).reshape(lt.shape))
            return

        # Bucket stream or prepacked_chunks mode
        entries, total_bytes = _build_virtual_stream(local_tensors)
        strided_assemblies: dict[int, torch.Tensor] = {}

        def _consume_window(
            win_start: int, win_end: int, src_buf: torch.Tensor
        ) -> None:
            lo, hi = 0, len(entries)
            while lo < hi:
                mid = (lo + hi) // 2
                if entries[mid].stream_end <= win_start:
                    lo = mid + 1
                else:
                    hi = mid
            for idx in range(lo, len(entries)):
                e = entries[idx]
                if e.stream_start >= win_end:
                    break
                if e.nbytes == 0:
                    continue
                ov_s = max(win_start, e.stream_start)
                ov_e = min(win_end, e.stream_end)
                loc_s = ov_s - e.stream_start
                loc_e = ov_e - e.stream_start
                buf_s = ov_s - win_start
                buf_e = ov_e - win_start
                dst_t = e.tensor
                if dst_t.is_contiguous():
                    dst_t.reshape(-1).view(torch.uint8)[loc_s:loc_e].copy_(
                        src_buf[buf_s:buf_e]
                    )
                else:
                    asm = strided_assemblies.get(idx)
                    if asm is None:
                        asm = torch.empty(e.nbytes, dtype=torch.uint8, device="cpu")
                        strided_assemblies[idx] = asm
                    asm[loc_s:loc_e].copy_(src_buf[buf_s:buf_e])
                    if loc_e == e.nbytes:
                        dst_t.copy_(asm.view(dst_t.dtype).reshape(dst_t.shape))
                        del strided_assemblies[idx]

        self._stream_remote_windows(
            sock=sock,
            rfile=rfile,
            manifest=manifest,
            src_session=src_session,
            transfer_mode=transfer_mode,
            total_bytes=total_bytes,
            consume_fn=_consume_window,
        )

    def _pull_checkpoint_store(
        self,
        sock: socket.socket,
        rfile: Any,
        manifest: dict[str, Any],
        src_session: str,
        transfer_mode: str,
        tensor_specs: list[dict[str, Any]],
    ) -> None:
        total_bytes = int(manifest["total_bytes"])
        # Build cumulative byte spans for checkpoint specs
        spans: list[tuple[int, int, str, torch.dtype, list[int], int]] = []
        cursor = 0
        for spec in tensor_specs:
            nbytes = int(spec["nbytes"])
            dt = getattr(torch, spec["dtype"])
            shape = [int(d) for d in spec["shape"]]
            if nbytes == 0:
                empty_w = torch.empty(shape, dtype=dt, device=self.device)
                self.model.load_weights([(spec["name"], empty_w)])
            spans.append((cursor, cursor + nbytes, spec["name"], dt, shape, nbytes))
            cursor += nbytes

        assemblies: dict[int, torch.Tensor] = {}

        def _consume_ckpt_window(
            win_start: int, win_end: int, src_buf: torch.Tensor
        ) -> None:
            lo, hi = 0, len(spans)
            while lo < hi:
                mid = (lo + hi) // 2
                if spans[mid][1] <= win_start:
                    lo = mid + 1
                else:
                    hi = mid
            ready: list[tuple[str, torch.Tensor]] = []
            for idx in range(lo, len(spans)):
                s_start, s_end, name, dt, shape, nbytes = spans[idx]
                if s_start >= win_end:
                    break
                if nbytes == 0:
                    continue
                ov_s = max(win_start, s_start)
                ov_e = min(win_end, s_end)
                loc_s = ov_s - s_start
                loc_e = ov_e - s_start
                buf_s = ov_s - win_start
                buf_e = ov_e - win_start

                # Fast zero-extra-copy path when whole tensor sits in src_buf
                if loc_s == 0 and loc_e == nbytes:
                    gpu_w = torch.empty(shape, dtype=dt, device=self.device)
                    gpu_w.reshape(-1).view(torch.uint8).copy_(src_buf[buf_s:buf_e])
                    ready.append((name, gpu_w))
                    continue

                asm = assemblies.get(idx)
                if asm is None:
                    asm = torch.empty(shape, dtype=dt, device=self.device)
                    assemblies[idx] = asm
                asm.reshape(-1).view(torch.uint8)[loc_s:loc_e].copy_(
                    src_buf[buf_s:buf_e]
                )
                if loc_e == nbytes:
                    ready.append((name, assemblies.pop(idx)))
            if ready:
                self.model.load_weights(ready)

        self._stream_remote_windows(
            sock=sock,
            rfile=rfile,
            manifest=manifest,
            src_session=src_session,
            transfer_mode=transfer_mode,
            total_bytes=total_bytes,
            consume_fn=_consume_ckpt_window,
        )

    def _stream_remote_windows(
        self,
        *,
        sock: socket.socket,
        rfile: Any,
        manifest: dict[str, Any],
        src_session: str,
        transfer_mode: str,
        total_bytes: int,
        consume_fn: Any,
    ) -> None:
        assert self._engine is not None
        assert self._recv_bucket is not None
        if total_bytes == 0:
            return
        local_bucket = self._recv_bucket
        src_bucket_size = int(manifest["bucket_size"])

        if transfer_mode == "prepacked_chunks":
            chunk_addrs = [int(a) for a in manifest["chunk_addrs"]]
            for chunk_idx, rem_chunk_addr in enumerate(chunk_addrs):
                win_start = chunk_idx * src_bucket_size
                win_end = min(total_bytes, win_start + src_bucket_size)
                sub_off = 0
                win_len = win_end - win_start
                while sub_off < win_len:
                    chunk_len = min(local_bucket.nbytes, win_len - sub_off)
                    ret = self._engine.transfer_sync_read(
                        src_session,
                        local_bucket.addr,
                        rem_chunk_addr + sub_off,
                        chunk_len,
                    )
                    if ret != 0:
                        raise RuntimeError(
                            f"Mooncake prepacked transfer_sync_read failed: {ret}"
                        )
                    consume_fn(
                        win_start + sub_off,
                        win_start + sub_off + chunk_len,
                        local_bucket.tensor[:chunk_len],
                    )
                    sub_off += chunk_len
            return

        if transfer_mode != "bucket_stream":
            raise ValueError(f"Unknown Mooncake transfer_mode: {transfer_mode!r}")

        rem_bucket_addr = int(manifest["bucket_addr"])
        num_chunks = math.ceil(total_bytes / src_bucket_size)
        for chunk_idx in range(num_chunks):
            _send_json_line(sock, {"op": "fill", "chunk_idx": chunk_idx})
            ack = _recv_json_line(rfile)
            if ack is None or ack.get("status") != "ok":
                raise RuntimeError(f"Source failed filling chunk {chunk_idx}: {ack}")
            win_len = int(ack["nbytes"])
            win_start = chunk_idx * src_bucket_size
            sub_off = 0
            while sub_off < win_len:
                chunk_len = min(local_bucket.nbytes, win_len - sub_off)
                ret = self._engine.transfer_sync_read(
                    src_session,
                    local_bucket.addr,
                    rem_bucket_addr + sub_off,
                    chunk_len,
                )
                if ret != 0:
                    raise RuntimeError(
                        f"Mooncake bucket transfer_sync_read failed: {ret}"
                    )
                consume_fn(
                    win_start + sub_off,
                    win_start + sub_off + chunk_len,
                    local_bucket.tensor[:chunk_len],
                )
                sub_off += chunk_len

    def _receive_inline_chunk(
        self, update_info: MooncakeWeightTransferUpdateInfo
    ) -> None:
        assert self._engine is not None
        assert self._recv_bucket is not None
        self._ensure_checkpoint_reload_started()

        packed_nbytes = update_info.packed_nbytes or 0
        # Handle zero-byte tensors declared in this chunk
        ready: list[tuple[str, torch.Tensor]] = []
        for name, dt_name, shape in zip(
            update_info.names, update_info.dtype_names, update_info.shapes
        ):
            if math.prod(shape) == 0:
                dt = getattr(torch, dt_name)
                ready.append((name, torch.empty(shape, dtype=dt, device=self.device)))

        if packed_nbytes > 0:
            assert update_info.source_session is not None
            assert update_info.remote_addr is not None
            assert update_info.piece_offsets is not None
            bucket = self._recv_bucket

            # Read packed remote buffer (slicing if trainer bucket > worker bucket)
            if packed_nbytes <= bucket.nbytes:
                ret = self._engine.transfer_sync_read(
                    update_info.source_session,
                    bucket.addr,
                    update_info.remote_addr,
                    packed_nbytes,
                )
                if ret != 0:
                    raise RuntimeError(
                        f"Mooncake inline transfer_sync_read failed: {ret}"
                    )
                host_payload = bucket.tensor[:packed_nbytes]
            else:
                host_payload = torch.empty(
                    packed_nbytes, dtype=torch.uint8, device="cpu"
                )
                off = 0
                while off < packed_nbytes:
                    chunk_len = min(bucket.nbytes, packed_nbytes - off)
                    ret = self._engine.transfer_sync_read(
                        update_info.source_session,
                        bucket.addr,
                        update_info.remote_addr + off,
                        chunk_len,
                    )
                    if ret != 0:
                        raise RuntimeError(
                            f"Mooncake inline transfer_sync_read failed: {ret}"
                        )
                    host_payload[off : off + chunk_len].copy_(bucket.tensor[:chunk_len])
                    off += chunk_len

            for p_idx, b_start, b_end, buf_off in update_info.piece_offsets:
                name = update_info.names[p_idx]
                dt = getattr(torch, update_info.dtype_names[p_idx])
                shape = update_info.shapes[p_idx]
                total_param_bytes = math.prod(shape) * dt.itemsize
                span = b_end - b_start
                src_slice = host_payload[buf_off : buf_off + span]

                if b_start == 0 and b_end == total_param_bytes:
                    gpu_t = torch.empty(shape, dtype=dt, device=self.device)
                    gpu_t.reshape(-1).view(torch.uint8).copy_(src_slice)
                    ready.append((name, gpu_t))
                else:
                    entry = self._inline_assemblies.get(name)
                    if entry is None:
                        gpu_t = torch.empty(shape, dtype=dt, device=self.device)
                        self._inline_assemblies[name] = (gpu_t, shape, dt)
                    else:
                        gpu_t = entry[0]
                    gpu_t.reshape(-1).view(torch.uint8)[b_start:b_end].copy_(src_slice)
                    if b_end == total_param_bytes:
                        del self._inline_assemblies[name]
                        ready.append((name, gpu_t))

        if ready:
            self.model.load_weights(ready)

    def shutdown(self) -> None:
        if self._peer_server is not None:
            self._peer_server.shutdown()
            self._peer_server.server_close()
            self._peer_server = None
        if self._peer_thread is not None:
            self._peer_thread.join(timeout=5.0)
            self._peer_thread = None
        self._peer_port = None

        if self._engine is not None:
            if self._direct_registered_ptrs:
                self._engine.batch_unregister_memory(list(self._direct_registered_ptrs))
                self._direct_registered_ptrs.clear()
            for b in self._serve_buckets:
                self._engine.unregister_memory(b.addr)
            self._serve_buckets.clear()
            self._free_serve_buckets.clear()
            if self._recv_bucket is not None:
                self._engine.unregister_memory(self._recv_bucket.addr)
                self._recv_bucket = None
            self._engine = None
            self._session_id = None


class MooncakeTrainerWeightTransferEngine(
    TrainerWeightTransferEngine[MooncakeTrainerInitInfo]
):
    """Trainer-side Mooncake weight transfer engine.

    Streams checkpoint parameters via a reusable page-aligned RDMA bucket so
    all inference workers pull each chunk concurrently via one-sided RDMA Read.
    """

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource,
        is_sender: bool = True,
        rank: int = 0,
        engine: Any = None,
        session_id: str | None = None,
        send_bucket: _PageAlignedHostBuffer | None = None,
    ) -> None:
        super().__init__(client=client, source=source, is_sender=is_sender, rank=rank)
        self._engine = engine
        self._session_id = session_id
        self._send_bucket = send_bucket

    @classmethod
    def trainer_init(
        cls,
        init_info: MooncakeTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        if source is None:
            raise ValueError(
                "Mooncake trainer weight transfer requires a WeightSource."
            )
        if not source.implements_iter_full():
            raise TypeError(
                f"Mooncake trainer sends full tensors, but "
                f"{type(source).__name__} does not implement iter_full()."
            )
        if not init_info.is_sender:
            return cls(
                client=client,
                source=source,
                is_sender=False,
                rank=init_info.rank,
            )

        engine, session_id = _create_transfer_engine(
            init_info.local_hostname, init_info.protocol, init_info.device_name
        )
        send_bucket = _alloc_and_register_bucket(engine, init_info.bucket_size_bytes)
        worker_init = MooncakeWeightTransferInitInfo(
            protocol=init_info.protocol,
            device_name=init_info.device_name,
            bucket_size_bytes=send_bucket.nbytes,
            peer_listen_port=init_info.worker_peer_listen_port,
        )
        try:
            client.init_weight_transfer_engine(asdict(worker_init))
        except BaseException:
            engine.unregister_memory(send_bucket.addr)
            raise

        return cls(
            client=client,
            source=source,
            is_sender=True,
            rank=init_info.rank,
            engine=engine,
            session_id=session_id,
            send_bucket=send_bucket,
        )

    def send_weights(self, weight_version: str | None = None) -> None:
        assert self.source is not None
        if not self.is_sender:
            for _ in self.source.iter_full():
                pass
            if torch.accelerator.is_available():
                torch.accelerator.current_stream().synchronize()
            return

        assert self._send_bucket is not None
        assert self._session_id is not None
        bucket = self._send_bucket
        cap = bucket.nbytes

        self.client.start_weight_update()

        chunk_names: list[str] = []
        chunk_dtypes: list[str] = []
        chunk_shapes: list[list[int]] = []
        chunk_pieces: list[list[int]] = []
        used = 0

        def _flush() -> None:
            nonlocal used
            if not chunk_names:
                return
            payload = MooncakeWeightTransferUpdateInfo(
                source_session=self._session_id,
                names=list(chunk_names),
                dtype_names=list(chunk_dtypes),
                shapes=list(chunk_shapes),
                remote_addr=bucket.addr if used > 0 else None,
                packed_nbytes=used,
                piece_offsets=list(chunk_pieces) if used > 0 else None,
                target_weight_version=weight_version,
            )
            self.client.update_weights(asdict(payload))
            chunk_names.clear()
            chunk_dtypes.clear()
            chunk_shapes.clear()
            chunk_pieces.clear()
            used = 0

        for name, tensor in self.source.iter_full():
            t = tensor.detach()
            nbytes = t.numel() * t.element_size()
            dt_str = dtype_name(t.dtype)
            shape_list = list(t.shape)

            if nbytes == 0:
                chunk_names.append(name)
                chunk_dtypes.append(dt_str)
                chunk_shapes.append(shape_list)
                continue

            contig = t if t.is_contiguous() else t.contiguous()
            flat = contig.reshape(-1).view(torch.uint8)
            start = 0
            while start < nbytes:
                aligned = (used + _TENSOR_ALIGN - 1) & ~(_TENSOR_ALIGN - 1)
                if aligned >= cap:
                    _flush()
                    aligned = 0
                used = aligned
                take = min(nbytes - start, cap - used)
                bucket.tensor[used : used + take].copy_(flat[start : start + take])
                if t.device.type != "cpu":
                    torch.accelerator.current_stream().synchronize()

                if not chunk_names or chunk_names[-1] != name:
                    p_idx = len(chunk_names)
                    chunk_names.append(name)
                    chunk_dtypes.append(dt_str)
                    chunk_shapes.append(shape_list)
                else:
                    p_idx = len(chunk_names) - 1

                chunk_pieces.append([p_idx, start, start + take, used])
                used += take
                start += take
                if used >= cap:
                    _flush()

        _flush()
        self.client.finish_weight_update(weight_version=weight_version)

    def shutdown(self) -> None:
        if self._engine is not None and self._send_bucket is not None:
            self._engine.unregister_memory(self._send_bucket.addr)
            self._send_bucket = None
            self._engine = None
            self._session_id = None


@dataclass
class _StoredVersion:
    version: str
    tensors: list[dict[str, Any]]
    total_bytes: int
    bucket_size: int
    chunks: list[_PageAlignedHostBuffer] | None
    entries: list[_TensorStreamEntry] | None
    active_readers: int = 0
    evicting: bool = False


class MooncakeVersionStore:
    """Multi-version Trainer CPU Offload store backed by Mooncake RDMA.

    Maintains up to `max_versions` immutable checkpoint snapshots in host DRAM
    so multiple rollout pools or restarted `--load-format dummy` vLLM HTTP
    servers can pull any retained `expected_version` concurrently on demand.
    """

    def __init__(
        self,
        *,
        listen_port: int = 0,
        local_hostname: str | None = None,
        protocol: MooncakeProtocol = "rdma",
        device_name: str = "",
        bucket_size_bytes: int = DEFAULT_MOONCAKE_BUCKET_BYTES,
        max_versions: int = 2,
        prepack_mr: bool = True,
        num_stream_buckets: int = 2,
        lease_ttl_s: float = 300.0,
    ) -> None:
        if max_versions < 1:
            raise ValueError(f"max_versions must be >= 1, got {max_versions}")
        self._engine, self.session_id = _create_transfer_engine(
            local_hostname, protocol, device_name
        )
        self.host = self.session_id.rsplit(":", 1)[0]
        self.max_versions = max_versions
        self.prepack_mr = prepack_mr
        self.lease_ttl_s = lease_ttl_s

        # Always keep at least one fallback stream bucket in case prepack_mr
        # hits RLIMIT_MEMLOCK for a large model.
        self._stream_buckets: list[_PageAlignedHostBuffer] = []
        for _ in range(max(1, num_stream_buckets)):
            try:
                b = _alloc_and_register_bucket(self._engine, bucket_size_bytes)
                self._stream_buckets.append(b)
                bucket_size_bytes = b.nbytes
            except RuntimeError:
                if not self._stream_buckets:
                    raise
                break
        self.bucket_size_bytes = self._stream_buckets[0].nbytes
        self._free_stream_buckets = list(self._stream_buckets)
        self._stream_sem = threading.Semaphore(len(self._stream_buckets))

        self._cv = threading.Condition()
        self._versions: OrderedDict[str, _StoredVersion] = OrderedDict()

        parent = self

        class _StoreHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                parent._handle_client(self.connection, self.rfile)

        self._server = _ThreadingTCPServer(("0.0.0.0", listen_port), _StoreHandler)
        self.listen_port: int = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name=f"mooncake-version-store-{self.listen_port}",
            daemon=True,
        )
        self._thread.start()

    def publish_version(
        self,
        version: str,
        weights: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    ) -> None:
        """Snapshot `weights` into host DRAM and publish under `version`."""
        items = weights.items() if isinstance(weights, Mapping) else weights
        cpu_pairs: list[tuple[str, torch.Tensor]] = []
        for name, t in items:
            cpu_t = t.detach().to(device="cpu").contiguous()
            cpu_pairs.append((name, cpu_t))

        entries, total_bytes = _build_virtual_stream(cpu_pairs)
        specs = [
            {
                "name": e.name,
                "dtype": e.dtype_str,
                "shape": e.shape,
                "nbytes": e.nbytes,
            }
            for e in entries
        ]

        prepacked: list[_PageAlignedHostBuffer] | None = None
        if self.prepack_mr and total_bytes > 0:
            candidate_chunks: list[_PageAlignedHostBuffer] = []
            ok = True
            num_chunks = math.ceil(total_bytes / self.bucket_size_bytes)
            for c_idx in range(num_chunks):
                w_s = c_idx * self.bucket_size_bytes
                w_e = min(total_bytes, w_s + self.bucket_size_bytes)
                buf = _PageAlignedHostBuffer(w_e - w_s)
                if self._engine.register_memory(buf.addr, buf.reg_nbytes) != 0:
                    ok = False
                    break
                _copy_stream_window_into_bucket(entries, w_s, w_e, buf.tensor)
                candidate_chunks.append(buf)
            if ok:
                prepacked = candidate_chunks
            else:
                for b in candidate_chunks:
                    self._engine.unregister_memory(b.addr)

        stored = _StoredVersion(
            version=version,
            tensors=specs,
            total_bytes=total_bytes,
            bucket_size=self.bucket_size_bytes,
            chunks=prepacked,
            # Free duplicate `cpu_pairs` if prepacked RDMA chunks succeeded!
            entries=None if prepacked is not None else entries,
        )

        to_evict: list[_StoredVersion] = []
        with self._cv:
            if version in self._versions:
                old = self._versions.pop(version)
                old.evicting = True
                to_evict.append(old)
            while len(self._versions) >= self.max_versions:
                _, oldest = self._versions.popitem(last=False)
                oldest.evicting = True
                to_evict.append(oldest)
            self._versions[version] = stored

            for victim in to_evict:
                while victim.active_readers > 0:
                    self._cv.wait()

        for victim in to_evict:
            self._free_stored_version(victim)

    def _free_stored_version(self, stored: _StoredVersion) -> None:
        if stored.chunks is not None and self._engine is not None:
            for b in stored.chunks:
                self._engine.unregister_memory(b.addr)
            stored.chunks = None
        stored.entries = None

    def list_versions(self) -> list[str]:
        with self._cv:
            return list(self._versions.keys())

    def _handle_client(self, conn: socket.socket, rfile: Any) -> None:
        conn.settimeout(self.lease_ttl_s)
        leased_ver: _StoredVersion | None = None
        leased_bucket: _PageAlignedHostBuffer | None = None
        try:
            req = _recv_json_line(rfile)
            if req is None or req.get("op") != "acquire":
                return
            expected_ver = req.get("expected_version")

            with self._cv:
                if not self._versions:
                    _send_json_line(
                        conn,
                        {
                            "status": "error",
                            "code": "EMPTY",
                            "error": "MooncakeVersionStore has no published versions.",
                        },
                    )
                    return
                stored: _StoredVersion | None
                if expected_ver is None:
                    # Latest published version
                    ver_key = next(reversed(self._versions))
                    stored = self._versions[ver_key]
                else:
                    stored = self._versions.get(str(expected_ver))
                    if stored is None or stored.evicting:
                        _send_json_line(
                            conn,
                            {
                                "status": "error",
                                "code": "VERSION_NOT_FOUND",
                                "error": (
                                    f"Requested version {expected_ver!r} not in store "
                                    f"(available={list(self._versions.keys())})."
                                ),
                            },
                        )
                        return
                stored.active_readers += 1
                leased_ver = stored

            if leased_ver.chunks is not None or leased_ver.total_bytes == 0:
                _send_json_line(
                    conn,
                    {
                        "status": "ok",
                        "format": "checkpoint",
                        "transfer_mode": "prepacked_chunks",
                        "session_id": self.session_id,
                        "weight_version": leased_ver.version,
                        "total_bytes": leased_ver.total_bytes,
                        "bucket_size": leased_ver.bucket_size,
                        "chunk_addrs": [b.addr for b in (leased_ver.chunks or [])],
                        "tensors": leased_ver.tensors,
                    },
                )
                while True:
                    msg = _recv_json_line(rfile)
                    if msg is None or msg.get("op") == "release":
                        break
            else:
                assert leased_ver.entries is not None
                self._stream_sem.acquire()
                with self._cv:
                    leased_bucket = self._free_stream_buckets.pop()
                bsize = leased_bucket.nbytes
                _send_json_line(
                    conn,
                    {
                        "status": "ok",
                        "format": "checkpoint",
                        "transfer_mode": "bucket_stream",
                        "session_id": self.session_id,
                        "weight_version": leased_ver.version,
                        "total_bytes": leased_ver.total_bytes,
                        "bucket_size": bsize,
                        "bucket_addr": leased_bucket.addr,
                        "tensors": leased_ver.tensors,
                    },
                )
                while True:
                    msg = _recv_json_line(rfile)
                    if msg is None or msg.get("op") == "release":
                        break
                    if msg.get("op") == "fill":
                        chunk_idx = int(msg["chunk_idx"])
                        w_s = chunk_idx * bsize
                        w_e = min(leased_ver.total_bytes, w_s + bsize)
                        copied = _copy_stream_window_into_bucket(
                            leased_ver.entries,
                            w_s,
                            w_e,
                            leased_bucket.tensor,
                        )
                        _send_json_line(conn, {"status": "ok", "nbytes": copied})
        except Exception:
            logger.debug("Store client closed with error", exc_info=True)
        finally:
            if leased_bucket is not None:
                with self._cv:
                    self._free_stream_buckets.append(leased_bucket)
                self._stream_sem.release()
            if leased_ver is not None:
                with self._cv:
                    leased_ver.active_readers -= 1
                    if leased_ver.active_readers == 0:
                        self._cv.notify_all()

    def shutdown(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)
        with self._cv:
            versions = list(self._versions.values())
            self._versions.clear()
        for v in versions:
            self._free_stored_version(v)
        if self._engine is not None:
            for b in self._stream_buckets:
                self._engine.unregister_memory(b.addr)
            self._stream_buckets.clear()
            self._free_stream_buckets.clear()
            self._engine = None
