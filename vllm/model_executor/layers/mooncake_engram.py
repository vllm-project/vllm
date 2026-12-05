# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake-backed immutable row storage shared by Engram model families."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import socket
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_REMOTE_FIELDS = {
    "backend",
    "assignment",
    "group_size",
    "group_id",
    "shard_id",
    "timeout",
}
_REMOVED_FIELDS = {
    "local_dir": "remote Engram does not use local_dir",
    "num_shards": "use group_size",
    "master_addr": "set MOONCAKE_MASTER or MOONCAKE_CONFIG_PATH",
    "session_id": "Mooncake assigns the session",
    "caller_id": "caller_id is the local worker rank",
    "num_callers": "num_callers is the local worker count",
    "max_lookup_rows": "lookup capacity is derived from the vLLM runtime",
    "rdma_device": "select NICs with NCCL_IB_HCA",
}


def _load_mooncake_config(path: str) -> dict[str, Any]:
    """Load the user options accepted by remote EngramStoreConfig."""
    try:
        options = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Mooncake Engram config {path!r}") from exc
    if not isinstance(options, dict):
        raise ValueError("Mooncake Engram config must be a JSON object")
    if removed := options.keys() & _REMOVED_FIELDS.keys():
        details = ", ".join(
            f"{name} ({_REMOVED_FIELDS[name]})" for name in sorted(removed)
        )
        raise ValueError(f"Removed Mooncake Engram options: {details}")
    if unknown := options.keys() - _REMOTE_FIELDS:
        raise ValueError(f"Unknown Mooncake Engram options: {sorted(unknown)}")
    if options.get("backend") != "deepep_rdma":
        raise ValueError("Mooncake Engram config requires backend='deepep_rdma'")
    if options.get("assignment") not in ("auto", "manual"):
        raise ValueError("Mooncake Engram assignment must be 'auto' or 'manual'")
    group_size = options.get("group_size")
    if type(group_size) is not int or not 1 <= group_size <= 64:
        raise ValueError("Mooncake Engram group_size must be an integer in [1,64]")
    if options["assignment"] == "auto":
        if "group_id" in options or "shard_id" in options:
            raise ValueError("Auto assignment does not accept group_id or shard_id")
    elif (
        not isinstance(options.get("group_id"), str)
        or not options["group_id"]
        or type(options.get("shard_id")) is not int
        or not 0 <= options["shard_id"] < group_size
    ):
        raise ValueError(
            "Manual assignment requires group_id and shard_id in [0,group_size)"
        )
    if "timeout" in options and (
        isinstance(options["timeout"], bool)
        or not isinstance(options["timeout"], (int, float))
        or not math.isfinite(options["timeout"])
        or options["timeout"] <= 0
    ):
        raise ValueError("Mooncake Engram timeout must be finite and positive")
    return options


def _head_shard(
    head_sizes: tuple[int, ...], num_shards: int, shard_id: int
) -> tuple[int, int, int, int]:
    """Return owned head and concatenated-row bounds for one storage node."""
    if not head_sizes or any(size <= 0 for size in head_sizes):
        raise ValueError("Mooncake Engram requires positive head sizes")
    if num_shards > len(head_sizes):
        raise ValueError("More Mooncake node shards than Engram hash heads")
    head_begin = len(head_sizes) * shard_id // num_shards
    head_end = len(head_sizes) * (shard_id + 1) // num_shards
    row_begin = sum(head_sizes[:head_begin])
    row_end = sum(head_sizes[:head_end])
    return head_begin, head_end, row_begin, row_end


def _gather_factor(parallel: Any) -> int:
    """Return the largest attention-DP gather this caller can submit."""
    factor = max(int(getattr(parallel, "data_parallel_size_local", 1) or 1), 1)
    try:
        from vllm.distributed import get_etp_group, get_tp_group

        etp = get_etp_group().world_size
        tp = get_tp_group().world_size
    except AssertionError:
        return factor
    if tp < 1 or etp % tp:
        return factor
    return max(factor, etp // tp)


def _lookup_capacity(config: Any, num_heads: int) -> int:
    """Bound caller-local row IDs from scheduler, graph, and gather width."""
    scheduler = config.scheduler_config
    tokens = max(
        int(scheduler.max_num_batched_tokens),
        int(scheduler.max_num_seqs),
    )
    compilation = config.compilation_config
    for name in (
        "max_cudagraph_capture_size",
        "max_decode_cudagraph_capture_tokens",
        "max_prefill_cudagraph_capture_tokens",
    ):
        tokens = max(tokens, int(getattr(compilation, name, 0) or 0))
    speculative = config.speculative_config
    draft = 1
    if speculative is not None and speculative.num_speculative_tokens:
        draft = int(speculative.num_speculative_tokens)
    tokens = max(tokens, int(scheduler.max_num_seqs) * (draft + 1))
    if tokens < 1 or num_heads < 1:
        raise ValueError("Mooncake Engram lookup capacity must be positive")
    return tokens * _gather_factor(config.parallel_config) * num_heads


def _node_identity(parallel: Any) -> str:
    """Identify one engine on one host without using a per-worker CUDA view."""
    host = os.environ.get("MOONCAKE_HOST_ID", "").strip() or socket.gethostname()
    assigned = getattr(parallel, "assigned_physical_gpu_ids", None)
    if assigned is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        visible_count = len([part for part in visible.split(",") if part.strip()])
        placement: Any = (
            "" if visible_count == 1 and parallel.local_world_size > 1 else visible
        )
    else:
        placement = list(assigned)
    payload = json.dumps(
        [
            host,
            placement,
            int(parallel.node_rank),
            int(parallel.data_parallel_rank),
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _remote_runtime(num_heads: int) -> dict[str, Any]:
    """Build the Engram fields supplied by vLLM rather than user JSON."""
    if os.environ.get("NCCL_CUMEM_ENABLE") != "1":
        raise ValueError("deepep_rdma requires NCCL_CUMEM_ENABLE=1 before vLLM launch")
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_world_group

    config = get_current_vllm_config()
    parallel = config.parallel_config
    if parallel.pipeline_parallel_size > 1:
        raise ValueError("Mooncake Engram does not yet support pipeline parallelism")
    if parallel.world_size % parallel.nnodes_within_dp:
        raise ValueError("Mooncake Engram requires uniform local worker placement")
    local_rank = get_world_group().local_rank
    num_callers = parallel.local_world_size
    if type(local_rank) is not int or not 0 <= local_rank < num_callers:
        raise ValueError(
            "Mooncake Engram caller_id must identify a local worker in "
            f"[0,{num_callers}), got {local_rank}"
        )
    model = config.model_config
    model_path = getattr(model, "model", None)
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("Mooncake Engram requires a model path")
    revision = getattr(model, "revision", None) or ""
    return {
        "node_id": _node_identity(parallel),
        "model_key": json.dumps([model_path, revision], separators=(",", ":")),
        "caller_id": local_rank,
        "num_callers": num_callers,
        "max_lookup_rows": _lookup_capacity(config, num_heads),
    }


def pack_mooncake_rows(*planes: torch.Tensor) -> torch.Tensor:
    """Pack same-row CPU tensors into EngramStore's byte-row representation."""
    if not planes:
        raise ValueError("At least one Engram row plane is required")
    rows = planes[0].shape[0]
    if any(plane.device.type != "cpu" or plane.shape[0] != rows for plane in planes):
        raise ValueError("Engram row planes must be same-length CPU tensors")
    byte_planes = [
        plane.detach().contiguous().view(torch.uint8).reshape(rows, -1)
        for plane in planes
    ]
    return byte_planes[0] if len(byte_planes) == 1 else torch.cat(byte_planes, dim=1)


class MooncakeEngramStorage:
    """One model layer's node-sharded EngramStore deployment."""

    def __init__(
        self,
        config_path: str,
        *,
        namespace: str,
        head_sizes: tuple[int, ...],
        row_bytes: int,
    ) -> None:
        if not namespace:
            raise ValueError("Mooncake Engram namespace must be nonempty")
        if row_bytes <= 0:
            raise ValueError("Mooncake Engram row_bytes must be positive")
        self.options = _load_mooncake_config(config_path)
        if self.options["group_size"] > len(head_sizes):
            raise ValueError("More Mooncake node shards than Engram hash heads")
        self.head_sizes = head_sizes
        self.row_bytes = row_bytes
        self.names = tuple(f"head{index}" for index in range(len(head_sizes)))
        self.namespace = namespace
        self._published = False
        runtime = _remote_runtime(len(head_sizes))
        try:
            from mooncake.engram import EngramStore, EngramStoreConfig
        except ImportError as exc:
            raise RuntimeError(
                "Mooncake Engram requires EngramStoreConfig from Mooncake main"
            ) from exc
        if not hasattr(EngramStore, "populate_and_sync"):
            raise RuntimeError(
                "Mooncake Engram requires populate_and_sync from Mooncake main"
            )
        config_kwargs = {
            "backend": "deepep_rdma",
            "assignment": self.options["assignment"],
            "group_size": self.options["group_size"],
            **runtime,
        }
        if "timeout" in self.options:
            config_kwargs["timeout"] = self.options["timeout"]
        if self.options["assignment"] == "manual":
            config_kwargs["group_id"] = self.options["group_id"]
            config_kwargs["shard_id"] = self.options["shard_id"]
        store = EngramStore(
            tables={
                name: {"num_rows": size, "row_bytes": row_bytes}
                for name, size in zip(self.names, head_sizes)
            },
            namespace=namespace,
            config=EngramStoreConfig(**config_kwargs),
        )
        try:
            shard, shards = store.shard_id, store.group_size
            if (
                type(shard) is not int
                or type(shards) is not int
                or shards != self.options["group_size"]
                or not 0 <= shard < shards
            ):
                raise RuntimeError(
                    "Mooncake Engram placement did not match group_size "
                    f"{self.options['group_size']}: shard={shard}, group={shards}"
                )
            if (
                self.options["assignment"] == "manual"
                and shard != self.options["shard_id"]
            ):
                raise RuntimeError(
                    f"Mooncake assigned shard {shard}, not requested "
                    f"{self.options['shard_id']}"
                )
            (
                self.head_begin,
                self.head_end,
                self.row_begin,
                self.row_end,
            ) = _head_shard(head_sizes, shards, shard)
        except BaseException:
            store.close()
            raise
        self.owners = {
            name: ((index + 1) * shards - 1) // len(head_sizes)
            for index, name in enumerate(self.names)
        }
        self.offsets = tuple(
            sum(head_sizes[:index]) for index in range(len(head_sizes))
        )
        self._store: Any | None = store

    @property
    def local_rows(self) -> int:
        return self.row_end - self.row_begin

    def initialize(self, rows: torch.Tensor) -> None:
        """Publish owned heads with populate_and_sync and wait for the group."""
        if self._published:
            raise RuntimeError("Mooncake Engram storage is already initialized")
        if self._store is None:
            raise RuntimeError("Mooncake Engram storage is closed")
        if (
            rows.device.type != "cpu"
            or rows.dtype != torch.uint8
            or rows.shape != (self.local_rows, self.row_bytes)
            or not rows.is_contiguous()
        ):
            raise ValueError(
                "Mooncake Engram initialization requires contiguous CPU uint8 "
                f"[{self.local_rows},{self.row_bytes}] rows"
            )
        local_tables = {}
        for index in range(self.head_begin, self.head_end):
            start = self.offsets[index] - self.row_begin
            end = start + self.head_sizes[index]
            local_tables[self.names[index]] = rows[start:end]
        try:
            self._store.populate_and_sync(
                local_tables,
                table_owners=self.owners,
            )
        except BaseException:
            self.close()
            raise
        self._published = True

    def lookup(
        self,
        ids: torch.Tensor,
        output: torch.Tensor,
        *,
        head_start: int = 0,
    ) -> None:
        """Enqueue a token-major lookup for a contiguous compute-head shard."""
        if self._store is None or not self._published:
            raise RuntimeError("Initialize Mooncake Engram storage before lookup")
        if (
            ids.ndim != 2
            or ids.shape[1] != len(self.names)
            or ids.dtype not in (torch.int32, torch.int64)
            or not ids.is_cuda
        ):
            raise ValueError(
                "Mooncake Engram IDs must be CUDA int32/int64 [tokens,heads]"
            )
        if not 0 <= head_start < len(self.names):
            raise ValueError("Mooncake Engram head_start is out of range")
        if output.ndim != 3:
            raise ValueError("Mooncake Engram output must be a 3D byte tensor")
        active_heads = min(output.shape[1], len(self.names) - head_start)
        expected = (ids.shape[0], output.shape[1], self.row_bytes)
        if (
            output.dtype != torch.uint8
            or output.shape != expected
            or not output.is_cuda
        ):
            raise ValueError(f"Mooncake Engram output must be CUDA uint8 {expected}")
        if ids.shape[0] and active_heads:
            head_end = head_start + active_heads
            self._store.lookup(
                self.names[head_start:head_end],
                ids[:, head_start:head_end],
                output[:, :active_heads],
                offsets=self.offsets[head_start:head_end],
                stream=torch.cuda.current_stream(ids.device).cuda_stream,
            )

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None
        self._published = False

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def collect_mooncake_engram_storages(
    model: torch.nn.Module,
) -> tuple[MooncakeEngramStorage, ...]:
    """Collect live stores in a deterministic cross-worker shutdown order."""
    storages: dict[int, MooncakeEngramStorage] = {}
    for module in model.modules():
        storage = getattr(module, "mooncake_storage", None)
        if isinstance(storage, MooncakeEngramStorage):
            storages[id(storage)] = storage
    return tuple(sorted(storages.values(), key=lambda storage: storage.namespace))


def close_mooncake_engram_storages(
    storages: tuple[MooncakeEngramStorage, ...],
) -> None:
    """Close every store after model CUDA graphs have been released."""
    for storage in storages:
        try:
            storage.close()
        except Exception:
            logger.exception(
                "Failed to close Mooncake Engram storage %s during shutdown",
                storage.namespace,
            )
