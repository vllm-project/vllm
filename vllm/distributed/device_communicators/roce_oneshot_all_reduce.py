# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot RoCE collective backend for cross-node DGX Spark (GB10) TP.

Routes small cross-node tensor-parallel collectives on integrated SM12x (GB10)
nodes over RoCEv2 using pinned host memory that both the ConnectX-7 NIC and the
integrated GPU can access directly.

Design properties:
- Opt-in via `VLLM_ALLREDUCE_USE_ROCE_ONESHOT=1` (off by default).
- Lazy optional dependency on `flashinfer.experimental.b12x.comm.roce`;
  vLLM has no build-time dependency on `libibverbs-dev` headers and probes
  `libibverbs.so.1` at runtime via `ctypes.CDLL`.
- World-size-aware byte cutoffs (1 MiB at TP=2, 512 KiB at TP=3/TP=4,
  384 KiB at TP=8), overridable via `VLLM_ROCE_ALLREDUCE_MAX_BYTES`.
- Fixed rank-order FP32 accumulation is 0-ULP bit-identical across ranks, so
  this backend remains compatible with `VLLM_BATCH_INVARIANT=1`.
- Clean fallback to NCCL whenever any hardware, RDMA, runtime, dtype, or shape
  precondition is not met.
"""

from __future__ import annotations

import ctypes
import inspect
import os
import socket
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.device_communicators.all_reduce_utils import (
    default_roce_oneshot_max_bytes,
)
from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_EXPECTED_FLASHINFER_ROCE_API_VERSION = 1
_PACK_BYTES = 16
_SUPPORTED_WORLD_SIZES = tuple(range(2, 17))
_SUPPORTED_AR_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DEFAULT_GID_INDEX = 3
_MAX_HCAS = 4


def resolve_roce_max_bytes(
    world_size: int,
    override: int | None = None,
) -> int:
    """Return the 16-byte-aligned inclusive byte cutoff for a world size.

    When `override` is `None`, uses the empirically tuned world-size table
    in `all_reduce_utils.default_roce_oneshot_max_bytes`. Passing `0`
    disables the cutoff (returns `0`). Negative values raise `ValueError`.
    """
    if override is None:
        return default_roce_oneshot_max_bytes(world_size)
    val = int(override)
    if val < 0:
        raise ValueError(f"RoCE max_bytes must be non-negative, got {val}")
    if val < _PACK_BYTES:
        return 0
    return (val // _PACK_BYTES) * _PACK_BYTES


def probe_libibverbs(lib_name: str = "libibverbs.so.1") -> bool:
    """Probe `libibverbs.so.1` via `dlopen` without header dependencies.

    Verifies that the shared library loads and exposes the LP64 rdma-core
    device-enumeration symbols (`ibv_get_device_list` and
    `ibv_free_device_list`).
    """
    try:
        lib = ctypes.CDLL(lib_name)
    except OSError:
        return False
    return hasattr(lib, "ibv_get_device_list") and hasattr(lib, "ibv_free_device_list")


def _env_hca_list() -> tuple[str, ...]:
    for name in ("B12X_ROCE_HCA", "NCCL_IB_HCA"):
        raw = os.getenv(name)
        if raw:
            items: list[str] = []
            for item in raw.split(","):
                cleaned = item.strip().lstrip("=^")
                if cleaned:
                    items.append(cleaned.split(":")[0])
            if items:
                return tuple(items[:_MAX_HCAS])
    return ()


def _default_gid_index() -> int:
    for name in ("B12X_ROCE_GID_INDEX", "NCCL_IB_GID_INDEX"):
        raw = os.getenv(name)
        if raw:
            try:
                return int(raw)
            except ValueError:
                logger.warning_once("Ignoring invalid %s=%r.", name, raw)
    return _DEFAULT_GID_INDEX


def discover_active_hcas(
    gid_index: int | None = None,
    sysfs_root: Path | None = None,
) -> tuple[str, ...]:
    """Return active RDMA HCA names with a populated GID at `gid_index`."""
    explicit = _env_hca_list()
    if explicit:
        return explicit

    gid_idx = _default_gid_index() if gid_index is None else int(gid_index)
    root = Path("/sys/class/infiniband") if sysfs_root is None else sysfs_root
    if not root.is_dir():
        return ()

    found: list[str] = []
    for dev in sorted(root.iterdir()):
        state_path = dev / "ports" / "1" / "state"
        gid_path = dev / "ports" / "1" / "gids" / str(gid_idx)
        try:
            if "ACTIVE" not in state_path.read_text():
                continue
            gid_text = gid_path.read_text().strip().replace(":", "").strip("0")
            if not gid_text:
                continue
        except OSError:
            continue
        found.append(dev.name)
    return tuple(found[:_MAX_HCAS])


def _is_sm12x_integrated_gpu(device_index: int) -> bool:
    """Return True only on integrated SM12x GPUs (e.g., DGX Spark GB10)."""
    capability = current_platform.get_device_capability(device_index)
    if capability is None:
        return False
    cap_int = capability.to_int()
    if not (120 <= cap_int < 130):
        return False
    try:
        props = torch.cuda.get_device_properties(device_index)
    except Exception:
        return False
    return bool(getattr(props, "is_integrated", False))


def _import_flashinfer_roce() -> Any | None:
    """Lazily import FlashInfer optional b12x RoCE runtime."""
    try:
        import flashinfer.experimental.b12x.comm.roce as roce_mod
    except ImportError:
        return None
    api_version = getattr(roce_mod, "API_VERSION", None)
    if api_version != _EXPECTED_FLASHINFER_ROCE_API_VERSION:
        logger.debug_once(
            "RoCE one-shot disabled: unsupported FlashInfer b12x.comm.roce "
            "API_VERSION=%r (expected %d).",
            api_version,
            _EXPECTED_FLASHINFER_ROCE_API_VERSION,
        )
        return None
    return roce_mod


def _runtime_requires_plan(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("plan")
    return param is not None and param.default is inspect.Parameter.empty


class RoceOneshotCommunicator:
    """Opt-in one-shot RoCE collective backend for cross-node GB10 TP."""

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        *,
        max_bytes: int | None = None,
        max_gather_bytes: int | None = None,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.runtime: Any | None = None
        self._roce_mod: Any | None = None
        self._peer_hosts: tuple[str, ...] = ()
        self._plans: dict[str, Any] = {}
        self._ar_requires_plan = False
        self._ag_requires_plan = False

        ar_override = (
            max_bytes if max_bytes is not None else envs.VLLM_ROCE_ALLREDUCE_MAX_BYTES
        )
        ag_override = (
            max_gather_bytes
            if max_gather_bytes is not None
            else envs.VLLM_ROCE_ALLGATHER_MAX_BYTES
        )
        self.max_bytes = resolve_roce_max_bytes(self.world_size, ar_override)
        self.max_gather_bytes = (
            resolve_roce_max_bytes(self.world_size, ag_override)
            if ag_override is not None
            else self.max_bytes
        )

        if self.max_bytes <= 0:
            logger.debug_once("RoCE one-shot disabled: max_bytes=%d.", self.max_bytes)
            return

        if not current_platform.is_cuda():
            logger.debug_once("RoCE one-shot requires the CUDA platform.")
            return

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.parallel_config.enable_elastic_ep:
            logger.debug_once("RoCE one-shot is disabled with elastic EP.")
            return

        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            logger.debug_once(
                "RoCE one-shot does not support world_size=%d; supported=%s.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return

        device_index = 0 if self.device.index is None else self.device.index
        local_hw_ok = _is_sm12x_integrated_gpu(device_index)
        if not _all_ranks_true(group, local_hw_ok):
            logger.debug_once(
                "RoCE one-shot disabled: requires integrated SM12x (GB10) GPUs "
                "on all ranks."
            )
            return

        gathered_hosts: list[str] = [""] * self.world_size
        dist.all_gather_object(gathered_hosts, socket.gethostname(), group=group)
        if len(set(gathered_hosts)) < self.world_size:
            logger.debug_once(
                "RoCE one-shot disabled: requires cross-node placement "
                "(unique_hosts=%d < world_size=%d).",
                len(set(gathered_hosts)),
                self.world_size,
            )
            return
        self._peer_hosts = tuple(gathered_hosts)

        local_rdma_ok = probe_libibverbs() and len(discover_active_hcas()) > 0
        if not _all_ranks_true(group, local_rdma_ok):
            logger.debug_once(
                "RoCE one-shot disabled: libibverbs.so.1 or active RDMA HCAs "
                "unavailable on at least one rank."
            )
            return

        roce_mod = _import_flashinfer_roce()
        local_runtime_ok = roce_mod is not None and bool(
            roce_mod.is_supported(self.device)
        )
        if not _all_ranks_true(group, local_runtime_ok):
            logger.debug_once(
                "RoCE one-shot disabled: optional FlashInfer b12x.comm.roce "
                "runtime unavailable or unsupported on at least one rank."
            )
            return

        assert roce_mod is not None
        self._roce_mod = roce_mod
        try:
            runtime = roce_mod.AllReduce.from_exchange_group(
                exchange_group=group,
                device=self.device,
                max_size=self.max_bytes,
                max_gather_bytes=max(self.max_bytes, self.max_gather_bytes),
            )
        except Exception:
            logger.warning(
                "RoCE one-shot runtime initialization failed; falling back to NCCL.",
                exc_info=True,
            )
            return

        self.runtime = runtime
        self._ar_requires_plan = _runtime_requires_plan(
            getattr(runtime, "all_reduce", None)
        )
        self._ag_requires_plan = _runtime_requires_plan(
            getattr(runtime, "all_gather", None)
        )
        self.disabled = False
        logger.info_once(
            "RoCE one-shot communicator enabled (world_size=%d, max_bytes=%d, "
            "max_gather_bytes=%d).",
            self.world_size,
            self.max_bytes,
            self.max_gather_bytes,
        )

    def _is_poisoned(self) -> bool:
        if self.runtime is None:
            return True
        poisoned_fn = getattr(self.runtime, "poisoned", None)
        if callable(poisoned_fn):
            return bool(poisoned_fn())
        return False

    def _ensure_plan(self, surface: str = "AllReduce.all_reduce") -> Any | None:
        if surface in self._plans:
            return self._plans[surface]
        if self.runtime is None or self._roce_mod is None:
            return None
        from flashinfer.experimental.b12x.preparation import (
            PreparedCall,
            prepare_default,
        )

        query = self._roce_mod.query_from_runtime(
            self.runtime,
            surface=surface,
            call={"dtypes": ("bfloat16", "float16", "float32")},
            topology="roce_rdma",
            peer_hosts=self._peer_hosts,
        )
        plan = self._roce_mod.plan(query, runtime=self.runtime)
        request = (
            plan.request(
                name="vllm:roce_oneshot",
                prepare_call=lambda _state: PreparedCall(run=lambda: None),
            )
            if hasattr(plan, "request")
            else plan
        )
        prepare_default(request)
        self._plans[surface] = plan
        return plan

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        if self.disabled or self.runtime is None or self._is_poisoned():
            return False
        if not inp.is_cuda or inp.numel() == 0 or not inp.is_contiguous():
            return False
        if inp.dtype not in _SUPPORTED_AR_DTYPES:
            return False
        nbytes = inp.numel() * inp.element_size()
        return nbytes <= self.max_bytes and nbytes % _PACK_BYTES == 0

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.runtime is not None
        if self._ar_requires_plan:
            return self.runtime.all_reduce(inp, plan=self._ensure_plan())
        return self.runtime.all_reduce(inp)

    def should_all_gather(self, inp: torch.Tensor, dim: int = -1) -> bool:
        if self.disabled or self.runtime is None or self._is_poisoned():
            return False
        if self.max_gather_bytes <= 0:
            return False
        if not inp.is_cuda or inp.numel() == 0 or not inp.is_contiguous():
            return False
        ndim = inp.dim()
        if ndim <= 0:
            return False
        norm_dim = dim if dim >= 0 else dim + ndim
        if norm_dim not in (0, ndim - 1):
            return False
        nbytes = inp.numel() * inp.element_size()
        return nbytes <= self.max_gather_bytes and nbytes % _PACK_BYTES == 0

    def all_gather(self, inp: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert self.runtime is not None
        if self._ag_requires_plan:
            return self.runtime.all_gather(
                inp, dim=dim, plan=self._ensure_plan("AllReduce.all_gather")
            )
        return self.runtime.all_gather(inp, dim=dim)

    def should_reduce_scatter(
        self,
        inp: torch.Tensor,
        dim: int = -1,
        sizes: Sequence[int] | None = None,
    ) -> bool:
        """Return True only when the active runtime provides shard-only RS."""
        if self.disabled or self.runtime is None or self._is_poisoned():
            return False
        if not callable(getattr(self.runtime, "reduce_scatter", None)):
            return False
        if not inp.is_cuda or inp.numel() == 0:
            return False
        if inp.dtype not in _SUPPORTED_AR_DTYPES:
            return False
        if sizes is not None and (
            len(sizes) != self.world_size or not all(s == sizes[0] for s in sizes)
        ):
            return False
        ndim = inp.dim()
        if ndim <= 0:
            return False
        norm_dim = dim if dim >= 0 else dim + ndim
        if norm_dim < 0 or norm_dim >= ndim:
            return False
        if inp.size(norm_dim) % self.world_size != 0:
            return False
        shard_bytes = (inp.numel() * inp.element_size()) // self.world_size
        if shard_bytes <= 0 or shard_bytes > self.max_bytes:
            return False
        return shard_bytes % _PACK_BYTES == 0

    def reduce_scatter(self, inp: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert self.runtime is not None
        norm_dim = dim if dim >= 0 else dim + inp.dim()
        moved = (
            inp.movedim(norm_dim, 0).contiguous() if norm_dim != 0 else inp.contiguous()
        )
        out = self.runtime.reduce_scatter(moved)
        return out.movedim(0, norm_dim).contiguous() if norm_dim != 0 else out

    def capture(self) -> AbstractContextManager[Any]:
        if self.disabled or self.runtime is None:
            return nullcontext()
        capture_fn = getattr(self.runtime, "capture", None)
        if callable(capture_fn):
            return capture_fn()
        return nullcontext()

    def destroy(self) -> None:
        runtime = self.runtime
        self.runtime = None
        if hasattr(self, "_plans"):
            self._plans.clear()
        self.disabled = True
        if runtime is None:
            return
        close_fn = getattr(runtime, "close", None) or getattr(runtime, "destroy", None)
        if callable(close_fn):
            close_fn()
