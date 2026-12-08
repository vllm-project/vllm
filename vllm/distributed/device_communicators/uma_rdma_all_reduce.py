# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-copy multi-rail RDMA communicator for 2-node integrated-GPU (UMA) setups."""

from __future__ import annotations

import atexit
import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DEFAULT_MAX_BYTES = 4 * 1024 * 1024  # 4 MiB per slot
_DEFAULT_MULTI_CHANNEL_THRESHOLD = 8192
_DEFAULT_QPS_PER_RAIL = 2
_MAX_CHANNELS = 8
_INSTANCE_COUNTER = 0


def _is_ops_available() -> bool:
    """Return True if the compiled UMA RDMA custom ops and libibverbs are ready."""
    try:
        return bool(ops.uma_rdma_ibverbs_available())
    except (AttributeError, RuntimeError):
        return False


def _is_integrated_gpu(device: torch.device) -> bool:
    """Return True if the target CUDA device is an integrated (UMA) GPU."""
    if not current_platform.is_cuda():
        return False
    idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    props = torch.cuda.get_device_properties(idx)
    return bool(getattr(props, "is_integrated", False)) and props.major >= 8


def _discover_hcas(ib_root: Path = Path("/sys/class/infiniband")) -> list[str]:
    """Discover up to 4 active RDMA HCA device names, honoring NCCL_IB_HCA."""
    env_hcas = os.environ.get("NCCL_IB_HCA", "").strip()
    if env_hcas and not env_hcas.startswith("^"):
        raw = env_hcas.lstrip("=")
        parsed: list[str] = []
        for item in raw.split(","):
            name = item.strip().split(":")[0]
            if name and (ib_root / name).is_dir():
                parsed.append(name)
        if parsed:
            return parsed[:4]

    if not ib_root.is_dir():
        return []

    active: list[str] = []
    for entry in sorted(ib_root.iterdir()):
        state_file = entry / "ports" / "1" / "state"
        try:
            if state_file.is_file() and "ACTIVE" in state_file.read_text():
                active.append(entry.name)
        except OSError:
            continue
    return active[:4]


def _discover_gid_index(
    hca: str,
    ib_root: Path = Path("/sys/class/infiniband"),
) -> int:
    """Discover the RoCEv2 IPv4-mapped GID index, honoring NCCL_IB_GID_INDEX."""
    env_gid = os.environ.get("NCCL_IB_GID_INDEX")
    if env_gid is not None and env_gid.strip() != "":
        return int(env_gid)

    gid_dir = ib_root / hca / "ports" / "1" / "gids"
    type_dir = ib_root / hca / "ports" / "1" / "gid_attrs" / "types"
    if gid_dir.is_dir() and type_dir.is_dir():
        gid_files = sorted(
            (p for p in gid_dir.iterdir() if p.name.isdigit()),
            key=lambda p: int(p.name),
        )
        for idx_file in gid_files:
            try:
                gid_str = idx_file.read_text().strip().lower()
                gtype = (type_dir / idx_file.name).read_text().strip().lower()
                if "roce v2" in gtype and gid_str.startswith(
                    "0000:0000:0000:0000:0000:ffff:"
                ):
                    return int(idx_file.name)
            except (OSError, ValueError):
                continue
    return 3


def _pick_high_freq_cpu(
    slot_index: int = 0,
    cpu_root: Path = Path("/sys/devices/system/cpu"),
) -> int:
    """Select a distinct highest-frequency CPU core for the RDMA proxy thread."""
    if not cpu_root.is_dir():
        return -1

    candidates: list[tuple[int, int]] = []
    for entry in cpu_root.iterdir():
        if not entry.name.startswith("cpu") or not entry.name[3:].isdigit():
            continue
        core = int(entry.name[3:])
        freq_file = entry / "cpufreq" / "cpuinfo_max_freq"
        try:
            freq = int(freq_file.read_text().strip())
            candidates.append((freq, core))
        except (OSError, ValueError):
            continue
    if not candidates:
        return -1
    candidates.sort(reverse=True)
    return candidates[slot_index % len(candidates)][1]


def _all_ranks_true(group: ProcessGroup, local_value: bool) -> bool:
    """Return True iff every rank in `group` passes `local_value=True`."""
    flag = torch.tensor(int(local_value), dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


class UmaRdmaCommunicator:
    """Zero-copy multi-rail RDMA collective backend for 2-node UMA GPUs.

    On integrated-GPU systems with unified CPU/GPU memory (e.g. GB10 / DGX
    Spark) that lack GPUDirect RDMA, NCCL falls back to host staging copies.
    This communicator maps pinned host-visible buffers directly into the GPU
    address space via `cudaHostAllocMapped` and registers them directly with
    `libibverbs` (loaded via `dlopen` at runtime) using relaxed ordering
    and multi-rail / multi-QP striping. It supports CUDA Graph capture and
    provides `all_reduce`, `all_gather` (dim 0), and `reduce_scatter`
    (dim 0) for `world_size == 2` cross-node groups.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size: int = _DEFAULT_MAX_BYTES,
    ) -> None:
        self.disabled = True
        self._handle: int = 0
        self.device = (
            torch.device(f"cuda:{device}")
            if isinstance(device, int)
            else torch.device(device)
        )
        self.max_size = max_size
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)

        if self.world_size != 2 or not envs.VLLM_ALLREDUCE_USE_UMA_RDMA:
            return

        hosts: list[str] = ["", ""]
        dist.all_gather_object(hosts, socket.gethostname(), group=group)
        if hosts[0] == hosts[1]:
            return

        local_ok = _is_integrated_gpu(self.device) and _is_ops_available()
        hcas = _discover_hcas() if local_ok else []
        local_ok = local_ok and bool(hcas)
        if not _all_ranks_true(group, local_ok):
            return

        peer_counts: list[int] = [0, 0]
        dist.all_gather_object(peer_counts, len(hcas), group=group)
        num_rails = min(peer_counts)
        if num_rails < 1:
            return
        hcas = hcas[:num_rails]
        gid_index = _discover_gid_index(hcas[0])
        qps_per_rail = min(_DEFAULT_QPS_PER_RAIL, max(1, _MAX_CHANNELS // num_rails))

        global _INSTANCE_COUNTER
        slot_index = _INSTANCE_COUNTER
        _INSTANCE_COUNTER += 1
        cpu_core = _pick_high_freq_cpu(slot_index)

        handle = 0
        handshake: bytes | None = None
        try:
            with torch.accelerator.device_index(self.device.index):
                handle = ops.init_uma_rdma(
                    self.rank,
                    ",".join(hcas),
                    gid_index,
                    max_size,
                    _DEFAULT_MULTI_CHANNEL_THRESHOLD,
                    cpu_core,
                    qps_per_rail,
                )
                if handle:
                    hs_tensor = ops.uma_rdma_local_handshake(handle)
                    handshake = bytes(hs_tensor.cpu().tolist())
        except Exception as err:
            logger.warning("UmaRdmaCommunicator init failed: %s", err)
            if handle:
                ops.uma_rdma_dispose(handle)
            handle = 0

        if not _all_ranks_true(group, handle != 0 and handshake is not None):
            if handle:
                ops.uma_rdma_dispose(handle)
            return

        gathered: list[bytes | None] = [None, None]
        dist.all_gather_object(gathered, handshake, group=group)
        peer_hs = gathered[1 - self.rank]
        connected = False
        try:
            assert peer_hs is not None
            peer_tensor = torch.tensor(list(peer_hs), dtype=torch.uint8)
            ops.uma_rdma_connect(handle, peer_tensor)
            connected = True
        except Exception as err:
            logger.warning("UmaRdmaCommunicator connect failed: %s", err)

        if not _all_ranks_true(group, connected):
            ops.uma_rdma_dispose(handle)
            return

        self._handle = handle
        self.disabled = False
        atexit.register(self.close)
        logger.info_once(
            "UmaRdmaCommunicator enabled: rank=%d hcas=%s gid=%d "
            "qps/rail=%d cpu_core=%d max_size=%d",
            self.rank,
            ",".join(hcas),
            gid_index,
            qps_per_rail,
            cpu_core,
            max_size,
        )

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        """Return True if `inp` can use the UMA RDMA all-reduce fast path."""
        if self.disabled or not inp.is_cuda or inp.numel() == 0:
            return False
        if inp.dtype not in _SUPPORTED_DTYPES:
            return False
        nbytes = inp.numel() * inp.element_size()
        return nbytes <= self.max_size and (nbytes % 16 == 0)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        """Perform out-of-place FP32-accumulated sum all-reduce over RDMA."""
        if not self.should_all_reduce(inp):
            return None
        inp_c = inp.contiguous()
        if inp_c.data_ptr() % 16 != 0:
            inp_c = inp_c.clone()
        out = torch.empty_like(inp_c)
        ops.uma_rdma_all_reduce(self._handle, inp_c, out)
        return out

    def should_all_gather(self, inp: torch.Tensor) -> bool:
        """Return True if `inp` can use the UMA RDMA dim-0 all-gather path."""
        if self.disabled or not inp.is_cuda or inp.dim() == 0 or inp.numel() == 0:
            return False
        nbytes = inp.numel() * inp.element_size()
        return nbytes <= self.max_size

    def all_gather_dim0(self, inp: torch.Tensor) -> torch.Tensor | None:
        """Perform dim-0 all-gather of `inp` across the 2 ranks."""
        if not self.should_all_gather(inp):
            return None
        inp_c = inp.contiguous()
        out_shape = (inp_c.shape[0] * 2,) + tuple(inp_c.shape[1:])
        out = torch.empty(out_shape, dtype=inp_c.dtype, device=inp_c.device)
        ops.uma_rdma_all_gather(self._handle, inp_c, out)
        return out

    def should_reduce_scatter(self, inp: torch.Tensor) -> bool:
        """Return True if `inp` can use the UMA RDMA dim-0 reduce-scatter."""
        if self.disabled or not inp.is_cuda or inp.dim() == 0 or inp.numel() == 0:
            return False
        if inp.dtype not in _SUPPORTED_DTYPES or inp.shape[0] % 2 != 0:
            return False
        half_bytes = (inp.numel() // 2) * inp.element_size()
        return half_bytes <= self.max_size and (half_bytes % 16 == 0)

    def reduce_scatter_dim0(
        self,
        inp: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Perform dim-0 FP32-accumulated reduce-scatter across the 2 ranks."""
        if not self.should_reduce_scatter(inp):
            return None
        inp_c = inp.contiguous()
        if inp_c.data_ptr() % 16 != 0:
            inp_c = inp_c.clone()
        out_shape = (inp_c.shape[0] // 2,) + tuple(inp_c.shape[1:])
        if out is None:
            out = torch.empty(out_shape, dtype=inp_c.dtype, device=inp_c.device)
            ops.uma_rdma_reduce_scatter(self._handle, inp_c, out)
            return out
        if not out.is_contiguous() or out.data_ptr() % 16 != 0:
            tmp = torch.empty(out_shape, dtype=inp_c.dtype, device=inp_c.device)
            ops.uma_rdma_reduce_scatter(self._handle, inp_c, tmp)
            return out.copy_(tmp)
        ops.uma_rdma_reduce_scatter(self._handle, inp_c, out)
        return out

    def close(self) -> None:
        """Stop the RDMA proxy thread and release verbs/pinned-memory state."""
        if self._handle:
            handle, self._handle = self._handle, 0
            self.disabled = True
            if atexit is not None:
                atexit.unregister(self.close)
            if ops is not None:
                ops.uma_rdma_dispose(handle)

    def __del__(self) -> None:
        self.close()
