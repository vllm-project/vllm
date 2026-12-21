# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-major CUDA tensors whose expert slabs live in GPU or CPU memory.

On coherent CPU-GPU systems whose driver exposes GPU memory as a NUMA node
(GH200 with `NVreg_CoherentGPUMemoryMode=numa`), one anonymous mapping can bind
some pages to the GPU's node and the rest to the nearest CPU node; the GPU reads
both in place through ATS. The mapping is handed to torch as a CUDA tensor via
DLPack, registered with CUDA (Triton validates pointers), and released by the
DLPack deleter only, after the device is idle.
"""

import ctypes
import errno
import mmap
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache, partial

import torch

from vllm.logger import init_logger
from vllm.model_executor.offloader.moe_placement import (
    PageRange,
    gpu_bytes,
    page_ranges,
)
from vllm.utils.extensible_tensor import uint8_tensor_from_ptr
from vllm.utils.host_memory import pin_tensor, unpin_tensor
from vllm.utils.numa_utils import get_libnuma

logger = init_logger(__name__)

PAGE_SIZE = mmap.PAGESIZE
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MPOL_BIND, _MPOL_MF_STRICT = 2, 1
_MAX_NODES = 1024


@dataclass(frozen=True)
class NumaNodes:
    """A GPU and the NUMA nodes of its own memory and of its nearest CPU memory."""

    device: int
    gpu: int
    cpu: int


def _libnuma() -> ctypes.CDLL:
    if (libnuma := get_libnuma()) is None:
        raise RuntimeError("MoE expert placement needs libnuma (libnuma.so.1)")
    return libnuma


def _os_error(call: str) -> OSError:
    err = ctypes.get_errno()
    return OSError(
        err, f"{call} failed: {errno.errorcode.get(err, err)} ({os.strerror(err)})"
    )


def _mbind(addr: int, length: int, node: int, flags: int) -> None:
    assert addr % PAGE_SIZE == 0 and length % PAGE_SIZE == 0 and length > 0
    mask = (ctypes.c_ulong * (_MAX_NODES // 64))()
    mask[node // 64] |= 1 << (node % 64)
    if _libnuma().mbind(
        ctypes.c_void_p(addr),
        ctypes.c_ulong(length),
        ctypes.c_int(_MPOL_BIND),
        mask,
        ctypes.c_ulong(_MAX_NODES + 1),
        ctypes.c_uint(flags),
    ):
        raise _os_error(f"mbind(addr=0x{addr:x}, len={length}, MPOL_BIND, {node=})")


def _page_nodes(addr: int, length: int) -> list[int]:
    """Node of each page, or a negative errno (-ENOENT: not present)."""
    nodes: list[int] = []
    chunk = 1 << 16
    for first in range(0, length // PAGE_SIZE, chunk):
        n = min(chunk, length // PAGE_SIZE - first)
        base = addr + first * PAGE_SIZE
        pages = (ctypes.c_void_p * n)(*range(base, base + n * PAGE_SIZE, PAGE_SIZE))
        status = (ctypes.c_int * n)()
        if _libnuma().move_pages(
            ctypes.c_int(0), ctypes.c_ulong(n), pages, None, status, ctypes.c_int(0)
        ):
            raise _os_error(f"move_pages(addr=0x{base:x}, pages={n})")
        nodes.extend(status)
    return nodes


@cache
def device_numa_nodes(device: int) -> NumaNodes:
    """NUMA nodes for `device`, failing with what to change if the system
    cannot place GPU-read memory per page."""
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import import_pynvml

    pynvml = import_pynvml()
    pynvml.nvmlInit()
    try:
        physical = current_platform.device_id_to_physical_device_id(device)
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical)
        gpu = pynvml.nvmlDeviceGetNumaNodeId(handle)
    finally:
        pynvml.nvmlShutdown()
    cpu = current_platform.get_device_numa_node(device)
    meminfo = f"/sys/devices/system/node/node{gpu}/meminfo"
    has_memory = gpu >= 0 and gpu != cpu and os.path.exists(meminfo)
    if has_memory:
        with open(meminfo) as f:
            has_memory = int(f.read().split("MemTotal:")[1].split()[0]) > 0
    if not has_memory or cpu is None:
        raise RuntimeError(
            f"--cpu-offload-moe-counts needs the GPU memory onlined as a NUMA node "
            f"(GPU node {gpu}, CPU node {cpu}): load the NVIDIA driver with "
            "NVreg_CoherentGPUMemoryMode=numa (the CDMM default does not expose it)."
        )
    return NumaNodes(device=device, gpu=gpu, cpu=cpu)


@dataclass(eq=False)
class _Mapping:
    """One anonymous mapping; released only when torch frees its tensor."""

    buf: mmap.mmap
    nodes: NumaNodes
    on_gpu: tuple[bool, ...]
    slab: int
    ranges: list[PageRange]
    size: int = 0  # page-rounded mapped bytes
    addr: int = 0
    registered: bool = False

    def __post_init__(self) -> None:
        self.size = len(self.buf)
        self.addr = self.host_view().data_ptr()

    def host_view(self) -> torch.Tensor:
        return torch.frombuffer(self.buf, dtype=torch.uint8)

    def bind(self) -> None:
        for r in self.ranges:
            node = self.nodes.gpu if r.on_gpu else self.nodes.cpu
            _mbind(self.addr + r.begin, r.end - r.begin, node, _MPOL_MF_STRICT)

    def madvise(self, option: int, name: str) -> None:
        try:
            self.buf.madvise(option)
        except OSError as e:
            e.add_note(f"madvise(0x{self.addr:x}, {self.size}, {name}) {self.nodes}")
            raise

    def register(self) -> None:
        # Triton validates pointers; ATS reads do not need the registration.
        with torch.accelerator.device_index(self.nodes.device):
            pin_tensor(self.host_view())
        self.registered = True


@dataclass
class ResidencyReport:
    """Pages of all live mappings by where they are versus where bound, and
    their VMAs whose policy no longer binds them (the driver may move those)."""

    pages: int = 0
    misplaced: int = 0
    not_present: int = 0
    unbound_vmas: int = 0
    gpu_bytes: int = 0
    samples: list[tuple[int, int, int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.misplaced == self.not_present == self.unbound_vmas == 0


_live: dict[int, _Mapping] = {}
_deferred: list[_Mapping] = []
COUNTERS = {"mapped": 0, "released": 0}


def live_bytes() -> int:
    return COUNTERS["mapped"] - COUNTERS["released"]


def _unmap(m: _Mapping) -> None:
    torch.accelerator.synchronize(m.nodes.device)  # queued kernels may read it
    if m.registered:
        unpin_tensor(m.host_view())
    m.buf.close()
    COUNTERS["released"] += m.size


def _release(addr: int) -> None:
    m = _live.pop(addr)
    if torch.cuda.is_current_stream_capturing():
        _deferred.append(m)  # synchronizing would invalidate the capture
    else:
        _unmap(m)


def flush_deferred_releases() -> None:
    while _deferred:
        _unmap(_deferred.pop())


def expert_slab(t: torch.Tensor) -> int | None:
    """Bytes of one expert if `t` stores its experts as consecutive dense slabs
    along dim 0, else None."""
    if t.dim() < 2 or not t.shape[0]:
        return None
    per_expert = t[0]
    extent = 1 + sum(
        (s - 1) * st for s, st in zip(per_expert.shape, per_expert.stride())
    )
    slab = t.stride(0) * t.element_size()
    dense = extent == per_expert.numel() and slab == per_expert.nbytes
    return slab if dense else None


def place_experts(
    src: torch.Tensor, on_gpu: Sequence[bool], nodes: NumaNodes
) -> torch.Tensor:
    """A copy of expert-major `src` whose expert `i` lives in GPU memory iff
    `on_gpu[i]`, with the same shape and strides; `src` if already so. A CPU
    `src` is copied by the CPU, so placing it needs no other GPU memory."""
    if is_placed(src, on_gpu, nodes):
        return src
    flush_deferred_releases()
    if (slab := expert_slab(src)) is None or src.shape[0] != len(on_gpu):
        raise ValueError(
            f"tensor of shape {tuple(src.shape)} and strides {src.stride()} does "
            f"not hold {len(on_gpu)} experts as dense slabs along dim 0"
        )
    ranges = page_ranges(slab, on_gpu, PAGE_SIZE)
    buf = mmap.mmap(-1, ranges[-1].end, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    m = _Mapping(buf, nodes, tuple(on_gpu), slab, ranges)
    COUNTERS["mapped"] += m.size
    try:
        # Huge pages would be faulted whole onto one node before binding.
        m.madvise(mmap.MADV_NOHUGEPAGE, "MADV_NOHUGEPAGE")
        m.bind()
        m.madvise(_MADV_POPULATE_WRITE, "MADV_POPULATE_WRITE")
        m.register()
        m.bind()  # cudaHostRegister replaced the policy with one preferring the CPU
        _live[m.addr] = m
        flat = uint8_tensor_from_ptr(
            m.addr, slab * len(on_gpu), nodes.device, partial(_release, m.addr)
        )
    except BaseException:
        _live.pop(m.addr, None)
        _unmap(m)
        raise
    dst = flat.view(src.dtype).as_strided(src.shape, src.stride())
    if src.is_cuda:
        return dst.copy_(src)
    m.host_view().view(src.dtype).as_strided(src.shape, src.stride()).copy_(src)
    return dst


def _mapping_of(t: torch.Tensor) -> _Mapping | None:
    ptr = t.untyped_storage().data_ptr()
    return next((m for m in _live.values() if m.addr <= ptr < m.addr + m.size), None)


def _placement(t: torch.Tensor) -> _Mapping | None:
    """The mapping `t` spans with the expert slabs it was placed for."""
    m = _mapping_of(t)
    if m is None or t.data_ptr() != m.addr or expert_slab(t) != m.slab:
        return None
    return m if t.shape[0] == len(m.on_gpu) else None


def is_mapped(t: torch.Tensor) -> bool:
    """Whether `t` is in placed memory (of any expert mask)."""
    return _mapping_of(t) is not None


def is_placed(t: torch.Tensor, on_gpu: Sequence[bool], nodes: NumaNodes) -> bool:
    """Whether expert `i` of `t` lives in GPU memory iff `on_gpu[i]`."""
    m = _placement(t)
    return m is not None and m.on_gpu == tuple(on_gpu) and m.nodes == nodes


def effective_gpu_bytes(t: torch.Tensor) -> int:
    """Bytes of placed `t` bound to GPU memory, after page rounding."""
    m = _mapping_of(t)
    assert m is not None
    return gpu_bytes(m.ranges, m.slab * len(m.on_gpu))


def residency() -> ResidencyReport:
    """Check every page of every live mapping against its binding."""
    report = ResidencyReport()
    for m in _live.values():
        for r in m.ranges:
            want = m.nodes.gpu if r.on_gpu else m.nodes.cpu
            for i, node in enumerate(_page_nodes(m.addr + r.begin, r.end - r.begin)):
                report.pages += 1
                report.gpu_bytes += PAGE_SIZE if node == m.nodes.gpu else 0
                if node == want:
                    continue
                if node == -errno.ENOENT:
                    report.not_present += 1
                else:
                    report.misplaced += 1
                if len(report.samples) < 8:
                    report.samples.append(
                        (m.addr + r.begin + i * PAGE_SIZE, want, node)
                    )
    spans = [(m.addr, m.addr + m.size) for m in _live.values()]
    with open("/proc/self/numa_maps") as f:
        for line in f:
            start, policy = line.split(maxsplit=2)[:2]
            if not policy.startswith("bind:") and any(
                lo <= int(start, 16) < hi for lo, hi in spans
            ):
                report.unbound_vmas += 1
    return report
