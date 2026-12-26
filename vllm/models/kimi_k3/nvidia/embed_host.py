# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_EMBED_HOST (EMBED-GRACE, opt-in): the input-embedding table off HBM.

The BF16 [163840, 7168] table (2.1875 GiB per TP1 rank; the DSpark drafter aliases the same module) moves into
pinned Grace LPDDR on the GPU's own host NUMA node (anonymous mmap + mbind + cudaHostRegister). The GPU reads
it in place over NVLink-C2C through UVA: the parameter stays a CUDA tensor whose pointer is the registered host
address, so every consumer (stock F.embedding, the drafter's CuTe EmbeddingGather, CUDA graphs) runs unchanged.
Exactness Q1: the same bytes (full-table torch.equal + a gather check at install); a lookup is a copy.

The move runs inside the model runner's load_model DeviceMemoryProfiler window, so model_memory_usage, and hence
the KV budget at fixed --gpu-memory-utilization, sees the freed HBM.

  K31_EMBED_HOST=1           host table, stock lookup (F.embedding / the drafter's own path)
  K31_EMBED_HOST_GATHER=cute TP1 only: route the stock lookup through the CuTe EmbeddingGather (16 B vectors,
                             every row in flight in one wave; bitwise = stock for in-range ids)
Boot line (every rank): 'K31_EMBED_HOST: installed: ...' or 'K31_EMBED_HOST: NOT installed: <reason>'.
"""

import ctypes
import mmap
import os
import platform

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "K31_EMBED_HOST"
_MPOL_BIND = 2
_SYS_MBIND = {"aarch64": 235, "x86_64": 237}
_HOST_REGISTER_PORTABLE_MAPPED = 0x01 | 0x02
_GIB = float(1 << 30)


def enabled() -> bool:
    return os.environ.get(ENV, "0") not in ("", "0")


def _rt():
    try:
        from cuda.bindings import runtime as rt  # cuda-python (a CuTe DSL dependency)

        return rt
    except Exception:  # noqa: BLE001
        return None


def _dev_attr(rt, name, dev):
    try:
        err, val = rt.cudaDeviceGetAttribute(getattr(rt.cudaDeviceAttr, name), dev)
        return int(val) if int(err) == 0 else None
    except Exception:  # noqa: BLE001
        return None


def _host_numa(dev):
    """(node, source) of the host NUMA node closest to `dev`, or (-1, reason)."""
    rt = _rt()
    if rt is not None:
        node = _dev_attr(rt, "cudaDevAttrHostNumaId", dev)
        if node is not None and node >= 0:
            return node, "cudaDevAttrHostNumaId"
    try:
        p = torch.cuda.get_device_properties(dev)
        bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as f:
            node = int(f.read().strip())
        if node >= 0:
            return node, f"sysfs {bdf}"
    except Exception:  # noqa: BLE001
        pass
    return -1, "unknown"


def _mbind(addr, size, node):
    nr = _SYS_MBIND.get(platform.machine())
    if nr is None or not 0 <= node < 64:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    mask = ctypes.c_ulong(1 << node)
    rc = libc.syscall(ctypes.c_long(nr), ctypes.c_void_p(addr), ctypes.c_ulong(size), ctypes.c_int(_MPOL_BIND),
                      ctypes.byref(mask), ctypes.c_ulong(65), ctypes.c_uint(0))
    return rc == 0


class _CudaArray:
    """__cuda_array_interface__ over a registered host address (UVA: device pointer == host pointer)."""

    def __init__(self, ptr, shape):
        self.__cuda_array_interface__ = {"shape": tuple(shape), "typestr": "<i2", "data": (ptr, False),
                                         "version": 3, "strides": None}


def _host_copy(w):
    """A CUDA-device view of a registered, NUMA-bound host copy of `w`; (view, keepalive, info)."""
    dev = w.device.index
    nbytes = w.numel() * w.element_size()
    rt = _rt()
    if rt is not None and _dev_attr(rt, "cudaDevAttrCanUseHostPointerForRegisteredMem", dev) == 0:
        raise RuntimeError("device cannot use host pointers for registered memory")
    node, src = _host_numa(dev)
    buf = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE)
    thp = False
    try:
        buf.madvise(mmap.MADV_HUGEPAGE)
        thp = True
    except Exception:  # noqa: BLE001
        pass
    anchor = ctypes.c_char.from_buffer(buf)
    addr = ctypes.addressof(anchor)
    bound = _mbind(addr, nbytes, node)
    with torch.cuda.device(dev):
        rc = torch.cuda.cudart().cudaHostRegister(addr, nbytes, _HOST_REGISTER_PORTABLE_MAPPED)
        if int(rc) != 0:
            raise RuntimeError(f"cudaHostRegister({nbytes} B) failed: {int(rc)}")
        dptr = addr
        if rt is not None:
            try:
                err, p = rt.cudaHostGetDevicePointer(addr, 0)
                if int(err) == 0:
                    dptr = int(p)
            except Exception:  # noqa: BLE001
                pass
        if dptr != addr:
            raise RuntimeError(f"device pointer {dptr:#x} != host pointer {addr:#x} (no UVA identity)")
        cpu = torch.frombuffer(buf, dtype=w.dtype, count=w.numel()).view(w.shape)
        cpu.copy_(w)  # D2H DMA into the registered pages
        torch.cuda.synchronize(dev)
        arr = _CudaArray(addr, w.shape)
        view = torch.as_tensor(arr, device=w.device).view(w.dtype)
    if not (view.is_cuda and view.data_ptr() == addr and view.shape == w.shape and view.is_contiguous()):
        raise RuntimeError("host view is not a contiguous CUDA alias of the registered copy")
    info = f"Grace host NUMA node {node} ({src}, mbind {'ok' if bound else 'NOT applied'}, THP {'on' if thp else 'off'})"
    return view, (buf, anchor, cpu, arr), info


def _verify(view, w):
    """Q1 at install: full-table equality + a seeded 4098-id gather (incl. both ends) on the device."""
    step = 8192  # rows per chunk: the bool temp stays ~59 MB instead of 1.2 GB
    for r in range(0, w.shape[0], step):
        if not torch.equal(view[r:r + step], w[r:r + step]):
            return False, f"full-table mismatch at rows {r}+"
    g = torch.Generator(device=w.device)
    g.manual_seed(31)
    ids = torch.randint(0, w.shape[0], (4096,), device=w.device, generator=g)
    ids = torch.cat([ids, torch.tensor([0, w.shape[0] - 1], device=w.device)])
    if not torch.equal(F.embedding(ids, view), F.embedding(ids, w)):
        return False, "gather mismatch"
    return True, "full table + 4098-id gather"


def _cute_forward(mod, w_ref):
    """TP1 stock forward routed through the CuTe EmbeddingGather; returns (forward, check) or raises."""
    from .specialized_decode.cutedsl.common.embedding import compile_gather
    from .specialized_decode.cutedsl.common.host import architecture

    w = mod.weight
    if w.dim() != 2 or w.shape[1] != 7168 or w.dtype != torch.bfloat16:
        raise ValueError(f"CuTe gather needs a BF16 [V, 7168] table, got {tuple(w.shape)} {w.dtype}")
    with torch.accelerator.device_index(w.device.index):
        arch = architecture(w.device)
        kernels = {t: compile_gather(t, w.shape[0], arch) for t in (torch.int32, torch.int64)}
    stock, vocab, cols = mod.forward, int(mod.org_vocab_size), int(w.shape[1])

    def forward(input_):
        if (input_.ndim == 1 and input_.dtype in kernels and input_.is_contiguous()
                and input_.shape[0] > 0):
            out = torch.empty((input_.shape[0], cols), dtype=torch.bfloat16, device=input_.device)
            kernels[input_.dtype](input_, mod.weight, out, 0, vocab)
            return out
        return stock(input_)

    g = torch.Generator(device=w.device)
    g.manual_seed(32)
    for t in (torch.int32, torch.int64):
        ids = torch.randint(0, w.shape[0], (192,), device=w.device, generator=g).to(t)
        if not torch.equal(forward(ids), F.embedding(ids.long(), w_ref)):
            raise RuntimeError(f"CuTe gather mismatch ({t})")
    return forward


def install(model, extra=None):
    """Move every TP-local input embedding of `model` (and `extra`, e.g. the drafter) to Grace host memory."""
    if not enabled():
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    gather = os.environ.get("K31_EMBED_HOST_GATHER", "stock")
    seen, users = {}, {}
    for root_name, root in (("target", model), ("drafter", extra)):
        if root is None:
            continue
        for name, mod in root.named_modules():
            if isinstance(mod, VocabParallelEmbedding) and not isinstance(mod, ParallelLMHead):
                p = getattr(mod, "weight", None)
                if isinstance(p, torch.Tensor) and p.is_cuda and p.numel() > 0:
                    seen.setdefault(id(p), (f"{root_name}:{name}", mod, p))
                    users.setdefault(id(p), set()).add(f"{root_name}:{name}")
    if not seen:
        logger.warning("K31_EMBED_HOST: NOT installed: no CUDA input embedding found")
        return
    for key, (name, mod, p) in seen.items():
        try:
            w = p.data
            if not w.is_contiguous():
                raise ValueError("embedding weight is not contiguous")
            dev = w.device
            before = torch.cuda.memory_allocated(dev)
            view, keep, where = _host_copy(w)
            ok, how = _verify(view, w)
            if not ok:
                raise RuntimeError(f"Q1 check failed: {how}")
            route = "stock"
            if gather == "cute":
                if getattr(mod, "tp_size", 1) != 1:
                    route = "stock (cute needs TP1)"
                else:
                    p.data = view
                    try:
                        mod.forward = _cute_forward(mod, w)
                        route = "cute (EmbeddingGather, 16 B vectors)"
                    except Exception as exc:  # noqa: BLE001
                        route = f"stock (cute failed: {exc})"
            p.data = view
            mod._k31_embed_host = keep
            # The non-DEP specialized decode keeps its own handle to the table (PreparedEmbedding.weight).
            for root in (model, extra):
                prep = getattr(getattr(root, "specialized_decode", None), "embedding", None)
                if prep is not None and getattr(prep, "weight", None) is not None \
                        and prep.weight.data_ptr() == w.data_ptr():
                    prep.weight = view
            nbytes = w.numel() * w.element_size()
            del w
            torch.cuda.empty_cache()
            freed = before - torch.cuda.memory_allocated(dev)
            logger.info(
                "K31_EMBED_HOST: installed: %s %s %s %.4f GiB -> %s via NVLink-C2C UVA; gather %s; bitwise verified "
                "(%s); HBM allocated %+.4f GiB%s; users %s",
                name, list(view.shape), str(view.dtype).replace("torch.", ""), nbytes / _GIB, where, route, how,
                -freed / _GIB, "" if freed >= nbytes - (2 << 20) else " (GPU COPY STILL REFERENCED)",
                ",".join(sorted(users[key])))
        except Exception as exc:  # noqa: BLE001
            logger.warning("K31_EMBED_HOST: NOT installed: %s: %s", name, exc)
