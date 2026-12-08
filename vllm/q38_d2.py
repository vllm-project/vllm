"""Round 21 dense2 (2026-12-01): x-shared resident kernels for the dense target GEMMs of
the tree verify, M = 1..16 (q38_d2.cubin from kernels/q38_d2.cu, sm_120a), launched
through the CUDA driver like q38_resgemv / q38_reshc (cuLaunchKernelEx on the current
torch stream, programmatic stream serialization, cluster attribute).

o_proj (2560 x 6144 MXFP8 W8A16): a CTA covers 128 output rows over one 384-column K
chunk (grid 20 x 16; deployed: 32 rows x 1536 columns), so the x chunk is staged once
per CTA in shared memory (x L2 reads / 4, no x registers); weights + scales
register-resident before griddepcontrol.wait as deployed; same per-output fp32
summation tree as q38_resgemv (bit-identical per token). Q38_D2_OPROJ_CS = 16
(default: one (1, 16, 1) cluster per 128 rows, DSMEM reduce-scatter) or 4 (cluster of
the 4 quarters of a rank + a global stage for the 4 ranks).

Flags: Q38_D2_OPROJ=1 routes the resident o_proj calls (q38_resgemv.resgemv) for M <=
Q38_D2_OPROJ_MAXM (default 16) here.
"""

import ctypes
import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_CUBIN = os.environ.get("Q38_D2_CUBIN", os.path.join(_DIR, "q38_d2.cubin"))
_CARVE = int(os.environ.get("Q38_D2_CARVEOUT", "32"))
OPROJ = os.environ.get("Q38_D2_OPROJ", "0") == "1"
OPROJ_MAXM = int(os.environ.get("Q38_D2_OPROJ_MAXM", "16"))
OPROJ_MINM = int(os.environ.get("Q38_D2_OPROJ_MINM", "1"))
OPROJ_CS = int(os.environ.get("Q38_D2_OPROJ_CS", "16"))


class _Attr(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_uint),
        ("value", ctypes.c_uint * 16),
    ]


class _Cfg(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_Attr)),
        ("numAttrs", ctypes.c_uint),
    ]


_cu = None
_ST = {}


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"q38_d2: {what} failed with CUresult {rc}")


def preload(dev: torch.device | None = None):
    global _cu
    dev = dev or torch.device("cuda", torch.accelerator.current_device_index())
    if dev.index is None:
        dev = torch.device("cuda", torch.accelerator.current_device_index())
    if dev.index in _ST:
        return _ST[dev.index]
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
        _cu.cuLaunchKernelEx.argtypes = [
            ctypes.POINTER(_Cfg),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
    # Initialize PyTorch CUDA and query the current device before the driver load.
    torch.cuda.init()
    torch.accelerator.current_device_index()
    mod = ctypes.c_void_p()
    with open(_CUBIN, "rb") as image:
        data = image.read()
    _check(
        _cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(data)),
        "cuModuleLoadData",
    )
    fns = {}
    for cs in (4, 16):
        for m in range(1, 17):
            f = ctypes.c_void_p()
            _check(
                _cu.cuModuleGetFunction(
                    ctypes.byref(f), mod, f"q38_d2_oproj_cs{cs}_m{m}".encode()
                ),
                "cuModuleGetFunction",
            )
            if _CARVE >= 0:
                _check(_cu.cuFuncSetAttribute(f, 9, ctypes.c_int(_CARVE)), "carveout")
            if cs > 8:  # CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
                _check(
                    _cu.cuFuncSetAttribute(f, 14, ctypes.c_int(1)),
                    "non-portable cluster",
                )
            fns[("oproj", cs, m)] = f
    for m in (1, 8, 16):
        f = ctypes.c_void_p()
        if (
            _cu.cuModuleGetFunction(
                ctypes.byref(f), mod, f"q38_d2_oproj_dbg_cs16_m{m}".encode()
            )
            == 0
        ):
            _check(_cu.cuFuncSetAttribute(f, 9, ctypes.c_int(_CARVE)), "carveout")
            _check(
                _cu.cuFuncSetAttribute(f, 14, ctypes.c_int(1)), "non-portable cluster"
            )
            fns[("oproj_dbg", 16, m)] = f
    ws = torch.empty(
        80 * 4 * 32 * 16, dtype=torch.float32, device=dev
    )  # o_proj CS=4: [80 row blocks][4 ranks][32 x 16]
    cnt = torch.zeros(80, dtype=torch.int32, device=dev)
    _ST[dev.index] = (fns, ws, cnt, mod, data)
    return _ST[dev.index]


def _launch(fn, grid, args, cluster=(1, 1, 1), pdl=True):
    params = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args]
    )
    attrs = (_Attr * 2)()
    na = 0
    if pdl:
        attrs[na].id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attrs[na].value[0] = 1
        na += 1
    if cluster != (1, 1, 1):
        attrs[na].id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attrs[na].value[0], attrs[na].value[1], attrs[na].value[2] = cluster
        na += 1
    cfg = _Cfg(
        grid[0],
        grid[1],
        1,
        128,
        1,
        1,
        0,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        attrs,
        na,
    )
    _check(
        _cu.cuLaunchKernelEx(ctypes.byref(cfg), fn, params, None), "cuLaunchKernelEx"
    )


def oproj_ok(m: int, n: int, k: int) -> bool:
    return OPROJ and OPROJ_MINM <= m <= OPROJ_MAXM and (n, k) == (2560, 6144)


def oproj(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    pdl: bool = True,
    cs: int | None = None,
) -> torch.Tensor:
    """Compute y = x @ dequant(w, s)^T for the o_proj shape; x [M, K] bf16 (row stride
    may exceed K), w [N, K] e4m3 bytes, s [N, K/32] e8m0 (bit-identical to
    q38_resgemv.resgemv).
    """
    M, K = x.shape
    N = w.shape[0]
    assert (
        (N, K) == (2560, 6144)
        and 1 <= M <= 16
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
    )
    assert (
        x.data_ptr() % 16 == 0
        and x.stride(0) % 4 == 0
        and w.stride(1) == 1
        and s.stride(1) == 1
    )
    cs = cs or OPROJ_CS
    fns, ws, cnt, _, _ = preload(x.device)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_int(x.stride(0)),
        ctypes.c_uint64(w.data_ptr()),
        ctypes.c_int(w.stride(0)),
        ctypes.c_uint64(s.data_ptr()),
        ctypes.c_int(s.stride(0)),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_int(y.stride(0)),
        ctypes.c_uint64(ws.data_ptr()),
        ctypes.c_uint64(cnt.data_ptr()),
    ]
    _launch(
        fns[("oproj", cs, M)], (N // 128, K // 384), args, cluster=(1, cs, 1), pdl=pdl
    )
    return y


def oproj_dbg(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, pdl: bool = True
) -> torch.Tensor:
    """Phase probe (M = 1 / 8 / 16, CS = 16): launches the DBG kernel; returns int64
    [320 CTAs, 8] globaltimer stamps (entry, weights in, wait done, x staged, MMAs
    done, partials visible, reduced, end) after synchronising.
    """
    M, K = x.shape
    N = w.shape[0]
    fns, ws, cnt, _, _ = preload(x.device)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_int(x.stride(0)),
        ctypes.c_uint64(w.data_ptr()),
        ctypes.c_int(w.stride(0)),
        ctypes.c_uint64(s.data_ptr()),
        ctypes.c_int(s.stride(0)),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_int(y.stride(0)),
        ctypes.c_uint64(ws.data_ptr()),
        ctypes.c_uint64(cnt.data_ptr()),
    ]
    _launch(
        fns[("oproj_dbg", 16, M)],
        (N // 128, K // 384),
        args,
        cluster=(1, 16, 1),
        pdl=pdl,
    )
    return y


def dbg_stamps(dev: torch.device) -> torch.Tensor:
    idx = (
        dev.index if dev.index is not None else torch.accelerator.current_device_index()
    )
    return _ST[idx][1].view(torch.int64)[: 8 * 320].view(320, 8).clone()


def bench_fn(kind: str):
    """d2_kbench.py hook: fn(x, weights, pdl) for a kernel kind, or None."""
    if kind == "o_proj":
        return lambda x, ws, pdl: oproj(x, *ws, pdl=pdl)
    if kind == "o_proj_cs4":
        return lambda x, ws, pdl: oproj(x, *ws, pdl=pdl, cs=4)
    return None
