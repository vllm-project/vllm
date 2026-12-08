"""R4-1: register-resident MXFP8 W8A16 GEMV for the decode o_proj (q38_resgemv.cu,
prebuilt cubin for sm_120a).

Launched through the CUDA driver (cuLaunchKernelEx on the current torch stream, so
CUDA-graph capture records it) with programmatic stream serialization: the CTAs load
their weights while the previous kernel runs (if that kernel triggers early) and wait
for it with griddepcontrol.wait. Same dtypes and dequant as q38_mxfp8_gemv; fp32
summation order differs. Flags: Q38_RESGEMV=1 routes eligible calls here
(q38_mxfp8_gemv.mxfp8_gemv), Q38_RESGEMV_PDL=0 disables the programmatic launch
attribute.

Round 19 (tree verify of 5..8 tokens): M <= 8. The cubin is built from
kernels/q38_resgemv_m8.cu: its M = 1..4 kernels are SASS-identical to the round-4
cubin; M = 5..8 stage x per warp in two K halves (same smem budget, two CTAs per SM,
all 320 CTAs resident in one wave). Q38_RESGEMV_MAXM (default 8) lowers the limit;
the model's M gates of P32 (qsa.py, ops/qsa.py) read MAX_M. With a round-4 cubin (M
<= 4 kernels only) set Q38_RESGEMV_MAXM=4.
"""

import ctypes
import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))

_PDL = os.environ.get("Q38_RESGEMV_PDL", "1") == "1"
# Q38_RESGEMV=1: only the GEMV right after an early-triggering GDN core (armed by
# q38_gdn_mtp); =all: every eligible call
MODE = os.environ.get("Q38_RESGEMV", "0")
_armed = False
_CARVE = int(
    os.environ.get("Q38_RESGEMV_CARVEOUT", "32")
)  # % of max smem; 32 matches the GDN / warm kernels
_CLUSTER = (
    os.environ.get("Q38_RESGEMV_CLUSTER", "1") == "1"
)  # split-K partials reduced through a (1, 4, 1) cluster
_DBG = (
    os.environ.get("Q38_RESGEMV_DBG", "0") == "1"
)  # phase probe (M = 4, cluster): stamps in the workspace
NBLK, KSPLIT_K = 6, 1536  # compiled tile: 4 warps x 6 x 64 columns per CTA
SHAPES = {(2560, 6144)}  # (N, K) served
MAX_M = max(
    0, min(16, int(os.environ.get("Q38_RESGEMV_MAXM", "8")))
)  # 1..4: round-4 kernels, 5..8: round 19
# r21 dense: M = 9..16. Q38_RESGEMV_M16=split (default): two launches of the M <= 8
# kernels (rows 0..7, then 8..M-1;
# the second one's weights come from L2, it starts under PDL while the first finishes;
# every token bit-identical to the
# M <= 8 path). =kernel: one launch of kernels/q38_resgemv_m16c.cu (two n = 8 MMA tiles
# per dequantized resident weight
# fragment, x fragments loaded from global into registers, 8 KB smem, 228 registers, two
# CTAs per SM).
_M16 = os.environ.get("Q38_RESGEMV_M16", "split")
_KMAX = (
    MAX_M if _M16 in ("kernel", "kernel168") else min(8, MAX_M)
)  # largest M with its own kernel
# r21 dense2: Q38_D2_OPROJ=1 -> q38_d2.oproj (x chunk shared per CTA, same summation
# tree) for its M range
_D2_OPROJ = os.environ.get("Q38_D2_OPROJ", "0") == "1"
# r21 dense2: Q38_RESGEMV_M16=kernel168 -> q38_resgemv_m16d.cubin: the same M = 9..16
# kernels (m16c) at <= 168
# registers (__launch_bounds__(128, 3), as the M <= 8 kernels), so two o_proj CTAs per
# SM still leave room for a
# co-resident producer CTA under PDL (bit-identical; in-model V16 step -0.09 ms vs
# m16c's 228 registers).
_CUBIN = os.environ.get(
    "Q38_RESGEMV_CUBIN",
    os.path.join(
        _DIR,
        "q38_resgemv_m16d.cubin"
        if (_KMAX > 8 and _M16 == "kernel168")
        else "q38_resgemv_m16c.cubin"
        if _KMAX > 8
        else "q38_resgemv.cubin",
    ),
)


class _CUlaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_uint),
        ("value", ctypes.c_uint * 16),
    ]  # value: 64-byte union


class _CUlaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CUlaunchAttribute)),
        ("numAttrs", ctypes.c_uint),
    ]


_cu = None
_DEV = {}  # device index -> (functions by M, workspace, counters)


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"q38_resgemv: {what} failed with CUresult {rc}")


def _state(dev: torch.device, n: int):
    global _cu
    key = (dev.index, n)
    st = _DEV.get(key)
    if st is not None:
        return st
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
        _cu.cuLaunchKernelEx.argtypes = [
            ctypes.POINTER(_CUlaunchConfig),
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
    for m, cl in [(m, cl) for m in range(1, _KMAX + 1) for cl in (False, True)]:
        f = ctypes.c_void_p()
        name = f"q38_resgemv_{'cl_' if cl else ''}m{m}_b{NBLK}"
        _check(
            _cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()),
            "cuModuleGetFunction",
        )
        if _CARVE >= 0:  # CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
            _check(
                _cu.cuFuncSetAttribute(f, 9, ctypes.c_int(_CARVE)), "cuFuncSetAttribute"
            )
        fns[(m, cl)] = f
    if _DBG:
        f = ctypes.c_void_p()
        _check(
            _cu.cuModuleGetFunction(ctypes.byref(f), mod, b"q38_resgemv_dbg_cl_m4_b6"),
            "cuModuleGetFunction",
        )
        _check(_cu.cuFuncSetAttribute(f, 9, ctypes.c_int(_CARVE)), "cuFuncSetAttribute")
        fns[(4, True)] = f
    ws = torch.empty(
        16 * MAX_M * n, dtype=torch.float32, device=dev
    )  # up to 16 K-splits
    cnt = torch.zeros(n // 32, dtype=torch.int32, device=dev)
    st = (fns, ws, cnt, mod, data)
    _DEV[key] = st
    return st


def dbg_stamps(dev: torch.device, n: int = 2560) -> torch.Tensor:
    """Q38_RESGEMV_DBG: int64 [CTAs, 8] globaltimer stamps of the last launch (entry,
    weights in, wait done, x staged, MMAs done, end).
    """
    ws = _DEV[(dev.index, n)][1]
    return ws.view(torch.int64)[: 8 * (n // 32) * 4].view(-1, 8).clone()


def eligible(m: int, n: int, k: int) -> bool:
    return 1 <= m <= MAX_M and (n, k) in SHAPES


def arm() -> None:
    """Called by the GDN core launcher: the next eligible GEMV consumes its output and
    may start during it.
    """
    global _armed
    _armed = True


def take(m: int, n: int, k: int) -> bool:
    """Route this GEMV call to the resident kernel? Consumes the arm flag."""
    global _armed
    armed, _armed = _armed, False
    return eligible(m, n, k) and (MODE == "all" or armed)


def _d2():
    try:
        from . import q38_d2
    except ImportError:
        import q38_d2
    return q38_d2


def preload(dev: torch.device | None = None) -> None:
    """Load the module and allocate workspaces outside any graph capture."""
    dev = dev or torch.device("cuda", torch.accelerator.current_device_index())
    for n, _ in SHAPES:
        _state(dev, n)
    if _D2_OPROJ:
        _d2().preload(dev)


def resgemv(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    pdl: bool | None = None,
    cluster: bool | None = None,
) -> torch.Tensor:
    """Compute y = x @ dequant(w, s)^T; x [M, K] bf16 (row stride may exceed K), w [N,
    K] e4m3 bytes, s [N, K/32] e8m0.
    """
    M, K = x.shape
    N = w.shape[0]
    assert eligible(M, N, K) and K % KSPLIT_K == 0, (M, N, K)
    assert (
        x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and w.stride(1) == 1
        and s.stride(1) == 1
    )
    assert (
        x.data_ptr() % 16 == 0
        and x.stride(0) % 8 == 0
        and w.stride(0) % 16 == 0
        and w.data_ptr() % 16 == 0
    )
    assert s.stride(0) % 4 == 0 and s.data_ptr() % 4 == 0
    if _D2_OPROJ and _d2().oproj_ok(
        M, N, K
    ):  # r21 dense2: x-shared kernel (bit-identical)
        return _d2().oproj(x, w, s, pdl=_PDL if pdl is None else pdl)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M > _KMAX:  # r21 dense split mode: rows 0..7, then 8..M-1
        _launch(x[:8], w, s, y[:8], pdl, cluster)
        _launch(x[8:], w, s, y[8:], True if pdl is None else pdl, cluster)
        return y
    _launch(x, w, s, y, pdl, cluster)
    return y


def _launch(x, w, s, y, pdl, cluster):
    M, K = x.shape
    N = w.shape[0]
    fns, ws, cnt, _, _ = _state(x.device, N)
    ksplit = K // KSPLIT_K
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
        ctypes.c_int(N),
    ]
    params = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args]
    )
    use_pdl = _PDL if pdl is None else pdl
    use_cl = (_CLUSTER if cluster is None else cluster) and ksplit == 4
    attrs = (_CUlaunchAttribute * 2)()
    na = 0
    if use_pdl:
        attrs[na].id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attrs[na].value[0] = 1
        na += 1
    if use_cl:
        attrs[na].id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attrs[na].value[0], attrs[na].value[1], attrs[na].value[2] = 1, 4, 1
        na += 1
    cfg = _CUlaunchConfig(
        N // 32,
        ksplit,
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
        _cu.cuLaunchKernelEx(ctypes.byref(cfg), fns[(M, use_cl)], params, None),
        "cuLaunchKernelEx",
    )
