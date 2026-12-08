"""r22 S3-1 (2026-12-01): SM120 NVFP4 W4A16 skinny GEMM for the DFlash2 drafter linears
(q38_fp4gemv.cubin from kernels/q38_fp4gemv.cu, sm_120a), replacing Marlin for M <=
16 tokens. Same arithmetic class as Marlin W4A16: exact bf16 dequant of E2M1 x E4M3,
bf16 MMA with fp32 accumulation, fp32 global scale, one bf16 rounding (only the fp32
summation order differs). Launched through the CUDA driver on the current torch
stream (CUDA-graph capturable).

Flags: Q38_DFP4=1 routes the eligible calls of Nvfp4OnlineLinearMethod (the drafter's
online NVFP4 linears) here; Q38_DFP4_MAXM (default 16); Q38_DFP4_PDL (default 1:
programmatic stream serialization, weights of the first super tile load before
griddepcontrol.wait); Q38_DFP4_CL (default 1: K-splits <= 8 reduced through a (1, KS,
1) cluster in DSMEM, else global workspace + counter); Q38_DFP4_PLANS = JSON {"N:K":
[mtw, ks], ...} overrides the built-in plan table.
"""

import ctypes
import json
import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_CUBIN = os.environ.get("Q38_DFP4_CUBIN", os.path.join(_DIR, "q38_fp4gemv.cubin"))
ENABLED = os.environ.get("Q38_DFP4", "0") == "1"
PDL = os.environ.get("Q38_DFP4_PDL", "1") == "1"
CL = os.environ.get("Q38_DFP4_CL", "1") == "1"
MAX_M = max(0, min(16, int(os.environ.get("Q38_DFP4_MAXM", "16"))))
# (N, K) -> (MTW 16-row tiles per warp, KS K-splits); default: 64-row CTAs, enough
# K-splits for >= ~1 wave
# S3-1 kbench v2 (runs/r22_s3/kb/kb_v2.txt, cold per-call best at M = 8 / ctx M = 4,
# cluster reduce)
PLANS = {
    (2560, 12800): (1, 5),
    (6144, 2560): (1, 3),
    (256, 2560): (1, 5),
    (640, 2560): (1, 5),
    (2560, 4096): (2, 8),
    (15360, 2560): (1, 1),
    (2560, 7680): (1, 4),
}
if os.environ.get("Q38_DFP4_PLANS"):
    with open(os.environ["Q38_DFP4_PLANS"]) as plan_file:
        PLANS = {
            tuple(int(v) for v in k.split(":")): tuple(p)
            for k, p in json.load(plan_file).items()
        }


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
WS_FLOATS = 4 << 20  # 16 MB fp32 partials
CNT_INTS = 4096


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"q38_fp4gemv: {what} failed with CUresult {rc}")


def _state(dev: torch.device):
    global _cu
    idx = (
        dev.index if dev.index is not None else torch.accelerator.current_device_index()
    )
    st = _ST.get(idx)
    if st is not None:
        return st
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
    for mtw in (1, 2):
        for nt in (1, 2):
            for cl in (0, 1):
                f = ctypes.c_void_p()
                _check(
                    _cu.cuModuleGetFunction(
                        ctypes.byref(f), mod, f"q38_fp4gemv_w{mtw}_n{nt}_c{cl}".encode()
                    ),
                    "cuModuleGetFunction",
                )
                fns[(mtw, nt, cl)] = f
    pf = ctypes.c_void_p()
    _check(
        _cu.cuModuleGetFunction(ctypes.byref(pf), mod, b"q38_fp4gemv_probe"),
        "cuModuleGetFunction",
    )
    fns["probe"] = pf
    d = torch.device("cuda", idx)
    ws = torch.empty(WS_FLOATS, dtype=torch.float32, device=d)
    cnt = torch.zeros(CNT_INTS, dtype=torch.int32, device=d)
    st = (fns, ws, cnt, mod, data)
    _ST[idx] = st
    return st


def preload(dev: torch.device | None = None):
    _state(dev or torch.device("cuda", torch.accelerator.current_device_index()))


def repack(
    packed: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack packed [N, K/2] uint8 (E2M1 codes, low nibble first), scales [N, K/16]
    E4M3 -> (W2 int32 [N/16, K/128, 2, 32, 4], S2 uint8 [N/16, K/512, 32, 16]) in the
    kernel layout (see kernels/q38_fp4gemv.cu).
    """
    N, K2 = packed.shape
    K = 2 * K2
    assert N % 16 == 0 and K % 512 == 0, (N, K)
    p = packed.contiguous().view(torch.uint8)
    codes = torch.stack(((p & 0xF), (p >> 4)), dim=-1).reshape(N, K).to(torch.int64)
    c = codes.view(N // 16, 2, 8, K // 128, 4, 4, 8)  # nt, h, g, kt, t, v, e
    c = c.permute(0, 3, 1, 2, 4, 5, 6)  # nt, kt, h, g, t, v, e
    shift = torch.tensor(
        [12, 28, 8, 24, 4, 20, 0, 16], dtype=torch.int64, device=packed.device
    )
    words = (c << shift).sum(-1)  # nt, kt, h, g, t, v  (disjoint bits)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    w2 = words.reshape(N // 16, K // 128, 2, 32, 4).contiguous()
    s = scales.contiguous().view(torch.uint8)
    s = s.view(N // 16, 2, 8, K // 512, 4, 4, 2)  # nt, h, g, S, ktl, t, grp
    s = s.permute(0, 3, 2, 5, 4, 1, 6)  # nt, S, g, t, ktl, h, grp
    s2 = s.reshape(N // 16, K // 512, 32, 16).contiguous()
    return w2, s2


def plan(n: int, k: int) -> tuple[int, int]:
    p = PLANS.get((n, k))
    if p is not None:
        return int(p[0]), int(p[1])
    kt = k // 512
    mtw = 1
    rb = n // 64
    # K-splits: smallest divisor-friendly count giving >= 188 CTAs (one wave), capped at
    # the number of super tiles
    ks = 1
    while rb * ks < 188 and ks < kt:
        ks += 1
    return mtw, ks


def eligible(m: int, n: int, k: int) -> bool:
    return 1 <= m <= MAX_M and n % 64 == 0 and k % 512 == 0 and n // 64 <= CNT_INTS


def gemv(
    x: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    gscale: torch.Tensor,
    n: int,
    out: torch.Tensor | None = None,
    mtw: int | None = None,
    ks: int | None = None,
    pdl: bool | None = None,
    cl: bool | None = None,
) -> torch.Tensor:
    """Compute y [M, n] bf16 = x [M, K] bf16 @ dequant(W)^T * gscale (fp32 scalar tensor
    on the device).
    """
    M, K = x.shape
    assert (
        x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.data_ptr() % 16 == 0
        and x.stride(0) % 8 == 0
    )
    assert eligible(M, n, K), (M, n, K)
    pm, pk = plan(n, K)
    mtw = mtw or pm
    ks = ks or pk
    if (n // 16) % (4 * mtw):
        mtw = 1
    y = (
        out
        if out is not None
        else torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    )
    fns, ws, cnt, _, _ = _state(x.device)
    assert ks == 1 or ks * M * n <= WS_FLOATS
    nt = 1 if M <= 8 else 2
    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_int(x.stride(0)),
        ctypes.c_int(M),
        ctypes.c_uint64(w2.data_ptr()),
        ctypes.c_uint64(s2.data_ptr()),
        ctypes.c_uint64(gscale.data_ptr()),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_int(y.stride(0)),
        ctypes.c_uint64(ws.data_ptr()),
        ctypes.c_uint64(cnt.data_ptr()),
        ctypes.c_int(n),
        ctypes.c_int(K),
    ]
    params = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args]
    )
    use_cl = (CL if cl is None else cl) and 1 < ks <= 8
    attrs = (_Attr * 2)()
    na = 0
    if PDL if pdl is None else pdl:
        attrs[na].id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attrs[na].value[0] = 1
        na += 1
    if use_cl:
        attrs[na].id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attrs[na].value[0], attrs[na].value[1], attrs[na].value[2] = 1, ks, 1
        na += 1
    cfg = _Cfg(
        n // (64 * mtw),
        ks,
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
        _cu.cuLaunchKernelEx(
            ctypes.byref(cfg), fns[(mtw, nt, int(use_cl))], params, None
        ),
        "cuLaunchKernelEx",
    )
    return y


def probe(dev: torch.device | None = None) -> torch.Tensor:
    """Exhaustive dequant table: uint32 [256 bytes, 128 scale bytes] = bf16x2 of the
    kernel's (w * s * 2^-8).
    """
    dev = dev or torch.device("cuda", torch.accelerator.current_device_index())
    fns = _state(dev)[0]
    out = torch.zeros(256 * 128, dtype=torch.int32, device=dev)
    args = [ctypes.c_uint64(out.data_ptr())]
    params = (ctypes.c_void_p * 1)(
        *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args]
    )
    attrs = (_Attr * 1)()
    cfg = _Cfg(
        256,
        1,
        1,
        128,
        1,
        1,
        0,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        attrs,
        0,
    )
    _check(
        _cu.cuLaunchKernelEx(ctypes.byref(cfg), fns["probe"], params, None),
        "cuLaunchKernelEx",
    )
    torch.accelerator.synchronize(dev)
    return out.view(256, 128)
