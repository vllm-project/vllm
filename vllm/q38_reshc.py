"""R4-2: register-resident hyper-connection GEMVs (q38_reshc.cu, prebuilt cubin for
sm_120a): hc_down + mHC SiLU (replaces vLLM's CuTe hc_down_silu) and hc_up + gated
stream mix (replaces the P13 Triton hc_up_mix), for M <= 4. Launched with
programmatic stream serialization; each releases its dependents at entry and loads
its weights into registers before griddepcontrol.wait. Q38_RESHC=1 routes eligible
calls here.

Round 19 (tree verify of 5..8 tokens): M <= 8 (hc_down, hc_up, router). The cubin is
built from kernels/q38_reshc_m8.cu: the M = 1..4 kernels are SASS-identical to the
round-4 cubin; M = 5..8: hc_up is a new instantiation of its template, hc_down and
the router exchange their split-K partials as a reduce-scatter over the cluster
(bit-identical; the gather into rank 0 dominated the HC down tail at M >= 5).
Q38_RESHC_MAXM (default 8) lowers the limit; the model's M gates of P30 / P34 / P37
(hyperconnection via the helpers below, gate_linear.py, ops/hc.py) read MAX_M. With a
round-4 cubin set Q38_RESHC_MAXM=4.
"""

import ctypes
import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))

_CARVE = int(os.environ.get("Q38_RESHC_CARVEOUT", "32"))
ENABLED = os.environ.get("Q38_RESHC", "0") == "1"
_DOWN = os.environ.get("Q38_RESHC_DOWN", "1") == "1"  # bisect switches
_DFLAGS = int(
    os.environ.get("Q38_RESHC_DFLAGS", "3")
)  # hc_down: bit 0 early trigger, bit 1 initial cluster sync
ROUTER = (
    os.environ.get("Q38_RESROUTER", "0") == "1"
)  # R5-3: resident MoE router GEMV (fp32 logits)
ROUTER_N, ROUTER_K = 512, 2560
_UP = os.environ.get("Q38_RESHC_UP", "1") == "1"
MAX_M = max(
    0, min(16, int(os.environ.get("Q38_RESHC_MAXM", "8")))
)  # 1..4: round-4 kernels, 5..8: round 19
# r21 dense: M = 9..16 (a second n = 8 MMA tile, kernels/q38_reshc_m16.cu; its M <= 8
# kernels are the round-19 ones)
# r21 dense2: Q38_RESHC_XG=1 -> q38_reshc_m16z.cubin: HC down and the router for M =
# 5..16 load their activation B
# fragments straight from global memory after griddepcontrol.wait (one L2 round trip, no
# smem x tile: HC down 20 -> 2.5
# KB smem); HC up and M <= 4 as q38_reshc_m16.cubin. Same MMA order and reductions
# (bit-identical).
_XG = os.environ.get("Q38_RESHC_XG", "0") == "1"
_CUBIN = os.environ.get(
    "Q38_RESHC_CUBIN",
    os.path.join(
        _DIR,
        "q38_reshc_m16z.cubin"
        if _XG
        else ("q38_reshc_m16.cubin" if MAX_M > 8 else "q38_reshc.cubin"),
    ),
)
DOWN_N, DOWN_K, RANK, HC = 336, 10240, 320, 4
UP_R, UP_D = 320, 2560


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
_FN = {}


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"q38_reshc: {what} failed with CUresult {rc}")


def preload(dev: torch.device | None = None):
    global _cu
    dev = dev or torch.device("cuda", torch.accelerator.current_device_index())
    if dev.index in _FN:
        return _FN[dev.index]
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
        _cu.cuLaunchKernelEx.argtypes = [
            ctypes.POINTER(_Cfg),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
    mod = ctypes.c_void_p()
    with open(_CUBIN, "rb") as image:
        data = image.read()
    _check(
        _cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(data)),
        "cuModuleLoadData",
    )
    fns = {}
    for kind in ("hcdown", "hcup", "router"):
        for m in range(1, MAX_M + 1):
            f = ctypes.c_void_p()
            _check(
                _cu.cuModuleGetFunction(
                    ctypes.byref(f), mod, f"q38_{kind}_m{m}".encode()
                ),
                "cuModuleGetFunction",
            )
            if _CARVE >= 0:
                _check(
                    _cu.cuFuncSetAttribute(f, 9, ctypes.c_int(_CARVE)),
                    "cuFuncSetAttribute",
                )
            fns[(kind, m)] = f
    _FN[dev.index] = (fns, mod, data)
    return _FN[dev.index]


def _launch(fn, grid, args, cluster_y=0, pdl=True):
    params = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args]
    )
    attrs = (_Attr * 2)()
    na = 0
    if pdl:
        attrs[na].id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attrs[na].value[0] = 1
        na += 1
    if cluster_y:
        attrs[na].id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attrs[na].value[0], attrs[na].value[1], attrs[na].value[2] = 1, cluster_y, 1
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


def down_eligible(x: torch.Tensor, w: torch.Tensor, rank: int, hc: int) -> bool:
    return (
        ENABLED
        and _DOWN
        and 1 <= x.shape[0] <= MAX_M
        and tuple(w.shape) == (DOWN_N, DOWN_K)
        and rank == RANK
        and hc == HC
        and x.dtype == w.dtype == torch.bfloat16
        and w.is_contiguous()
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
    )


def hc_down(x: torch.Tensor, w: torch.Tensor, rank: int, hc: int, pdl: bool = True):
    """(SiLU(bf16(x @ w^T)[:, :rank] / hc), bf16(x @ w^T)[:, rank:rank + hc]) as slices
    of one [M, N] bf16 tensor.
    """
    M = x.shape[0]
    fns, _, _ = preload(x.device)
    y = torch.empty((M, DOWN_N), dtype=torch.bfloat16, device=x.device)
    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_int(x.stride(0)),
        ctypes.c_uint64(w.data_ptr()),
        ctypes.c_int(w.stride(0)),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_int(y.stride(0)),
        ctypes.c_int(rank),
        ctypes.c_float(1.0 / hc),
        ctypes.c_int(_DFLAGS),
    ]
    _launch(fns[("hcdown", M)], (DOWN_N // 16, 8), args, cluster_y=8, pdl=pdl)
    return y[:, :rank], y[:, rank : rank + hc]


HCN_EARLY = os.environ.get("Q38_HCN_TRIGGER", "0") == "1"


def early_ok(hc_module, m: int) -> bool:
    """May combine+norm release its dependents at entry? Only when the next kernel is
    the resident HC down kernel (which loads weights first and then waits); other
    successors may rely on the implicit trigger at grid exit.
    """
    if not (
        ENABLED
        and _DOWN
        and HCN_EARLY
        and 1 <= m <= MAX_M
        and getattr(hc_module, "use_combine", False)
        and getattr(hc_module, "_use_hc_down_silu", False)
    ):
        return False
    w = hc_module.input_mix_weight_down_block_inject.weight
    return (
        tuple(w.shape) == (DOWN_N, DOWN_K)
        and hc_module.hc_lowrank == RANK
        and hc_module.hc_count == HC
        and w.is_contiguous()
        and w.dtype == torch.bfloat16
    )


def up_eligible(
    lowrank: torch.Tensor, w: torch.Tensor, xn: torch.Tensor, hc: int
) -> bool:
    return (
        ENABLED
        and _UP
        and 1 <= lowrank.shape[0] <= MAX_M
        and tuple(w.shape) == (HC * UP_D, UP_R)
        and hc == HC
        and lowrank.shape[1] == UP_R
        and xn.shape == (lowrank.shape[0], HC * UP_D)
        and w.is_contiguous()
        and lowrank.dtype == w.dtype == xn.dtype == torch.bfloat16
        and lowrank.stride(1) == 1
        and xn.stride(1) == 1
        and lowrank.stride(0) % 8 == 0
        and lowrank.data_ptr() % 16 == 0
    )


def hc_up_mix(
    lowrank: torch.Tensor,
    w: torch.Tensor,
    xn: torch.Tensor,
    hc: int,
    pdl: bool = True,
    early: bool = False,
) -> torch.Tensor:
    """early: release dependents at entry (only when the next kernel is the resident
    router, which waits).
    """
    M = lowrank.shape[0]
    fns, _, _ = preload(lowrank.device)
    y = torch.empty((M, UP_D), dtype=torch.bfloat16, device=lowrank.device)
    args = [
        ctypes.c_uint64(lowrank.data_ptr()),
        ctypes.c_int(lowrank.stride(0)),
        ctypes.c_uint64(w.data_ptr()),
        ctypes.c_uint64(xn.data_ptr()),
        ctypes.c_int(xn.stride(0)),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_int(y.stride(0)),
        ctypes.c_int(UP_D),
        ctypes.c_int(1 if early else 0),
    ]
    _launch(fns[("hcup", M)], (UP_D // 16, 1), args, pdl=pdl)
    return y


def router_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        ROUTER
        and 1 <= x.shape[0] <= MAX_M
        and tuple(w.shape) == (ROUTER_N, ROUTER_K)
        and w.is_contiguous()
        and x.dtype == w.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
    )


def router(x: torch.Tensor, w: torch.Tensor, pdl: bool = True) -> torch.Tensor:
    """fp32 logits [M, N] = x @ w^T (bf16 in), like vLLM's ll_bf16 router GEMM; releases
    its dependent at entry.
    """
    M = x.shape[0]
    fns, _, _ = preload(x.device)
    y = torch.empty((M, ROUTER_N), dtype=torch.float32, device=x.device)
    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_int(x.stride(0)),
        ctypes.c_uint64(w.data_ptr()),
        ctypes.c_int(w.stride(0)),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_int(y.stride(0)),
    ]
    _launch(fns[("router", M)], (ROUTER_N // 16, 4), args, cluster_y=4, pdl=pdl)
    return y


def router_ok(m: int, w) -> bool:
    """Will the router of a layer with gate weight w run the resident kernel for m
    tokens? (HC up may then trigger early, since its successor is that kernel.)
    """
    return (
        ROUTER
        and w is not None
        and 1 <= m <= MAX_M
        and tuple(w.shape) == (ROUTER_N, ROUTER_K)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
    )
