"""Round 17: r24-style persistent decode MoE (q38_moe_persist.cu v3, prebuilt cubin for
sm_120a).

One launch replaces P21's FC1 / FC2 Triton pair for M <= 16 tokens (same inputs, same
per-element numerics: the routed sum is bit-identical to nvfp4_moe_decode with CB11's
configuration and no shared-expert join). A producer warp per SM claims weight units
in address order across the FC1 -> FC2 boundary and copies each into a shared-memory
ring slot with one or two large cp.async.bulk copies (FC1: 8 up + 8 gate rows, FC2:
32 rows), at most `cap` slots in flight per SM; four consumer warps load the units'
block scales and routed activations from global memory and run the mma chains; FC2
waits per expert on FC1 (in-kernel counters). Launched through the CUDA driver
(cuLaunchKernelEx on the current torch stream, so CUDA-graph capture records it) with
programmatic stream serialization when pdl=True. All CTAs need not be co-resident
(every wait is on work claimed earlier), but grid <= #SMs is the intended shape.
"""

import ctypes
import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_CUBIN = os.environ.get(
    "Q38_MOE_PERSIST_CUBIN", os.path.join(_DIR, "q38_moe_persist.cubin")
)
H, INTERMEDIATE_SIZE, TOPK, MAXS = 2560, 640, 10, 160

c_vp, c_ll, c_int, c_u32, c_u64 = (
    ctypes.c_void_p,
    ctypes.c_longlong,
    ctypes.c_int,
    ctypes.c_uint32,
    ctypes.c_uint64,
)


class _Params(ctypes.Structure):
    _fields_ = [
        ("x", c_vp),
        ("sx", c_ll),
        ("ids", c_vp),
        ("tw", c_vp),
        ("w13", c_vp),
        ("s13", c_vp),
        ("gs13", c_vp),
        ("w2", c_vp),
        ("s2", c_vp),
        ("gs2", c_vp),
        ("act", c_vp),
        ("part", c_vp),
        ("out", c_vp),
        ("so", c_ll),
        ("ws", c_vp),
        ("M", c_int),
        ("cap", c_int),
        ("flags", c_int),
        ("pad", c_int),
        ("errh", c_vp),
    ]


class _CUlaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_uint),
        ("value", ctypes.c_uint * 16),
    ]


class _CUlaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("hStream", c_vp),
        ("attrs", ctypes.POINTER(_CUlaunchAttribute)),
        ("numAttrs", ctypes.c_uint),
    ]


_cu = None
_DEV = {}


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"q38_moe_persist: {what} failed with CUresult {rc}")


def _state(dev: torch.device):
    global _cu
    st = _DEV.get(dev.index)
    if st is not None:
        return st
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
        _cu.cuLaunchKernelEx.argtypes = [
            ctypes.POINTER(_CUlaunchConfig),
            c_vp,
            ctypes.POINTER(c_vp),
            c_vp,
        ]
    torch.empty(1, device=dev)
    mod = c_vp()
    with open(_CUBIN, "rb") as image:
        data = image.read()
    _check(
        _cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(data)),
        "cuModuleLoadData",
    )
    probe, fn = c_vp(), c_vp()
    _check(
        _cu.cuModuleGetFunction(ctypes.byref(probe), mod, b"q38_moe_layout"),
        "cuModuleGetFunction(layout)",
    )
    _check(
        _cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"q38_moe_persist"),
        "cuModuleGetFunction(persist)",
    )
    lay = torch.zeros(8, dtype=torch.int64, device=dev)
    arg = c_ll(lay.data_ptr())
    params = (c_vp * 1)(ctypes.cast(ctypes.pointer(arg), c_vp))
    cfg = _CUlaunchConfig(
        1, 1, 1, 1, 1, 1, 0, c_vp(torch.cuda.current_stream().cuda_stream), None, 0
    )
    _check(
        _cu.cuLaunchKernelEx(ctypes.byref(cfg), probe, params, None),
        "cuLaunchKernelEx(layout)",
    )
    smem, size, off_x, off_ws, off_m, nt, ws_words, ws_err = [int(v) for v in lay.cpu()]
    if (size, off_x, off_ws, off_m) != (
        ctypes.sizeof(_Params),
        _Params.x.offset,
        _Params.ws.offset,
        _Params.M.offset,
    ):
        raise RuntimeError(
            "q38_moe_persist: params layout mismatch "
            f"(device {size}/{off_x}/{off_ws}/{off_m}, host "
            f"{ctypes.sizeof(_Params)}/{_Params.x.offset}/{_Params.ws.offset}/{_Params.M.offset})"
        )
    _check(
        _cu.cuFuncSetAttribute(fn, 8, c_int(smem)),
        "cuFuncSetAttribute(max dynamic smem)",
    )
    _check(
        _cu.cuFuncSetAttribute(
            fn, 9, c_int(int(os.environ.get("Q38_MOE_PERSIST_CARVEOUT", "100")))
        ),
        "cuFuncSetAttribute(preferred carveout)",
    )
    errh = torch.zeros(
        8, dtype=torch.int32, pin_memory=True
    )  # host-mapped error record (survives a trap)
    st = dict(
        mod=mod,
        data=data,
        fn=fn,
        smem=smem,
        nt=nt,
        ws_err=ws_err,
        errh=errh,
        nsm=torch.cuda.get_device_properties(dev).multi_processor_count,
        ws=torch.zeros(ws_words, dtype=torch.int32, device=dev),
        act=torch.empty(MAXS, INTERMEDIATE_SIZE, dtype=torch.bfloat16, device=dev),
        part=torch.empty(MAXS, H, dtype=torch.float32, device=dev),
    )
    _DEV[dev.index] = st
    return st


def preload(dev: torch.device | None = None) -> None:
    _state(dev or torch.device("cuda", torch.accelerator.current_device_index()))


def moe_persist_decode(
    x,
    topk_ids,
    topk_w,
    w13,
    w13_sf,
    w13_gs,
    w2,
    w2_sf,
    w2_gs,
    out=None,
    cap: int = 1,
    grid: int = 0,
    pdl: bool = True,
    trigger: bool = False,
    nomath: bool = False,
    **_unused,
):
    """Use x [M, H] bf16 (M <= 16), topk_ids [M, 10] int (distinct per token), topk_w
    [M, 10] fp32, w13 [E, 2I, H/2] u8, w13_sf e4m3 swizzled, w13_gs [E] fp32, w2 [E,
    H, I/2] u8, w2_sf, w2_gs. Returns out [M, H] bf16 (routed sum).
    """
    M = x.shape[0]
    assert (
        x.shape[1] == H
        and x.stride(1) == 1
        and x.dtype == torch.bfloat16
        and 1 <= M <= 16
    )
    assert (
        w13.shape[1:] == (2 * INTERMEDIATE_SIZE, H // 2)
        and w2.shape[1:] == (H, INTERMEDIATE_SIZE // 2)
        and topk_ids.shape == (M, TOPK)
    )
    assert w13_sf.dtype == torch.float8_e4m3fn and w2_sf.dtype == torch.float8_e4m3fn
    dev = x.device
    st = _state(dev)
    if out is None:
        out = torch.empty(M, H, dtype=x.dtype, device=dev)
    ids = topk_ids.reshape(-1)
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    tw = topk_w.reshape(-1)
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.to(torch.float32).contiguous()
    assert (
        w13_sf.is_contiguous()
        and w2_sf.is_contiguous()
        and w13.is_contiguous()
        and w2.is_contiguous()
    )
    p = _Params()
    p.x, p.sx, p.ids, p.tw = x.data_ptr(), x.stride(0), ids.data_ptr(), tw.data_ptr()
    p.w13, p.s13, p.gs13 = w13.data_ptr(), w13_sf.data_ptr(), w13_gs.data_ptr()
    p.w2, p.s2, p.gs2 = w2.data_ptr(), w2_sf.data_ptr(), w2_gs.data_ptr()
    p.act, p.part, p.out, p.so, p.ws = (
        st["act"].data_ptr(),
        st["part"].data_ptr(),
        out.data_ptr(),
        out.stride(0),
        st["ws"].data_ptr(),
    )
    p.M, p.cap = M, int(cap)
    p.flags = (1 if pdl else 0) | (2 if trigger else 0) | (4 if nomath else 0)
    p.errh = st["errh"].data_ptr()
    params = (c_vp * 1)(ctypes.cast(ctypes.pointer(p), c_vp))
    attrs = (_CUlaunchAttribute * 1)()
    na = 0
    if pdl:
        attrs[0].id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attrs[0].value[0] = 1
        na = 1
    G = grid or st["nsm"]
    cfg = _CUlaunchConfig(
        G,
        1,
        1,
        st["nt"],
        1,
        1,
        st["smem"],
        c_vp(torch.cuda.current_stream().cuda_stream),
        attrs,
        na,
    )
    _check(
        _cu.cuLaunchKernelEx(ctypes.byref(cfg), st["fn"], params, None),
        "cuLaunchKernelEx(persist)",
    )
    return out


def error_word(dev: torch.device | None = None) -> int:
    """Debug: the kernel's error word (non-zero after a trapped hang: 1-3 producer, 4
    consumer ring, 5 FC1 wait).
    """
    st = _state(dev or torch.device("cuda", torch.accelerator.current_device_index()))
    return int(st["ws"][st["ws_err"]].item())


def error_record(dev: torch.device | None = None):
    """Debug: host-mapped record of the last trap (code, block, thread, position, unit,
    T, D); readable after the context is lost.
    """
    st = _DEV.get(
        (dev or torch.device("cuda", torch.accelerator.current_device_index())).index
    )
    return None if st is None else st["errh"].tolist()
