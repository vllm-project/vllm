# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import functools
import os

import torch

import vllm.envs as envs

CODE_OBJECT = os.path.join(
    os.path.dirname(__file__), "rocm_kernels", "mla_decode_prep_gfx942.co"
)
_P, _L, _I = ctypes.c_void_p, ctypes.c_long, ctypes.c_int


class _Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("ql", _P),
        ("s_ql_b", _L),
        ("s_ql_h", _L),
        ("qpe", _P),
        ("s_qp_b", _L),
        ("s_qp_h", _L),
        ("kvc", _P),
        ("s_kvc_b", _L),
        ("kpe", _P),
        ("s_kpe_b", _L),
        ("slot", _P),
        ("kv", _P),
        ("kv_blk_stride", _L),
        ("kv_ent_stride", _L),
        ("kv_blk_size", _I),
        ("out", _P),
        ("B", _I),
        ("H", _I),
        ("rep", _I),
        ("write_kv", _I),
    ]


@functools.cache
def _hip() -> ctypes.CDLL:
    with open("/proc/self/maps") as f:
        libs = sorted({ln.split()[-1] for ln in f if "libamdhip64" in ln})
    torch_libs = [p for p in libs if "-packages" in p]
    hip = ctypes.CDLL((torch_libs or libs or ["libamdhip64.so"])[0])
    out = ctypes.POINTER(_P)
    hip.hipModuleLoad.argtypes = [out, ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [out, _P, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = (
        [_P] + [ctypes.c_uint] * 7 + [_P, ctypes.POINTER(_P), ctypes.POINTER(_P)]
    )
    return hip


@functools.cache
def _kernel(index: int) -> _P:
    hip = _hip()
    module, fn = _P(), _P()
    with torch.accelerator.device_index(index):
        rc = hip.hipModuleLoad(ctypes.byref(module), CODE_OBJECT.encode())
    if rc != 0:
        raise RuntimeError(f"hipModuleLoad({CODE_OBJECT}) failed: {rc}")
    if hip.hipModuleGetFunction(ctypes.byref(fn), module, b"mla_decode_cat_pad"):
        raise RuntimeError("hipModuleGetFunction(mla_decode_cat_pad) failed")
    return fn


@functools.cache
def _on_gfx942() -> bool:
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


def _rows_ok(t: torch.Tensor, width: int) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.shape[-1] == width
        and t.stride(-1) == 1
        and all(s % 8 == 0 for s in t.stride()[:-1])
        and t.data_ptr() % 16 == 0
    )


def try_cat_pad(
    ql_nope: torch.Tensor, q_pe: torch.Tensor, num_padded_heads: int
) -> torch.Tensor | None:
    if not (envs.VLLM_ROCM_MLA_DECODE_PREP and _on_gfx942()):
        return None
    if torch.compiler.is_compiling() or ql_nope.dim() != 3 or q_pe.dim() != 3:
        return None
    B, H = ql_nope.shape[:2]
    if not (
        q_pe.shape[:2] == (B, H)
        and H > 0
        and num_padded_heads % H == 0
        and _rows_ok(ql_nope, 512)
        and _rows_ok(q_pe, 64)
        and ql_nope.device == q_pe.device
    ):
        return None
    out = torch.empty(
        (B, num_padded_heads, 576), dtype=torch.bfloat16, device=ql_nope.device
    )
    if B == 0:
        return out
    args = _Args(
        ql=ql_nope.data_ptr(),
        s_ql_b=ql_nope.stride(0),
        s_ql_h=ql_nope.stride(1),
        qpe=q_pe.data_ptr(),
        s_qp_b=q_pe.stride(0),
        s_qp_h=q_pe.stride(1),
        kv_blk_size=1,
        out=out.data_ptr(),
        B=B,
        H=H,
        rep=num_padded_heads // H,
    )
    size = ctypes.c_size_t(ctypes.sizeof(args))
    extra = (_P * 5)(
        _P(1),
        ctypes.cast(ctypes.pointer(args), _P),
        _P(2),
        ctypes.cast(ctypes.pointer(size), _P),
        _P(3),
    )
    stream = torch.cuda.current_stream(ql_nope.device).cuda_stream
    fn = _kernel(ql_nope.device.index)
    grid = B * (H + 1)
    rc = _hip().hipModuleLaunchKernel(fn, grid, 1, 1, 64, 1, 1, 0, stream, None, extra)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel(mla_decode_cat_pad) failed: {rc}")
    return out
