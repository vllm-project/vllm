# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx942 int4 W4A16 MoE for one token at the Kimi K2.x TP8 expert shapes."""

import ctypes
import functools
import os

import torch

import vllm.envs as envs

E, H, INTER, TOPK, GROUP = 384, 7168, 256, 8, 32
CODE_OBJECT = os.path.join(
    os.path.dirname(__file__), "rocm_kernels", "int4_w4a16_moe_m1_gfx942.co"
)
_FAST, _WIDE = "kimi_moe1_v12f", "kimi_moe1_v10"
_SLOTS = 8200 + 16 * 256 + 16
_VARIANT = "rocm_int4_moe_m1_variant"


@functools.cache
def _hip() -> ctypes.CDLL:
    with open("/proc/self/maps") as f:
        libs = sorted({ln.split()[-1] for ln in f if "libamdhip64" in ln})
    torch_libs = [p for p in libs if "-packages" in p]
    hip = ctypes.CDLL((torch_libs or libs or ["libamdhip64.so"])[0])
    ptr, out = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    hip.hipModuleLoad.argtypes = [out, ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [out, ptr, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = (
        [ptr] + [ctypes.c_uint] * 7 + [ptr, ctypes.POINTER(ptr), ptr]
    )
    return hip


class _Kernel:
    def __init__(self, device: torch.device):
        hip = _hip()
        self.module = ctypes.c_void_p()
        with torch.accelerator.device_index(device.index):
            rc = hip.hipModuleLoad(ctypes.byref(self.module), CODE_OBJECT.encode())
        if rc != 0:
            raise RuntimeError(f"hipModuleLoad({CODE_OBJECT}) failed: {rc}")
        self.fn = {}
        for name in (_FAST, _WIDE):
            fn = ctypes.c_void_p()
            if hip.hipModuleGetFunction(ctypes.byref(fn), self.module, name.encode()):
                raise RuntimeError(f"hipModuleGetFunction({name}) failed")
            self.fn[name] = fn
        self.act = torch.zeros(TOPK * INTER * 2, dtype=torch.int16, device=device)
        self.slot = torch.zeros(_SLOTS, dtype=torch.int32, device=device)


@functools.cache
def _kernel(index: int) -> _Kernel:
    return _Kernel(torch.device("cuda", index))


@functools.cache
def _on_gfx942() -> bool:
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


def pick_variant(w1_scale: torch.Tensor) -> None:
    """Pick the kernel for these w1 scales; run again after every weight load."""
    variant = None
    if (
        w1_scale.shape == (E, 2 * INTER, H // GROUP)
        and w1_scale.dtype == torch.bfloat16
    ):
        bits = w1_scale.view(torch.int16).to(torch.int32)
        variant = _FAST if int(((bits >> 7) & 0xFF).max()) <= 235 else _WIDE
    setattr(w1_scale, _VARIANT, variant)


def _fits(x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, output) -> bool:
    bf16, u8 = torch.bfloat16, torch.uint8
    return (
        x.shape == (1, H)
        and x.dtype == bf16
        and output.shape == (1, H)
        and output.dtype == bf16
        and output.is_contiguous()
        and w1.shape == (E, 2 * INTER, H // 2)
        and w1.dtype == u8
        and w1.is_contiguous()
        and w2.shape == (E, H, INTER // 2)
        and w2.dtype == u8
        and w2.is_contiguous()
        and w1_scale.shape == (E, 2 * INTER, H // GROUP)
        and w1_scale.dtype == bf16
        and w1_scale.is_contiguous()
        and w2_scale.shape == (E, H, INTER // GROUP)
        and w2_scale.dtype == bf16
        and w2_scale.is_contiguous()
        and topk_ids.shape == (1, TOPK)
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_weights.shape == (1, TOPK)
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
    )


def try_apply(
    output: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    if not (
        envs.VLLM_ROCM_INT4_MOE_M1
        and _fits(x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, output)
        and _on_gfx942()
    ):
        return False
    variant = getattr(w1_scale, _VARIANT, None)
    if variant is None:
        return False
    k = _kernel(x.device.index)
    ids = topk_ids.to(torch.int32).contiguous()
    tensors = (x, w1, w1_scale, ids, k.act, w2, w2_scale, topk_weights, output, k.slot)
    args = (ctypes.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))
    base = ctypes.addressof(args)
    params = (ctypes.c_void_p * len(tensors))(
        *(base + i * ctypes.sizeof(ctypes.c_void_p) for i in range(len(tensors)))
    )
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = _hip().hipModuleLaunchKernel(
        k.fn[variant], 256, 1, 1, 512, 1, 1, 0, stream, params, None
    )
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel({variant}) failed: {rc}")
    return True
