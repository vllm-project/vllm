# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx942 int4 W4A16 MoE for 1 to 8 tokens at the Kimi K2.x TP8 expert shapes."""

import ctypes
import functools
import os

import torch

import vllm.envs as envs

E, H, INTER, TOPK, GROUP = 384, 7168, 256, 8, 32
MAX_TOKENS = 8
CODE_OBJECT = os.path.join(
    os.path.dirname(__file__), "rocm_kernels", "int4_w4a16_moe_m1_gfx942.co"
)
_ENTRY = "kimi_moe1_v10"
_SLOTS = 8200 + 16 * 256 + 16
_workspaces: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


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
        self.fn = ctypes.c_void_p()
        name = _ENTRY.encode()
        if hip.hipModuleGetFunction(ctypes.byref(self.fn), self.module, name):
            raise RuntimeError(f"hipModuleGetFunction({_ENTRY}) failed")


@functools.cache
def _kernel(index: int) -> _Kernel:
    return _Kernel(torch.device("cuda", index))


def _workspace(index: int, stream: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """One set per stream; None if a graph capture would have to create it."""
    key = (index, stream)
    if key not in _workspaces and not torch.cuda.is_current_stream_capturing():
        device = torch.device("cuda", index)
        act = torch.zeros(TOPK * INTER * 2, dtype=torch.int16, device=device)
        slot = torch.zeros(_SLOTS, dtype=torch.int32, device=device)
        _workspaces[key] = act, slot
    return _workspaces.get(key)


@functools.cache
def _on_gfx942() -> bool:
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


def _fits(x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, output) -> bool:
    bf16, u8 = torch.bfloat16, torch.uint8
    return (
        x.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == H
        and x.dtype == bf16
        and x.is_contiguous()
        and output.shape == x.shape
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
        and topk_ids.shape == (x.shape[0], TOPK)
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_weights.shape == (x.shape[0], TOPK)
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
    stream = torch.cuda.current_stream(x.device).cuda_stream
    workspace = _workspace(x.device.index, stream)
    if workspace is None:
        return False
    k = _kernel(x.device.index)
    ids = topk_ids.to(torch.int32).contiguous()
    act, slot = workspace
    tensors = (x, w1, w1_scale, ids, act, w2, w2_scale, topk_weights, output, slot)
    args = (ctypes.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))
    base = ctypes.addressof(args)
    params = (ctypes.c_void_p * len(tensors))(
        *(base + i * ctypes.sizeof(ctypes.c_void_p) for i in range(len(tensors)))
    )
    for t in range(x.shape[0]):
        if t:
            for i, step in ((0, H * 2), (3, TOPK * 4), (7, TOPK * 4), (8, H * 2)):
                args[i] += step
        rc = _hip().hipModuleLaunchKernel(
            k.fn, 256, 1, 1, 512, 1, 1, 0, stream, params, None
        )
        if rc != 0:
            raise RuntimeError(f"hipModuleLaunchKernel({_ENTRY}) failed: {rc}")
    return True
