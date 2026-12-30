# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired-CTA FP8 expert projections for sorted, unpadded Hopper MoE."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch

from vllm.logger import init_logger

from .codegen import DOWN, UP, Projection, source

logger = init_logger(__name__)


def _check(rc: int) -> None:
    if rc:
        msg = ct.c_char_p()
        _driver().cuGetErrorString(rc, ct.byref(msg))
        raise RuntimeError(f"SM90 FP8 experts: CUDA driver {rc}: {msg.value}")


@cache
def _driver():
    return ct.CDLL("libcuda.so.1")


def _context() -> int:
    ctx = ct.c_void_p()
    _check(_driver().cuCtxGetCurrent(ct.byref(ctx)))
    if not ctx.value:
        raise RuntimeError("SM90 FP8 experts require a current CUDA context")
    return ctx.value


@cache
def _compile(name: str, down: bool) -> bytes | None:
    from cuda.bindings import nvrtc

    def checked(result):
        if int(result[0]):
            raise RuntimeError(f"NVRTC {name}: {result[0]}")
        if len(result) > 1:
            return result[1]

    if name == "plan":
        text = Path(__file__).with_name("plan.cu").read_text()
    else:
        text = source(DOWN if down else UP)
    prog = checked(nvrtc.nvrtcCreateProgram(text.encode(), name.encode(), 0, [], []))
    try:
        flags = [b"--gpu-architecture=sm_90a", b"--std=c++17", b"--generate-line-info"]
        rc = nvrtc.nvrtcCompileProgram(prog, len(flags), flags)
        if int(rc[0]):
            log = b" " * checked(nvrtc.nvrtcGetProgramLogSize(prog))
            checked(nvrtc.nvrtcGetProgramLog(prog, log))
            if rc[0] not in (
                nvrtc.nvrtcResult.NVRTC_ERROR_INVALID_OPTION,
                nvrtc.nvrtcResult.NVRTC_ERROR_COMPILATION,
            ):
                raise RuntimeError(
                    f"NVRTC {name}: {rc[0]}: {log.decode(errors='replace')}"
                )
            logger.warning_once(
                "SM90 FP8 expert pairs: NVRTC could not compile %s (%s); "
                "using CUTLASS. %s",
                name,
                rc[0],
                log.rstrip(b"\0").decode(errors="replace"),
            )
            return None
        cubin = b" " * checked(nvrtc.nvrtcGetCUBINSize(prog))
        checked(nvrtc.nvrtcGetCUBIN(prog, cubin))
        return cubin
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


@cache
def _kernel(context: int, projection: Projection | None):
    """Cache handles and unsupported builds per context, not per layer."""
    from cuda.bindings import driver as cu

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare SM90 FP8 experts before CUDA graph capture")
    d = _driver()
    name = "expert" if projection else "plan"
    binary = _compile(name, projection == DOWN)
    if binary is None:
        return None
    module, fn = ct.c_void_p(), ct.c_void_p()
    _check(d.cuModuleLoadData(ct.byref(module), binary))
    _check(d.cuModuleGetFunction(ct.byref(fn), module, name.encode()))
    if projection:
        attr = cu.CUfunction_attribute
        shared = attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _check(d.cuFuncSetAttribute(fn, int(shared), projection.smem))

        def get(key):
            value = ct.c_int()
            _check(d.cuFuncGetAttribute(ct.byref(value), int(key), fn))
            return value.value

        # setmaxnreg redistributes the CTA's register budget as 40/232/232.
        per_thread = get(attr.CU_FUNC_ATTRIBUTE_NUM_REGS)
        regs = (per_thread + 7) // 8 * 8 * 384
        threads = get(attr.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
        if not (40 + 2 * 232) * 128 <= regs <= 65536 or threads < 384:
            _check(d.cuModuleUnload(module))
            logger.warning_once(
                "SM90 FP8 expert pairs: incompatible NVRTC %s kernel "
                "(%d registers/thread, max %d threads/block); using CUTLASS.",
                "down" if projection.down else "up",
                per_thread,
                threads,
            )
            return None
    return fn


def pack_w2(w: torch.Tensor) -> torch.Tensor:
    """Permute FP8 bytes within each 32-column block for 16-byte BF16 stores."""
    return (
        w.view(torch.uint8)
        .view(-1, 4, 4, 2, 704)
        .transpose(1, 2)
        .contiguous()
        .view(w.shape)
        .view(w.dtype)
    )


def prepare(w: torch.Tensor) -> torch.Tensor | None:
    if not (
        w.is_cuda
        and w.is_contiguous()
        and w.shape == (128, 2816, 704)
        and w.dtype == torch.float8_e4m3fn
    ):
        logger.warning_once(
            "SM90 FP8 expert pairs require contiguous CUDA E4M3 down weights "
            "of shape (128, 2816, 704); using CUTLASS."
        )
        return None
    gpu = torch.cuda.get_device_properties(w.device)
    if (gpu.major, gpu.minor, gpu.multi_processor_count) != (9, 0, 132):
        logger.warning_once(
            "SM90 FP8 expert pairs require a 132-SM Hopper GPU; "
            "found %s with %d SMs, using CUTLASS.",
            gpu.name,
            gpu.multi_processor_count,
        )
        return None
    with torch.accelerator.device_index(w.device.index):
        ctx = _context()
        for projection in (None, UP, DOWN):
            if _kernel(ctx, projection) is None:
                return None
        return pack_w2(w)


def supports(y, x, w, xs, ws, offsets, *, down: bool) -> bool:
    """Metadata only. The terminal offset may be smaller than the workspace."""
    rows = x.size(0)
    n, k = (2816, 704) if down else (1408, 2816)
    if not (
        x.is_cuda
        and 4096 < rows <= 131072
        and x.shape == (rows, k)
        and y.shape == (rows, n)
        and w.shape == (128, n, k)
        and x.dtype == w.dtype == torch.float8_e4m3fn
        and y.dtype == torch.bfloat16
        and xs is not None
        and xs.dtype == ws.dtype == torch.float32
        and xs.numel() == rows
        and ws.numel() == 128 * n
        and offsets.shape == (129,)
        and offsets.dtype in (torch.int32, torch.int64)
    ):
        return False
    tensors = (y, x, w, xs, ws, offsets)
    alignments = (16 if down else 8, 16, 16, 4, 4, offsets.element_size())
    start = y.data_ptr()
    for t, alignment in zip(tensors, alignments):
        if t.device != x.device or not t.is_contiguous() or t.is_neg():
            return False
        ptr = t.data_ptr()
        if not ptr or ptr % alignment:
            return False
        if t is not y and ptr < start + y.nbytes and start < ptr + t.nbytes:
            return False
    gpu = torch.cuda.get_device_properties(x.device)
    return (gpu.major, gpu.minor, gpu.multi_processor_count) == (9, 0, 132)


def _maps(x, w, s: Projection):
    from cuda.bindings import driver as cu

    # Six 128-byte CUtensorMaps passed as a single aligned, by-value argument.
    raw = ct.create_string_buffer(6 * 128 + 63)
    base = (ct.addressof(raw) + 63) & ~63
    k = x.size(1)
    u64, u32 = ct.c_uint64, ct.c_uint32
    dtype = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
    for slot, box in enumerate((32, 64, 128, 192, s.width, s.width // 2)):
        buf = x if slot < 4 else w
        _check(
            _driver().cuTensorMapEncodeTiled(
                ct.c_void_p(base + 128 * slot),
                int(dtype),
                2,
                ct.c_void_p(buf.data_ptr()),
                (u64 * 2)(k, buf.numel() // k),
                (u64 * 1)(k),
                (u32 * 2)(s.step, box),
                (u32 * 2)(1, 1),
                0,
                3 if s.step == 128 else 2,
                0,
                0,
            )
        )
    return raw, base


def run(y, x, w, xs, ws, offsets, *, down: bool) -> None:
    """Plan and write only valid rows. MM2 requires the prepared weight."""
    if not supports(y, x, w, xs, ws, offsets, down=down):
        raise ValueError("Invalid SM90 FP8 expert operands")
    with torch.accelerator.device_index(x.device.index):
        s = DOWN if down else UP
        stream = torch.cuda.current_stream()
        if not torch.cuda.is_current_stream_capturing():
            for t in (y, x, w, xs, ws, offsets):
                t.record_stream(stream)
        # Scratch belongs to this stream or graph pool, never a global cache.
        scratch = torch.empty(132 * (4 + 224 * 8), device=x.device, dtype=torch.int32)
        lists, tiles = scratch[: 132 * 4], scratch[132 * 4 :]
        ctx = _context()
        plan, expert = _kernel(ctx, None), _kernel(ctx, s)
        if plan is None or expert is None:
            raise RuntimeError(
                "SM90 FP8 experts unavailable in the current CUDA context"
            )
        raw, base = _maps(x, w, s)
        launch = _driver().cuLaunchKernel
        handle = ct.c_void_p(stream.cuda_stream)
        # Keep each parameter's host storage alive until cuLaunchKernel returns.
        pointers = [
            ct.c_void_p(t.data_ptr()) for t in (offsets, lists, tiles, xs, ws, y)
        ]
        values = pointers[:3] + [
            ct.c_int(offsets.element_size() == 8),
            ct.c_int(x.size(0)),
            ct.c_int(down),
        ]
        args = (ct.c_void_p * 6)(*(ct.addressof(v) for v in values))
        _check(launch(plan, 66, 1, 1, 128, 1, 1, 0, handle, args, None))
        args = (ct.c_void_p * 6)(base, *(ct.addressof(v) for v in pointers[1:]))
        _check(launch(expert, 132, 1, 1, 384, 1, 1, s.smem, handle, args, None))
