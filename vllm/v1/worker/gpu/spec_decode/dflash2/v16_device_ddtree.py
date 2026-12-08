"""Build and conditionally repair a V16/KC4 DDTree on the submitting CUDA stream."""

import ctypes as ct
import logging
import os
import weakref
from pathlib import Path
from threading import get_ident

import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.native_ddtree_hash import check_image

logger = logging.getLogger(__name__)
_IMAGE_SHA = "36755939658089437b9e5c4b39250eda175f8e3a58fecda0a1f6f1494b6c3311"
_NATIVE_SHA = "4f47d7ba143f7d64d42e0033fd52195b72adcb3acc4e810a4fa358ba257b570e"
# One BF16-independent workspace per concurrent stream. All seven exact-repair arrays
# start on 128-byte boundaries and have room for the original 100 items (one slot).
_OFFSETS = (128, 1024, 1536, 2048, 2560, 3072, 3584)
_ARENA_WORDS = 928


def checked(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} returned CUDA error {rc}")


def unload(driver, module, context):
    if driver.cuCtxPushCurrent_v2(context) == 0:
        driver.cuModuleUnload(module)
        previous = ct.c_void_p()
        driver.cuCtxPopCurrent_v2(ct.byref(previous))


class DeviceGuardV16:
    def __init__(self, ids, scores, native, image):
        self.device = ids.device
        self.ids, self.scores = ids, scores
        self.native = native
        self.guarded = native.q38_ddtree_v16_guarded
        self.guarded.argtypes = [ct.c_int] + [ct.c_void_p] * 10
        self.guarded.restype = ct.c_int
        self.driver = ct.CDLL("libcuda.so.1")
        self.function = ct.c_void_p()
        module, context = ct.c_void_p(), ct.c_void_p()
        with torch.accelerator.device_index(self.device.index):
            checked(self.driver.cuCtxGetCurrent, ct.byref(context))
            checked(self.driver.cuModuleLoadData, ct.byref(module), ct.c_char_p(image))
            self._unload = weakref.finalize(self, unload, self.driver, module, context)
            checked(
                self.driver.cuModuleGetFunction,
                ct.byref(self.function),
                module,
                b"q38_v16_repair",
            )
        self.driver.cuLaunchKernel.argtypes = (
            [ct.c_void_p] + [ct.c_uint] * 7 + [ct.c_void_p, ct.c_void_p, ct.c_void_p]
        )
        self.stream_states = {}
        self.launches = 0
        self.observe_flags = False
        self.last_flag = None

    @classmethod
    def for_model(cls, ws, ids, scores, cix):
        if (
            os.getenv("Q38_V16_DEVICE_DDTREE") != "1"
            or ws.adapt
            or (ws.v, ws.d, ws.w, ws.k, ws.m) != (16, 7, 4, 4, 100)
        ):
            return None
        if (
            not ids.is_cuda
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(ids.device) != (12, 0)
        ):
            return None
        rows = ids.size(0)
        if (
            rows < 1
            or tuple(ids.shape) != (rows, 7, 16)
            or tuple(scores.shape) != (rows, 7, 16, 16)
            or ids.dtype != torch.int64
            or scores.dtype != torch.float32
            or scores.device != ids.device
            or not ids.is_contiguous()
            or not scores.is_contiguous()
        ):
            return None
        try:
            root = Path(
                os.getenv(
                    "Q38_V16_DEVICE_DDTREE_DIR", str(Path(__file__).resolve().parent)
                )
            )
            so = root / "libq38_ddtree_v16_guarded.so"
            image = (root / "q38_v16_repair.cubin").read_bytes()
            if not check_image(
                "q38_v16_repair.cubin", image, _IMAGE_SHA
            ) or not check_image(so.name, so.read_bytes(), _NATIVE_SHA):
                raise ValueError("unrecognized V16 native or exact-repair image")
            return cls(ids, scores, ct.CDLL(str(so)), image)
        except (OSError, ValueError, AttributeError, RuntimeError) as error:
            logger.warning("Using original V16 DDTree kernels: %s", error)
            return None

    def try_build(self, b, ids, scores, slots, topo, draft):
        if b != 1 or topo is None or ids is not self.ids or scores is not self.scores:
            return False
        outputs = tuple(
            getattr(topo, k, None) for k in ("parent", "depth", "anc", "children")
        )
        if not all(isinstance(t, torch.Tensor) for t in (slots, draft, *outputs)):
            return False
        if (
            slots.device != self.device
            or slots.dtype != torch.int64
            or slots.ndim != 1
            or slots.numel() < 1
            or draft.device != self.device
            or draft.dtype != torch.int64
            or draft.ndim != 2
            or draft.shape[0] < 1
            or draft.shape[1] < 15
            or draft.stride(1) != 1
            or outputs[0].ndim != 2
        ):
            return False
        rows = outputs[0].size(0)
        shapes = ((rows, 16), (rows, 16), (rows, 16, 8), (rows, 16, 15))
        if rows < 1 or any(
            t.device != self.device
            or t.dtype != torch.int32
            or t.shape != s
            or not t.is_contiguous()
            for t, s in zip(outputs, shapes)
        ):
            return False
        with torch.accelerator.device_index(self.device.index):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            capturing = torch.cuda.is_current_stream_capturing()
            owner = (stream, get_ident())
            state = None if capturing else self.stream_states.get(owner)
            if state is None:
                # An allocation during capture belongs to this graph's private memory
                # pool.
                arena = torch.empty(_ARENA_WORDS, device=self.device, dtype=torch.int32)
                state = [arena, None, None, None]
                if not capturing:
                    self.stream_states[owner] = state
            arena = state[0]
            flag = arena.data_ptr()
            dynamic = (
                slots.data_ptr(),
                draft.data_ptr(),
                *(t.data_ptr() for t in outputs),
            )
            if state[1] != dynamic:
                req, draft_ptr, *outptr = dynamic
                # CUDA copies parameter values when a kernel is submitted (including
                # graph capture).
                addresses = (
                    flag,
                    ids.data_ptr(),
                    scores.data_ptr(),
                    req,
                    *(flag + k for k in _OFFSETS),
                    draft_ptr,
                    *outptr,
                    0,
                    0,
                )
                values = (ct.c_void_p * len(addresses))(*addresses)
                params = (ct.c_void_p * len(addresses))(
                    *(
                        ct.addressof(values) + i * ct.sizeof(ct.c_void_p)
                        for i in range(len(values))
                    )
                )
                state[1:] = [dynamic, values, params]
            req, draft_ptr, *outptr = dynamic
            checked(
                self.guarded,
                16,
                ids.data_ptr(),
                scores.data_ptr(),
                req,
                *outptr,
                draft_ptr,
                flag,
                stream,
            )
            checked(
                self.driver.cuLaunchKernel,
                self.function,
                1,
                1,
                1,
                128,
                1,
                1,
                128,
                stream,
                state[3],
                None,
            )
            if self.observe_flags:
                self.last_flag = arena
        self.launches += 1
        return True
