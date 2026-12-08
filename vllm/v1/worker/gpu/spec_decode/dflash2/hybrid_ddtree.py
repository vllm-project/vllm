"""Build and conditionally repair a V8/KC6 DDTree on the submitting CUDA stream."""

import ctypes as ct
import logging
import os
import weakref
from pathlib import Path
from threading import get_ident

import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.native_ddtree_hash import check_image

logger = logging.getLogger(__name__)
_IMAGE_SHA = "ad60b6e5e0b4413377f34c5be63b2dc42ea92d3d1a3820de562d20cb3b38d3ea"
_NATIVE_SHA = "3dd5bb65b769df975e0e9d35892e7a0bb271eb04623e30ae9940c7d60eb5cfbf"
# One BF16-independent workspace per concurrent stream. All seven exact-repair arrays
# start on 128-byte boundaries and have room for the original 78 items (one slot).
_OFFSETS = (128, 768, 1152, 1536, 1920, 2304, 2688)
_ARENA_WORDS = 704


def checked(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} returned CUDA error {rc}")


def unload(driver, module, context):
    if driver.cuCtxPushCurrent_v2(context) == 0:
        driver.cuModuleUnload(module)
        previous = ct.c_void_p()
        driver.cuCtxPopCurrent_v2(ct.byref(previous))


class HybridV8Tree:
    def __init__(self, ids, scores, native, image):
        self.device = ids.device
        self.ids, self.scores = ids, scores
        self.native = native
        self.guarded = native.q38_ddtree_build_kc6_guarded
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
                b"q38_hybrid_repair",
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
            os.getenv("Q38_HYBRID_DDTREE") != "1"
            or ws.adapt
            or (ws.v, ws.d, ws.w, ws.k, ws.m) != (8, 7, 2, 6, 78)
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
                os.getenv("Q38_HYBRID_DDTREE_DIR", str(Path(__file__).resolve().parent))
            )
            so = root / "libq38_ddtree_kc6_guarded.so"
            image = (root / "q38_hybrid_repair.cubin").read_bytes()
            if not check_image(
                "q38_hybrid_repair.cubin", image, _IMAGE_SHA
            ) or not check_image(so.name, so.read_bytes(), _NATIVE_SHA):
                raise ValueError("unrecognized V8 native or exact-repair image")
            return cls(ids, scores, ct.CDLL(str(so)), image)
        except (OSError, ValueError, AttributeError, RuntimeError) as error:
            logger.warning("Using original V8 DDTree kernels: %s", error)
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
            or draft.shape[1] < 7
            or draft.stride(1) != 1
            or outputs[0].ndim != 2
        ):
            return False
        rows = outputs[0].size(0)
        shapes = ((rows, 8), (rows, 8), (rows, 8, 8), (rows, 8, 7))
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
                8,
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
                64,
                stream,
                state[3],
                None,
            )
            if self.observe_flags:
                self.last_flag = arena
        self.launches += 1
        return True
