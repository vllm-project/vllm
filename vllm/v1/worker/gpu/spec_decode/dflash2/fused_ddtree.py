# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch the single-CTA V8 variant of the DDTree reference builder and selector."""

import ctypes as ct
import logging
import os
import weakref
from pathlib import Path

import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.hybrid_ddtree import checked, unload
from vllm.v1.worker.gpu.spec_decode.dflash2.native_ddtree_hash import check_image

logger = logging.getLogger(__name__)
_IMAGE = "q38_async_v8.cubin"
_RELEASE = "af74198e75f4ded6fa3305ae8912c7e5ba91d6fe4f23945e0324cd8d0ce113e5"


class FusedV8Tree:
    def __init__(self, ids, scores, workspace, image):
        self.ids, self.scores = ids, scores
        self.workspace = workspace
        self.driver = ct.CDLL("libcuda.so.1")
        self.function = ct.c_void_p()
        module, context = ct.c_void_p(), ct.c_void_p()
        with torch.accelerator.device_index(ids.device.index):
            checked(self.driver.cuCtxGetCurrent, ct.byref(context))
            checked(self.driver.cuModuleLoadData, ct.byref(module), ct.c_char_p(image))
            self._release = weakref.finalize(self, unload, self.driver, module, context)
            checked(
                self.driver.cuModuleGetFunction,
                ct.byref(self.function),
                module,
                b"q38_async_v8",
            )
        self.driver.cuLaunchKernel.argtypes = (
            [ct.c_void_p] + [ct.c_uint] * 7 + [ct.c_void_p] * 3
        )
        self._params = None

    @classmethod
    def for_model(cls, ws, ids, scores, cix):
        if os.getenv("Q38_FUSED_DDTREE") != "1" or ws.adapt:
            return None
        if (ws.v, ws.d, ws.w, ws.k, ws.m) != (8, 7, 2, 6, 78):
            return None
        if (
            not ids.is_cuda
            or torch.version.hip
            or torch.cuda.get_device_capability(ids.device) != (12, 0)
        ):
            return None

        rows = ids.shape[0]
        workspace = (ws.tok, ws.lp, ws.par, ws.dep, ws.rnk, cix, ws.req)
        tensors = (ids, scores, *workspace)
        shapes = ((rows, 7, 16), (rows, 7, 16, 16), *((rows, 78),) * 6, (rows,))
        types = (
            torch.int64,
            torch.float32,
            torch.int64,
            torch.float32,
            *(torch.int32,) * 4,
            torch.int64,
        )
        if rows < 1 or any(
            t.shape != shape
            or t.dtype != dtype
            or t.device != ids.device
            or not t.is_contiguous()
            for t, shape, dtype in zip(tensors, shapes, types)
        ):
            return None
        try:
            image = Path(__file__).with_name(_IMAGE).read_bytes()
            if not check_image(_IMAGE, image, _RELEASE):
                raise ValueError("unrecognized SM120 image")
            return cls(ids, scores, workspace, image)
        except (OSError, ValueError, AttributeError, RuntimeError) as error:
            logger.warning("Falling back to V8 DDTree build and select: %s", error)
            return None

    def try_build(self, batch, ids, scores, slots, topo, draft):
        if (
            batch != 1
            or ids is not self.ids
            or scores is not self.scores
            or topo is None
        ):
            return False
        outputs = tuple(
            getattr(topo, key, None) for key in ("parent", "depth", "anc", "children")
        )
        if not all(isinstance(t, torch.Tensor) for t in (slots, draft, *outputs)):
            return False
        if (
            slots.ndim != 1
            or slots.numel() < 1
            or slots.dtype != torch.int64
            or slots.device != ids.device
            or draft.ndim != 2
            or draft.shape[0] < 1
            or draft.shape[1] < 7
            or draft.stride(1) != 1
            or draft.dtype != torch.int64
            or draft.device != ids.device
            or outputs[0].ndim != 2
        ):
            return False
        rows = outputs[0].size(0)
        shapes = ((rows, 8), (rows, 8), (rows, 8, 8), (rows, 8, 7))
        if rows < 1 or any(
            t.shape != shape
            or t.dtype != torch.int32
            or t.device != ids.device
            or not t.is_contiguous()
            for t, shape in zip(outputs, shapes)
        ):
            return False
        # Only request and output addresses can change. CUDA captures the values,
        # including
        # the two null Triton scratch arguments, at submission on the current stream.
        key = (slots.data_ptr(), draft.data_ptr(), *(t.data_ptr() for t in outputs))
        params = self._params
        if params is None or params[0] != key:
            addresses = (
                ids.data_ptr(),
                scores.data_ptr(),
                key[0],
                *(t.data_ptr() for t in self.workspace),
                *key[1:],
                0,
                0,
            )
            values = (ct.c_void_p * len(addresses))(*addresses)
            array = (ct.c_void_p * len(addresses))(
                *(
                    ct.addressof(values) + i * ct.sizeof(ct.c_void_p)
                    for i in range(len(values))
                )
            )
            params = self._params = key, values, array
        with torch.accelerator.device_index(ids.device.index):
            stream = torch.cuda.current_stream(ids.device).cuda_stream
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
                params[2],
                None,
            )
        return True
