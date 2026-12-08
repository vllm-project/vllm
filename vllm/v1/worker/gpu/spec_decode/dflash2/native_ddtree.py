"""Optional frozen SM120 single-request DDTree kernels for DFlash2."""

import ctypes
import logging
import os
from pathlib import Path

import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.native_ddtree_hash import check_image

logger = logging.getLogger(__name__)
_WIDTHS = (
    "libq38_kc4_widths_frozen_score.so",
    "q38_ddtree_build_width",
    "8d573bc4c2d786a41be69a00488dc46455bd3e59ff5bed38b05ab0c4785e7911",
)
_KERNELS = {
    (8, 7, 2, 6): (
        "libq38_ddtree_kc6.so",
        "q38_ddtree_build_kc6",
        "dc8de174a5ab50dce966fcb5d30bf7c506ff06d0f93638ca59cb9b7dbbc9fb51",
    ),
    (16, 7, 4, 4): _WIDTHS,
    (32, 7, 6, 4): (
        "libq38_kc4_v32_frozen_score.so",
        "q38_ddtree_build",
        "f50836e33adfee87417df34c9e687ff85f7aa3ef1f695fd7f77fa3157a6df8b3",
    ),
    (64, 7, 10, 4): _WIDTHS,
}


class NativeDDTree:
    def __init__(self, v, device, library, symbol):
        self.v = v
        self.device = device
        self.library = library
        self.launch = getattr(library, symbol)
        self.launch.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 9
        self.launch.restype = ctypes.c_int
        self.slot = torch.empty(1, dtype=torch.int32, device=device)
        self.launches = 0

    @classmethod
    def for_model(cls, workspace, candidates):
        if os.getenv("Q38_NATIVE_DDTREE") != "1" or workspace.adapt:
            return None
        kernel = _KERNELS.get((workspace.v, workspace.d, workspace.w, workspace.k))
        if (
            kernel is None
            or candidates.shape[1:] != (7, 16)
            or candidates.dtype != torch.int64
        ):
            return None
        if (
            not candidates.is_cuda
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(candidates.device) != (12, 0)
        ):
            return None
        filename, symbol, expected = kernel
        path = (
            Path(
                os.getenv(
                    "Q38_NATIVE_DDTREE_LIB_DIR", Path(__file__).with_name("native_libs")
                )
            )
            / filename
        )
        try:
            if not check_image(filename, path.read_bytes(), expected):
                raise ValueError("unexpected SHA-256")
            return cls(workspace.v, candidates.device, ctypes.CDLL(str(path)), symbol)
        except (OSError, AttributeError, ValueError) as err:
            logger.warning(
                "Using Triton DDTree for V%s because %s could not be loaded: %s",
                workspace.v,
                path,
                err,
            )
            return None

    def try_build(self, b, ids, scores, slots, topo, draft):
        if b != 1 or topo is None:
            return False
        v = self.v
        outputs = tuple(
            getattr(topo, name, None) for name in ("parent", "depth", "anc", "children")
        )
        if any(
            not isinstance(t, torch.Tensor)
            for t in (ids, scores, slots, draft, *outputs)
        ):
            return False
        rows = outputs[0].shape[0] if outputs[0].ndim == 2 else 0
        if (
            rows < 1
            or ids.ndim != 3
            or ids.shape[0] < 1
            or ids.shape[1:] != (7, 16)
            or scores.ndim != 4
            or scores.shape[0] < 1
            or scores.shape[1:] != (7, 16, 16)
            or ids.dtype != torch.int64
            or scores.dtype != torch.float32
            or slots.ndim != 1
            or slots.numel() < 1
            or slots.dtype not in (torch.int32, torch.int64)
            or draft.ndim != 2
            or draft.shape[0] < 1
            or draft.shape[1] < v - 1
            or draft.stride(1) != 1
            or draft.dtype != torch.int64
        ):
            return False
        if (
            outputs[0].shape != (rows, v)
            or outputs[1].shape != (rows, v)
            or outputs[2].shape != (rows, v, 8)
            or outputs[3].shape != (rows, v, v - 1)
            or any(t.dtype != torch.int32 for t in outputs)
        ):
            return False
        if any(
            t.device != self.device for t in (ids, scores, slots, draft, *outputs)
        ) or any(not t.is_contiguous() for t in (ids, scores, slots, *outputs)):
            return False
        # The production scheduler maps a request to a valid topology row with int64.
        # The frozen native ABI consumes int32. Own the conversion storage across graph
        # replay.
        with torch.accelerator.device_index(self.device.index):
            # A host read during capture would invalidate the caller's CUDA graph.
            if torch.cuda.is_current_stream_capturing():
                return False
            # The Triton reference uses finite score sentinels. This bound keeps
            # every seven-edge path well inside those sentinels and FP32 range.
            # aminmax propagates NaN; both scalars share a single host transfer.
            low, high = torch.aminmax(scores[0])
            low, high = torch.stack((low, high)).tolist()
            if not -1.0e20 <= low <= high <= 1.0e20:
                return False
            self.slot.copy_(slots[:1])
            stream = torch.cuda.current_stream(self.device).cuda_stream
            rc = self.launch(
                v,
                ids.data_ptr(),
                scores.data_ptr(),
                self.slot.data_ptr(),
                *(t.data_ptr() for t in outputs),
                draft.data_ptr(),
                stream,
            )
        if rc:
            raise RuntimeError(f"native DDTree V{v} launch returned CUDA error {rc}")
        self.launches += 1
        return True
