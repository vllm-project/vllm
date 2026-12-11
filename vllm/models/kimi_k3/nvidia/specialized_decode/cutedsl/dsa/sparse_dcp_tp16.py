# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DCP16 sparse attention decode and the pushed DcpValue of one request (8 verify
rows) in one launch (sparse_dcp_tp16.cu), bitwise equal to SparseDcpDecodePx +
DcpValue: the same outputs, pushes to the other DCP ranks and mailbox re-arms.

The CUDA library is built from source at first use (common/cuda_lib.py) for each
DcpBox capacity it addresses and launched with PDL on the current stream. It is used
only where it is exact: DCP16, 6 heads, the pushed BF16 sparse core, 8 verify rows
of one request, projection pitch 3040; everything else keeps the default path."""

import ctypes
import math
from pathlib import Path

import torch

from vllm.logger import init_logger

from ..common import cuda_lib

logger = init_logger(__name__)

SOURCE = Path(__file__).with_suffix(".cu")
B, H, DCP, QH, ROW, TOPK, PITCH, GATE_COL = 8, 6, 16, 128, 576, 2048, 3040, 2112
CAPS = (64, 256)  # DcpBox rows the kernel is built for (DCP_BOX_CAP)
_libs: dict = {}


class Params(ctypes.Structure):
    _fields_ = [  # type: ignore[assignment]
        (name, ctypes.c_void_p)
        for name in (
            "q",
            "kv",
            "rows",
            "valid",
            "proj",
            "lens",
            "out",
            "peers",
            "lse_peers",
            "box_partial",
            "box_lse",
            "w_uv",
        )
    ] + [
        ("scale_log2", ctypes.c_float),
        ("out_scale", ctypes.c_float),
        ("parity", ctypes.c_int),
        ("rank", ctypes.c_int),
    ]


def library(cap):
    """The library for DcpBox capacity `cap`, or None (build failed: default path)."""
    if cap not in _libs:
        lib = cuda_lib.load(SOURCE, defines=(f"DCP_BOX_CAP={cap}",))
        if lib is not None:
            lib.dsa_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.dsa_launch.restype = ctypes.c_int
            lib.dsa_setup.restype = ctypes.c_int
            if lib.dsa_setup():
                logger.warning_once("Kimi K3 TP16 sparse DCP: setup failed")
                lib = None
        _libs[cap] = lib
    return _libs[cap]


def make_params(box, parity, w_uv, scale_log2, k_scale, batch=B):
    """The launch's static fields from the layer's DcpBox / DcpMailbox (q mailbox,
    partial / LSE boxes and their peers), W_UV [H, 512, 128] (strides (131072, 1,
    512)) and the scales."""
    mail = box.mailbox(batch)
    cap = box.cap
    assert cap in CAPS, cap
    assert box.q.shape == (2, cap, QH, ROW) and box.q.element_size() == 1
    assert box.q.is_contiguous(), box.q.shape
    assert mail.partial.shape == (2, DCP, cap, H, 512), mail.partial.shape
    assert mail.partial.is_contiguous()
    assert mail.lse.shape == (2, DCP, cap, H) and mail.lse.is_contiguous()
    assert mail.peers.numel() == DCP and mail.lse_peers.numel() == DCP
    assert w_uv.shape == (H, 512, 128) and w_uv.stride() == (131072, 1, 512)
    assert w_uv.dtype == torch.bfloat16
    p = Params()
    p.q = box.q.data_ptr()
    p.peers, p.lse_peers = mail.peers.data_ptr(), mail.lse_peers.data_ptr()
    p.box_partial, p.box_lse = mail.partial.data_ptr(), mail.lse.data_ptr()
    p.w_uv = w_uv.data_ptr()
    p.scale_log2, p.out_scale = float(scale_log2), float(k_scale)
    p.parity, p.rank = int(parity), int(box.rank)
    p.keep = (box, mail, w_uv)
    p.lib = library(cap)
    return p


def launch(p, kv, rows, valid, projected, lens, out):
    assert kv.stride(0) * kv.element_size() == ROW and rows.shape == (B, TOPK)
    assert rows.stride(1) == 1 and rows.dtype == torch.int32
    assert valid.dtype == torch.int32 and lens.dtype == torch.int32
    assert projected.shape[0] == B and projected.stride(0) == PITCH
    assert projected.stride(1) == 1 and lens.numel() >= 1
    assert out.shape == (B, H * 128) and out.is_contiguous()
    p.kv, p.rows, p.valid = kv.data_ptr(), rows.data_ptr(), valid.data_ptr()
    p.proj, p.lens, p.out = projected.data_ptr(), lens.data_ptr(), out.data_ptr()
    stream = ctypes.c_void_p(torch.cuda.current_stream(out.device).cuda_stream)
    rc = p.lib.dsa_launch(ctypes.byref(p), stream)
    if rc:
        raise RuntimeError(f"Kimi K3 TP16 sparse DCP: launch failed ({rc})")
    return out


def install(mod):
    """Rebind `PreparedDsa.run_dcp` (dsa.prepared) to run the fused kernel where it
    is exact."""
    cls = mod.PreparedDsa
    base_run_dcp = cls.run_dcp
    base_init = cls.__init__

    def eligible(self, batch, q, projected):
        box, fi = self.box, self.fi
        if box is None or fi is None or getattr(fi, "fmt", None) != "native":
            return False
        if (batch, q) != (B, B) or self.heads != H or box.size != DCP:
            return False
        if box.cap not in CAPS or box.q_heads != QH or library(box.cap) is None:
            return False
        if not self.pushes(batch, q) or not self.indexer_stage.local_topk:
            return False
        return (
            projected.stride(0) == PITCH and mod.gate_columns(self.heads)[0] == GATE_COL
        )

    def __init__(self, *args, **kwargs):
        base_init(self, *args, **kwargs)
        self.tp16_params = None
        if self.box is not None and self.fi is not None and self.box.cap in CAPS:
            library(self.box.cap)  # build and set up outside graph capture

    def run_dcp(self, projected, out, cache, slots, index_slots, metadata, q):
        batch = projected.shape[0]
        if not eligible(self, batch, q, projected):
            return base_run_dcp(
                self, projected, out, cache, slots, index_slots, metadata, q
            )
        logger.info_once("Kimi K3 TP16 sparse DCP: fused kernel in use")
        # As the default run_dcp (FlashInfer native sparse path, merged indexer
        # rows), with the sparse decode + DcpValue pair replaced by the fused kernel.
        reqs, box, p = batch // q, self.box, self.parity
        _, lengths, _ = mod.pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        _, index, _ = self.kernels[batch, q]
        stage = self.query_stage
        publish = mod.publish_args(box, p)
        if (batch, q) in self.after_front:  # IndexFront, then the fork
            self.run_index(index, projected, index_slots, q)
            join = self.run_query(projected, cache, slots, q, publish)
        else:
            join = self.run_query(projected, cache, slots, q, publish)
            self.run_index(index, projected, index_slots, q)
        md = metadata
        kv, stride_rows = self.fi.rows(cache, md.block_size)
        merged = self.indexer_stage.merge_rows(
            stage.q_fp8, stage.head_w, md, stride_rows, batch, q
        )
        if merged is None:
            topk = self.indexer_core(projected, batch)
            interleave = self.indexer.cp_kv_cache_interleave_size
            merged = self.fi.convert(topk, md, batch, stride_rows, interleave)
        if join is not None:
            join()
        if self.tp16_params is None:
            layer = self.layer
            softmax = self.impl.scale * layer._q_scale_float * layer._k_scale_float
            scale_log2 = softmax * math.log2(math.e)
            self.tp16_params = make_params(
                box, p, stage.weights[4], scale_log2, layer._k_scale_float, batch
            )
        rows, valid = merged[0], merged[1]
        return launch(
            self.tp16_params,
            kv,
            rows[:batch],
            valid[:batch],
            projected,
            lengths[:reqs],
            out,
        )

    cls.__init__ = __init__
    cls.run_dcp = run_dcp
