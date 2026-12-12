# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layers 0 and 61 of Muse Spark TP8 decode steps (8 rows): pooler + router +
pre-expert norm + top-8 as ONE 256-CTA HIP launch (split-K, the rank's share of
the stock weights read in place, the result exchanged over P2P), and layer 61's
unpooler + post-FFN gated residual + final norm as one launch that writes both
the residual stream (aux state 62) and the final norm output. Every peer wait
is bounded and stops on the fused layers' failure word."""

from __future__ import annotations

import ctypes
from typing import Any

import torch
import torch.distributed as dist

from vllm.models.muse_spark.amd.ops.fused_decode_tail import load_hip

ROWS = 8
HID = 8192
PH = 4096
NE = 256
TOPK = 8
TP_REQUIRED = 8

_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = load_hip("fused_bnd_p2p")
        lib.bnd_peer_workspace_bytes.restype = ctypes.c_size_t
        lib.bnd_ipc_handle_bytes.restype = ctypes.c_size_t
        lib.bnd_alloc_peer_ws.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.bnd_alloc_peer_ws.restype = ctypes.c_int
        lib.bnd_create_context.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.bnd_create_context.restype = ctypes.c_int
        lib.bnd_destroy_context.argtypes = [ctypes.c_void_p]
        lib.bnd_destroy_context.restype = None

        lib.bnd_launch_pool_route.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,  # ctx, stream
            ctypes.c_void_p,  # ffn_in
            ctypes.c_void_p,
            ctypes.c_void_p,  # W_pool, W_router
            ctypes.c_void_p,
            ctypes.c_void_p,  # pre_exp_w, expert_bias
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,  # route_scale, router_mult, pre_exp_eps, div_eps
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,  # h_out, tw_out, ids_out
        ]
        lib.bnd_launch_pool_route.restype = ctypes.c_int

        lib.bnd_launch_l61_unpool_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,  # ctx, stream
            ctypes.c_void_p,  # fin_in
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,  # W_unpool, stream_in, post_ffn_w
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,  # alpha, beta, final_norm_w
            ctypes.c_float,
            ctypes.c_float,  # post_ffn_eps, final_eps
            ctypes.c_float,
            ctypes.c_float,  # post_ffn_gain_center, final_gain_center
            ctypes.c_void_p,
            ctypes.c_void_p,  # s62_out, final_out
        ]
        lib.bnd_launch_l61_unpool_norm.restype = ctypes.c_int
        _LIB = lib
    return _LIB


class PrecomputedFinalOut:
    """Marker returned by MuseSparkFusedLayers.try_forward when Layer 61 unpool+norm
    already computed final_out = model.norm(s62) in place."""

    __slots__ = ("output",)

    def __init__(self, output: torch.Tensor) -> None:
        self.output = output


class FusedBndP2P:
    """Per-rank IPC P2P context and CUDA-graph-safe buffers of layers 0 and 61."""

    def __init__(self, group: Any, rank: int, dev: torch.device) -> None:
        self.lib = _load_lib()
        self.rank = int(rank)
        self.dev = dev
        self.ctx = ctypes.c_void_p(0)

        hbytes = int(self.lib.bnd_ipc_handle_bytes())
        ws_ptr = ctypes.c_void_p(0)
        my_handle = (ctypes.c_ubyte * hbytes)()
        rc = self.lib.bnd_alloc_peer_ws(ctypes.byref(ws_ptr), my_handle)
        if rc != 0:
            raise RuntimeError(f"bnd_alloc_peer_ws failed: hipError={rc}")

        all_handles: list[Any] = [None] * TP_REQUIRED
        dist.all_gather_object(all_handles, bytes(my_handle), group=group)
        flat = b"".join(all_handles)
        flat_buf = (ctypes.c_ubyte * len(flat)).from_buffer_copy(flat)

        rc = self.lib.bnd_create_context(
            self.rank, ws_ptr, flat_buf, ctypes.byref(self.ctx)
        )
        if rc != 0:
            raise RuntimeError(f"bnd_create_context failed: hipError={rc}")

        # Pre-allocated CUDA-graph-safe output buffers (distinct for L0 and L61!)
        self.l0_h = torch.empty((ROWS, PH), dtype=torch.bfloat16, device=dev)
        self.l0_tw = torch.empty((ROWS, TOPK), dtype=torch.float32, device=dev)
        self.l0_ids = torch.zeros(
            (ROWS, TOPK), dtype=torch.int32, device=dev
        )  # valid ids after an abort

        self.l61_h = torch.empty((ROWS, PH), dtype=torch.bfloat16, device=dev)
        self.l61_tw = torch.empty((ROWS, TOPK), dtype=torch.float32, device=dev)
        self.l61_ids = torch.zeros(
            (ROWS, TOPK), dtype=torch.int32, device=dev
        )  # valid ids after an abort
        self.l61_fin = torch.empty((ROWS, PH), dtype=torch.bfloat16, device=dev)
        self.l61_s62_fallback = torch.empty(
            (ROWS, HID), dtype=torch.float32, device=dev
        )
        self.l61_final_out = torch.empty((ROWS, HID), dtype=torch.bfloat16, device=dev)

    def set_fail(self, ptrs: list[int]) -> None:  # the fused layers' failure words
        self.lib.bnd_set_fail(self.ctx, (ctypes.c_uint64 * len(ptrs))(*ptrs), len(ptrs))

    def close(self) -> None:
        if self.ctx and self.ctx.value:
            self.lib.bnd_destroy_context(self.ctx)
            self.ctx = ctypes.c_void_p(0)

    def run_pool_route(
        self,
        layer: Any,
        ffn_in: torch.Tensor,
        *,
        is_l61: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        moe = layer.feed_forward
        router_mult = (
            1.0
            if (
                moe.router_output_multiplier is None
                or getattr(moe, "_router_multiplier_folded", False)
            )
            else float(moe.router_output_multiplier)
        )
        div_eps = float(
            getattr(moe.moe_router, "router_score_division_eps", 1e-15) or 0.0
        )
        if is_l61:
            h_out, tw_out, ids_out = self.l61_h, self.l61_tw, self.l61_ids
        else:
            h_out, tw_out, ids_out = self.l0_h, self.l0_tw, self.l0_ids

        cur_stream = torch.cuda.current_stream(self.dev).cuda_stream
        rc = self.lib.bnd_launch_pool_route(
            self.ctx,
            ctypes.c_void_p(cur_stream),
            ctypes.c_void_p(ffn_in.data_ptr()),
            ctypes.c_void_p(moe.pooler.weight.data_ptr()),
            ctypes.c_void_p(moe.router.weight.data_ptr()),
            ctypes.c_void_p(moe.pre_expert_norm.weight.data_ptr()),
            ctypes.c_void_p(moe.expert_bias.data_ptr()),
            ctypes.c_float(float(moe.route_scale)),
            ctypes.c_float(router_mult),
            ctypes.c_float(float(moe.pre_expert_norm.variance_epsilon)),
            ctypes.c_float(div_eps),
            ctypes.c_void_p(h_out.data_ptr()),
            ctypes.c_void_p(tw_out.data_ptr()),
            ctypes.c_void_p(ids_out.data_ptr()),
        )
        if rc != 0:
            raise RuntimeError(f"bnd_launch_pool_route failed: hipError={rc}")
        return h_out, tw_out, ids_out

    def run_l61_unpool_norm(
        self,
        layer61: Any,
        final_norm: Any,
        fin_in: torch.Tensor,
        stream_s61: torch.Tensor,
        s62_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        moe = layer61.feed_forward
        conn = layer61.add_ffn
        s62_dst = s62_out if s62_out is not None else self.l61_s62_fallback

        cur_stream = torch.cuda.current_stream(self.dev).cuda_stream
        rc = self.lib.bnd_launch_l61_unpool_norm(
            self.ctx,
            ctypes.c_void_p(cur_stream),
            ctypes.c_void_p(fin_in.data_ptr()),
            ctypes.c_void_p(moe.unpooler.weight.data_ptr()),
            ctypes.c_void_p(stream_s61.data_ptr()),
            ctypes.c_void_p(layer61.post_ffn_norm.weight.data_ptr()),
            ctypes.c_void_p(conn.alpha.data_ptr()),
            ctypes.c_void_p(conn.beta.data_ptr()),
            ctypes.c_void_p(final_norm.weight.data_ptr()),
            ctypes.c_float(float(layer61.post_ffn_norm.variance_epsilon)),
            ctypes.c_float(float(final_norm.variance_epsilon)),
            ctypes.c_float(float(layer61.post_ffn_norm.fused_gain_center)),
            ctypes.c_float(float(final_norm.fused_gain_center)),
            ctypes.c_void_p(s62_dst.data_ptr()),
            ctypes.c_void_p(self.l61_final_out.data_ptr()),
        )
        if rc != 0:
            raise RuntimeError(f"bnd_launch_l61_unpool_norm failed: hipError={rc}")
        return s62_dst, self.l61_final_out


def check_bnd_layer_ok(
    layer: Any, *, need_epilogue: bool = False, final_norm: Any = None
) -> str | None:
    """None if layer 0 / 61 (shapes, dtypes, norms, weights) fits the kernels."""
    from vllm.models.muse_spark.common.layers import (
        MuseSparkNormPreservingResidualConnection as Gate,
    )
    from vllm.models.muse_spark.common.layers import (
        MuseSparkRMSNormWithInputScale,
    )

    def _norm_ok(n, *, weight, before, size, require_gain1=True):
        if weight != bool(n.has_weight) or not (float(n.variance_epsilon) > 0.0):
            return False
        if not weight:
            return True
        return (
            bool(n.applies_weight_before_norm) == before
            and (not require_gain1 or n.fused_gain_center == 1.0)
            and n.variance_size_override is None
            and n.weight.dtype == torch.bfloat16
            and tuple(n.weight.shape) == (size,)
            and n.weight.is_contiguous()
        )

    def _gate_ok(c):
        return (
            isinstance(c, Gate)
            and getattr(c, "_coefficients_ready", False)
            and all(
                isinstance(t, torch.Tensor)
                and t.dtype == torch.float32
                and t.numel() == HID
                and t.is_contiguous()
                for t in (c.alpha, c.beta)
            )
        )

    moe = layer.feed_forward
    checks = [
        (getattr(layer, "is_moe_layer", False), "not moe"),
        (
            moe.router.weight.dtype == torch.float32
            and tuple(moe.router.weight.shape) == (NE, HID)
            and moe.router.weight.is_contiguous(),
            "router",
        ),
        (
            moe.expert_bias.dtype == torch.float32
            and moe.expert_bias.numel() == NE
            and moe.expert_bias.is_contiguous(),
            "expert_bias",
        ),
        (
            moe.top_k == TOPK
            and moe.num_experts == NE
            and not moe.is_sequence_parallel,
            "moe tp",
        ),
        (
            getattr(moe.moe_router, "router_score_normalization", "sigmoid")
            == "sigmoid",
            "router norm",
        ),
        (
            moe.pooler is not None
            and moe.pooler.weight.dtype == torch.bfloat16
            and tuple(moe.pooler.weight.shape) == (PH, HID)
            and moe.pooler.weight.is_contiguous(),
            "pooler",
        ),
        (
            moe.pre_expert_norm is not None
            and _norm_ok(moe.pre_expert_norm, weight=True, before=False, size=PH),
            "pre_expert_norm",
        ),
    ]
    if need_epilogue:
        checks += [
            (
                isinstance(moe.post_expert_norm, MuseSparkRMSNormWithInputScale)
                and _norm_ok(moe.post_expert_norm, weight=True, before=True, size=PH),
                "post_expert_norm",
            ),
            (
                moe.unpooler is not None
                and moe.unpooler.weight.dtype == torch.bfloat16
                and tuple(moe.unpooler.weight.shape) == (HID, PH)
                and moe.unpooler.weight.is_contiguous(),
                "unpooler",
            ),
            (
                isinstance(layer.post_ffn_norm, MuseSparkRMSNormWithInputScale)
                and _norm_ok(
                    layer.post_ffn_norm,
                    weight=True,
                    before=True,
                    size=HID,
                    require_gain1=False,
                ),
                "post_ffn_norm",
            ),
            (_gate_ok(layer.add_ffn), "add_ffn"),
            (
                final_norm is not None
                and _norm_ok(
                    final_norm, weight=True, before=False, size=HID, require_gain1=False
                ),
                "final_norm",
            ),
        ]
    for ok, why in checks:
        if not ok:
            return why
    return None
