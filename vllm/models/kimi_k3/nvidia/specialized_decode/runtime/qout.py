# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlap immutable KDA output weights with the paired verify scan."""

import os

import torch

from vllm.logger import init_logger

from .qin import b32_requests, partial_scan

logger = init_logger(__name__)
_K, _N = 1536, 7168
# The original k7 output widths bind their input trigger only after
# output compilation. The added widths require a paired input first.
_ROWS = (96, 104, 112, 120, 128)
_PREFIX = {
    6: {90: 4, 96: 4, 144: 8, 192: 8, 288: 6},
    8: {72: 8, 80: 8, 88: 4, 96: 4, 104: 8, 112: 8, 120: 8, 128: 8, 256: 8},
}
# Rows whose projection sends its columns straight to their TP8 owners.
COLUMN_ROWS = {6: (144, 192, 288), 8: (128, 256)}


def small_rows(q):
    return tuple(b * q for b in b32_requests(q) if b * q <= 128)


def prefixes(q):
    return {**_PREFIX[q], **dict.fromkeys(small_rows(q), 8)}


def _supported(linear, device):
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutedslMxfp8LinearKernel,
    )

    w, sf = linear.weight, linear.weight_scale
    return (
        isinstance(linear.quant_method.kernel, FlashInferCutedslMxfp8LinearKernel)
        and not getattr(linear, "dep_decode", False)
        and getattr(linear, "bias", None) is None
        and linear.output_size_per_partition == _N
        and w.device == sf.device == device
        and w.dtype == torch.float8_e4m3fn
        and w.shape == (_K, _N)
        and w.stride() == (1, _K)
        and sf.dtype == torch.uint8
        and sf.shape == (_N * 48,)
        and sf.is_contiguous()
        and (w.data_ptr() | sf.data_ptr()) % 16 == 0
    )


class EarlyOutput:
    def __init__(self, linear, compiled, q):
        self.q = q
        self.linear = linear
        self.compiled = compiled

    def __call__(self, qa, out, *, columns=None):
        rows = out.shape[0]
        if rows not in self.compiled:
            return None
        a, sf = qa.data, qa.scale
        if not (
            qa.orig_dtype == torch.bfloat16
            and qa.orig_shape == a.shape == (rows, _K)
            and a.dtype == torch.float8_e4m3fn
            and a.is_contiguous()
            and sf.shape == ((rows + 127) // 128 * 128 * 48,)
            and sf.dtype == torch.uint8
            and sf.is_contiguous()
            and out.shape == (rows, _N)
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and a.device == sf.device == out.device
            and (a.data_ptr() | sf.data_ptr() | out.data_ptr()) % 16 == 0
            and _supported(self.linear, out.device)
        ):
            return None
        return self.gemm(a, sf, out, columns=columns)

    def gemm(self, a, sf, out, *, columns=None):
        if columns is None:
            gemm, alpha = self.compiled[a.shape[0]]
        else:
            gemm, alpha = columns
            if (
                a.shape[0] not in COLUMN_ROWS[self.q] + small_rows(self.q)
                or alpha.shape != (10,)
                or alpha.dtype != torch.int64
                or not alpha.is_contiguous()
            ):
                raise RuntimeError("Invalid TP8 column projection")

        if alpha.device != out.device:
            return None
        gemm(
            a,
            self.linear.weight.t(),
            out,
            (a.shape[0] + 127) // 128,
            56,
            12,
            sf.data_ptr(),
            self.linear.weight_scale.data_ptr(),
            alpha,
        )
        return out


def _paired_input_owner(a, q, m):
    # These widths were measured with the paired input trigger.
    # For k5 the trigger also checks the post-quantized residual path.
    if a.panel is None or a.panel.q != q:
        return False
    partial = partial_scan(q, m, a.layer.is_block_write_layer)
    if (m, partial) not in a.panel.scan_gemms:
        return False
    if q == 6 and m == 96 and m not in a.paired_outputs:
        return m in a.paired_direct_rows and m in a.ax09
    return m in a.paired_outputs and (q == 8 or m not in a.ax09)


def _site_gemms(layer, compiled):
    # At k7 B9 only the direct path won. Leave writers and all possible
    # snapshot sites on the stock projection even when a tap is disabled.
    from .prefix_snapshot import SITES

    if 72 in compiled and (layer.is_block_write_layer or layer.layer_idx in SITES):
        return {m: gemm for m, gemm in compiled.items() if m != 72}
    return compiled


def bind_outputs(runtime):
    from .hybrid import _NOPAD, _ep48_nvfp4_rows
    from .qin import (
        _K5_ROWS,
        _STOCK_OUTPUT_ROWS,
        _pinned,
        bind_scan_panels,
    )

    layers = [a for a in runtime.attention.values() if a.kind == "kda"]
    for a in layers:
        a.early_output = None
        if a.panel is not None:
            a.panel.scan_gemms.clear()
    if runtime.q not in (6, 8) or len(layers) != 69:
        return
    k5 = runtime.q == 6
    candidates = _K5_ROWS if k5 else _STOCK_OUTPUT_ROWS + _ROWS
    candidates += tuple(b * runtime.q for b in b32_requests(runtime.q))
    candidates = tuple(dict.fromkeys(candidates))
    rows = tuple(
        m
        for m in _ep48_nvfp4_rows(runtime, candidates)
        if all(
            m in a.paired_outputs or (k5 and m in a.paired_direct_rows) for a in layers
        )
    )
    if not rows:
        return

    from vllm.model_executor.kernels.linear.mxfp8 import flashinfer as fi

    device = runtime.device
    if (
        os.getenv("K31_PF_K3") == "1"
        or os.getenv("VLLM_PD_ROLE") == "prefill"
        or os.getenv("K31_MXFP8_TACTICS", fi._K31_HYB_DEFAULT) != "1"
        or os.getenv("K31_MXFP8_TACTICS_HYB", fi._K31_HYB_DEFAULT) != "1"
        or torch.cuda.get_device_properties(device).multi_processor_count != 152
        or torch.cuda.is_current_stream_capturing()
        or not all(_supported(a.output.mx, device) for a in layers)
    ):
        return
    try:
        if not _pinned():
            return
        if k5:
            # Input scheduling stays available if the output compiler fails.
            post = runtime.hybrid.post_quant_rows
            if not _NOPAD:
                post = tuple(m for m in post if m % 8 == 0)
            bind_scan_panels(layers, rows, device, post_rows=post)
        else:
            stock = tuple(m for m in rows if m in _STOCK_OUTPUT_ROWS)
            if stock:
                bind_scan_panels(
                    layers, stock, device, post_rows=runtime.hybrid.post_quant_rows
                )
        stages = prefixes(runtime.q)
        rows = tuple(
            m
            for m in rows
            if m in stages
            and (
                m > 128
                or (not k5 and m in _ROWS)
                or all(_paired_input_owner(a, runtime.q, m) for a in layers)
            )
        )
        if not rows:
            return
        from ..cutedsl.kda.qout_gemm import compile_gemm

        shapes = {m: (stages[m], (m + 127) // 128) for m in rows}
        by_shape = {
            s: compile_gemm(device, stages=s[0], blocks=s[1])
            for s in sorted(set(shapes.values()))
        }
        compiled = {m: by_shape[shapes[m]] for m in rows}
    except (ImportError, OSError, torch.cuda.OutOfMemoryError):
        logger.warning("Keeping stock KDA output projections", exc_info=True)
        return
    for a in layers:
        kernels = _site_gemms(a.layer, compiled)
        if kernels:
            a.early_output = EarlyOutput(a.output.mx, kernels, runtime.q)
    # Keep the k7 B12–16 input trigger independent of prefix length.
    rows = tuple(m for m in rows if not k5 and m in _ROWS)
    if rows:
        bind_scan_panels(layers, rows, device)
