# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed KDA projection mirrors for EP48 hybrid NVFP4 verification."""

import hashlib
import os
from functools import cache
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger

from ..logits_shapes import small_seats

logger = init_logger(__name__)
_K, _N, _PAD = 7168, 6288, 6400


@cache
def b32_requests(q):
    """Request counts `K31_HYB_KDA_B32` adds at `q` rows per request, on a build whose
    TP8 post kernels take the rows."""
    if not envs.K31_HYB_KDA_B32:
        return ()
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

    first = getattr(torch.ops._C, "kimi_k3_tp8_min_rows", lambda: 129)()
    limit = getattr(torch.ops._C, "kimi_k3_tp8_max_rows", lambda: 0)()
    if limit < 256:
        logger.warning(
            "K31_HYB_KDA_B32 is ignored: this vLLM build limits the TP8 direct "
            "residual to 128 rows"
        )
        return ()
    seats = small_seats(q - 1) + ((24, 32, 48) if q == 6 else (32,))
    return tuple(b for b in seats if first <= b * q <= limit)


def panel_rows(q):
    # Skip the narrower projection tactics and batches above the tested range.
    first = {6: 6, 8: 5}.get(q, 17)
    # The two-CTA tiles run in one wave up to 256 rows.
    wide = tuple(b for b in b32_requests(q) if 16 < b <= 256 // q)
    return tuple(b * q for b in (*range(first, 17), *wide))


def _pack(dst, weight):
    # Fill the mirror directly, including 112 zero-padded rows in cluster 24.
    # Never mutate the logical [K,N] weight shared with prefill and other graphs.
    panels = dst.view(torch.uint8).view(25, 56, 256, 128).transpose(1, 2)
    src = weight.t().view(torch.uint8).view(_N, 56, 128)
    panels[:-1].copy_(src[:6144].view(24, 256, 56, 128))
    panels[-1, :144].copy_(src[6144:])
    panels[-1, 144:].zero_()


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
        and sf.shape == (_PAD * 224,)
        and sf.is_contiguous()
        and sf.data_ptr() % 16 == 0
    )


class PanelProjection:
    def __init__(self, linear, rows, q, compiled):
        self.linear = linear
        self.q, self.rows = q, rows
        self.gemm, self.alpha = compiled
        self.scan_gemms = {}
        self.scale = linear.weight_scale
        # Two-CTA tiles (B32) read the logical weight.
        self.packed = all(r <= 128 for r in rows)
        if not self.packed:
            self.mirror = linear.weight.t()
            return
        self.mirror = linear.weight.new_empty((_PAD, _K))
        _pack(self.mirror, linear.weight)

    def refresh(self):
        # Captures retain both pointers. The model loader refills scales in place.
        if (
            not _supported(self.linear, self.mirror.device)
            or self.linear.weight_scale.data_ptr() != self.scale.data_ptr()
        ):
            raise RuntimeError("KDA panel reload requires graph recapture")
        if self.packed:
            _pack(self.mirror, self.linear.weight)

    def run(self, qa, q, rows, *, paired=False, partial=False):
        if qa is None or q != self.q or rows not in self.rows:
            return None
        a, sf = qa.data, qa.scale
        if not (
            qa.orig_dtype == torch.bfloat16
            and qa.orig_shape == (rows, _K)
            and a.device == self.mirror.device == sf.device
            and a.shape == (rows, _K)
            and a.dtype == torch.float8_e4m3fn
            and a.is_contiguous()
            and sf.shape == ((rows + 127) // 128 * 128 * 224,)
            and sf.dtype == torch.uint8
            and sf.is_contiguous()
            and (a.data_ptr() | sf.data_ptr()) % 16 == 0
        ):
            return None
        y = a.new_empty((rows, _N), dtype=torch.bfloat16)
        gemm = self.gemm
        if paired:
            gemm = self.scan_gemms.get((rows, partial), gemm)
        gemm(
            a,
            self.mirror[:_N],
            y,
            (rows + 127) // 128,
            50,
            56,
            sf.data_ptr(),
            self.scale.data_ptr(),
            self.alpha,
        )
        return y


def _pinned():
    # The coordinate view depends on the private FlashInfer kernel contract.
    from flashinfer.gemm import gemm_base as gb
    from flashinfer.gemm.kernels import (
        dense_blockscaled_gemm_sm100 as dense,
        dense_blockscaled_gemm_sm100_common as common,
    )

    return all(
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == expected
        for module, expected in (
            (gb, "e67752b3f4a290c062d7a91c032837d13e4dcce19fa7caef83a001b74a6ed818"),
            (dense, "1d4518fba16bd2f9a04b667ed36235b07ba50f0684d190dceb9e3db57f25191a"),
            (common, "fe37095a053c5c49d4c14ce29fc8adef894507a40c51e8efcabbeb4e4f2dd82c"),
        )
    )


def bind_panels(runtime, rows):
    from vllm.model_executor.kernels.linear.mxfp8 import flashinfer as fi

    device = runtime.device
    if (
        os.getenv("K31_PF_K3") == "1"
        or os.getenv("VLLM_PD_ROLE") == "prefill"
        or os.getenv("K31_MXFP8_TACTICS", fi._K31_HYB_DEFAULT) != "1"
        or os.getenv("K31_MXFP8_TACTICS_HYB", fi._K31_HYB_DEFAULT) != "1"
        or torch.cuda.get_device_properties(device).multi_processor_count != 152
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    layers = [a for a in runtime.attention.values() if a.kind == "kda"]
    if len(layers) != 69 or not all(
        a.input_quant_rows and _supported(a.projection.mx, device) for a in layers
    ):
        return
    wide = max(rows) > 128
    size = 0 if wide else len(layers) * _PAD * _K
    if torch.cuda.mem_get_info(device)[0] < size + (1 << 30):
        logger.info("Keeping dense KDA projections due to device memory headroom")
        return
    try:
        if not _pinned():
            logger.warning("Keeping dense KDA projections for this FlashInfer version")
            return
        if wide:
            from ..cutedsl.kda.qin_scan import compile_wide as compile_gemm
        else:
            from ..cutedsl.kda.qin_gemm import compile_gemm

        compiled = compile_gemm(device)
        mirrors = [
            PanelProjection(
                a.projection.mx,
                frozenset(rows).intersection(a.input_quant_rows),
                runtime.q,
                compiled,
            )
            for a in layers
        ]
    except (ImportError, OSError, torch.cuda.OutOfMemoryError):
        logger.warning("Cannot prepare KDA panel mirrors", exc_info=True)
        return
    for attention, panel in zip(layers, mirrors):
        attention.panel = panel
    logger.info("KDA MXFP8 panel mirrors: %d bytes, rows %s", size, rows)


# Trigger at the incoming wait (True) or before the TMA drain (False).
# EP48 k7 uses the ordinary reduction at B6–8, direct post at B9–16
# and a full sum at every block writer. These paths were timed separately.
_SCAN_START = {m: m >= 120 for m in range(48, 129, 8)}
_STOCK_OUTPUT_ROWS = (48, 56, 64, 72, 80, 88)

# k5 uses ordinary reduction even at rows with a direct WF scan owner.
_K5_START = {
    36: False,
    42: False,
    48: False,
    54: False,
    60: False,
    66: False,
    72: True,
    78: False,
    84: False,
    90: True,
    96: True,
}
_K5_WRITER_START = _K5_START
_K5_ROWS = tuple(sorted(_K5_START.keys() | _K5_WRITER_START.keys()))


def partial_scan(q, rows, writer):
    """Whether the scan at `rows` feeds a post kernel that owns the reduction."""
    small = rows <= 128 and rows // q in b32_requests(q)
    return not writer and (small or (q == 8 and rows >= 72))


def bind_scan_panels(layers, rows, device, *, post_rows=()):
    """Keep the stock panel for any unmeasured scan or reduction path."""
    try:
        from ..cutedsl.kda.qin_scan import compile_gemm

        compiled = {}
        for a in layers:
            panel = a.panel
            if panel is None or panel.q not in (6, 8):
                continue
            writer = a.layer.is_block_write_layer
            k5 = panel.q == 6
            starts = (_K5_WRITER_START if writer else _K5_START) if k5 else _SCAN_START
            for m in rows:
                if m not in starts or m not in panel.rows:
                    continue
                if m not in a.paired_outputs and not (k5 and m in a.paired_direct_rows):
                    continue
                # k7 B7 supports both quantized and plain residuals.
                if not writer and (k5 or (m < 72 and m != 56)):
                    quant = m in ((72, 84, 96) if k5 else (48, 64))
                    quant = quant or m // panel.q in b32_requests(panel.q)
                    if quant != (m in post_rows):
                        continue
                start = starts[m]
                if start not in compiled:
                    compiled[start], _ = compile_gemm(device, at_start=start)
                partial = partial_scan(panel.q, m, writer)
                panel.scan_gemms[m, partial] = compiled[start]
    except (ImportError, OSError, torch.cuda.OutOfMemoryError):
        logger.warning("Cannot prepare early KDA scan launches", exc_info=True)
