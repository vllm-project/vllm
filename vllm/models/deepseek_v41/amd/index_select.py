# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compressor and indexer launches an index layer runs between mono's K1 and K2.

The key and query chains fork onto a side stream inside a FULL graph capture
(as `_forward_csa2_full` does) and run serially otherwise; outputs are
bit-identical either way.
"""

from typing import TYPE_CHECKING

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v41.amd import akr_indexer
from vllm.models.deepseek_v41.amd.ops import mono_on_128_ctas
from vllm.platforms import current_platform
from vllm.utils.multi_stream_utils import execute_in_parallel

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.amd.model import DeepseekV4DecoderLayer


def _side_streams(attn) -> list[torch.cuda.Stream] | None:
    """The layer's side streams during a graph capture; only the MXFP4 indexer
    forks."""
    streams = getattr(attn, "aux_stream_list", None)
    if streams is None or not getattr(attn.indexer.k_cache, "rocm_mxfp4", False):
        return None
    ok = current_platform.enable_multi_stream_overlap(
        streams, get_forward_context().attn_metadata
    )
    return streams if ok else None


def _takes_mxfp8_qr(indexer) -> bool:
    """Whether the indexer's wq_b takes a pre-quantized MXFP8 activation (cached)."""
    taken = getattr(indexer, "_mono_takes_mxfp8_qr", None)
    if taken is None:
        from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input

        taken = takes_rocm_mxfp8_input(indexer.wq_b)
        indexer._mono_takes_mxfp8_qr = taken
    return taken


def _mxfp8_qr(
    qr: torch.Tensor, data: torch.Tensor, scale: torch.Tensor
) -> QuantizedActivation:
    """Wrap K1's MXFP8 qr (row-major E8M0 scales) as a `kMxfp8Dynamic` input."""
    return QuantizedActivation(
        data=data,
        scale=scale,
        orig_dtype=qr.dtype,
        orig_shape=qr.shape,
        quant_key=kMxfp8Dynamic,
    )


def select(
    layer: "DeepseekV4DecoderLayer",
    positions: torch.Tensor,
    normed: torch.Tensor,
    qr: torch.Tensor,
    qx: tuple[torch.Tensor, torch.Tensor] | None = None,
    proj: tuple[torch.Tensor | None, torch.Tensor] | None = None,
) -> None:
    """Compressor and top-k selection of an index layer from K1's `normed` and
    `qr`. `qx` is K1's MXFP8 (data, scale) form of qr, used as wq_b's input;
    `proj`, K1's kv_score and indexer weights (`stages.ixp`), when K1 ran them."""
    attn = layer.attn
    comp, indexer = attn.compressor, attn.indexer
    assert indexer is not None
    rotary = attn.indexer_rotary_emb

    def keys() -> None:
        assert comp is not None  # only index sources run it
        if proj is not None and proj[0] is not None:
            kv_score = proj[0]
        else:
            kv_score = torch.mm(
                normed, comp.fused_wkv_wgate.weight.T, out_dtype=torch.float32
            )
        latent = comp(kv_score, positions, attn.rotary_emb)
        indexer._produce_k(latent, positions, rotary)

    q_in = qr
    if qx is not None and _takes_mxfp8_qr(indexer):
        q_in = _mxfp8_qr(qr, *qx)

    def queries():
        weights = None if proj is None else proj[1]
        return indexer.forward_q(q_in, None, weights, positions, rotary, normed)

    if comp is None:
        out = queries()
    else:
        streams = _side_streams(attn)
        _, (out,) = execute_in_parallel(
            keys,
            [queries],
            attn.ln_events[0] if streams else None,
            attn.ln_events[1:2] if streams else [None],
            streams and streams[:1],
            enable=streams is not None,
            default_first=True,
        )
    q, q_scale, weights = out
    assert weights is not None
    if mono_on_128_ctas() and attn.akr is not None:
        # amd_kernels route `indexer`: scores and top-k in one launch
        served = not akr_indexer.dispatch(attn, q, q_scale, weights)
        attn.akr.ragged_fresh = False  # its slot lists: K2 reads the positions
        if served:
            return
    indexer.indexer_op(
        normed, (q, q_scale) if q_scale is not None else q, None, weights
    )
