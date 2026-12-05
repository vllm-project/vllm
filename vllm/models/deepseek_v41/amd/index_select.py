# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compressor and indexer launches an index layer runs between mono's K1
and K2 (`select`).

An index source's work is two independent chains on K1's outputs: the keys
(compressor, the main cache rows, the indexer's key store) read `normed`, and
the queries (`weights_proj`, `wq_b`, the query quantizer) read `normed` and
`qr`. Inside a FULL graph capture the query chain forks onto a side stream, so
the chains become parallel graph branches that join before the indexer op, as
vLLM's own CSA forward does (`DeepseekV41ROCMAiterMLAAttention.
_forward_csa2_full`). Elsewhere, and where a layer has no side streams, they
run one after the other. Every kernel and its inputs are those of the serial
order, so the outputs are bit-identical.
"""

from typing import TYPE_CHECKING

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform
from vllm.utils.multi_stream_utils import execute_in_parallel

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.amd.model import DeepseekV4DecoderLayer


def _side_streams(attn) -> list[torch.cuda.Stream] | None:
    """The layer's side streams when this launch is a graph capture, where a
    fork and join are static graph edges. Only the MXFP4 indexer (CDNA4)
    forks."""
    streams = getattr(attn, "aux_stream_list", None)
    if streams is None or not getattr(attn.indexer.k_cache, "rocm_mxfp4", False):
        return None
    ok = current_platform.enable_multi_stream_overlap(
        streams, get_forward_context().attn_metadata
    )
    return streams if ok else None


def _takes_mxfp8_qr(indexer) -> bool:
    """Whether the indexer's wq_b reads a pre-quantized MXFP8 activation with
    row-major E8M0 scales as is (decided once, as the model is built)."""
    taken = getattr(indexer, "_mono_takes_mxfp8_qr", None)
    if taken is None:
        from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input

        taken = takes_rocm_mxfp8_input(indexer.wq_b)
        indexer._mono_takes_mxfp8_qr = taken
    return taken


def _mxfp8_qr(
    qr: torch.Tensor, data: torch.Tensor, scale: torch.Tensor
) -> QuantizedActivation:
    """K1's MXFP8 qr as the activation the indexer's wq_b takes pre-quantized
    (row-major E8M0 scales, the layout of `kMxfp8Dynamic`)."""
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
) -> None:
    """An index layer's compressor and top-k selection from K1's normed input
    and bf16 qr: `_forward_csa2_full` / `_forward_csa2_reindex` and the indexer
    op. An index source writes its keys (`keys`); every index layer scores
    with its queries (`queries`). `qx` is K1's MXFP8 form of qr (e4m3 data and
    row-major E8M0 bytes, the bytes of the indexer wq_b's own input
    quantization): the projection takes it as its input, as vLLM's CSA forward
    hands it the fused norm and quant kernel's."""
    attn = layer.attn
    comp, indexer = attn.compressor, attn.indexer
    assert indexer is not None
    rotary = attn.indexer_rotary_emb

    def keys() -> None:
        assert comp is not None  # only index sources run it
        kv_score = torch.mm(
            normed, comp.fused_wkv_wgate.weight.T, out_dtype=torch.float32
        )
        latent = comp(kv_score, positions, attn.rotary_emb)
        indexer._produce_k(latent, positions, rotary)

    q_in = qr
    if qx is not None and _takes_mxfp8_qr(indexer):
        q_in = _mxfp8_qr(qr, *qx)

    def queries():
        weights, _ = indexer.weights_proj(normed)
        return indexer.forward_q(q_in, None, weights, positions, rotary)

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
    indexer.indexer_op(
        normed, (q, q_scale) if q_scale is not None else q, None, weights
    )
