# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram WKV ahead of the decoder layers.

With host-offloaded tables, `Engram` looks up its rows on a prefetch stream
before the decoder layers. The rest of the WKV chain (head all-gather, MXFP8
quantize, column-parallel GEMM, output all-gather) reads only those rows, so
for decode steps `EngramPrefetch` runs it on a side stream right after each
layer's lookup, and the layer only waits for it before the fused post
kernel. The kernels, inputs and collectives are those of `Engram.forward`.

The chain issues TP collectives on the side stream, so whether a step starts it
depends only on the step's rows, which every TP rank shares.
"""

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
)
from vllm.models.deepseek_v41.common.engram import (
    Engram,
    engram_gated_update,
)

logger = init_logger(__name__)


def prefetchable(engram: Engram) -> bool:
    """Whether `engram`'s WKV can run ahead: host-offloaded, TP-only tables
    and a CuTe DSL MXFP8 WKV (FlashInfer's CUTLASS MXFP8 GEMM shares one
    process-wide workspace with GEMMs on other streams)."""
    kernel = getattr(getattr(engram.wkv, "quant_method", None), "kernel", None)
    return (
        engram._prefetch_stream is not None
        and engram._prefetch_done is not None
        and engram._batch is None
        and engram.embed_tokens.dp_size == 1
        and not engram.use_sequence_parallel
        and isinstance(kernel, FlashInferCutedslMxfp8LinearKernel)
    )


class EngramPrefetch:
    """The WKV chains of a decode step's Engram layers, on one side stream."""

    def __init__(self, engrams: list[Engram], max_rows: int) -> None:
        self.stream = torch.cuda.Stream()
        self._buffers: dict[Engram, tuple[torch.Tensor, torch.cuda.Event]] = {
            engram: (
                torch.empty(
                    max_rows,
                    (engram.hc_mult + 1) * engram.dim,
                    dtype=torch.bfloat16,
                    device=engram.q_weight.device,
                ),
                torch.cuda.Event(),
            )
            for engram in engrams
            if prefetchable(engram)
        }
        # Started chains no layer has waited for yet.
        self._pending: set[Engram] = set()
        if self._buffers:
            logger.info_once(
                "Engram WKV runs ahead of the decoder layers for decode steps of "
                "up to %d rows.",
                max_rows,
            )

    def start(self, num_tokens: int) -> None:
        """Start every layer's WKV chain once its lookup is done."""
        stream = self.stream
        for engram, (out, done) in self._buffers.items():
            assert engram._prefetch_done is not None
            stream.wait_event(engram._prefetch_done)
            with torch.cuda.stream(stream):
                heads = engram.staged_rows[:num_tokens]
                if engram.embed_tokens.tp_size > 1:
                    heads = tensor_model_parallel_all_gather(heads, dim=1)
                kv = engram.wkv(heads[:, : engram.embed_tokens.n_hash_cols].flatten(-2))
                # Temporaries stay on this stream; only the persistent output
                # reaches the consumer, after the event below.
                out[:num_tokens].copy_(kv)
            done.record(stream)
            self._pending.add(engram)

    def join(self) -> None:
        """Make the current stream wait for every chain no layer waited for."""
        if self._pending:
            torch.cuda.current_stream().wait_stream(self.stream)
            self._pending.clear()

    def forward(
        self,
        engram: Engram,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """`engram(hidden_states, hash_ids, token_mask)`, on the WKV started
        ahead when there is one."""
        if engram not in self._pending:
            return engram(hidden_states, hash_ids, token_mask)
        self._pending.remove(engram)
        out, done = self._buffers[engram]
        torch.cuda.current_stream().wait_event(done)

        num_tokens, hc_mult, _ = hidden_states.shape
        assert hash_ids.shape[0] == num_tokens and hc_mult == engram.hc_mult
        assert token_mask is None or token_mask.shape == (num_tokens,)
        return engram_gated_update(
            hidden_states,
            out[:num_tokens],
            engram.q_weight,
            engram.k_weight,
            engram.eps,
            engram.clamp_value,
            token_mask,
        )
