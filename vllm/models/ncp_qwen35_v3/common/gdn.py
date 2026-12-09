# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream-routed Gated Delta Network layer for both text and concept clocks.

Purpose and Design
------------------
Each GDN layer inherits state shapes, checkpoint alignment, recurrence kernels,
and output gating from ``QwenGatedDeltaNetAttention``. Unlike single-stream GDN,
MUDD routes three normalized input streams ``[3, rows, hidden]`` into the input
projections: stream 0 (query stream) drives query, output gate, and decay
parameters (``beta``, ``alpha``); stream 1 drives key; stream 2 drives value.
After checkpoint loading, ``fold_absorbed()`` packs the three stream-0 weight
blocks (``query``, ``gate``, ``ba``) followed by ``key`` and ``value`` into one
contiguous buffer in place, reducing the five per-stream projections to three
GEMMs with zero extra device memory.

Public Classes
--------------
- ``NCPGatedDeltaNet(config, vllm_config, prefix="", concept_clock=False)``:
  - Interface:
    - ``fold_absorbed() -> None``: Packs ``in_proj_qkvz`` and ``in_proj_ba``
      into stream-grouped order ``[query, gate, ba, key, value]``.
    - ``get_attn_backend() -> type[AttentionBackend]``: Returns
      ``NCPConceptGDNBackend`` on the concept clock and the inherited text-clock
      GDN backend otherwise.
    - ``forward(streams: torch.Tensor) -> torch.Tensor``: Takes
      ``[3, rows, hidden]`` normalized query/key/value streams and returns
      ``[rows, hidden]``.
  - Principles:
    - Output RMS norm uses ``effective_gamma_loader`` to add back the
      zero-centered unit offset at load time.
    - Concept-clock and text-clock GDN layers use distinct backend classes so
      their per-step metadata remains isolated by clock.
  - Usage::

      layer = NCPGatedDeltaNet(config, vllm_config, prefix=prefix, concept_clock=True)
      # after loading weights:
      layer.fold_absorbed()
      out = layer(normed_streams)
"""

import torch
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
    _encode_layer_name,
)

from ..nvidia.concept_gdn import NCPConceptGDNBackend
from .config import NCPQwen35V3Config
from .mudd import effective_gamma_loader


class NCPGatedDeltaNet(QwenGatedDeltaNetAttention):
    def __init__(
        self,
        config: NCPQwen35V3Config,
        vllm_config: VllmConfig,
        prefix: str = "",
        concept_clock: bool = False,
    ) -> None:
        super().__init__(config=config, vllm_config=vllm_config, prefix=prefix)
        self.concept_clock = concept_clock
        self.norm.weight.weight_loader = effective_gamma_loader
        self.narrow = self.key_dim // self.tp_size
        self.wide = self.value_dim // self.tp_size
        self._ba_width = 0
        self._q_gate_ba_end = 0
        self._k_end = 0
        self._folded = False

    def get_attn_backend(self):
        if self.concept_clock:
            return NCPConceptGDNBackend
        return super().get_attn_backend()

    def fold_absorbed(self) -> None:
        if self._folded:
            return
        weight = self.in_proj_qkvz.weight.data
        ba = self.in_proj_ba.weight.data
        pair = 2 * self.narrow
        query_w, key_w = weight[:pair].split(self.narrow)
        value_w, gate_w = weight[pair:].split(self.wide)
        packed = torch.cat((query_w, gate_w, ba, key_w, value_w), dim=0).contiguous()
        self._ba_width = ba.shape[0]
        self._q_gate_ba_end = self.narrow + self.wide + self._ba_width
        self._k_end = self._q_gate_ba_end + self.narrow
        self.in_proj_qkvz.weight.data = packed
        self.in_proj_ba.weight.data = packed.new_empty(0)
        self._folded = True

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        if not self._folded:
            raise RuntimeError(
                f"{self.prefix} weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )
        weight = self.in_proj_qkvz.weight
        q_gate_ba = F.linear(streams[0], weight[: self._q_gate_ba_end])
        q, gate, decay = q_gate_ba.split(
            (self.narrow, self.wide, self._ba_width), dim=-1
        )
        k = F.linear(streams[1], weight[self._q_gate_ba_end : self._k_end])
        v = F.linear(streams[2], weight[self._k_end :])
        mixed_qkv = torch.cat((q, k, v), dim=-1)
        beta, alpha = self.split_ba(decay)
        gate = gate.reshape(gate.size(0), -1, self.head_v_dim)

        core_out = torch.zeros(
            (streams.size(1), self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=streams.dtype,
            device=streams.device,
        )
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            beta.contiguous(),
            alpha.contiguous(),
            core_out,
            layer_name=_encode_layer_name(self.prefix),
        )
        return self._output_projection(core_out, gate)
