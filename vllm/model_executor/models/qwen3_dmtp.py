# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMTP draft: a DFlash2 block drafter whose first proposal comes from the
target's native MTP layer.

The draft sees [A, T1, MASK x 6] where A is the last emitted token and T1 is the
native MTP proposal. The MTP hidden state that predicted T1 is passed through a
learned rank-256 residual and added to T1's input embedding only.

Checkpoint conventions (matching the reference SGLang runtime):
- only `hidden_norm` (the context projection norm) uses a zero-centered gamma;
  every other norm is a plain RMSNorm,
- the grouped-conv `base_kernel` already contains the identity tap,
- RoPE is NeoX-style on 25% of the head dim with theta 1e7.
"""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.dmtp.config import (
    DMTP_BLOCK_SIZE,
    DMTPSpeculatorConfig,
)

from .qwen3_dflash2 import DFlash2Qwen3ForCausalLM, DFlash2Qwen3Model


class MTPT1Residual(nn.Module):
    """E(T1) += W_up act(W_down RMS(h_MTP)); the RMS has no learned gain.

    `activation` is the checkpoint's `dflash_config.mtp_prefix_activation`:
    `silu` for the Qwen3.6 export, `none` for the linear low-rank residual of
    the Qwen3.8 export.
    """

    ACTS = {"silu": F.silu, "none": lambda x: x}

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        eps: float,
        dtype: torch.dtype,
        activation: str = "silu",
    ):
        super().__init__()
        if activation not in self.ACTS:
            raise ValueError(f"Unsupported MTP T1 residual activation {activation!r}.")
        self.eps = eps
        self.act = self.ACTS[activation]
        self.down = nn.Linear(hidden_size, rank, bias=False, dtype=dtype)
        self.up = nn.Linear(rank, hidden_size, bias=False, dtype=dtype)

    def forward(self, mtp_hidden: torch.Tensor) -> torch.Tensor:
        hidden = mtp_hidden.float()
        normalized = hidden * torch.rsqrt(
            hidden.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return self.up(self.act(self.down(normalized.to(self.down.weight.dtype))))


class DMTPQwen3Model(DFlash2Qwen3Model):
    def __init__(
        self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix: str = ""
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        draft_config = self.config.dflash_config
        self.mtp_prefix_conditioner = MTPT1Residual(
            self.config.hidden_size,
            int(draft_config["mtp_prefix_rank"]),
            float(draft_config.get("mtp_prefix_eps", 1e-6)),
            vllm_config.model_config.dtype,
            str(draft_config.get("mtp_prefix_activation") or "silu"),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        # A silently missing conditioner tensor would serve the residual as
        # whatever the module was initialized with, so fail instead.
        required = {
            name
            for name, _ in self.named_parameters()
            if "mtp_prefix_conditioner" in name
        }
        if missing := required - loaded:
            raise ValueError(f"DMTP T1 residual weights missing: {sorted(missing)}")
        if self.config.dflash_config.get("hidden_norm_zero_centered_gamma", False):
            # x * rsqrt(mean(x^2)) * (1 + w): fold the 1 in so the plain RMSNorm
            # kernels (and the fused context-KV path aliasing this weight) match.
            with torch.no_grad():
                weight = self.hidden_norm.weight
                weight.copy_((weight.float() + 1.0).to(weight.dtype))
        return loaded


class DMTPQwen3ForCausalLM(DFlash2Qwen3ForCausalLM):
    speculator_config_class = DMTPSpeculatorConfig

    model_cls = DMTPQwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        spec = vllm_config.speculative_config
        if spec is None or spec.custom_method != "dmtp":
            raise ValueError("A DMTP draft requires speculative method 'dmtp'.")
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def embed_dmtp_inputs(
        self, input_ids: torch.Tensor, mtp_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Embed [A, T1, MASK x 6] rows, adding the MTP residual at slot 1.

        input_ids: [num_tokens] laid out in blocks of DMTP_BLOCK_SIZE;
        mtp_hidden: [num_tokens // DMTP_BLOCK_SIZE, hidden].
        """
        embeds = self.model.embed_input_ids(input_ids).view(
            -1, DMTP_BLOCK_SIZE, self.config.hidden_size
        )
        residual = self.model.mtp_prefix_conditioner(mtp_hidden)
        slot = int(self.config.dflash_config.get("mtp_t1_input_slot", 1))
        embeds[:, slot] += residual.to(embeds.dtype)
        return embeds.view(-1, self.config.hidden_size)


EntryClass = DMTPQwen3ForCausalLM
