# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    from vllm.model_executor.layers.fused_moe.experts.lora_context import (
        MoELoRAContext,
    )


class LoRADispatchMixin:
    """Prepare/finalize that sends each token's LoRA id with its dispatch.

    FusedMoEWithLoRA.set_mapping() sets the context; prepare() writes the
    dispatched ids back to it so the experts see the mapping of the tokens
    this rank received.
    """

    _lora_context: "MoELoRAContext | None" = None

    def set_lora_context(self, ctx: "MoELoRAContext") -> None:
        self._lora_context = ctx

    def _token_lora_ids(self, num_tokens: int) -> torch.Tensor | None:
        # int32, as moe_lora_align_block_size expects.
        if self._lora_context is None:
            return None
        punica_wrapper = cast("PunicaWrapperGPU", self._lora_context.punica_wrapper)
        return punica_wrapper.token_mapping_meta.token_lora_mapping[:num_tokens]

    def _set_dispatched_lora_ids(self, lora_ids: torch.Tensor) -> None:
        assert self._lora_context is not None
        self._lora_context.local_token_lora_mapping = lora_ids
