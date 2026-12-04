# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state of Nemotron-H."""

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.solospec.carry import SoloSpecCarry


class NemotronHModelState(MambaHybridModelState):
    """Mamba-hybrid model state that hosts the add-ons of speculators.

    With the SoloSpec speculator and a carry (`carry_top_k > 0` in the
    adapter's settings), `solospec` takes the top k of the target's logits of
    each step. Without add-ons every hook is the parent's.
    """

    solospec: "SoloSpecCarry | None" = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        speculative_config = vllm_config.speculative_config
        if speculative_config is not None and speculative_config.method == "solospec":
            # Imported here: the SoloSpec code is imported only when it is used.
            from vllm.v1.worker.gpu.spec_decode.solospec.carry import SoloSpecCarry

            settings = speculative_config.speculator_config.settings  # type: ignore[attr-defined]
            if settings.carry_top_k > 0:
                self.solospec = SoloSpecCarry(
                    settings.carry_top_k,
                    settings.mask_token_id,
                    settings.carry_last_verify_row,
                    vllm_config.scheduler_config.max_num_seqs,
                    speculative_config.num_speculative_tokens,
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    vllm_config.model_config.get_vocab_size(),
                    device,
                )

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The parent's logits. The SoloSpec carry reads them first, before
        the sampler's token masks or a grammar change them in place."""
        logits = super().compute_sample_logits(hidden_states)
        if self.solospec is not None:
            self.solospec.observe(logits)
        return logits
