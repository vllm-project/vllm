# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state of Nemotron-H."""

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.solospec.carry import SoloSpecCarry
    from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import TreeVerifyState


class NemotronHModelState(MambaHybridModelState):
    """Mamba-hybrid model state that hosts the add-ons of speculators.

    With the SoloSpec speculator and a carry (`carry_top_k > 0` in the
    adapter's settings), `solospec` takes the top k of the target's logits of
    each step. When the speculator proposes draft trees
    (`speculator_config.proposes_draft_trees`), `tree_verify` owns the draft
    tree of the step in flight and the hooks below hand it the step. Without
    add-ons every hook is the parent's.
    """

    solospec: "SoloSpecCarry | None" = None
    tree_verify: "TreeVerifyState | None" = None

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
        if (
            speculative_config is not None
            and speculative_config.speculator_config.proposes_draft_trees
        ):
            # Imported here: the tree-verification code is imported only when
            # it is used.
            from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import (
                TreeVerifyState,
            )

            # The Mamba fields are those of the text config: the model config
            # itself for the plain model, its `text_config` for the VL wrapper.
            conv_kernel = vllm_config.model_config.hf_text_config.conv_kernel
            self.tree_verify = TreeVerifyState(
                vllm_config, model, device, conv_history=conv_kernel - 1
            )

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The parent's logits. The SoloSpec carry reads them first, before
        the sampler's token masks or a grammar change them in place."""
        logits = super().compute_sample_logits(hidden_states)
        if self.solospec is not None:
            self.solospec.observe(logits)
        return logits

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        if self.tree_verify is None:
            return super().custom_sampler(sampler)
        return self.tree_verify.custom_sampler(sampler)

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self.tree_verify is not None:
            self.tree_verify.initialize_kv_cache(kv_cache_config)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if self.tree_verify is not None:
            self.tree_verify.record_step(input_batch, attn_metadata)
        return attn_metadata

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        # The parent reads the state slot of the accepted position, so the
        # accepted path is first moved to where a chain verify leaves it.
        if self.tree_verify is not None:
            self.tree_verify.commit_step()
        super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
