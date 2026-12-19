# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedConfig

from vllm.config.lora import LoRAConfig
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform

from .base import BaseLayerWithLoRA
from .utils import _get_lora_device


class VocabParallelEmbeddingWithLoRA(BaseLayerWithLoRA):
    def __init__(self, base_layer: VocabParallelEmbedding) -> None:
        super().__init__()
        self.base_layer = base_layer

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PreTrainedConfig | None = None,
    ) -> None:
        device = _get_lora_device(self.base_layer)
        self.lora_a_stacked = torch.zeros(
            (
                max_loras,
                self.base_layer.org_vocab_size,
                lora_config.max_lora_rank,
            ),
            dtype=lora_config.lora_dtype,
            device=device,
        )
        self.lora_b_stacked = torch.zeros(
            (
                max_loras,
                1,
                self.base_layer.embedding_dim,
                lora_config.max_lora_rank,
            ),
            dtype=lora_config.lora_dtype,
            device=device,
        )
        self.lora_a_stacked_2d = self.lora_a_stacked.view(
            self.lora_a_stacked.shape[0] * self.lora_a_stacked.shape[1],
            self.lora_a_stacked.shape[2],
        )
        self._init_lora_rank_buffers(1, max_loras, device, track_a=False)

    def reset_lora(self, index: int):
        self.lora_a_stacked[index] = 0
        self.lora_b_stacked[index] = 0
        self._clear_lora_rank_slot(index)

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ):
        assert isinstance(lora_a, torch.Tensor)
        assert isinstance(lora_b, torch.Tensor)
        self.reset_lora(index)
        # NOTE self.lora_a_stacked is row-major, and lora_a is col-major,
        # so we need transpose here

        self.lora_a_stacked[index, : lora_a.shape[1], : lora_a.shape[0]].copy_(
            lora_a.T, non_blocking=True
        )
        self.lora_b_stacked[index, 0, : lora_b.shape[0], : lora_b.shape[1]].copy_(
            lora_b, non_blocking=True
        )
        self._set_slot_rank(
            self.lora_b_ranks,
            self._b_submax_slots,
            self._has_submax_b_ranks_cpu,
            index,
            0,
            lora_b.shape[1],
            self.lora_b_stacked.shape[3],
        )
        # A scaled embedding (e.g. a Transformers `*ScaledWordEmbedding`) scales
        # the lookup in its forward; PEFT scales the LoRA delta by the same factor.
        embed_scale = getattr(self.base_layer, "embed_scale", None)
        if embed_scale is not None:
            self.lora_b_stacked[index].mul_(embed_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # NB: Don't use torch.narrow here. torch.narrow triggers some
        # Dynamic Shape specialization in torch.compile
        num_tokens = x.numel()
        embeddings_indices = self.punica_wrapper._embeddings_indices[:num_tokens]
        offsets = embeddings_indices.view_as(x) * self.base_layer.org_vocab_size

        full_lora_a_embeddings = F.embedding(
            x + offsets,
            self.lora_a_stacked_2d,
        )
        full_output = self.base_layer.forward(x)

        full_output_org = full_output
        if full_output.ndim == 3:
            full_output = full_output.view(
                full_output.shape[0] * full_output.shape[1], -1
            )
        if full_lora_a_embeddings.ndim == 3:
            full_lora_a_embeddings = full_lora_a_embeddings.view(
                full_lora_a_embeddings.shape[0] * full_lora_a_embeddings.shape[1],
                -1,
            )

        lora_output: torch.Tensor | None = self.punica_wrapper.add_lora_embedding(
            full_output,
            full_lora_a_embeddings,
            self.lora_b_stacked,
            add_input=True,
            lora_b_ranks=self.lora_b_ranks,
            lora_b_has_submax_cpu=self._has_submax_b_ranks_cpu,
        )

        if not current_platform.can_update_inplace():
            full_output = lora_output

        return full_output.view_as(full_output_org)

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PreTrainedConfig | None = None,
    ) -> bool:
        # Accept both the in-tree and any OOT class, because layers built on top of
        # `VocabParallelEmbedding` (e.g. by the Transformers modelling backend) use the
        # former while `PluggableLayer.__new__` instantiates the latter
        embedding_classes = (
            VocabParallelEmbedding,
            maybe_get_oot_by_class(VocabParallelEmbedding),
        )
        lm_head_classes = (ParallelLMHead, maybe_get_oot_by_class(ParallelLMHead))
        return isinstance(source_layer, embedding_classes) and not isinstance(
            source_layer, lm_head_classes
        )

    @property
    def weight(self):
        return self.base_layer.weight
