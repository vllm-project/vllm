# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Padded Hugging Face encoders that do not dispatch to packed vLLM attention."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from vllm import envs
from vllm.model_executor.models.interfaces_base import attn_type
from vllm.model_executor.offloader.base import NoopOffloader
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d

from .base import Base

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@attn_type("encoder_only")
class PaddedEncoder(Base):
    """Run independent, complete prompts as a bounded right-padded batch."""

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError(
                "Padded encoders require tensor and pipeline parallel size 1"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        encoder = self.model.encoder
        buckets = None
        if (
            self.model.config.model_type == "deberta-v2"
            and getattr(encoder, "position_buckets", -1) > 0
        ):
            from transformers.models.deberta_v2.modeling_deberta_v2 import (
                make_log_bucket_position,
            )

            # HF's log bucketing copies CPU scalars to the GPU. Precompute one
            # bucket per signed offset, not a max_model_len square matrix.
            limit = self.model_config.max_model_len
            with torch.device("cpu"):
                buckets = make_log_bucket_position(
                    torch.arange(1 - limit, limit),
                    encoder.position_buckets,
                    encoder.max_relative_positions,
                ).long()
            buckets = buckets.to(self.device_config.device)
        self.register_buffer("relative_buckets", buckets, persistent=False)
        self.max_batch_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        if not current_platform.uses_standalone_cpu_model_runner():
            self.get_model_state_cls = self._model_state_cls

    @staticmethod
    def _model_state_cls():
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        class PaddedEncoderModelState(DefaultModelState):
            def prepare_inputs(self, input_batch, req_states) -> dict[str, Tensor]:
                lengths = torch.from_numpy(input_batch.num_scheduled_tokens)
                return {"sequence_lengths_cpu": lengths}

        return PaddedEncoderModelState

    def _patch_config(self) -> None:
        # Unlike Base.forward, the HF model owns its padded, bidirectional mask.
        self._from_config_kwargs["config"]._attn_implementation = "eager"
        self.config.dtype = torch.get_default_dtype()

    def _decorate_for_torch_compile(self) -> None:
        return  # Execution groups depend on scheduled prompt lengths.

    def _create_attention_instances(self, prefix: str = "") -> None:
        return  # No paged attention or KV cache in a dense HF forward.

    def recursive_replace(self) -> None:
        if (
            not current_platform.is_cuda()
            or self.quant_config
            or self.vllm_config.lora_config
            or envs.VLLM_BATCH_INVARIANT
            or not isinstance(self._offloader(), NoopOffloader)
        ):
            super().recursive_replace()

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors=None,
        inputs_embeds: Tensor | None = None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        if kwargs.get("token_type_ids") is not None:
            raise ValueError("Padded encoder pooling does not support token_type_ids")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Expected exactly one of input_ids or inputs_embeds")
        tokens = input_ids if input_ids is not None else inputs_embeds
        assert tokens is not None
        if sequence_lengths_cpu is not None:
            if not sequence_lengths_cpu.is_cpu:
                raise ValueError("Padded encoders require scheduled lengths on CPU")
            lengths = sequence_lengths_cpu.tolist()
        elif positions.is_cpu:
            starts = (positions.flatten() == 0).nonzero().flatten()
            lengths = starts.diff(append=starts.new_tensor([tokens.shape[0]])).tolist()
        else:
            raise ValueError("Padded encoders require scheduled sequence lengths")
        total = sum(lengths)
        if not lengths or min(lengths) < 1 or total > tokens.shape[0]:
            raise ValueError(
                "Expected positive sequence lengths within the packed input"
            )
        groups = self._encode(tokens[:total], lengths)
        hidden = groups[0] if len(groups) == 1 else torch.cat(groups)
        padding = tokens.shape[0] - total
        return F.pad(hidden, (0, 0, 0, padding)) if padding else hidden

    def _encode(self, tokens: Tensor, lengths: list[int]) -> list[Tensor]:
        batch, width = len(lengths), max(lengths)
        if batch > 1 and batch * width > self.max_batch_tokens:
            mid = batch // 2
            cut = sum(lengths[:mid])
            # Keep each sub-batch compact and concatenate only once in forward.
            return self._encode(tokens[:cut], lengths[:mid]) + self._encode(
                tokens[cut:], lengths[mid:]
            )
        uniform = tokens.shape[0] == batch * width
        if uniform:
            padded = tokens.unflatten(0, (batch, width))
            mask = tokens.new_ones((batch, width), dtype=torch.uint8)
        else:
            padded = torch.nn.utils.rnn.pad_sequence(
                tokens.split(lengths), batch_first=True
            )
            sizes = async_tensor_h2d(lengths, tokens.device, torch.long)
            mask = (torch.arange(width, device=tokens.device) < sizes[:, None]).byte()
        inputs = {"input_ids" if tokens.ndim == 1 else "inputs_embeds": padded}
        if self.relative_buckets is None:
            hidden = self.model(
                **inputs,
                attention_mask=mask,
                output_hidden_states=False,
                return_dict=False,
            )[0]
        else:
            center = self.relative_buckets.numel() // 2
            offsets = self.relative_buckets[center + 1 - width : center + width]
            # HF's encoder accepts precomputed q - k buckets; its model does not.
            hidden = self.model.encoder(
                self.model.embeddings(**inputs, mask=mask),
                mask,
                relative_pos=offsets.unfold(0, width, 1).flip([-1]).unsqueeze(0),
                output_hidden_states=False,
                return_dict=False,
            )[0]
        if uniform:
            return [hidden.flatten(0, 1)]
        return [torch.cat([row[:n] for row, n in zip(hidden, lengths, strict=True)])]
