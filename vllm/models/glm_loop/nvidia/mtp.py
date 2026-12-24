# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 MTP using the GlmMoeDsa predictor and physical checkpoint layers."""

from collections.abc import Iterable

import torch
import torch.nn as nn

from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config, replace
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.layers.fused_embed_norm import fused_embed_eh_norm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.deepseek_v32.common.kernels import fused_eh_norm
from vllm.models.deepseek_v32.nvidia.mtp import (
    DeepseekV32MTP,
    DeepseekV32MultiTokenPredictor,
    DeepseekV32MultiTokenPredictorLayer,
)
from vllm.models.glm_loop.common.mxfp8 import remap_mxfp8_scales, use_mxfp8_weights
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)

from .attention import GlmLoopStepCache
from .ep_mega_moe import ep_mega_moe_enabled
from .model import GlmLoopDecoderLayer, GlmLoopTextMRoPE, _normed, _padded_query_buffer
from .ops import gemv
from .specialized_decode import boundary
from .specialized_decode.all_reduce_norm import ColumnPartial
from .specialized_decode.argmax_gather import ArgmaxGather


class GlmLoopMultiTokenPredictorLayer(DeepseekV32MultiTokenPredictorLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.shared_head = SharedHead(
            config=config, prefix=prefix, quant_config=vllm_config.quant_config
        )
        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        index_group_builder = SparseMLAIndexGroupBuilder(
            topk_indices_buffer,
            get_sparse_mla_index_group_max_rows(vllm_config),
        )
        self.mtp_block = GlmLoopDecoderLayer(
            vllm_config,
            f"{prefix}.mtp_block",
            config=config,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )
        # The decode kernels of the target model's layers (prologue FP8 q_c,
        # GEMVs, sparse decode, head MMAs).
        attn = self.mtp_block.self_attn
        attn.loop_step_cache = GlmLoopStepCache(
            _padded_query_buffer(vllm_config, config)
        )
        attn.init_fused_prologue()
        self._zero_residual: torch.Tensor | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        embed_table: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The embedding fusion masks position zero; attention keeps all MRoPE axes.
        input_positions = positions[0] if positions.ndim == 2 else positions
        if embed_table is not None:
            eh_input = fused_embed_eh_norm(
                input_positions,
                input_ids,
                embed_table,
                previous_hidden_states,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
            )
        else:
            eh_input = fused_eh_norm(
                input_positions,
                inputs_embeds,
                previous_hidden_states,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
            )
        split = self._split_eh_proj(eh_input)
        residual = None
        if split is not None:
            # The block's input norm is done: the layer skips it (`_normed`).
            hidden_states, residual = split
            _normed[0] = hidden_states
        else:
            hidden_states = self.eh_proj(eh_input)
        hidden_states, residual = self.mtp_block(
            positions=positions, hidden_states=hidden_states, residual=residual
        )
        hidden_states, _ = fused_allreduce_rms_norm(
            hidden_states, residual, self.shared_head.norm
        )
        return hidden_states, hidden_states

    def _split_eh_proj(
        self, eh_input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """At decode sizes with the fused boundaries: each TP rank computes its
        1 / tp of `eh_proj`'s output columns (the replicated BF16 weight is
        otherwise read whole on every rank), and the Lamport boundary gathers
        them, RMS-normalizes the block's input and quantizes it for the first
        linear. Returns `(normed, residual)`, or None for the stock path."""
        instance = boundary.active()
        tokens = eh_input.shape[0]
        norm = self.mtp_block.input_layernorm
        weight = self.eh_proj.weight
        tp = get_tensor_model_parallel_world_size()
        if (
            instance is None
            or not instance.supports(tokens)
            or norm.variance_epsilon != instance.eps
            or weight.shape[0] != instance.hidden_size
            or weight.shape[0] % (tp * 8)
            or weight.dtype != torch.bfloat16
            or not ll_bf16.is_available()
            or get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        ):
            return None
        if self._zero_residual is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._zero_residual = torch.zeros(
                instance.capacity, weight.shape[0], dtype=weight.dtype,
                device=weight.device,
            )  # fmt: skip
        width = weight.shape[0] // tp
        rank = get_tensor_model_parallel_rank()
        columns = ll_bf16.ll_bf16_gemm(
            eh_input.contiguous(), weight[rank * width : (rank + 1) * width],
            torch.bfloat16,
        )  # fmt: skip
        normed, residual, codes, scales = instance(
            ColumnPartial(columns), self._zero_residual[:tokens], norm.weight,
            quant=True,
        )  # fmt: skip
        gemv.set_prequantized(normed, codes, scales)
        return normed, residual


class GlmLoopMultiTokenPredictor(DeepseekV32MultiTokenPredictor):
    layer_cls = GlmLoopMultiTokenPredictorLayer
    _argmax_gather: ArgmaxGather | None = None

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        """Greedy draft token ids: under the specialized decode, each rank's
        shard argmax, the gather and the reduce run as one kernel
        (`ArgmaxGather`); same tokens as the stock chain."""
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[str(self.mtp_start_layer_idx + current_step_idx)]
        head = mtp_layer.shared_head.head
        gather = self._draft_argmax(head, hidden_states)
        if gather is None:
            return super().get_top_tokens(hidden_states, spec_step_idx)
        return gather(self.logits_processor._apply_head(head, hidden_states, None))

    def _draft_argmax(
        self, head: torch.nn.Module, hidden_states: torch.Tensor
    ) -> ArgmaxGather | None:
        """The fused argmax for these rows, or None for the stock chain: it
        takes unscaled BF16 logits of equal, unpadded, rank-ordered shards."""
        instance = boundary.active()
        processor = self.logits_processor
        shard = head.shard_indices
        tp = get_tensor_model_parallel_world_size()
        columns, valid = head.weight.shape[0], shard.num_org_elements
        if (
            instance is None
            or tp == 1
            or not instance.supports(hidden_states.shape[0])
            or processor.scale != 1.0
            or processor.soft_cap is not None
            or processor.head_dtype not in (None, torch.bfloat16)
            or hidden_states.dtype != torch.bfloat16
            or head.weight.dtype != torch.bfloat16
            or shard.org_vocab_start_index != get_tensor_model_parallel_rank() * valid
            or valid * tp != processor.org_vocab_size
            or not ArgmaxGather.supported(columns, valid)
        ):
            return None
        if self._argmax_gather is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._argmax_gather = ArgmaxGather(
                columns=columns,
                valid=valid,
                capacity=instance.capacity,
                device=head.weight.device,
            )
        return self._argmax_gather


class GlmLoopMTP(DeepseekV32MTP, GlmLoopTextMRoPE):
    model_cls = GlmLoopMultiTokenPredictor

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        use_mxfp8_weights(vllm_config.quant_config)
        # The drafter receives the target config, whose loop layers are expanded.
        super().__init__(
            vllm_config=replace(vllm_config, model_config=draft_model_config),
            prefix=prefix,
        )

    def set_moe_parameters(self):
        self.num_moe_layers = self.config.num_nextn_predict_layers
        self.num_expert_groups = self.config.n_group
        self.moe_mlp_layers = [
            layer.mtp_block.mlp for layer in self.model.layers.values()
        ]
        self.moe_layers = [mlp.experts for mlp in self.moe_mlp_layers]
        self.extract_moe_parameters(self.moe_mlp_layers[-1])
        # EPLB balances only the target's MegaMoE experts; the drafter's
        # TRTLLM-Gen experts expose no weights for EPLB to move.
        if ep_mega_moe_enabled(get_current_vllm_config()):
            self.num_moe_layers = 0

    def process_weights_after_loading(self) -> None:
        gemv.process_weights_after_loading(self)  # the draft's own plans

    @staticmethod
    def _checkpoint_name(name: str) -> str:
        return name.replace("model.language_model.", "model.", 1)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return super().is_unused_checkpoint_weight(self._checkpoint_name(name))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            (
                self._checkpoint_name(name).replace(
                    ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
                ),
                tensor,
            )
            for name, tensor in remap_mxfp8_scales(weights, self.quant_config)
        )
