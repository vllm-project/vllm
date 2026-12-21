# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE text model.

The residual stream stays in fp32 and is rounded to the model dtype only at
projection inputs. Module names follow the checkpoint.

On MegaMoE with TP > 1 the residual stream is token-sharded over the TP group:
each rank holds its `sp_shard` rows of the batch padded to a multiple of the TP
size. TP-sharded projections all-gather their normed input and reduce-scatter
their output; the norms, residual mixes and MoE layers run on the shard. With
`VLLM_ENABLE_GEMM_RS=1` attention's `wo` runs fused with the reduce-scatter.
"""

from collections.abc import Iterable
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING

import regex as re
import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    make_layers,
    spec_decode_needs_target_embed,
)
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.sequence import IntermediateTensors

from ..configs import ErgoConfig
from .attention import ErgoAttention
from .mega_moe import ErgoMegaMoE, trtllm_max_tokens
from .moe import ErgoMLP, ErgoMoE, non_expert_linear_quant_config
from .norm import ErgoResidual
from .ops.allreduce_norm import ErgoAllReduceWorkspace, allreduce_residual_norm
from .ops.norm import residual_norm
from .specialized_decode import specialized_decode_config

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    from .specialized_decode.decode import SpecializedDecode


_CHECKPOINT_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def use_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Whether the residual stream is token-sharded: MegaMoE routes each TP
    rank's token shard, so the decoder keeps that shard between layers."""
    parallel_config = vllm_config.parallel_config
    return (
        vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        and parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
    )


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
        gemm_rs: bool,
        allreduce_workspace: ErgoAllReduceWorkspace | None,
    ) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config
        linear_quant_config = non_expert_linear_quant_config(quant_config)
        self.attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config.cache_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
            gemm_rs=gemm_rs,
        )
        self.post_attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.feed_forward: nn.Module
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        if not config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
            )
        elif vllm_config.kernel_config.moe_backend != "deep_gemm_mega_moe":
            self.feed_forward = ErgoMoE(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
            )
        else:
            self.feed_forward = ErgoMegaMoE(
                vllm_config, config, prefix=f"{prefix}.feed_forward"
            )
        self.post_ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_ffn_residual = ErgoResidual(hidden_size)
        # Reduces a TP-partial branch at the boundary.
        self.reduce_boundary = partial(
            allreduce_residual_norm, workspace=allreduce_workspace
        )
        # Replicated hybrid MoE steps take their MXFP8 input from it.
        ffn = self.feed_forward
        mxfp8 = isinstance(ffn, ErgoMegaMoE) and ffn.use_hybrid_moe
        self.reduce_attention_boundary = partial(
            self.reduce_boundary,
            mxfp8=mxfp8,
            mxfp8_swizzled=mxfp8 and ffn.mxfp8_shared_expert,
        )

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: RMSNorm,
        sequence_parallel: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input, returns the new residual and the
        input of `next_norm`'s projection (the next block or the head); all
        three are token shards under sequence parallelism."""
        attention_output = self.attention(positions, attention_input, sequence_parallel)
        args = (
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.variance_epsilon,
        )
        ffn_input_mxfp8 = None
        if sequence_parallel:
            residual, ffn_input = residual_norm(attention_output, *args)
        else:
            residual, ffn_input, ffn_input_mxfp8 = self.reduce_attention_boundary(
                attention_output, *args
            )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
            partial_outputs = self.feed_forward.partial_outputs
        elif isinstance(self.feed_forward, ErgoMegaMoE):
            ffn_output, shared = self.feed_forward(
                ffn_input, sequence_parallel, ffn_input_mxfp8
            )
            # Only its TRT-LLM steps leave partial rows, the shared expert's too.
            partial_outputs = shared is not None
            if partial_outputs:
                shared_scale = self.feed_forward.experts.shared_post_expert_norm_scale
        else:
            ffn_output = self.feed_forward(ffn_input, sequence_parallel)
            partial_outputs = not sequence_parallel
        args = (
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
        )
        if not partial_outputs:
            return residual_norm(
                ffn_output, *args, shared=shared, shared_scale=shared_scale
            )
        residual, next_input, _ = self.reduce_boundary(
            ffn_output, *args, shared=shared, shared_scale=shared_scale
        )
        return residual, next_input


class ErgoNextStageNorm(nn.Module):
    """The `attention_norm` of the first layer of the next pipeline stage.

    A layer applies the next layer's `attention_norm` in its last fused update,
    so a stage that is not the last one holds this in place of that layer.
    """

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=torch.float32
        )


class ErgoModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self.sequence_parallel = use_sequence_parallel(vllm_config)
        # Smaller steps stay replicated (hybrid MoE).
        self.sp_min_tokens = trtllm_max_tokens(vllm_config) + 1
        gemm_rs = self.sequence_parallel and envs.VLLM_ENABLE_GEMM_RS
        if gemm_rs:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                maybe_init_gemm_rs_ar,
            )

            # Collective: every TP rank takes the same decision.
            gemm_rs = maybe_init_gemm_rs_ar(
                vllm_config, N=config.hidden_size, all_reduce=False
            )
        # Collective: replicated steps reduce their boundaries through it.
        self.allreduce_workspace = (
            ErgoAllReduceWorkspace.create(
                get_tp_group().cpu_group,
                config.hidden_size,
                self.sp_min_tokens - 1
                if self.sequence_parallel
                else vllm_config.scheduler_config.max_num_batched_tokens,
            )
            if get_tensor_model_parallel_world_size() > 1
            else None
        )
        pp_group = get_pp_group()
        if pp_group.is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                params_dtype=torch.float32,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: ErgoDecoderLayer(
                vllm_config,
                extract_layer_index(prefix),
                prefix=prefix,
                gemm_rs=gemm_rs,
                allreduce_workspace=self.allreduce_workspace,
            ),
            prefix=f"{prefix}.layers",
        )
        if pp_group.is_last_rank:
            self.norm = RMSNorm(
                config.hidden_size, config.rms_norm_eps, dtype=torch.float32
            )
        else:
            self.norm = PPMissingLayer()
        if self.start_layer >= self.end_layer or (
            not pp_group.is_last_rank and self.end_layer >= config.num_hidden_layers
        ):
            raise ValueError(
                f"Pipeline stage has layers [{self.start_layer}, {self.end_layer}) "
                f"of {config.num_hidden_layers}; every stage needs at least one "
                "layer, check VLLM_PP_LAYER_PARTITION"
            )
        if not pp_group.is_last_rank:
            self.layers[self.end_layer] = ErgoNextStageNorm(config)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        # Every row crosses the stage boundary: sequence parallelism depends
        # on the step's token count, so a stage gathers its shard first.
        hidden_size = self.config.hidden_size
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, hidden_size), dtype=dtype, device=device
                ),
                "residual": torch.zeros(
                    (batch_size, hidden_size), dtype=torch.float32, device=device
                ),
            }
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = None
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            residual = inputs_embeds
        else:
            assert intermediate_tensors is not None
            residual = intermediate_tensors["residual"]
            hidden_states = intermediate_tensors["hidden_states"]
        num_tokens = positions.shape[0]
        if not is_sequence_parallel_active(
            self.sequence_parallel, num_tokens, self.sp_min_tokens
        ):
            return self._forward_layers(positions, residual, hidden_states, False)
        # MegaMoE reads the padding mask of the rows it routes: this shard's.
        forward_context = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            forward_context = get_forward_context()
            is_padding = forward_context.is_padding
            forward_context.is_padding = sp_padding_mask(
                None if is_padding is None else is_padding[:num_tokens],
                residual,
            )
        output = self._forward_layers(
            positions,
            sp_shard(residual),
            None if hidden_states is None else sp_shard(hidden_states),
            True,
        )
        if forward_context is not None:
            forward_context.is_padding = is_padding
        if isinstance(output, IntermediateTensors):
            return IntermediateTensors(
                {k: sp_all_gather(v)[:num_tokens] for k, v in output.items()}
            )
        if isinstance(output, tuple):
            hidden_states, aux_hidden_states = output
            return sp_all_gather(hidden_states)[:num_tokens], [
                sp_all_gather(aux)[:num_tokens] for aux in aux_hidden_states
            ]
        return sp_all_gather(output)[:num_tokens]

    def _forward_layers(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        hidden_states: torch.Tensor | None,
        sequence_parallel: bool,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        """Runs this stage's layers. The first stage takes the embeddings as
        `residual` and no `hidden_states`."""
        if hidden_states is None:
            residual = residual.float()
            hidden_states = self.layers[0].attention_norm(residual).to(self.dtype)
        aux_hidden_states: list[torch.Tensor] = []
        for layer_id, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            # The aux state of layer i is the output of layer i - 1.
            if layer_id in self.aux_hidden_state_layers:
                aux_hidden_states.append(residual.to(self.dtype))
            next_norm = (
                self.layers[layer_id + 1].attention_norm
                if layer_id + 1 < len(self.layers)
                else self.norm
            )
            residual, hidden_states = layer(
                positions, residual, hidden_states, next_norm, sequence_parallel
            )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class ErgoForCausalLM(nn.Module, SupportsEagle3, SupportsPP, MixtureOfExperts):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".shared_up_proj": ".shared_expert.up_proj.weight",
            ".shared_down_proj": ".shared_expert.down_proj.weight",
            ".expert_output_norm.scale": (
                ".experts.routed_experts.expert_output_norm_scale"
            ),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}lm_head",
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        moe_ffns = [m for m in self.modules() if isinstance(m, (ErgoMoE, ErgoMegaMoE))]
        self.moe_layers = [m.experts for m in moe_ffns]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        # The shared expert is never a routed (EPLB) expert slot.
        self.num_shared_experts = 0
        # A pipeline stage holding only the dense layer reports no experts,
        # which keeps it out of EPLB.
        example = moe_ffns[0] if moe_ffns else None
        self.num_logical_experts = example.n_logical_experts if example else 0
        self.num_physical_experts = example.n_physical_experts if example else 0
        self.num_local_physical_experts = (
            example.n_local_physical_experts if example else 0
        )
        self.num_routed_experts = self.num_logical_experts
        self.num_redundant_experts = example.n_redundant_experts if example else 0
        # decode_backend=latency_specialized: a specialized decode executor
        # over self.model, built by the model state once the weights are loaded.
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        self.specialized_decode: SpecializedDecode | None = None

    def build_specialized_decode(self) -> None:
        from .specialized_decode.decode import SpecializedDecode

        assert self.specialized_decode_config is not None
        self.specialized_decode = SpecializedDecode(
            self.model, self.specialized_decode_config
        )

    def get_model_state_cls(self) -> "type[ModelState]":
        if self.specialized_decode_config is None:
            from vllm.v1.worker.gpu.model_states.default import DefaultModelState

            return DefaultModelState
        from .model_state import ErgoModelState

        return ErgoModelState

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        raise NotImplementedError("Ergo does not support elastic EP.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        decode = self.specialized_decode
        if decode is not None and decode.plan(positions):
            return decode.run(positions, input_ids, inputs_embeds)
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of `compute_logits`, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    @staticmethod
    def _transpose_in_out(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        # The router and shared-expert weights are stored `[in, out]`.
        for name, weight in weights:
            if name.endswith((".gate_kernel", ".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if name.startswith("tok_embeddings."):
            return isinstance(self.model.embed_tokens, PPMissingLayer)
        if name.startswith(("norm.", "output.")):
            return not get_pp_group().is_last_rank
        layer = _CHECKPOINT_LAYER_RE.match(name)
        if layer is None:
            return False
        layer_id = int(layer.group(1))
        if self.model.start_layer <= layer_id < self.model.end_layer:
            return False
        # `ErgoNextStageNorm` holds only the `attention_norm` of this layer.
        return not (
            layer_id == self.model.end_layer
            and not get_pp_group().is_last_rank
            and name.endswith(".attention_norm.weight")
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        ignore = []
        if not get_pp_group().is_last_rank:
            # `ErgoNextStageNorm` holds only the `attention_norm` of this layer.
            ignore.append(f"model.layers.{self.model.end_layer}.")
        return AutoWeightsLoader(self, ignore_unexpected_prefixes=ignore).load_weights(
            self._transpose_in_out(weights), mapper=self.hf_to_vllm_mapper
        )
