# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable
from itertools import islice

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_embed_norm import (
    fused_embed_norm,
    has_full_vocab_on_rank,
    make_input_embedding,
)
from vllm.model_executor.layers.fused_moe import (
    RoutedScaleMode,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.nvfp4_norm_quant import (
    fused_add_rms_norm_nvfp4_quant,
    should_use_fused_norm_nvfp4,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV2MLP,
    DeepseekV2MoE,
    get_spec_layer_idx_from_weight_name,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    copy_pp_buffers,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    pp_topk_buffers,
)
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)

from .glm52_low_latency_gemm import enable_glm52_low_latency_gemm


class DeepseekV32DecoderLayer(torch.nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder: SparseMLAIndexGroupBuilder | None = None,
    ) -> None:
        super().__init__()

        if config is None:
            config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx
        self.use_mha = False
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe

        self.self_attn = DeepseekV32Attention(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )

        if (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % moe_layer_freq == 0
        ):
            # Keep the MoE output un-reduced. Non-SP fuses its all-reduce into
            # the next layer norm; SP keeps the token shard local.
            self.mlp = DeepseekV2MoE(
                config=config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.mlp",
                routed_scale_mode=RoutedScaleMode.ROUTER,
            )
        else:
            self.mlp = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=False,
                is_sequence_parallel=self.use_sequence_parallel,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self._tp_size = parallel_config.tensor_parallel_size
        self._fuse_post_attn_moe_nvfp4: bool | None = None
        self._prequant_moe_nvfp4_target: tuple[typing.Any, torch.Tensor] | None = None

    def _get_prequant_moe_nvfp4_target(
        self,
    ) -> tuple[typing.Any, torch.Tensor] | None:
        if self._fuse_post_attn_moe_nvfp4 is None:
            from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_one_sided import (  # noqa: E501
                FlashInferNVLinkOneSidedPrepareAndFinalize,
            )
            from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (  # noqa: E501
                MoEPrepareAndFinalizeNaiveDPEPModular,
            )
            from vllm.platforms import current_platform

            target: tuple[typing.Any, torch.Tensor] | None = None
            if (
                envs.VLLM_FUSED_NORM_NVFP4_MOE
                and self._tp_size == 1
                and not self.use_sequence_parallel
                and self.hidden_size % 16 == 0
                and current_platform.is_cuda()
                and current_platform.has_device_capability(100)
                and isinstance(self.mlp, DeepseekV2MoE)
            ):
                runner = self.mlp.experts
                qm = getattr(runner.routed_experts, "quant_method", None)
                mk = getattr(qm, "moe_kernel", None) if qm is not None else None
                if (
                    mk is not None
                    and not mk.is_monolithic
                    and runner.routed_input_transform is None
                    and runner.moe_config.hidden_dim == self.hidden_size
                    and not mk.fused_experts.expects_unquantized_inputs
                ):
                    pf = mk.prepare_finalize
                    qcfg = mk.fused_experts.quant_config
                    a1_gscale = qcfg.a1_gscale
                    if (
                        isinstance(
                            pf,
                            (
                                FlashInferNVLinkOneSidedPrepareAndFinalize,
                                MoEPrepareAndFinalizeNaiveDPEPModular,
                            ),
                        )
                        and qcfg.quant_dtype == "nvfp4"
                        and a1_gscale is not None
                        and a1_gscale.numel() == 1
                        and a1_gscale.dtype == torch.float32
                    ):
                        target = (pf, a1_gscale)
            self._prequant_moe_nvfp4_target = target
            self._fuse_post_attn_moe_nvfp4 = target is not None
        return self._prequant_moe_nvfp4_target

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        attn_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_num_tokens = positions.shape[0]
        use_sequence_parallel = (
            self.use_sequence_parallel or hidden_states.shape[0] < full_num_tokens
        )

        if residual is None:
            # First layer: hidden_states is the embedding (the residual).
            residual = hidden_states
            # ``attn_in`` is input_layernorm(embedding) already computed fused
            # with the embedding gather; otherwise apply it here.
            hidden_states = (
                attn_in if attn_in is not None else self.input_layernorm(hidden_states)
            )
        elif use_sequence_parallel:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        else:
            # The previous layer's MLP/MoE output is left un-reduced; fuse its
            # all-reduce into this input_layernorm.
            hidden_states, residual = fused_allreduce_rms_norm(
                hidden_states, residual, self.input_layernorm
            )
        # self_attn's o_proj runs reduce_results=False; reduce before RMSNorm.
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        if use_sequence_parallel:
            hidden_states = sp_reduce_scatter(hidden_states)
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
        elif (
            moe_nvfp4 := self._get_prequant_moe_nvfp4_target()
        ) is not None and should_use_fused_norm_nvfp4(
            hidden_states,
            residual,
            self.post_attention_layernorm.weight,
            moe_nvfp4[1],
        ):
            pf, a1_gscale = moe_nvfp4
            hidden_states, residual, fp4_q, fp4_sf = fused_add_rms_norm_nvfp4_quant(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                a1_gscale,
            )
            pf._prequant_nvfp4_input = (hidden_states, fp4_q, fp4_sf)
        else:
            hidden_states, residual = fused_allreduce_rms_norm(
                hidden_states, residual, self.post_attention_layernorm
            )

        if use_sequence_parallel and not self.use_sequence_parallel:
            # These MLP/expert weights retain their existing TP/EP layout.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            hidden_states = self.mlp(hidden_states)
            hidden_states = sp_reduce_scatter(hidden_states)
        elif self.use_sequence_parallel and isinstance(self.mlp, DeepseekV2MoE):
            hidden_states = self.mlp(hidden_states, already_sequence_parallel=True)
        else:
            hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class DeepseekV32Model(torch.nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        from vllm.platforms import current_platform

        self.device = current_platform.device_type

        self.vocab_size = config.vocab_size
        parallel_config = vllm_config.parallel_config
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe
        # DSA is always sparse (has index_topk); allocate the shared top-k
        # buffer the indexer writes and the sparse MLA backend reads.
        # On the model, not a local: the MTP proposer shares it with the draft.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        index_group_builder = SparseMLAIndexGroupBuilder(
            self.topk_indices_buffer,
            get_sparse_mla_index_group_max_rows(vllm_config),
            ubatch_rows=True,
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = make_input_embedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
                tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            )
        else:
            self.embed_tokens = PPMissingLayer()
        # The fused embed+norm gather needs the full table on-rank.
        self.replicated_embed = has_full_vocab_on_rank(self.embed_tokens)

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV32DecoderLayer(
                vllm_config=vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                index_group_builder=index_group_builder,
            ),
            prefix=f"{prefix}.layers",
        )
        speculative_config = vllm_config.speculative_config
        attention_config = vllm_config.attention_config
        self.residual_sp_min_tokens = envs.VLLM_RESIDUAL_SP_MIN_TOKENS
        # Preserve LoRA's global row mapping and auxiliary-state layouts.
        self.use_residual_sequence_parallel = (
            self.residual_sp_min_tokens > 0
            and parallel_config.tensor_parallel_size > 1
            and parallel_config.pipeline_parallel_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and parallel_config.decode_context_parallel_size == 1
            and vllm_config.lora_config is None
            and attention_config.hisparse_config is None
            and (
                speculative_config is None
                or not speculative_config.uses_aux_hidden_states
            )
            and not envs.VLLM_BATCH_INVARIANT
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.pp_buffers = pp_topk_buffers(
            config, self.topk_indices_buffer, range(config.num_hidden_layers)
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"],
            config.hidden_size,
            self.pp_buffers,
            sequence_parallel=self.use_sequence_parallel,
        )

        self.aux_hidden_state_layers = tuple[int, ...]()
        self.num_redundant_experts = parallel_config.eplb_config.num_redundant_experts

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        full_num_tokens = positions.shape[0]
        use_sequence_parallel = self.use_sequence_parallel or (
            self.use_residual_sequence_parallel
            and is_sequence_parallel_active(
                True, full_num_tokens, self.residual_sp_min_tokens
            )
        )
        attn_in = None
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif self.replicated_embed:
                assert input_ids is not None
                # Full table on-rank: gather the embedding and the first layer's
                # input_layernorm in one launch. ``attn_in`` is the pre-normed
                # attention input; ``hidden_states`` is the (residual) embedding.
                hidden_states, attn_in = fused_embed_norm(
                    input_ids,
                    self.embed_tokens.weight,
                    chain_weight=self.layers[self.start_layer].input_layernorm.weight,
                    eps=self.config.rms_norm_eps,
                )
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            copy_pp_buffers(intermediate_tensors, self.pp_buffers)
        # Later PP stages receive the TP-reduced residual stream, like an embedding;
        # with sequence-parallel MoE, each TP rank receives its own rows.
        residual = None

        if use_sequence_parallel:
            if (
                self.use_sequence_parallel
                and envs.VLLM_MOE_SKIP_PADDING
                and is_forward_context_available()
            ):
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, positions
                )
            if get_pp_group().is_first_rank:
                hidden_states = sp_shard(hidden_states)
                if attn_in is not None:
                    attn_in = sp_shard(attn_in)

        aux_hidden_states = []
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            if idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(
                    hidden_states if residual is None else hidden_states + residual
                )
            hidden_states, residual = layer(positions, hidden_states, residual, attn_in)
            attn_in = None

        if not get_pp_group().is_last_rank:
            if self.use_sequence_parallel:
                hidden_states = hidden_states + residual
            else:
                hidden_states = residual + tensor_model_parallel_all_reduce(
                    hidden_states
                )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **{k: v[:full_num_tokens] for k, v in self.pp_buffers.items()},
                }
            )

        if use_sequence_parallel:
            hidden_states, _ = self.norm(hidden_states, residual)
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                packed_hidden_states = torch.cat(
                    [hidden_states, *aux_hidden_states], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)
                packed_hidden_states = packed_hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = packed_hidden_states.split(
                    hidden_size, dim=-1
                )
            else:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        else:
            hidden_states, _ = fused_allreduce_rms_norm(
                hidden_states, residual, self.norm
            )
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # DSA-only: MLA (fused_qkv_a_proj) + routed experts. No MHA (qkv_proj)
        # or ROCm shared-expert-fusion paths.
        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("fused_qkv_a_proj", "q_a_proj", 0),
            ("fused_qkv_a_proj", "kv_a_proj_with_mqa", 1),
        ]
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=self.num_redundant_experts,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        # With index_topk_freq>1 only some layers build an indexer, yet the
        # checkpoint ships indexer weights for all of them; track the built ones.
        indexer_present_prefixes = {
            n.rsplit(".indexer.", 1)[0] for n in params_dict if ".indexer." in n
        }
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            # MTP / nextn layers are loaded by the MTP model, not here.
            if get_spec_layer_idx_from_weight_name(self.config, name) is not None:
                continue
            if ".indexer." in name and (
                name.rsplit(".indexer.", 1)[0] not in indexer_present_prefixes
            ):
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # Experts are handled below; skip here before the name rewrite.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                if (
                    param_name == "fused_qkv_a_proj"
                ) and name_mapped not in params_dict:
                    continue
                name = name_mapped
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping  # type: ignore[assignment]
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = typing.cast(
                        Callable[..., bool], param.weight_loader
                    )
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    name = maybe_remap_kv_scale_name(name, params_dict)  # type: ignore[assignment]
                    if name is None:
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class DeepseekV32ForCausalLM(DeepseekV2ForCausalLM):
    """DSA causal LM — DeepSeek V2/V3 orchestration with the DSA backbone.

    Serves DeepSeek V3.2 and any architecture reusing DSA (e.g. GLM-5.2).
    """

    model_cls = DeepseekV32Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        self.packed_modules_mapping = {
            **self.packed_modules_mapping,
            "wk_weights_proj": ["wk", "weights_proj"],
        }
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.config.model_type == "glm_moe_dsa":
            enable_glm52_low_latency_gemm(self, vllm_config.model_config.dtype)

    def set_moe_parameters(self):
        # Same as the base, but keyed on the MoE block type rather than the
        # decoder-layer type (DeepseekV32DecoderLayer is a plain nn.Module).
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if isinstance(layer.mlp, DeepseekV2MoE):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)
        self.extract_moe_parameters(example_moe)
