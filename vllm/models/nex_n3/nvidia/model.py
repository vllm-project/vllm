# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nex-N3 inference using the shared DeepSeek V4 and FusedMoE layers."""

from collections.abc import Iterable
from functools import cache
from itertools import islice

import torch
from torch import nn
from torch.nn import functional as F

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.kernels.mhc.tilelang import hc_head_fused_kernel_tilelang
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v4.common.eplb_util import collect_moe_layers
from vllm.models.deepseek_v4.nvidia.model import (
    DeepseekV4MixtureOfExperts,
    DeepseekV4MLP,
    DeepseekV4Model,
    DeepseekV4MoE,
    _use_sequence_parallel,
)
from vllm.models.hy_v4.nvidia.triton_ihc import triton_ihc_supported
from vllm.models.nex_n3.nvidia.attention import NexN3Attention
from vllm.models.nex_n3.nvidia.ihc import identity_post, identity_pre, ihc_post_pre
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors


def _clamped_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    # Nex-N3 rounds after the product; the generic clamp op rounds SiLU first.
    gate, up = gate_up.float().chunk(2, dim=-1)
    return (F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)).to(gate_up.dtype)


@cache
def _compiled_clamped_swiglu():
    return torch.compile(_clamped_swiglu, dynamic=True, fullgraph=True)


class NexN3ClampedSiluAndMul(nn.Module):
    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def forward(self, gate_up: torch.Tensor) -> torch.Tensor:
        op = _compiled_clamped_swiglu() if gate_up.is_cuda else _clamped_swiglu
        return op(gate_up, self.limit)


def _bf16_swiglu(limit: float | None) -> nn.Module:
    return NexN3ClampedSiluAndMul(limit) if limit and limit > 0 else SiluAndMul()


class NexN3MoE(DeepseekV4MoE):
    def __init__(self, vllm_config: VllmConfig, *args, **kwargs):
        super().__init__(vllm_config, *args, **kwargs)
        if self.shared_experts is not None:
            self.shared_experts.act_fn = _bf16_swiglu(self.swiglu_limit)


class NexN3DecoderLayer(nn.Module):
    def __init__(
        self, vllm_config, prefix, topk_indices_buffer=None, aux_stream_list=None
    ):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        self.attn = NexN3Attention(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
        )
        if self.use_sequence_parallel:
            self.attn.wo_b.reduce_results = False
        if extract_layer_index(prefix) < config.first_k_dense_replace:
            self.ffn = DeepseekV4MLP(
                config.hidden_size,
                config.intermediate_size,
                config.hidden_act,
                config.swiglu_limit,
                is_sequence_parallel=self.use_sequence_parallel,
                prefix=f"{prefix}.ffn",
            )
            self.ffn.act_fn = _bf16_swiglu(config.swiglu_limit)
        else:
            self.ffn = NexN3MoE(
                vllm_config,
                prefix=f"{prefix}.ffn",
                use_sequence_parallel=self.use_sequence_parallel,
                num_hash_layers=config.num_hash_layers,
            )
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        for name in ("attn", "ffn"):
            for suffix, shape in (
                ("fn", (2 * config.hc_mult, config.hc_mult * config.hidden_size)),
                ("base", (2 * config.hc_mult,)),
                ("scale", (2,)),
            ):
                self.register_parameter(
                    f"hc_{name}_{suffix}",
                    nn.Parameter(
                        torch.empty(shape, dtype=torch.float32), requires_grad=False
                    ),
                )

    def _forward_attn(self, positions, value):
        if self.use_sequence_parallel:
            value = sp_all_gather(value)[: positions.shape[0]]
        value = self.attn(positions, value)
        if self.use_sequence_parallel:
            value = sp_reduce_scatter(value)
        return value

    def _forward_ffn(self, value, input_ids):
        if isinstance(self.ffn, NexN3MoE):
            return self.ffn(value, input_ids)
        return self.ffn(value)

    def forward(self, hidden, positions, input_ids):
        config = self.config
        value, post = identity_pre(
            hidden,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            config.rms_norm_eps,
            config.hc_eps,
            norm=self.attn_norm,
        )
        value = self._forward_attn(positions, value)
        hidden = identity_post(value, hidden, post)
        value, post = identity_pre(
            hidden,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            config.rms_norm_eps,
            config.hc_eps,
            norm=self.ffn_norm,
        )
        return identity_post(self._forward_ffn(value, input_ids), hidden, post)

    def forward_fused_decode(self, hidden, positions, input_ids, residual, post):
        config = self.config
        if residual is None:
            residual = hidden
            value, post = identity_pre(
                residual,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                config.rms_norm_eps,
                config.hc_eps,
                norm=self.attn_norm,
                bf16_decode=True,
            )
        else:
            residual, value, post = ihc_post_pre(
                hidden,
                residual,
                post,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                config.rms_norm_eps,
                config.hc_eps,
                norm=self.attn_norm,
            )
        attention_output = self._forward_attn(positions, value)
        residual, value, post = ihc_post_pre(
            attention_output,
            residual,
            post,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            config.rms_norm_eps,
            config.hc_eps,
            norm=self.ffn_norm,
        )
        return self._forward_ffn(value, input_ids), residual, post


class NexN3Model(DeepseekV4Model):
    decoder_layer_cls = NexN3DecoderLayer

    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_config
        parallel = vllm_config.parallel_config
        if not current_platform.is_cpu() and not (
            current_platform.is_cuda() and current_platform.has_device_capability(90)
        ):
            raise NotImplementedError(
                "Nex-N3 BF16 requires NVIDIA CUDA compute capability >= 9.0 (SM90+)"
            )
        if config.expert_dtype != "bfloat16" or vllm_config.quant_config is not None:
            raise ValueError("Nex-N3 BF16 requires unquantized BF16 weights")
        if (
            vllm_config.model_config.dtype != torch.bfloat16
            or vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16")
        ):
            raise ValueError("Nex-N3 BF16 requires BF16 activations and KV cache")
        if getattr(config, "csa_stage_mode", "sparse") != "sparse":
            raise NotImplementedError("Nex-N3 BF16 requires sparse CSA")
        if vllm_config.kernel_config.moe_backend not in (
            "auto",
            "triton",
            "flashinfer_cutedsl",
        ):
            raise NotImplementedError(
                "Nex-N3 BF16 requires auto, triton, or flashinfer_cutedsl MoE backend"
            )
        if (
            parallel.enable_expert_parallel
            and parallel.all2all_backend != "allgather_reducescatter"
        ):
            raise NotImplementedError(
                "Nex-N3 BF16 requires allgather_reducescatter for EP"
            )
        if (
            not config.enable_hyper_connection
            or config.hc_residual_mode != "identity"
            or config.enable_attnres
        ):
            raise NotImplementedError("Nex-N3 currently supports identity HC only")
        if parallel.prefill_context_parallel_size != 1:
            raise NotImplementedError("Nex-N3 does not support PCP")
        if parallel.decode_context_parallel_size != 1:
            raise NotImplementedError("Nex-N3 does not support DCP")
        if parallel.enable_eplb and parallel.enable_elastic_ep:
            raise NotImplementedError("Nex-N3 EPLB requires a fixed EP group")
        if vllm_config.lora_config or vllm_config.speculative_config:
            raise NotImplementedError(
                "Nex-N3 does not support LoRA or speculative decoding"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def forward(self, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        if get_pp_group().is_first_rank:
            hidden = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            hidden = hidden.unsqueeze(-2).expand(-1, self.hc_mult, -1).contiguous()
        else:
            hidden = intermediate_tensors["hidden_states"]
        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, positions
                )
            if get_pp_group().is_first_rank:
                hidden = sp_shard(hidden)
            input_ids = sp_shard(input_ids)
        residual = post = None
        fuse_decode = 0 < hidden.shape[0] < 128 and triton_ihc_supported(hidden)
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if fuse_decode:
                hidden, residual, post = layer.forward_fused_decode(
                    hidden, positions, input_ids, residual, post
                )
            else:
                hidden = layer(hidden, positions, input_ids)
        if residual is not None:
            hidden = identity_post(hidden, residual, post)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden})
        if self.use_sequence_parallel:
            hidden = sp_all_gather(hidden)[:full_num_tokens]
        hidden = hc_head_fused_kernel_tilelang(
            hidden,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.rms_norm_eps,
            self.hc_eps,
        )
        return self.norm(hidden)

    def get_expert_mapping(self):
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=(
                self.parallel_config.eplb_config.num_redundant_experts
            ),
        )


class NexN3ForCausalLM(nn.Module, SupportsPP, DeepseekV4MixtureOfExperts):
    requires_raw_input_tokens = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "hc_head": "model.hc_head",
        },
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".ffn.w2.": ".ffn.down_proj.",
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = NexN3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        collect_moe_layers(
            self,
            self.model.layers,
            self.config,
            decoder_layer_type=NexN3DecoderLayer,
            moe_type=NexN3MoE,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
