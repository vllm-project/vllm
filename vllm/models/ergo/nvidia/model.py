# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE text model.

The residual stream stays in fp32 and is rounded to the model dtype only at
projection inputs. Module names follow the checkpoint.
"""

from collections.abc import Iterable

import regex as re
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    is_pp_missing_parameter,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors

from ..configs import ErgoConfig
from .attention import ErgoAttention
from .moe import ErgoMLP, ErgoMoE, non_expert_linear_quant_config
from .norm import ErgoResidual, ErgoRMSNorm
from .ops.norm import residual_norm, residual_norm_input

_EXPERT_SLAB_RE = re.compile(r"(.+\.feed_forward\.(up_proj|down_proj))\[(\d+):(\d+)\]")


_EXPERT_WHOLE_RE = re.compile(r"(.+\.feed_forward)\.(up_proj|down_proj)(_scale)?$")


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
    ) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config
        linear_quant_config = non_expert_linear_quant_config(quant_config)
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config.cache_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward: nn.Module
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        if config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMoE(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
            )
        else:
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
            )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: ErgoRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input, returns the new residual and the
        input of `next_norm`'s projection (the next block or the head)."""
        residual, ffn_input = residual_norm(
            self.attention(positions, attention_input),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.eps,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_output = self.feed_forward(ffn_input)
        return residual_norm(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.eps,
            shared=shared,
            shared_scale=shared_scale,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class ErgoModel(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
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
        self.start_layer, self.end_layer = get_pp_indices(
            config.num_hidden_layers, pp_group.rank_in_group, pp_group.world_size
        )
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(
                vllm_config, layer_id, prefix=f"{prefix}.layers.{layer_id}"
            )
            if self.start_layer <= layer_id < self.end_layer
            else PPMissingLayer()
            for layer_id in range(config.num_hidden_layers)
        )
        if pp_group.is_last_rank:
            self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return IntermediateTensors(
            {
                "residual": torch.zeros(
                    (batch_size, self.config.hidden_size),
                    dtype=torch.float32,
                    device=device,
                )
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            residual = inputs_embeds.float()
            hidden_states = self.layers[0].attention_norm(residual).to(self.dtype)
        else:
            assert intermediate_tensors is not None
            residual = intermediate_tensors["residual"]
            hidden_states = residual_norm_input(
                residual,
                self.layers[self.start_layer].attention_norm.weight,
                self.config.rms_norm_eps,
                self.dtype,
            )
        aux_hidden_states: list[torch.Tensor] = []
        for layer_id in range(self.start_layer, self.end_layer):
            layer = self.layers[layer_id]
            # The aux state of layer i is the output of layer i - 1.
            self._take_aux_hidden_state(aux_hidden_states, layer_id, residual)
            if layer_id + 1 < self.end_layer:
                next_norm = self.layers[layer_id + 1].attention_norm
            elif get_pp_group().is_last_rank:
                next_norm = self.norm
            else:
                next_norm = layer.attention_norm
            residual, hidden_states = layer(
                positions, residual, hidden_states, next_norm
            )
        self._take_aux_hidden_state(aux_hidden_states, self.end_layer, residual)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "residual": residual,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _take_aux_hidden_state(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_id: int,
        residual: torch.Tensor,
    ) -> None:
        if (
            layer_id >= self._aux_first_local_layer
            and layer_id in self.aux_hidden_state_layers
        ):
            aux_hidden_states.append(residual.to(self.dtype))


class ErgoForCausalLM(nn.Module, SupportsPP, SupportsEagle3, MixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self._is_prequant_experts = isinstance(
            vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config)
        )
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

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]
        self.moe_layers = [m.experts for m in moe_ffns]
        self.num_moe_layers = len(moe_ffns)
        self._initial_slots: list[tuple[int, int, int]] = []
        if not moe_ffns:
            return
        example = moe_ffns[0]
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        # The shared expert is never a routed (EPLB) expert slot.
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts
        # `(physical expert, local slot, logical expert)` of each local physical
        # expert in the initial EPLB arrangement, ordered by slot.
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            example.n_logical_experts, example.n_redundant_experts
        )
        self._initial_slots = sorted(
            (
                (physical, slot, physical_to_logical[physical])
                for physical, slot in enumerate(example.physical_to_local_slot())
                if slot >= 0
            ),
            key=lambda entry: entry[1],
        )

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
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of `compute_logits`, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Expert slabs holding none of this rank's experts are never read."""
        if is_pp_missing_parameter(_param_name(name), self):
            return True
        slab = _EXPERT_SLAB_RE.fullmatch(name)
        if slab is None:
            return False
        first, end = int(slab.group(3)), int(slab.group(4))
        return not any(first <= logical < end for _, _, logical in self._initial_slots)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for checkpoint_name, weight in weights:
            name = _param_name(checkpoint_name)
            if is_pp_missing_parameter(name, self):
                continue
            slab = _EXPERT_SLAB_RE.fullmatch(name)
            if slab is not None:
                loaded |= self._load_experts(
                    slab.group(1).rsplit(".", 1)[0],
                    _expert_param_name(slab.group(2), is_scale=False),
                    int(slab.group(3)),
                    weight,
                    transpose=True,
                )
                continue
            whole = _EXPERT_WHOLE_RE.fullmatch(name)
            if whole is not None:
                is_scale = whole.group(3) is not None
                if is_scale and not self._is_prequant_experts:
                    raise ValueError(
                        f"Unexpected expert scale {checkpoint_name} without "
                        "pre-quantized expert quantization_config"
                    )
                loaded |= self._load_experts(
                    whole.group(1),
                    _expert_param_name(whole.group(2), is_scale),
                    0,
                    weight,
                    # Pre-quantized experts are `[E, out, in]`, others `[E, in, out]`.
                    transpose=not self._is_prequant_experts,
                )
                continue
            if name.endswith((".shared_up_proj", ".shared_down_proj")):
                # [in, out] in the checkpoint.
                module = self.get_submodule(name)
                module.weight.weight_loader(module.weight, weight.t())
                name += ".weight"
            elif name.endswith(".feed_forward.expert_output_norm.scale"):
                # [num_experts, hidden]: keep the rows of the local slots.
                name = name.removesuffix(".expert_output_norm.scale")
                name += ".experts.routed_experts.expert_output_norm_scale"
                param = params[name]
                logicals = [logical for _, _, logical in self._initial_slots]
                # Through the weight loader, so online quantization's layerwise
                # loading counts these elements toward the layer.
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, weight[logicals])
            elif name.endswith(".feed_forward.gate_kernel"):
                # [hidden, num_experts] in the checkpoint.
                params[name].data.copy_(weight.t().to(torch.bfloat16))
            else:
                if name not in params:
                    raise ValueError(f"Unknown Ergo tensor {checkpoint_name}")
                param = params[name]
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader is None:
                    if param.shape != weight.shape:
                        raise ValueError(
                            f"Ergo weight {checkpoint_name} has shape "
                            f"{tuple(weight.shape)}, expected {tuple(param.shape)}"
                        )
                    param.data.copy_(weight)
                else:
                    weight_loader(param, weight)
            loaded.add(name)
        return loaded

    def _load_experts(
        self,
        feed_forward_name: str,
        param_name: str,
        first: int,
        experts: torch.Tensor,
        transpose: bool,
    ) -> set[str]:
        """Load the logical experts `first`.. of `experts` into every physical
        expert that replicates them; the experts' weight loader keeps only the
        local ones."""
        routed_experts = self.get_submodule(
            f"{feed_forward_name}.experts"
        ).routed_experts
        shard_id = "w1" if param_name.startswith("w13") else "w2"
        param = getattr(routed_experts, param_name)
        for physical, _, logical in self._initial_slots:
            if first <= logical < first + experts.shape[0]:
                expert = experts[logical - first]
                param.weight_loader(
                    param,
                    expert.t() if transpose else expert,
                    param_name,
                    shard_id=shard_id,
                    expert_id=physical,
                )
        return {
            name
            for name, _ in routed_experts.named_parameters(
                prefix=f"{feed_forward_name}.experts.routed_experts"
            )
            if name.endswith(param_name)
        }


def _param_name(checkpoint_name: str) -> str:
    if checkpoint_name.startswith("output."):
        return "lm_head." + checkpoint_name.removeprefix("output.")
    return "model." + checkpoint_name.replace("tok_embeddings.", "embed_tokens.", 1)


def _expert_param_name(leaf: str, is_scale: bool) -> str:
    base = "w13" if leaf == "up_proj" else "w2"
    return f"{base}_weight_scale" if is_scale else f"{base}_weight"
