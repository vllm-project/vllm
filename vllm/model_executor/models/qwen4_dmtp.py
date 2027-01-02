# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hyper-connection DFlash2 draft for the Qwen4 DMTP checkpoint."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

from .qwen3_dflash import DFlashQwen3Attention, DFlashQwen3Model
from .qwen3_dflash2 import DFlash2Qwen3DecoderLayer, DFlash2Qwen3Model
from .qwen3_dmtp import DMTPQwen3ForCausalLM
from .utils import ShardId, WeightsMapper, maybe_prefix


def _hc_config(config, dtype: torch.dtype) -> HyperConnectionConfig:
    draft = config.dflash_config
    return HyperConnectionConfig(
        hc_count=int(draft["hc_count"]),
        hidden_size=config.hidden_size,
        hc_lowrank=int(draft["hc_lowrank"]),
        rms_norm_eps=config.rms_norm_eps,
        params_dtype=dtype,
        hc_per_branch_norm=True,
    )


class Qwen4DMTPAttention(DFlashQwen3Attention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        eps = self.q_norm.variance_epsilon
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=eps)
        self.output_gate_proj = ColumnParallelLinear(
            self.hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            quant_config=kwargs.get("quant_config"),
            prefix=maybe_prefix(self.layer_name, "output_gate_proj"),
            return_bias=False,
        )

    def apply_attention_output(
        self, output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return output * torch.sigmoid(self.output_gate_proj(hidden_states))


class Qwen4DMTPDecoderLayer(DFlash2Qwen3DecoderLayer):
    attention_cls = Qwen4DMTPAttention

    def __init__(self, vllm_config: VllmConfig, *, config, prefix="", **kwargs):
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

        super().__init__(vllm_config, config=config, prefix=prefix, **kwargs)
        del self.input_layernorm, self.post_attention_layernorm
        hc_config = _hc_config(config, vllm_config.model_config.dtype)
        self.attn_hc = GatedResidual(hc_config, prefix=maybe_prefix(prefix, "attn_hc"))
        self.mlp_hc = GatedResidual(hc_config, prefix=maybe_prefix(prefix, "mlp_hc"))
        self.clip_attn_output = config.dflash_config.get("clip_attn_output")
        self.clip_mlp_output = config.dflash_config.get("clip_mlp_output")

    def forward(  # type: ignore[override]
        self,
        positions: torch.Tensor,
        streams: torch.Tensor,
        block_output: torch.Tensor | None,
        injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if block_output is None:
            streams, mixed, injection = self.attn_hc.mix(streams)
        else:
            streams, mixed, injection = self.attn_hc.combine_and_mix(
                streams, block_output, injection
            )
        mixed, coefficients = self.attention_conv.prepare(mixed)
        output = self.self_attn(positions=positions, hidden_states=mixed)
        output = self.attention_conv.finish(output, coefficients)
        if self.clip_attn_output is not None:
            output = output.clamp(-self.clip_attn_output, self.clip_attn_output)
        streams, mixed, injection = self.mlp_hc.combine_and_mix(
            streams, output, injection
        )
        mixed, coefficients = self.mlp_conv.prepare(mixed)
        output = self.mlp_conv.finish(self.mlp(mixed), coefficients)
        if self.clip_mlp_output is not None:
            output = output.clamp(-self.clip_mlp_output, self.clip_mlp_output)
        return streams, output, injection


class Qwen4T1Residual(nn.Module):
    def __init__(self, config, dtype: torch.dtype) -> None:
        super().__init__()
        layout = config.dflash_config
        hidden = config.hidden_size
        rank = int(layout["mtp_t1_residual_rank"])
        self.norm = RMSNorm(
            hidden, eps=float(layout["mtp_t1_residual_eps"]), dtype=dtype
        )
        self.down_proj = nn.Linear(hidden, rank, bias=False, dtype=dtype)
        self.proj = nn.Linear(rank, hidden, bias=False, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(self.down_proj(self.norm(hidden_states)))


class Qwen4DMTPModel(DFlash2Qwen3Model):
    decoder_layer_cls = Qwen4DMTPDecoderLayer
    hf_to_vllm_mapper = DFlashQwen3Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_stacked={
            f"{hc}.input_mix_weight_down.weight": (
                f"{hc}.input_mix_weight_down_block_inject.weight",
                0,
            )
            for hc in ("attn_hc", "mlp_hc")
        }
        | {
            f"{hc}.block_inject_weight.weight": (
                f"{hc}.input_mix_weight_down_block_inject.weight",
                1,
            )
            for hc in ("attn_hc", "mlp_hc")
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id=0, prefix=""):
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        del self.norm
        dtype = vllm_config.model_config.dtype
        hc_config = _hc_config(self.config, dtype)
        self.hc_count = hc_config.hc_count
        self.hc_mixer = GatedResidual(
            hc_config, use_combine=False, prefix=maybe_prefix(prefix, "hc_mixer")
        )
        self.hidden_norm = GemmaRMSNorm(
            self.config.hidden_size, eps=self.config.rms_norm_eps
        )
        self.mtp_prefix_conditioner = Qwen4T1Residual(self.config, dtype)

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        return self.hidden_norm(context_states)

    def _normalize_context_k(self, all_k: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                layer.self_attn.k_norm(keys)
                for layer, keys in zip(self.layers, all_k.unbind(0), strict=True)
            ]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)
        streams = torch.cat([input_embeds] * self.hc_count, dim=-1)
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        for layer in self.layers:
            streams, block_output, injection = layer(
                positions, streams, block_output, injection
            )
        assert block_output is not None
        _, hidden, _ = self.hc_mixer.combine_and_mix(streams, block_output, injection)
        return hidden

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        shards: dict[str, set[ShardId | None]] = {}

        def track_shards():
            for name, weight in weights:
                mapped = self.hf_to_vllm_mapper._map_name_with_shard(name)
                if mapped is not None:
                    param_name, shard = mapped
                    seen = shards.setdefault(param_name, set())
                    if isinstance(shard, list):
                        seen.update(shard)
                    else:
                        seen.add(shard)
                yield name, weight

        loaded = super().load_weights(track_shards())
        expected = {
            name
            for name, _ in self.named_parameters()
            if not name.startswith("embed_tokens.") and name != "mask_embedding"
        }
        if missing := expected - loaded:
            raise ValueError(f"Qwen4 DMTP draft weights missing: {sorted(missing)}")
        required: set[ShardId]
        for name in expected:
            if name.endswith("qkv_proj.weight"):
                required = {"q", "k", "v"}
            elif name.endswith(("gate_up_proj.weight", "down_block_inject.weight")):
                required = {0, 1}
            else:
                continue
            actual = shards.get(name, set())
            if None not in actual and not required.issubset(actual):
                raise ValueError(f"Qwen4 DMTP draft weight {name} has missing shards")
        return loaded


class Qwen4DMTPForCausalLM(DMTPQwen3ForCausalLM):
    model_cls = Qwen4DMTPModel

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        return super().load_weights(
            (name.removeprefix("model."), weight) for name, weight in weights
        )
