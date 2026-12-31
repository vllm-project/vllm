# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 text backbone.

* Attention: GQA, per-head QK RMSNorm, one sink logit per query head. Five
  sliding-window layers (window 512, RoPE) then one full layer without position
  encoding. Positions are `[N]`, or `[3,N]` (interleaved MRoPE) when the
  multimodal class passes image/video grids.
* Layer 0 is a dense SwiGLU. Every other layer is a latent MoE: an fp32 sigmoid router
  selects `top_k(s + bias)` and weights by `s / sum(s) * routed_scaling_factor`.
  Tokens are projected to the latent width, run through the routed experts,
  RMS-normalized and projected back. One shared expert runs on the full hidden state.

Two checkpoint layouts load (query head `h` uses KV head `h // groups`):

* split: `{q,k,v}_proj`, `{gate,up}_proj`, and expert `gate_proj`/`up_proj`
  tensors of shape `[E, I, L]`.
* fused: `qkv_proj` with rows grouped per KV head, `[Hkv, Hq/Hkv + 2, hd]` (the
  group's query heads, then its key, then its value), and
  `gate_up_proj` = `[gate; up]`.

Tensor parallelism shards attention heads, SwiGLU and expert widths, and the LM head
(vocabulary rows). The router, latent projections and embedding are replicated.
With `--enable-expert-parallel` whole experts are placed on ranks instead.
No pipeline parallelism.
"""

from collections.abc import Generator, Iterable
from contextlib import contextmanager

import regex as re
import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, RoutedExperts
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload import weight_update_active
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    make_attention_sink,
)
from vllm.model_executor.models.cosmos4_loop import Cosmos4LoopFeedback
from vllm.model_executor.models.cosmos4_rope import DEFAULT_MROPE_SECTION, rotary_angles
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.utils import maybe_prefix
from vllm.transformers_utils.configs.cosmos4 import Cosmos4TextConfig
from vllm.v1.attention.backend import AttentionType

SLIDING_ATTENTION = "sliding_attention"


class Cosmos4RMSNorm(nn.Module):
    """`x * rsqrt(mean(x^2) + eps) * weight` in fp32, rounded once."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [...,D]
        x32 = x.to(torch.float32)
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.to(torch.float32) * x32).to(x.dtype)


class Cosmos4MLP(nn.Module):
    """SwiGLU with an fp32 product rounded once (dense layer and shared expert)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        prefix: str,
        quant_config: QuantizationConfig | None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,D]
        gate, up = self.gate_up_proj(x).float().chunk(2, dim=-1)
        return self.down_proj((F.silu(gate) * up).to(x.dtype))


class Cosmos4Router(nn.Module):
    def __init__(self, config: Cosmos4TextConfig) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size), requires_grad=False
        )
        # Keep selection bias in fp32 because rounding can change the chosen experts.
        self.expert_bias = nn.Parameter(
            torch.zeros(config.num_experts, dtype=torch.float32), requires_grad=False
        )

    def logits(self, x: torch.Tensor) -> torch.Tensor:  # [N,D] -> [N,E] fp32
        return F.linear(x.to(torch.float32), self.weight.to(torch.float32))


class Cosmos4MoE(nn.Module):
    def __init__(
        self,
        config: Cosmos4TextConfig,
        prefix: str,
        quant_config: QuantizationConfig | None,
    ) -> None:
        super().__init__()
        if (
            config.scoring_func != "sigmoid"
            or not config.router_bias_for_selection_only
        ):
            raise ValueError("Cosmos4 routing is sigmoid with a selection-only bias")
        self.router = Cosmos4Router(config)
        self.latent_down_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.latent_down_proj",
        )
        self.latent_norm: nn.Module = (
            Cosmos4RMSNorm(config.moe_latent_size, config.rms_norm_eps)
            if config.use_latent_norm
            else nn.Identity()
        )
        self.latent_up_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.latent_up_proj",
        )
        self.shared_expert: Cosmos4MLP | None = (
            Cosmos4MLP(
                config.hidden_size,
                config.shared_expert_intermediate_size,
                f"{prefix}.shared_expert",
                quant_config,
            )
            if config.num_shared_experts
            else None
        )
        self.experts = FusedMoEFactory(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob and config.num_experts_per_tok > 1,
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.router.expert_bias,
            routed_scaling_factor=config.routed_scaling_factor,
            quant_config=quant_config,
            activation="silu",
            prefix=f"{prefix}.experts",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,D]
        routed = self.experts(
            hidden_states=self.latent_down_proj(x), router_logits=self.router.logits(x)
        )  # [N,L]
        output = self.latent_up_proj(self.latent_norm(routed))
        if self.shared_expert is not None:
            output = output + self.shared_expert(x)
        return output


class Cosmos4Attention(nn.Module):
    def __init__(
        self,
        config: Cosmos4TextConfig,
        layer_idx: int,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        sliding = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.use_rope = sliding or config.full_attention_rope
        self.rope_theta = float(config.rope_parameters["rope_theta"])
        section = config.rope_parameters.get("mrope_section", DEFAULT_MROPE_SECTION)
        self.mrope_section: tuple[int, int, int] = (
            int(section[0]),
            int(section[1]),
            int(section[2]),
        )
        bias = config.attention_bias
        # Each rank holds Hq/tp consecutive query heads and their KV heads.
        # When TP exceeds the KV head count, each rank holds one replicated KV head.
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=bias,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=bias,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_norm: nn.Module = (
            Cosmos4RMSNorm(self.head_dim, config.rms_norm_eps)
            if config.use_qk_norm
            else nn.Identity()
        )
        self.k_norm: nn.Module = (
            Cosmos4RMSNorm(self.head_dim, config.rms_norm_eps)
            if config.use_qk_norm
            else nn.Identity()
        )
        # Checkpoint name: `sink_logit`.
        self.sinks = (
            make_attention_sink(self.num_heads) if config.use_attention_sinks else None
        )

        def make_attention(name: str) -> Attention:
            return Attention(
                self.num_heads,
                self.head_dim,
                self.head_dim**-0.5,
                num_kv_heads=self.num_kv_heads,
                cache_config=vllm_config.cache_config,
                quant_config=vllm_config.quant_config,
                per_layer_sliding_window=config.sliding_window if sliding else None,
                attn_type=AttentionType.DECODER,
                prefix=f"{prefix}.{name}",
                sinks=self.sinks,
            )

        # Repeated passes share projections but need distinct KV cache handles.
        self.attn = make_attention("attn")
        self.loop_attn = self.loop_attn2 = None
        if (
            config.loop_enabled
            and config.loop_core_start <= layer_idx < config.loop_core_end
        ):
            self.loop_attn = make_attention("loop_pass1.attn")
            if config.loop_num_passes == 3:
                self.loop_attn2 = make_attention("loop_pass2.attn")

    def _rotate(
        self, states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:  # [N,H,hd]
        states32 = states.to(torch.float32)
        first, second = states32.chunk(2, dim=-1)
        return (states32 * cos + torch.cat((-second, first), dim=-1) * sin).to(
            states.dtype
        )

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, loop_pass: int = 0
    ) -> torch.Tensor:  # [N,D], [N]
        num_tokens = x.shape[0]
        query, key, value = self.qkv_proj(x).split(
            [
                self.num_heads * self.head_dim,
                self.num_kv_heads * self.head_dim,
                self.num_kv_heads * self.head_dim,
            ],
            dim=-1,
        )
        query = self.q_norm(query.view(num_tokens, self.num_heads, self.head_dim))
        key = self.k_norm(key.view(num_tokens, self.num_kv_heads, self.head_dim))
        if self.use_rope:
            freqs = rotary_angles(
                positions, self.head_dim, self.rope_theta, self.mrope_section
            )  # [N,hd/2]
            emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [N,1,hd]
            cos, sin = emb.cos(), emb.sin()
            query, key = self._rotate(query, cos, sin), self._rotate(key, cos, sin)
        attention = (self.attn, self.loop_attn, self.loop_attn2)[loop_pass]
        if attention is None:
            raise ValueError("A repeated attention call needs its own KV cache handle")
        output = attention(
            query.reshape(num_tokens, -1), key.reshape(num_tokens, -1), value
        )
        return self.o_proj(output.reshape(num_tokens, -1))


class Cosmos4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Cosmos4TextConfig,
        layer_idx: int,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.self_attn = Cosmos4Attention(
            config, layer_idx, vllm_config, f"{prefix}.self_attn"
        )
        self.mlp: nn.Module = (
            Cosmos4MLP(
                config.hidden_size,
                config.intermediate_size,
                f"{prefix}.mlp",
                vllm_config.quant_config,
            )
            if layer_idx in config.mlp_only_layers
            else Cosmos4MoE(config, f"{prefix}.mlp", vllm_config.quant_config)
        )
        self.input_layernorm = Cosmos4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Cosmos4RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, loop_pass: int = 0
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions, loop_pass=loop_pass)
        return x + self.mlp(self.post_attention_layernorm(x))


# Tokens occupy the last axis: [N] for text, [3,N] from the multimodal class.
@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": -1, "inputs_embeds": 0}
)
class Cosmos4TextModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Cosmos4TextConfig = vllm_config.model_config.hf_config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Cosmos4DecoderLayer(config, index, vllm_config, f"{prefix}.layers.{index}")
            for index in range(config.num_hidden_layers)
        )
        self.norm = Cosmos4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.loop_enabled = config.loop_enabled
        self.loop_v2_enabled: bool = getattr(config, "loop_v2_enabled", False)
        self.loop_num_passes: int = config.loop_num_passes
        self.loop_core_start = config.loop_core_start
        self.loop_core_end = config.loop_core_end
        self.loop_feedback = (
            Cosmos4LoopFeedback(
                config.hidden_size, config.loop_gate_rank, config.rms_norm_eps
            )
            if config.loop_enabled
            else None
        )

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if layers and (self.loop_enabled or self.loop_v2_enabled):
            raise ValueError(
                "Cosmos4 loop checkpoints run core layers multiple times, "
                "so their auxiliary hidden states are ambiguous."
            )
        super()._set_aux_hidden_state_layers(layers)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        if not self.loop_enabled:
            # State 0 is the merged input. State i+1 includes layer i's residual
            # and precedes the final norm, including at the last layer.
            # Cosmos4 adds residuals out of place, so these tensors can be shared.
            aux_layers = self.aux_hidden_state_layers
            aux = [x] if 0 in aux_layers else []
            for index, layer in enumerate(self.layers, start=1):
                x = layer(x, positions)
                if index in aux_layers:
                    aux.append(x)
            final = self.norm(x)
            return (final, aux) if aux else final
        loop_feedback = self.loop_feedback
        assert loop_feedback is not None
        for index in range(self.loop_core_start):
            x = self.layers[index](x, positions)
        anchor = x
        for index in range(self.loop_core_start, self.loop_core_end):
            x = self.layers[index](x, positions)
        for loop_pass in range(1, self.loop_num_passes):
            x = loop_feedback(anchor, x)  # [N,D]
            for index in range(self.loop_core_start, self.loop_core_end):
                x = self.layers[index](x, positions, loop_pass=loop_pass)  # [N,D]
        for index in range(self.loop_core_end, len(self.layers)):
            x = self.layers[index](x, positions)
        return self.norm(x)


_EXPERT_TENSOR = re.compile(r"(.*\.mlp\.experts)\.(gate|up|down|gate_up)_proj$")
_INDEXED_EXPERT = re.compile(
    r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\."
    r"(weight|weight_scale|weight_scale_2|input_scale)"
)
_QKV = re.compile(
    r"(.*\.self_attn)\.(q|k|v|qkv)_proj\."
    r"(weight|bias|weight_scale|weight_scale_2|input_scale)$"
)
_SPLIT_GATE_UP = re.compile(r"(.*)\.(gate_proj|up_proj)\.(\w+)$")


class Cosmos4ForCausalLM(nn.Module, SupportsEagle3):
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    _expert_shards: dict[tuple[str, str], set[int]] | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config: Cosmos4TextConfig = vllm_config.model_config.hf_config
        self.model = Cosmos4TextModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        self.lm_head = ParallelLMHead(self.config.vocab_size, self.config.hidden_size)
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @contextmanager
    def track_expert_weights(self) -> Generator[None]:
        """Check all language-model groups in a checkpoint together."""
        if self._expert_shards is not None or weight_update_active():
            yield
            return

        # Snapshot local counts before online quantization repacks the weights.
        expected = {}
        for prefix, experts in self.named_modules():
            if not isinstance(experts, RoutedExperts):
                continue
            method = experts.quant_method
            for field, param in experts.named_parameters(recurse=False):
                if not field.startswith(("w13_", "w2_")):
                    continue
                if field.endswith("_input_scale") and (
                    getattr(method, "per_token_activation", False)
                    or getattr(method, "use_a16", False)
                ):
                    continue
                expected[f"{prefix}.{field}"] = param.shape
        self._expert_shards = {}
        try:
            yield
            for name, shape in expected.items():
                shards = ("w1", "w3") if ".w13_" in name else ("w2",)
                if name.endswith("w13_input_scale") and len(shape) == 1:
                    # Either projection can supply the shared activation scale.
                    gate = self._expert_shards.setdefault((name, "w1"), set())
                    gate.update(self._expert_shards.get((name, "w3"), ()))
                    shards = ("w1",)
                for shard in shards:
                    count = len(self._expert_shards.get((name, shard), ()))
                    if count != shape[0]:
                        raise ValueError(
                            f"Incomplete {name} ({shard}): loaded {count} of "
                            f"{shape[0]} experts"
                        )
        finally:
            self._expert_shards = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with self.track_expert_weights():
            return self._load_weights(weights)

    def _load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        loaded_parts: dict[str, set[str]] = {}

        def load(target: str, tensor: torch.Tensor, *args: object) -> None:
            param = params[target]
            getattr(param, "weight_loader", default_weight_loader)(param, tensor, *args)
            loaded.add(target)

        def load_experts(
            base: str,
            projection: str,
            tensor: torch.Tensor,
            kind: str = "weight",
            expert_id: int | None = None,
        ) -> None:
            shard = {"gate": "w1", "up": "w3", "down": "w2"}[projection]
            fused = "w2" if shard == "w2" else "w13"
            target = f"{base}.routed_experts.{fused}_{kind}"
            param = params[target]
            if expert_id is not None and expert_id >= self.config.num_experts:
                raise ValueError(f"Invalid expert ID {expert_id} for {base}")
            if kind == "weight":
                rows, cols = (
                    self.config.moe_intermediate_size,
                    self.config.moe_latent_size,
                )
                if projection == "down":
                    rows, cols = cols, rows
                if param.dtype == torch.uint8:  # Two NVFP4 values per byte.
                    cols //= 2
                shape = (
                    (rows, cols)
                    if expert_id is not None
                    else (self.config.num_experts, rows, cols)
                )
                if tensor.shape != shape:
                    raise ValueError(
                        f"Expected {target} ({shard}) shape {shape}, "
                        f"got {tuple(tensor.shape)}"
                    )

            # Use the parameter loader so online quantization can buffer shards.
            loader = getattr(param, "weight_loader", None)
            if loader is None:
                raise ValueError(f"Missing expert weight loader for {target}")
            items = enumerate(tensor) if expert_id is None else [(expert_id, tensor)]
            for index, part in items:
                if not loader(param, part, target, shard, index, return_success=True):
                    continue
                if self._expert_shards is not None:
                    self._expert_shards.setdefault((target, shard), set()).add(index)
                loaded.add(target)

        for name, tensor in weights:
            if (match := _INDEXED_EXPERT.fullmatch(name)) is not None:
                base, expert_id, projection, kind = match.groups()
                load_experts(base, projection, tensor, kind, int(expert_id))
                continue
            if (match := _EXPERT_TENSOR.fullmatch(name)) is not None:
                base, projection = match.groups()
                if projection == "gate_up":
                    if tensor.ndim != 3 or tensor.shape[1] % 2:
                        raise ValueError(f"Invalid {name} shape {tuple(tensor.shape)}")
                    gate, up = tensor.chunk(2, dim=1)
                    load_experts(base, "gate", gate)
                    load_experts(base, "up", up)
                else:
                    load_experts(base, projection, tensor)
                continue
            if (match := _QKV.fullmatch(name)) is not None:
                base, proj, kind = match.groups()
                target = f"{base}.qkv_proj.{kind}"
                if proj != "qkv":
                    load(target, tensor, proj)
                    continue
                if kind != "weight" and kind != "bias" and tensor.numel() == 1:
                    for shard in ("q", "k", "v"):
                        load(target, tensor, shard)
                    continue
                # Fused rows [Hkv, Hq/Hkv + 2, hd]: query heads, key, value per group.
                hkv, hd = self.config.num_key_value_heads, self.config.head_dim
                groups = self.config.num_attention_heads // hkv
                rows = tensor.view(hkv, groups + 2, hd, *tensor.shape[1:])
                load(target, rows[:, :groups].reshape(-1, *tensor.shape[1:]), "q")
                load(target, rows[:, groups].reshape(-1, *tensor.shape[1:]), "k")
                load(target, rows[:, groups + 1].reshape(-1, *tensor.shape[1:]), "v")
                continue
            if (match := _SPLIT_GATE_UP.fullmatch(name)) is not None:
                base, proj, kind = match.groups()
                target = f"{base}.gate_up_proj.{kind}"
                param = params[target]
                param.weight_loader(param, tensor, 0 if proj == "gate_proj" else 1)
                done = loaded_parts.setdefault(target, set())
                done.add(proj)
                if len(done) == 2:
                    loaded.add(target)
                continue
            load(name.replace(".self_attn.sink_logit", ".self_attn.sinks"), tensor)
        required_gate = {
            name for name in params if name.startswith("model.loop_feedback.")
        }
        if required_gate - loaded:
            raise ValueError(
                "Missing loop gate checkpoint weights: "
                f"{sorted(required_gate - loaded)}"
            )
        return loaded


class Cosmos4LoopForCausalLM(Cosmos4ForCausalLM):
    """Runtime alias that requires a loop-enabled checkpoint configuration."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if not getattr(vllm_config.model_config.hf_config, "loop_enabled", False):
            raise ValueError(
                "Cosmos4LoopForCausalLM requires loop_enabled in the checkpoint config"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
