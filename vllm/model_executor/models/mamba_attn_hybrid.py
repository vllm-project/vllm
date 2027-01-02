# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm, RMSNormGated
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.v1.worker.gpu.spec_decode.mamba_attn_hybrid.config import (
    MambaAttnHybridSpeculatorConfig,
)

from .qwen3 import Qwen3MLP
from .qwen3_dflash import DFlashQwen3Attention, dflash_has_any_non_causal
from .qwen3_dspark import DSparkMarkovHead, Qwen3DSparkForCausalLM
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    maybe_prefix,
)


class MambaMixer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        state_size: int,
        num_groups: int,
        conv_kernel: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.state_size = state_size
        self.num_groups = num_groups
        self.inner_size = num_heads * head_dim
        self.conv_dim = self.inner_size + 2 * num_groups * state_size
        self.in_proj = nn.Linear(
            hidden_size, self.inner_size + self.conv_dim + num_heads, bias=False
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            conv_kernel,
            groups=self.conv_dim,
            padding=conv_kernel - 1,
        )
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.D = nn.Parameter(torch.ones(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_heads))
        self.norm = RMSNormGated(self.inner_size, eps=1e-5, norm_before_gate=False)
        self.out_proj = nn.Linear(self.inner_size, hidden_size, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, initial_state: torch.Tensor
    ) -> torch.Tensor:
        num_blocks, block_len, _ = hidden_states.shape
        gate, xbc, dt = torch.split(
            self.in_proj(hidden_states),
            [self.inner_size, self.conv_dim, self.num_heads],
            dim=-1,
        )
        assert self.conv1d.bias is not None
        kernel = self.conv1d.weight.squeeze(1).float()
        padded = F.pad(xbc.float(), (0, 0, kernel.shape[1] - 1, 0))
        conv = self.conv1d.bias.float() + sum(
            kernel[:, k] * padded[:, k : k + block_len] for k in range(kernel.shape[1])
        )
        x, B, C = torch.split(
            F.silu(conv.to(xbc.dtype)),
            [
                self.inner_size,
                self.num_groups * self.state_size,
                self.num_groups * self.state_size,
            ],
            dim=-1,
        )

        heads_per_group = self.num_heads // self.num_groups
        x = x.reshape(num_blocks, block_len, self.num_heads, self.head_dim).float()
        B = B.reshape(num_blocks, block_len, self.num_groups, self.state_size).float()
        C = C.reshape(num_blocks, block_len, self.num_groups, self.state_size).float()
        B = B.repeat_interleave(heads_per_group, dim=2)
        C = C.repeat_interleave(heads_per_group, dim=2)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        A = -torch.exp(self.A_log.float())
        D = self.D.float()

        state = initial_state
        outputs = []
        for t in range(block_len):
            decay = torch.exp(dt[:, t] * A)
            update = dt[:, t][..., None, None] * (
                x[:, t][..., None] * B[:, t][:, :, None, :]
            )
            state = decay[..., None, None] * state + update
            outputs.append(
                (state * C[:, t][:, :, None, :]).sum(-1) + D[None, :, None] * x[:, t]
            )
        y = torch.stack(outputs, dim=1).to(hidden_states.dtype)
        y = y.reshape(num_blocks, block_len, self.inner_size)
        return self.out_proj(self.norm(y, gate))


class MambaLayer(nn.Module):
    def __init__(self, config, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.ssm_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ssm = MambaMixer(
            config.hidden_size,
            config.mamba_num_heads,
            config.mamba_head_dim,
            config.mamba_d_state,
            config.mamba_n_groups,
            config.mamba_conv_kernel,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> torch.Tensor:
        blocks = self.ssm_norm(hidden_states).reshape(
            -1, self.block_size, hidden_states.shape[-1]
        )
        output = self.ssm(blocks, initial_state)
        return hidden_states + output.reshape(hidden_states.shape)


class AttentionLayer(nn.Module):
    def __init__(
        self,
        config,
        rope_parameters: dict,
        sliding_window: int | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = DFlashQwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_parameters=rope_parameters,
            max_position=config.max_position_embeddings,
            head_dim=getattr(config, "head_dim", None),
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config, "attention_bias", False),
            sliding_window=sliding_window,
            causal=not dflash_has_any_non_causal(config),
            cache_config=get_current_vllm_config().cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> torch.Tensor:
        attn = self.self_attn.attn
        shared_layer_name = attn.kv_sharing_target_layer_name
        # Share the prefix but write the draft tokens into the lookahead slots.
        attn.kv_sharing_target_layer_name = None
        try:
            output = self.self_attn(positions, self.input_layernorm(hidden_states))
        finally:
            attn.kv_sharing_target_layer_name = shared_layer_name
        return hidden_states + output


class MLPLayer(nn.Module):
    def __init__(
        self, config, quant_config: QuantizationConfig | None, prefix: str
    ) -> None:
        super().__init__()
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> torch.Tensor:
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


@support_torch_compile
class MambaAttnHybridModel(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={"seed_projs.0.": "seed_proj."},
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    def __init__(
        self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix: str = ""
    ) -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        config = speculative_config.draft_model_config.hf_config
        self.config = config
        self.block_size = speculative_config.num_speculative_tokens + 1
        quant_config = get_draft_quant_config(vllm_config)

        layer_types = set(getattr(config, "layer_types", None) or ["full_attention"])
        if len(layer_types) > 1:
            raise ValueError(
                "mamba_attn_hybrid needs every attention layer to have the same "
                f"layer type, got {sorted(layer_types)}."
            )
        sliding_window = (
            config.sliding_window if "sliding_attention" in layer_types else None
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        layers: list[nn.Module] = []
        attn_rope = getattr(config, "attn_rope", None)
        attention_idx = 0
        for i, layer_type in enumerate(config.block_pattern):
            layer_prefix = maybe_prefix(prefix, f"layers.{i + start_layer_id}")
            if layer_type == "mamba":
                layers.append(MambaLayer(config, self.block_size))
            elif layer_type == "attention":
                rope = (
                    config.rope_parameters
                    if attn_rope is None
                    else attn_rope[attention_idx]
                )
                layers.append(
                    AttentionLayer(
                        config, rope, sliding_window, quant_config, layer_prefix
                    )
                )
                attention_idx += 1
            else:
                layers.append(MLPLayer(config, quant_config, layer_prefix))
        self.layers = nn.ModuleList(layers)

        num_target_layers = len(config.eagle_aux_hidden_state_layer_ids)
        self.fc = nn.Linear(
            num_target_layers * config.hidden_size, config.hidden_size, bias=False
        )
        self.register_buffer(
            "latent_seed",
            torch.zeros(
                vllm_config.scheduler_config.max_num_seqs,
                self.fc.in_features,
                dtype=self.fc.weight.dtype,
                device=self.fc.weight.device,
            ),
            persistent=False,
        )
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.seed_proj = nn.Linear(
            config.hidden_size,
            config.mamba_num_heads * config.mamba_head_dim * config.mamba_d_state,
            bias=False,
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            config.draft_vocab_size,
            config.markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
        )
        self.confidence_head = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        hidden_states = inputs_embeds
        num_reqs = hidden_states.shape[0] // self.block_size
        initial_state = (
            self.seed_proj(self.hidden_norm(self.fc(self.latent_seed[:num_reqs])))
            .view(
                num_reqs,
                self.config.mamba_num_heads,
                self.config.mamba_head_dim,
                self.config.mamba_d_state,
            )
            .float()
        )
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, initial_state)
        return self.norm(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class MambaAttnHybridForCausalLM(Qwen3DSparkForCausalLM):
    speculator_config_class = MambaAttnHybridSpeculatorConfig
    model_cls = MambaAttnHybridModel

    def process_weights_after_loading(self) -> None:
        # H-Spec reads the target cache and needs no DFlash context projections.
        return

    def attention_layers(self) -> list[AttentionLayer]:
        return [
            layer for layer in self.model.layers if isinstance(layer, AttentionLayer)
        ]

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.attention_layers()]

    def get_draft_attn_causal(self) -> list[bool]:
        return [layer.self_attn.causal for layer in self.attention_layers()]

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        # The target already populated the shared KV cache.
        return
