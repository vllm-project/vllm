# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PreTrainedConfig


class CohereDSparkConfig(PreTrainedConfig):
    model_type = "cohere_dspark"
    has_no_defaults_at_init = True

    def __init__(
        self,
        *,
        vocab_size: int,
        draft_vocab_size: int,
        num_hidden_layers: int,
        layer_types: list[str],
        sliding_window: int,
        target_layer_ids: list[int],
        mask_token_id: int,
        block_size: int,
        markov_head_type: str,
        markov_rank: int,
        rope_theta: float,
        rope_style: str,
        rotary_pct: float = 1.0,
        partial_rotary_factor: float = 1.0,
        rope_parameters: dict | None = None,
        **kwargs,
    ) -> None:
        if layer_types != ["sliding_attention"] * num_hidden_layers or (
            num_hidden_layers <= 0 or sliding_window <= 0
        ):
            raise ValueError("Cohere DSpark requires sliding attention in every layer.")
        if not target_layer_ids or target_layer_ids != sorted(set(target_layer_ids)):
            raise ValueError("Cohere DSpark requires ascending, unique target taps.")
        if target_layer_ids[0] < 0 or not 0 <= mask_token_id < vocab_size:
            raise ValueError("Invalid Cohere DSpark target tap or mask token ID.")
        if block_size < 2 or not 0 < draft_vocab_size < vocab_size:
            raise ValueError("Cohere DSpark requires a block and a compact head.")
        if markov_head_type != "rnn" or markov_rank <= 0:
            raise ValueError("Cohere DSpark requires a recurrent Markov head.")
        if kwargs.get("dspark_draft_topk") is not None:
            raise ValueError("Cohere DSpark does not support dspark_draft_topk.")

        expected = {
            "hidden_act": "silu",
            "use_gated_activation": True,
            "transformer_block_type": "vanilla",
            "norm_type": "rms_norm",
            "attention_bias": False,
            "use_qk_norm": False,
            "use_aux_hidden_state": True,
            "sample_from_anchor": True,
            "is_causal": False,
            "tie_word_embeddings": False,
            "logit_scale": 1.0,
        }
        for name, value in expected.items():
            if kwargs.pop(name, value) != value:
                raise ValueError(f"Cohere DSpark requires {name}={value!r}.")

        rope = dict(rope_parameters or {})
        rope.setdefault("rope_theta", rope_theta)
        rope.setdefault("rope_type", "default")
        if (
            rope_style != "interleave"
            or rotary_pct != 1.0
            or partial_rotary_factor != 1.0
            or rope.pop("partial_rotary_factor", 1.0) != 1.0
            or rope != {"rope_type": "default", "rope_theta": rope_theta}
        ):
            raise ValueError("Cohere DSpark requires default, interleaved RoPE.")

        super().__init__(**expected, **kwargs)
        self.vocab_size = vocab_size
        self.draft_vocab_size = draft_vocab_size
        self.num_hidden_layers = num_hidden_layers
        self.layer_types = layer_types
        self.sliding_window = sliding_window
        self.target_layer_ids = target_layer_ids
        self.mask_token_id = mask_token_id
        self.block_size = block_size
        self.markov_head_type = markov_head_type
        self.markov_rank = markov_rank
        self.rope_style = rope_style
        self.rope_theta = rope_theta
        self.rope_parameters = rope
        self.partial_rotary_factor = 1.0
        self.is_neox_style = False
