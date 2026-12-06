# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NCP Qwen3.5 v3 configuration, and what it refuses to guess.

Three towers share one hidden width and differ only in depth and in which clock
they run on. Within a tower the layer pattern is positional: the last layer of
every `mla_period` is an MLA layer and the rest are GDN layers.

The concept stride must never be defaulted. It is how many text positions a
concept covers, so it decides which positions share a concept, and a value that
disagrees with the weights produces fluent, wrong output and no error. Nothing
in a checkpoint's tensors encodes it, so it cannot be checked against them; the
only protection is to require it. The checkpoint states it as `shift_tokens`,
the distance between a chunk closing and the last position that reads it, which
is one less than the stride. `concept_stride` is the derived name the engine's
generic machinery looks for.

The rope parameters are shared by both attentions except for one field: they
state the GDN side's partial rotary factor, while MLA rotates its whole
positional half, so `mla_rope_parameters` is the same dict with that one field
replaced. Passing the shared copy to MLA would rotate a quarter of the width and
produce output all the same.

Two more widths are derived rather than stored. A head is `head_dim` wide in
total and `qk_pos_emb_head_dim` of that is positional, so the content a key and
query share is the difference. And a tower's bank width is its block ends plus
its own input, which the checkpoint also states outright, so the two are
checked against each other.

Public classes

`NCPQwen35V3Config` is the HF configuration. Interface: the usual
`PretrainedConfig` keyword arguments plus the fields below; `shift_tokens` is
required and everything else has the trained default. Principle: every shape a
kernel depends on is explicit here, so no kernel infers a shape from a tensor it
happens to receive.

Usage

    config = NCPQwen35V3Config.from_pretrained(path)
    stride = config.concept_stride
"""

from transformers import PretrainedConfig


class NCPQwen35V3Config(PretrainedConfig):
    model_type = "ncp_qwen35_v3"

    def __init__(
        self,
        shift_tokens: int | None = None,
        head_dim: int = 256,
        hidden_size: int = 4096,
        intermediate_size: int = 12288,
        vocab_size: int = 248320,
        encoder_layers: int = 8,
        predictor_layers: int = 16,
        decoder_layers: int = 8,
        mla_period: int = 4,
        num_attention_heads: int = 24,
        q_lora_rank: int = 1536,
        kv_lora_rank: int = 512,
        qk_pos_emb_head_dim: int = 64,
        v_head_dim: int = 256,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        num_codebooks: int = 32,
        codebook_size: int = 128,
        layernorm_epsilon: float = 1.0e-6,
        mudd_epsilon: float = 1.0e-6,
        cross_mudd_epsilon: float = 1.0e-6,
        concept_route_epsilon: float = 1.0e-5,
        rotary_base: float = 10_000_000.0,
        rotary_percent: float = 0.25,
        mla_rotary_percent: float = 1.0,
        hidden_act: str = "silu",
        max_position_embeddings: int = 8192,
        original_max_position_embeddings: int | None = None,
        rope_parameters: dict | None = None,
        self_mudd_block_size: int = 4,
        cross_mudd_block_size: int = 4,
        encoder_cross_num_sources: int | None = None,
        predictor_cross_num_sources: int | None = None,
        **kwargs,
    ) -> None:
        if shift_tokens is None:
            raise ValueError(
                "shift_tokens must come from the checkpoint: the stride it "
                "implies decides which text positions share a concept, and a "
                "wrong stride is silent"
            )
        kwargs.setdefault("architectures", ["NCPQwen35V3ForCausalLM"])
        kwargs.setdefault("tie_word_embeddings", False)
        # These two are set before the base init rather than with the rest
        # below, because the base init standardizes the rope parameters during
        # its own run: it reads both off self, and a config that assigns them
        # afterwards fails inside transformers with an error about rope rather
        # than about the field that was missing. The checkpoint states the same
        # dictionary twice, as `rope_parameters` and as `rope_scaling`; the
        # former is the name transformers standardizes, so the latter is
        # dropped instead of being passed on as an unknown key.
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_parameters = rope_parameters
        kwargs.pop("rope_scaling", None)
        super().__init__(**kwargs)

        self.shift_tokens = int(shift_tokens)
        self.concept_stride = self.shift_tokens + 1
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.vocab_size = int(vocab_size)
        self.encoder_layers = int(encoder_layers)
        self.predictor_layers = int(predictor_layers)
        self.decoder_layers = int(decoder_layers)
        self.mla_period = int(mla_period)
        self.num_attention_heads = int(num_attention_heads)
        self.q_lora_rank = int(q_lora_rank)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_pos_emb_head_dim = int(qk_pos_emb_head_dim)
        self.qk_head_dim = self.head_dim - self.qk_pos_emb_head_dim
        self.v_head_dim = int(v_head_dim)
        self.linear_num_key_heads = int(linear_num_key_heads)
        self.linear_num_value_heads = int(linear_num_value_heads)
        self.linear_key_head_dim = int(linear_key_head_dim)
        self.linear_value_head_dim = int(linear_value_head_dim)
        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.layernorm_epsilon = float(layernorm_epsilon)
        self.mudd_epsilon = float(mudd_epsilon)
        self.cross_mudd_epsilon = float(cross_mudd_epsilon)
        self.concept_route_epsilon = float(concept_route_epsilon)
        self.rotary_base = float(rotary_base)
        self.rotary_percent = float(rotary_percent)
        self.mla_rotary_percent = float(mla_rotary_percent)
        # The checkpoint does not state this and the GDN layer this model
        # inherits reads it, so it is stated here rather than defaulted
        # silently somewhere downstream. Silu is what the weights were trained
        # with: the MLP is a SwiGLU and the recurrence's gate is a SiLU.
        self.hidden_act = str(hidden_act)
        self.original_max_position_embeddings = original_max_position_embeddings
        # The served context is a YaRN extension of the trained one, so the rope
        # the weights were trained with is recovered only by applying the same
        # scaling; ignoring it reads positions the model never saw.
        #
        # The shared parameters state the GDN side's partial factor. MLA rotates
        # its whole positional half, so its copy says so: passing the shared
        # factor would rotate a quarter of the width and still produce output.
        #
        # Built from `rotary_base` rather than passed through, because this
        # checkpoint states its base in a field of its own and carries no
        # `rope_parameters` dictionary at all. Passing that absence on meant
        # `get_rope` reading `rope_parameters.get("rope_theta", 10000)` and
        # rotating at ten thousand where the weights were trained at ten
        # million -- a thousandfold error in every frequency.
        #
        # A wrong base here is hard to recognise from what it does. At
        # position zero there is no rotation to get wrong, so the first token
        # is exact; the angle error grows with the position, so a short prompt
        # still answers correctly and only a long one collapses into one token
        # repeated; and the error at a given position does not depend on the
        # context length, so it resembles neither an accumulation nor a block
        # boundary. Every layer and every head is affected equally, which is
        # what rules out the layouts and the paging. Nothing but the
        # frequencies produces that combination.
        self.mla_rope_parameters = dict(rope_parameters or {})
        self.mla_rope_parameters.setdefault("rope_theta", self.rotary_base)
        self.mla_rope_parameters["partial_rotary_factor"] = float(
            mla_rotary_percent
        )
        self.self_mudd_block_size = int(self_mudd_block_size)
        self.cross_mudd_block_size = int(cross_mudd_block_size)
        self.encoder_cross_num_sources = encoder_cross_num_sources
        self.predictor_cross_num_sources = predictor_cross_num_sources

        if self.qk_head_dim <= 0:
            raise ValueError(
                f"head_dim {self.head_dim} must exceed the positional "
                f"{self.qk_pos_emb_head_dim}"
            )
        if self.hidden_size % self.num_codebooks:
            raise ValueError(
                f"hidden_size {self.hidden_size} must divide into "
                f"{self.num_codebooks} codebooks: a concept is one slice per "
                "codebook, concatenated back to the hidden width"
            )
