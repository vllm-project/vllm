# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid layer-pattern parsing for Mistral Large 5."""

from dataclasses import dataclass

from transformers import PreTrainedConfig

_HYBRID_MIXER_SYMBOLS: dict[str, str] = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS: dict[str, str] = {
    "-": "dense",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a hybrid layer pattern into blocks of one mixer and at most one FFN.

    Each character is a sublayer. Mixers are `M` (Gated DeltaProduct) and
    `*` (full/sparse attention). A feed-forward, `-` (dense) or `E` (MoE),
    belongs to the mixer immediately before it; a mixer followed by another
    mixer has `"none"` for its FFN.
    """
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one "
                "feed-forward (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in `pattern` to its decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


@dataclass(frozen=True)
class MistralLarge5LayerSpec:
    """Architecture choices of one ML5 decoder block."""

    layer_idx: int
    mixer_type: str  # "linear_attention" or "full_attention"
    ffn_type: str  # "none", "dense", or "moe"
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


def get_ml5_layer_specs(config: PreTrainedConfig) -> list[MistralLarge5LayerSpec]:
    """Resolve per-block specs for Mistral Large 5 from its HF/Mistral config."""
    num_layers = config.num_hidden_layers
    layer_types = getattr(config, "layer_types", None)
    ffn_layer_types = getattr(config, "ffn_layer_types", None)
    if layer_types is None or ffn_layer_types is None:
        pattern = getattr(config, "hybrid_layer_pattern", None)
        if pattern is None:
            raise ValueError(
                "MistralLarge5 config requires hybrid_layer_pattern or "
                "layer_types/ffn_layer_types"
            )
        layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    assert len(layer_types) == num_layers and len(ffn_layer_types) == num_layers, (
        f"Expected {num_layers} layer specs, got {len(layer_types)} / "
        f"{len(ffn_layer_types)}"
    )
    use_dsa = getattr(config, "index_topk", None) is not None
    index_topk_pattern = getattr(config, "index_topk_pattern", None)
    index_sharing = getattr(config, "index_sharing", None)

    specs: list[MistralLarge5LayerSpec] = []
    for i in range(num_layers):
        mixer = layer_types[i]
        if not use_dsa or mixer != "full_attention":
            is_sparse = False
            has_indexer = False
        elif index_topk_pattern is not None:
            mode = index_topk_pattern[i]
            is_sparse = mode in ("F", "S")
            has_indexer = mode == "F"
        elif index_sharing is not None:
            mode = index_sharing[i]
            is_sparse = mode in ("full", "shared")
            has_indexer = mode == "full"
        else:
            is_sparse = True
            has_indexer = True
        specs.append(
            MistralLarge5LayerSpec(
                layer_idx=i,
                mixer_type=mixer,
                ffn_type=ffn_layer_types[i],
                use_sparse=is_sparse,
                has_indexer=has_indexer,
            )
        )
    return specs
