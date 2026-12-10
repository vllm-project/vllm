# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer rules of EXAONE configs.

An MTP layer takes its sliding window from `mtp_layer_types` /
`mtp_sliding_windows` when the config has them, and from the main layer with
the same index otherwise; it always uses RoPE. Its `swiglu_limits` entry always
comes from that main layer, and its MLP is always dense.
"""

from dataclasses import dataclass

from transformers import PreTrainedConfig

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"
SPARSE_MLP = "sparse"


@dataclass(frozen=True)
class ExaoneAttentionLayout:
    sliding_window: int | None
    use_rope: bool


def _layer_list(config: PreTrainedConfig, name: str, *, is_mtp: bool) -> list | None:
    values = getattr(config, name, None)
    if is_mtp:
        values = getattr(config, f"mtp_{name}", None) or values
    return values


def get_attention_layout(
    config: PreTrainedConfig, layer_idx: int, *, is_mtp: bool = False
) -> ExaoneAttentionLayout:
    """Main full-attention layers of hybrid models are NoPE; others use RoPE."""
    layer_types = _layer_list(config, "layer_types", is_mtp=is_mtp)
    assert layer_types is not None
    layer_type = layer_types[layer_idx]

    if layer_type == FULL_ATTENTION:
        sliding_window = None
    elif layer_type == SLIDING_ATTENTION:
        # Older configs only have the scalar `sliding_window`.
        sliding_windows = _layer_list(config, "sliding_windows", is_mtp=is_mtp)
        sliding_window = (
            sliding_windows[layer_idx]
            if sliding_windows is not None
            else config.sliding_window
        )
        if not sliding_window:
            raise ValueError(
                f"EXAONE layer {layer_idx} is a sliding-window layer but its "
                f"window size is {sliding_window!r}."
            )
    else:
        raise NotImplementedError(
            f"EXAONE attention layer type {layer_type!r} (layer {layer_idx}) "
            "is not supported."
        )

    use_rope = (
        sliding_window is not None
        or is_mtp
        or SLIDING_ATTENTION not in config.layer_types
    )
    return ExaoneAttentionLayout(sliding_window, use_rope)


def get_swiglu_limit(config: PreTrainedConfig, layer_idx: int) -> float | None:
    limits = getattr(config, "swiglu_limits", None)
    limit = limits[layer_idx] if limits else 0
    return limit if limit > 0 else None


def is_sparse_mlp_layer(
    config: PreTrainedConfig, layer_idx: int, *, is_mtp: bool = False
) -> bool:
    mlp_layer_types = getattr(config, "mlp_layer_types", None)
    return (
        not is_mtp
        and mlp_layer_types is not None
        and mlp_layer_types[layer_idx] == SPARSE_MLP
    )


def get_num_mtp_layers(config: PreTrainedConfig) -> int | None:
    # Multimodal configs keep it in `text_config`.
    return getattr(config.get_text_config(), "num_nextn_predict_layers", None)


# Target model_type -> (MTP model_type, MTP architecture).
MTP_DRAFTERS: dict[str, tuple[str, str]] = {
    "exaone_moe": ("exaone_moe_mtp", "ExaoneMoeMTP"),
    "exaone4_5": ("exaone4_5_mtp", "Exaone4_5_MTP"),
}


def maybe_convert_to_mtp_config(hf_config: PreTrainedConfig) -> bool:
    """Turn an EXAONE target config into its MTP drafter config.

    Returns whether `hf_config` is an EXAONE config.
    """
    for target_type, (mtp_type, architecture) in MTP_DRAFTERS.items():
        if hf_config.model_type in (target_type, mtp_type):
            hf_config.model_type = mtp_type
            n_predict = get_num_mtp_layers(hf_config)
            hf_config.update({"n_predict": n_predict, "architectures": [architecture]})
            return True
    return False
