# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for the convolutional DSpark (DSpec) draft architecture."""

from typing import TYPE_CHECKING, Any, ClassVar

from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


def _export_dimension(key: str, value: object, conv: dict[str, Any]) -> int:
    # Training and serving both record these fields in the original export.
    # Check types before equality because True and 1 compare equal in Python.
    if type(value) is not int or value <= 0:
        raise ValueError(f"DSpec {key} must be a positive integer")
    nested = conv.get(key, value)
    if type(nested) is not int or nested != value:
        raise ValueError(f"DSpec {key} disagrees with dflash_config.{key}")
    return value


class DSparkConvSpeculatorConfig(DSparkSpeculatorConfig):
    speculator_class: ClassVar[str] = (
        "vllm.v1.worker.gpu.spec_decode.dspark.conv_speculator.DSparkConvSpeculator"
    )
    supported_options: ClassVar[frozenset[str]] = frozenset()
    supports_pcp: ClassVar[bool] = False

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        draft = spec.draft_model_config.hf_config
        conv = getattr(draft, "dflash_config", None)
        if not isinstance(conv, dict):
            raise ValueError("Qwen3DSparkConvModel requires dflash_config")
        block_size = _export_dimension(
            "block_size", getattr(draft, "block_size", conv.get("block_size")), conv
        )
        # The exported block includes the anchor. In the fill-in layout it
        # consumes one query without producing a draft.
        anchor = getattr(draft, "sample_from_anchor", True)
        if not isinstance(anchor, bool):
            raise ValueError("DSpec sample_from_anchor must be a boolean")
        if not anchor and block_size < 2:
            raise ValueError("DSpec fill-in requires block_size >= 2")
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = block_size if anchor else block_size - 1
        queries = cls(spec).num_lookahead_tokens
        if queries > block_size:
            raise ValueError(
                f"DSpec needs {queries} queries per request, but the checkpoint "
                f"declares block_size={block_size}"
            )

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        assert spec.target_model_config is not None
        parallel = spec.target_parallel_config
        if parallel.tensor_parallel_size > 1 and parallel.enable_batch_sharded_sampling:
            # Only rank zero's cached logits correspond to the broadcast drafts.
            raise ValueError(
                "DSpec requires replicated verification across TP ranks. "
                "Disable batch-sharded sampling."
            )
        if spec.draft_model_config.quantization is not None:
            raise ValueError(
                "DSpec draft quantization is unsupported. Load the original BF16 "
                "export and apply any online quantization to the target only."
            )
        target = spec.target_model_config.hf_text_config
        draft = spec.draft_model_config.hf_config
        conv = draft.dflash_config
        for key in ("slot_embed", "markov_hidden_gate"):
            if conv.get(key):
                raise ValueError(f"DSpec does not support dflash_config.{key}")
        for key in ("conv_kernel_size", "conv_group_size"):
            if type(conv.get(key)) is not int or conv[key] <= 0:
                raise ValueError(f"DSpec requires a positive dflash_config.{key}")
        if draft.hidden_size % conv["conv_group_size"]:
            raise ValueError("DSpec conv_group_size must divide hidden_size")
        _export_dimension("markov_rank", getattr(draft, "markov_rank", None), conv)
        width = conv.get("markov_hidden_mlp")
        if width is not None and (type(width) is not int or width < 0):
            raise ValueError("DSpec markov_hidden_mlp must be a nonnegative integer")

        # The RC1 exports share the target's embedding and output projection.
        for key in ("hidden_size", "vocab_size"):
            if getattr(draft, key) != getattr(target, key):
                raise ValueError(f"DSpec {key} must match the target text model")
        for key, expected in (
            ("target_hidden_size", target.hidden_size),
            ("num_target_layers", target.num_hidden_layers),
            ("draft_vocab_size", target.vocab_size),
        ):
            if getattr(draft, key, None) not in (None, expected):
                raise ValueError(f"DSpec {key} must match the target ({expected})")
        mask_id = conv.get("mask_token_id", getattr(draft, "mask_token_id", None))
        if mask_id is None and "mask_token_id" not in conv:
            mask_id = get_parallel_drafting_token_id(draft)
        if type(mask_id) is not int or not 0 <= mask_id < target.vocab_size:
            raise ValueError("DSpec mask_token_id is outside the target vocabulary")

        # The mixin collects states in model order. Reordering or deduplicating
        # the checkpoint's list would change the columns of the FC projection.
        layer_ids = conv.get("target_layer_ids")
        if not isinstance(layer_ids, list) or not all(
            type(i) is int for i in layer_ids
        ):
            raise ValueError("DSpec target_layer_ids must be a list of integers")
        if (
            not layer_ids
            or sorted(set(layer_ids)) != layer_ids
            or layer_ids[0] < 0
            or layer_ids[-1] >= target.num_hidden_layers
        ):
            raise ValueError(
                "DSpec target_layer_ids must be increasing, distinct and "
                "within the target decoder"
            )
        # Eagle IDs refer to states, while DFlash IDs refer to zero-based layers.
        layers = get_eagle3_aux_layers_from_config(spec)
        if layers != tuple(i + 1 for i in layer_ids) or not all(
            type(i) is int for i in layers
        ):
            raise ValueError(
                "DSpec eagle_aux_hidden_state_layer_ids must match "
                "dflash_config.target_layer_ids shifted by one"
            )

    def hash_factors(self) -> list[Any]:
        draft = self.spec_config.draft_model_config.hf_config
        return [
            *super().hash_factors(),
            get_eagle3_aux_layers_from_config(self.spec_config),
            self.num_lookahead_tokens,
            getattr(draft, "sample_from_anchor", True),
            getattr(draft, "markov_skip_first_slot", False),
        ]
