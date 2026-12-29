# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from itertools import pairwise
from typing import TYPE_CHECKING

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class LingDSparkSpeculatorConfig(DSparkSpeculatorConfig):
    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        if (
            spec.dspark_tree_num_drafts is not None
            or spec.dspark_tree_beam_widths is not None
        ):
            raise ValueError(
                "Ling MLA DSpark does not support speculative tree options "
                "(dspark_tree_num_drafts / dspark_tree_beam_widths)."
            )
        super().apply_options(spec)
        if spec.attention_backend is not AttentionBackendEnum.TRITON_MLA:
            raise ValueError(
                "The Ling MLA DSpark draft requires "
                "speculative_config.attention_backend='TRITON_MLA'."
            )
        if spec.enable_adaptive_verification:
            raise ValueError("Ling MLA DSpark requires static verification")

        target = spec.target_model_config
        assert target is not None
        draft = spec.draft_model_config.hf_config
        depth = target.get_total_num_hidden_layers()
        ids = getattr(draft, "target_layer_ids", None)
        # Eagle captures embeddings at 0 and layer outputs at 1..depth, in order.
        if (
            not isinstance(ids, (list, tuple))
            or not ids
            or any(type(i) is not int or not 0 <= i <= depth for i in ids)
            or any(a >= b for a, b in pairwise(ids))
        ):
            raise ValueError(
                "Ling MLA DSpark requires non-empty, strictly increasing "
                f"target_layer_ids in [0, {depth}], got {ids!r}"
            )

        for field, expected in (
            ("target_depth", depth),
            ("num_target_layers", len(ids)),
            ("eagle_aux_hidden_state_layer_ids", ids),
            ("target_hidden_size", target.get_hidden_size()),
            ("hidden_size", target.get_hidden_size()),
            ("vocab_size", target.get_vocab_size()),
            ("draft_vocab_size", target.get_vocab_size()),
            ("block_size", spec.num_speculative_tokens),
            ("target_attn_input_strategy", "mixed"),
        ):
            actual = getattr(draft, field, None)
            if actual != expected:
                raise ValueError(
                    f"Ling MLA DSpark requires {field}={expected!r}, got {actual!r}"
                )

        # The dense draft cannot inherit the target's sparse fp8_ds_mla layout.
        if spec.kv_cache_dtype is None:
            spec.kv_cache_dtype = "auto"
