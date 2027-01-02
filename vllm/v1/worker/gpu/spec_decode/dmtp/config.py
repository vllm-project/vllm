# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMTP: native MTP proposes T1, a DFlash2 block drafter proposes T2..T7.

Enable with `--speculative-config '{"method": "dmtp", "model": <DMTP draft>,
"num_speculative_tokens": 7}'`. This module must not import the speculator.
"""

from typing import TYPE_CHECKING

import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

DMTP_ARCHITECTURES = (
    "DFlash2T1ResidualDraftModel",
    "DFlash2T1LowRankResidualDraftModel",
    "DFlash2Qwen4DMTPDraftModel",
)
# One native MTP proposal plus six DFlash2 proposals, drafted as [A, T1, MASK x 6].
DMTP_NUM_SPECULATIVE_TOKENS = 7
DMTP_BLOCK_SIZE = DMTP_NUM_SPECULATIVE_TOKENS + 1

# The draft layout this implementation follows (see qwen3_dmtp.py).
_REQUIRED_LAYOUT = {
    "block_size": DMTP_BLOCK_SIZE,
    "known_prefix_tokens": 2,
    "mtp_t1_residual": True,
    "mtp_t1_input_slot": 1,
    "mtp_proposal_token_count": 1,
    "dflash_proposal_token_count": 6,
    "context_kv_boundary": "strictly_before_anchor",
    "mtp_prefix_injection": "add_to_t1_input_embedding",
}
# Only checked when the export sets them: the Qwen3.6 export states the block
# attention explicitly, the Qwen3.8 one leaves it to the draft's layer types.
_OPTIONAL_LAYOUT = {
    "block_attention": ("bidirectional",),
}


class DMTPSpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = "vllm.v1.worker.gpu.spec_decode.dmtp.speculator.DMTPSpeculator"
    supports_watermarking = False
    # The native layer's KV at position i reads the token at i + 1, so a block's
    # cache entry is only valid if that token matches. Covering it in the block
    # hash keeps prefix caching correct without recomputing the boundary row.
    draft_kv_depends_on_lookahead = True

    @property
    def sample_from_anchor(self) -> bool:
        # Even next-token DMTP exports use the full [A, T1, MASK x 6]
        # query block. Native T1 does not consume a DFlash proposal row.
        return False

    @property
    def suffix_score_start(self) -> int:
        draft = self.spec_config.draft_model_config
        assert draft is not None
        layout = draft.hf_config.dflash_config
        # Qwen4 predicts the next token from the conditioned T1 slot.
        # The dense DMTP checkpoints predict the token at each mask slot.
        return 1 if layout.get("use_hc") else 2

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        super().adapt_draft_model_config(spec)
        hf_config = spec.draft_model_config.hf_config
        layout = hf_config.dflash_config
        if layout.get("use_hc") and layout.get("mtp_t1_residual"):
            # The released Qwen4 checkpoint declares DFlash2DraftModel.
            # Its residual and HC weights require a distinct model implementation.
            hf_config.architectures = ["DFlash2Qwen4DMTPDraftModel"]
            hf_config.aux_hidden_state = "hc_mix"
            # The Qwen4 export's nested SWA value is a left-window extent;
            # vLLM's window includes the current token, as does the export's
            # top-level sliding_window (2049 for the released checkpoint).
            if "sliding_attention" in (hf_config.layer_types or []):
                if hf_config.sliding_window is None:
                    raise ValueError("Qwen4 DMTP requires a sliding_window size.")
                layout["swa_window_size"] = hf_config.sliding_window
            spec.update_arch_()
        # The export keeps rope_theta / partial_rotary_factor at the top level;
        # get_rope reads them from rope_parameters.
        rope = dict(getattr(hf_config, "rope_parameters", None) or {})
        rope.setdefault("rope_type", "default")
        rope["rope_theta"] = float(
            getattr(hf_config, "rope_theta", None) or rope.get("rope_theta", 1e7)
        )
        rope["partial_rotary_factor"] = float(
            getattr(hf_config, "partial_rotary_factor", None)
            or hf_config.dflash_config.get("partial_rotary_factor", 1.0)
        )
        if layout.get("use_mrope"):
            rope["mrope_section"] = layout["mrope_section"]
            rope["mrope_interleaved"] = layout.get("mrope_interleaved", False)
        hf_config.rope_parameters = rope

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        draft = spec.draft_model_config
        if draft is None or not any(
            arch in draft.architectures for arch in DMTP_ARCHITECTURES
        ):
            raise ValueError(
                f"method='dmtp' requires a {' or '.join(DMTP_ARCHITECTURES)} draft."
            )
        if spec.num_speculative_tokens != DMTP_NUM_SPECULATIVE_TOKENS:
            raise ValueError(
                "DMTP requires num_speculative_tokens=7 (one native MTP proposal "
                "and six DFlash2 proposals)."
            )
        if spec.enable_adaptive_verification:
            raise ValueError("DMTP does not support adaptive verification.")
        layout = draft.hf_config.dflash_config
        is_qwen4 = layout.get("use_hc", False)
        for name, expected in _REQUIRED_LAYOUT.items():
            if (
                is_qwen4
                and name in ("context_kv_boundary", "mtp_prefix_injection")
                and name not in layout
            ):
                # These fields are implicit in the Qwen4 export.
                continue
            if layout.get(name) != expected:
                raise ValueError(
                    f"Unsupported DMTP checkpoint: expected dflash_config.{name}="
                    f"{expected!r}, got {layout.get(name)!r}."
                )
        for name, allowed in _OPTIONAL_LAYOUT.items():
            if layout.get(name) is not None and layout[name] not in allowed:
                raise ValueError(
                    f"Unsupported DMTP checkpoint: expected dflash_config.{name} "
                    f"in {allowed!r}, got {layout[name]!r}."
                )
        target = spec.target_model_config.hf_text_config
        if is_qwen4:
            cls._validate_qwen4(spec, layout)
            return
        if spec.draft_sample_method != "greedy":
            raise ValueError("Dense DMTP requires draft_sample_method='greedy'.")
        if (
            not str(target.model_type).startswith("qwen3_5")
            or getattr(target, "mtp_num_hidden_layers", 0) < 1
            or getattr(target, "mtp_use_dedicated_embeddings", False)
        ):
            raise ValueError(
                "DMTP requires a Qwen3.5/3.6 target with a native MTP layer that "
                "shares the target embeddings."
            )
        if spec.target_model_config.quantization or draft.quantization:
            raise ValueError("DMTP currently requires unquantized weights.")

    @classmethod
    def _validate_qwen4(cls, spec: "SpeculativeConfig", layout: dict) -> None:
        from vllm.platforms import current_platform

        target = spec.target_model_config
        text = target.hf_text_config
        draft = spec.draft_model_config
        parallel = spec.target_parallel_config
        assert draft is not None and parallel is not None
        if not str(text.model_type).startswith("qwen4_exp") or not getattr(
            text, "mtp_num_hidden_layers", 0
        ):
            raise ValueError("Qwen4 DMTP requires a Qwen4 target with native MTP.")
        if (
            layout.get("feature_source") != "post_next_hc_mix"
            or layout.get("mtp_t1_residual_type") != "frozen_t1_lowrank_rmsnorm"
        ):
            raise ValueError("Unsupported Qwen4 DMTP feature or residual layout.")
        if layout.get("scored_query_slots") != list(range(1, 7)):
            raise ValueError("Qwen4 DMTP requires next-token scoring at slots 1–6.")
        layer_ids = layout.get("target_layer_ids", [])
        if (
            not layer_ids
            or layer_ids != sorted(set(layer_ids))
            or layer_ids[0] < 0
            or layer_ids[-1] >= text.num_hidden_layers
            or draft.hf_config.hidden_size != text.hidden_size
            or layout.get("target_hc_count", text.hc_count) != text.hc_count
        ):
            raise ValueError("Qwen4 DMTP draft features must match the target model.")
        if (
            not layout.get("use_final_hc_mixer")
            or not layout.get("hc_per_branch_norm")
            or not layout.get("use_attn_output_gate")
            or layout.get("hc_method") != "gated_residual_simple"
            or layout.get("hc_final_method") != "gated_residual_simple"
            or layout.get("hc_count", 0) <= 1
            or layout.get("hc_lowrank", 0) <= 0
            or layout.get("mtp_t1_residual_rank", 0) <= 0
            or layout.get("mtp_t1_residual_norm_zero_centered_gamma", False)
            or not all(
                layout.get("zero_centered_gamma", {}).get(name)
                for name in ("block_norms", "hidden_norm", "hc_norm")
            )
        ):
            raise ValueError("Unsupported Qwen4 DMTP HC or norm configuration.")
        if getattr(draft.hf_config, "is_causal", None) is not False:
            raise ValueError("Qwen4 DMTP requires bidirectional draft attention.")
        if not current_platform.is_cuda():
            raise ValueError("Qwen4 DMTP currently supports NVIDIA GPUs.")
        if (
            target.multimodal_config
            and not target.multimodal_config.language_model_only
        ):
            raise ValueError("Qwen4 DMTP currently requires --language-model-only.")
        if target.quantization or draft.quantization or target.dtype != torch.bfloat16:
            raise ValueError("Qwen4 DMTP currently requires unquantized BF16 weights.")
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise ValueError("Qwen4 DMTP requires PP=DP=PCP=DCP=1.")
        if spec.draft_tensor_parallel_size != parallel.tensor_parallel_size:
            raise ValueError("Qwen4 DMTP requires matching target and draft TP.")
        if parallel.enable_expert_parallel or parallel.enable_eplb:
            raise ValueError("Qwen4 DMTP currently uses tensor-parallel native MTP.")
        if spec.prefill_context_kv_only:
            raise ValueError("Qwen4 DMTP requires the native MTP and draft model.")
