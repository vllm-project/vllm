# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vllm.config.speculative import (
    _MINIMAX_M3_MODEL_TYPES,
    _QWEN3_OMNI_DSPARK_ARCHITECTURE,
    _get_qwen3_dspark_value,
    _validate_qwen3_omni_dspark,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig

MAX_TREE_DRAFTS = 62
MAX_FUSED_TREE_AV_POOL_SIZE = 64


def markov_tree_step_specs(
    beam_widths: Sequence[int],
    *,
    max_parents: int | None = None,
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Return `(step_idx, n_par, k_ch, pool_off, next_beam)` per depth."""
    if not beam_widths or any(
        not isinstance(w, int) or isinstance(w, bool) or w < 1 for w in beam_widths
    ):
        raise ValueError(
            f"beam_widths must contain positive integers, got {beam_widths!r}."
        )
    widths = [int(w) for w in beam_widths]
    fanouts = [
        min(w, 5 if d == 0 else (4 if d == 1 else 3)) for d, w in enumerate(widths)
    ]
    fanouts.append(min(widths[-1], 2))
    specs: list[tuple[int, int, int, int, int]] = []
    pool_off = 0
    prev_beam = 1
    for step_idx, k_ch in enumerate(fanouts):
        n_par = 1 if step_idx == 0 else prev_beam
        if step_idx < len(widths):
            raw_next = widths[step_idx]
            raw_par = 1 if step_idx == 0 else widths[step_idx - 1]
            if raw_next > raw_par * k_ch:
                raise ValueError(
                    f"dspark_tree_beam_widths[{step_idx}]={raw_next} exceeds "
                    f"{raw_par} * {k_ch} at depth {step_idx}"
                )
            next_beam = min(
                raw_next if max_parents is None else min(raw_next, max_parents),
                n_par * k_ch,
            )
        else:
            next_beam = 0
        specs.append((step_idx, n_par, k_ch, pool_off, next_beam))
        pool_off += n_par * k_ch
        prev_beam = next_beam
    return tuple(specs)


def markov_tree_pool_size(
    beam_widths: Sequence[int], *, max_parents: int | None = None
) -> int:
    last = markov_tree_step_specs(beam_widths, max_parents=max_parents)[-1]
    return last[3] + last[1] * last[2]


def dspark_draft_supports_eplb(draft_model_config: "ModelConfig") -> bool:
    """Return whether a DSpark draft should register with EPLB here."""
    return getattr(draft_model_config.hf_config, "model_type", None) in (
        "deepseek_v4",
        "deepseek_v41",
    )


class DSparkSpeculatorConfig(DFlashSpeculatorConfig):
    base_method = "dspark"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator"
    )
    supported_options = DFlashSpeculatorConfig.supported_options | {
        "dspark_draft_topk",
        "use_confidence_head",
        "dspark_tree_num_drafts",
        "dspark_tree_beam_widths",
        "draft_lm_head_quantization",
        "target_lm_head_quantization",
    }
    uses_separate_workspace_lane = True
    # DSpark predicts acceptance with its own confidence head.
    adaptive_verification_uses_draft_logits = False
    supports_skip_drafts = True
    supports_pcp = True

    @classmethod
    def matches(cls, spec: "SpeculativeConfig") -> bool:
        # e.g. deepseek-ai/dspark_qwen3_8b_block7
        return "dspark" in spec.draft_model_config.model.lower()

    @classmethod
    def supports_draft_eplb(cls, draft_model_config: "ModelConfig") -> bool:
        return dspark_draft_supports_eplb(draft_model_config)

    @classmethod
    def verify_draft_eplb(cls, spec: "SpeculativeConfig") -> int | None:
        target_parallel_config = spec.target_parallel_config
        if target_parallel_config.enable_elastic_ep:
            raise ValueError(
                "EPLB for a DSpark draft is not supported with Elastic EP. "
                "Set speculative_config.draft_enable_eplb=false to disable "
                "draft EPLB."
            )
        assert spec.draft_parallel_config is not None
        if (
            spec.draft_parallel_config.tensor_parallel_size == 1
            and target_parallel_config.prefill_context_parallel_size == 1
            and target_parallel_config.data_parallel_size == 1
        ):
            remediation = (
                " If you want to disable draft EPLB, remove "
                "eplb_config.draft_num_redundant_experts and set "
                "speculative_config.draft_enable_eplb=false."
                if target_parallel_config.eplb_config.draft_num_redundant_experts
                is not None
                else " To disable draft EPLB, set "
                "speculative_config.draft_enable_eplb=false."
            )
            raise ValueError(
                "EPLB for a DSpark draft requires its tensor parallel size, "
                "prefill context parallel size, or data parallel size to "
                "be greater than 1."
                f"{remediation}"
            )
        draft = spec.draft_model_config
        return (
            getattr(draft.hf_config, "dspark_n_routed_experts", 0)
            or getattr(draft.hf_text_config, "dspark_n_routed_experts", 0)
            or None
        )

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        target = spec.target_model_config
        if target is None:
            raise ValueError("target_model_config must be present for dspark")
        if target.hf_config.model_type in _MINIMAX_M3_MODEL_TYPES:
            # MiniMax-M3 ships the draft as a standalone checkpoint
            return spec.get_subfolder_checkpoint("dspark")
        # DeepSeek DSpark can ship the weights inside the target checkpoint.
        # Mistral Large 4 DSpark drafts ship in BF16.
        if (
            not spec.quantization
            and target.hf_text_config.model_type != "mistral_large_4"
        ):
            spec.quantization = target.quantization
        return target.model

    @classmethod
    def draft_quantization_config(cls, spec: "SpeculativeConfig") -> Any:
        # DeepSeek-V4(.1) DSpark experts ship in the target checkpoint: with the
        # target's quantization they also take its --quantization-config overrides.
        target = spec.target_model_config
        if (
            target is None
            or target.hf_config.model_type not in ("deepseek_v4", "deepseek_v41")
            or spec.model != target.model
            or spec.quantization != target.quantization
        ):
            return super().draft_quantization_config(spec)
        return copy.deepcopy(target.quantization_config)

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        draft = spec.draft_model_config
        target = spec.target_model_config
        if draft.speculator_config_class is None:
            # Not a self-contained DSpark draft: DeepSeek-V4(.1) DSpark reuses
            # the target's config, and its weights ship in the target checkpoint.
            is_v41 = target.hf_config.model_type == "deepseek_v41"
            draft.hf_config.model_type = "deepseek_v41" if is_v41 else "deepseek_v4"
            draft.hf_config.architectures = [
                "DSparkV41DraftModel" if is_v41 else "DSparkDraftModel"
            ]
            draft.quantization = target.quantization
            spec.update_arch_()
        elif (
            "MistralLarge4DSparkModel" in draft.architectures
            and spec.kv_cache_dtype is None
        ):
            # The target's sparse fp8_ds_mla cache layout does not apply to the
            # dense MLA draft layers.
            spec.kv_cache_dtype = "auto"

    @classmethod
    def _resolve_block_spec(cls, hf_config: Any) -> tuple[int, int] | None:
        """Return `(num_query_tokens, num_predicted_positions)` or `None`.

        `block_size` stores the physical draft query width (including the bonus
        anchor when `sample_from_anchor=False`), whereas `dspark_block_size`
        (e.g. `Inkling2DSparkConfig`) already stores the predicted draft count.
        """
        sample_from_anchor = cls._resolve_sample_from_anchor(hf_config)
        block_size = _get_qwen3_dspark_value(hf_config, "block_size")
        if block_size is not None:
            if (
                not isinstance(block_size, int)
                or isinstance(block_size, bool)
                or block_size <= 0
            ):
                raise ValueError(
                    "DSpark draft config block_size must be a positive integer, "
                    f"got {block_size!r}."
                )
            k_pred = block_size if sample_from_anchor else block_size - 1
            return block_size, k_pred

        dspark_block_size = _get_qwen3_dspark_value(hf_config, "dspark_block_size")
        if dspark_block_size is None:
            return None
        if (
            not isinstance(dspark_block_size, int)
            or isinstance(dspark_block_size, bool)
            or dspark_block_size <= 0
        ):
            raise ValueError(
                "DSpark draft config dspark_block_size must be a positive integer, "
                f"got {dspark_block_size!r}."
            )
        draft_block_size = _get_qwen3_dspark_value(hf_config, "draft_block_size")
        if draft_block_size is not None:
            if (
                not isinstance(draft_block_size, int)
                or isinstance(draft_block_size, bool)
                or draft_block_size <= 0
            ):
                raise ValueError(
                    "DSpark draft config draft_block_size must be a positive "
                    f"integer, got {draft_block_size!r}."
                )
            num_query_tokens = draft_block_size
        else:
            num_query_tokens = (
                dspark_block_size if sample_from_anchor else dspark_block_size + 1
            )
        return num_query_tokens, dspark_block_size

    @classmethod
    def _resolve_sample_from_anchor(cls, hf_config: Any) -> bool:
        value = _get_qwen3_dspark_value(hf_config, "sample_from_anchor")
        if value is None:
            # DSpark checkpoints default to anchor-first; speculators-format
            # checkpoints set the flag explicitly.
            return True
        return bool(value)

    @classmethod
    def resolve_draft_vocab_size(cls, hf_config: Any) -> int:
        return int(
            _get_qwen3_dspark_value(hf_config, "draft_vocab_size")
            or _get_qwen3_dspark_value(hf_config, "vocab_size")
            or hf_config.vocab_size
        )

    @classmethod
    def resolve_tree_layout(
        cls, spec: "SpeculativeConfig"
    ) -> tuple[int, int, tuple[int, ...]]:
        """Resolve `(num_query_tokens, num_predicted_positions, beam_widths)`."""
        assert spec.dspark_tree_num_drafts is not None
        hf_config = spec.draft_model_config.hf_config
        block_spec = cls._resolve_block_spec(hf_config)
        if block_spec is None:
            raise ValueError(
                "dspark_tree_num_drafts requires the DSpark draft checkpoint "
                "config to define a positive integer block_size (or dspark_block_size)."
            )
        num_query_tokens, k_pred = block_spec
        if k_pred < 2:
            raise ValueError(
                "DSpark tree speculation requires >= 2 predicted positions, "
                f"got {k_pred}."
            )
        if spec.dspark_tree_beam_widths is not None:
            beam_widths = tuple(spec.dspark_tree_beam_widths)
            if len(beam_widths) != k_pred - 1:
                raise ValueError(
                    f"dspark_tree_beam_widths must have length {k_pred - 1}, "
                    f"got {len(beam_widths)} ({beam_widths})."
                )
        else:
            beam_widths = tuple(3 if i < 2 else 2 for i in range(k_pred - 1))

        step_specs = markov_tree_step_specs(beam_widths)
        if any(w > MAX_TREE_DRAFTS for w in beam_widths):
            raise ValueError(
                "dspark_tree_beam_widths entries must be <= MAX_TREE_DRAFTS "
                f"({MAX_TREE_DRAFTS}), got {beam_widths}."
            )
        draft_vocab_size = cls.resolve_draft_vocab_size(hf_config)
        for step_idx, _, k_ch, _, _ in step_specs:
            if k_ch > draft_vocab_size:
                raise ValueError(
                    f"Tree child fanout {k_ch} at depth {step_idx} exceeds "
                    f"draft_vocab_size={draft_vocab_size}."
                )
        pool_size = step_specs[-1][3] + step_specs[-1][1] * step_specs[-1][2]
        max_drafts = min(MAX_TREE_DRAFTS, pool_size)
        n_tree = int(spec.dspark_tree_num_drafts)
        if not (1 <= n_tree <= max_drafts):
            raise ValueError(
                f"dspark_tree_num_drafts must be in [1, {max_drafts}], got {n_tree}."
            )
        if spec.enable_adaptive_verification:
            eff_pool_size = markov_tree_pool_size(beam_widths, max_parents=n_tree)
            if eff_pool_size > MAX_FUSED_TREE_AV_POOL_SIZE:
                raise ValueError(
                    "Adaptive tree verification requires effective candidate "
                    f"pool_size <= {MAX_FUSED_TREE_AV_POOL_SIZE}, got "
                    f"{eff_pool_size} for beam_widths={beam_widths} and "
                    f"dspark_tree_num_drafts={n_tree}. Reduce "
                    "dspark_tree_beam_widths or disable adaptive verification."
                )
        return num_query_tokens, k_pred, beam_widths

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        if spec.dspark_tree_num_drafts is not None:
            if spec.num_speculative_tokens is None:
                spec.num_speculative_tokens = spec.dspark_tree_num_drafts
            elif spec.num_speculative_tokens != spec.dspark_tree_num_drafts:
                raise ValueError(
                    "When dspark_tree_num_drafts is set, num_speculative_tokens "
                    f"({spec.num_speculative_tokens}) must match "
                    f"dspark_tree_num_drafts ({spec.dspark_tree_num_drafts})."
                )
            return
        if spec.num_speculative_tokens is None:
            # DSpark's parallel width is independent of MTP stages.
            block_spec = cls._resolve_block_spec(spec.draft_model_config.hf_config)
            spec.num_speculative_tokens = (
                max(1, block_spec[1]) if block_spec is not None else None
            )

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        draft = spec.draft_model_config
        hf_config = draft.hf_config
        dspark_draft_topk = spec.dspark_draft_topk
        if dspark_draft_topk is None:
            dspark_draft_topk = getattr(hf_config, "dspark_draft_topk", None)
        if dspark_draft_topk is not None:
            draft_vocab_size = cls.resolve_draft_vocab_size(hf_config)
            if not 1 <= dspark_draft_topk <= draft_vocab_size:
                raise ValueError(
                    "dspark_draft_topk must be between 1 and the "
                    f"draft vocabulary size ({draft_vocab_size})"
                )
            if (
                "Qwen3DSparkModel" not in draft.architectures
                and _QWEN3_OMNI_DSPARK_ARCHITECTURE not in draft.architectures
            ):
                raise ValueError(
                    "dspark_draft_topk is only supported by "
                    "Qwen3DSparkModel and Qwen3OmniDSparkModel"
                )
            hf_config.dspark_draft_topk = dspark_draft_topk

        if spec.use_confidence_head is False:
            hf_config.enable_confidence_head = False

        if spec.quantization and "MuseSparkDSparkModel" in draft.architectures:
            # Only the ROCm Muse Spark drafter reads its quantized weights
            # through the layers' methods. On ROCm, per-tensor FP8 GEMMs fail
            # at its fc shape.
            if not current_platform.is_rocm():
                raise ValueError(
                    "speculative_config.quantization is only supported by the "
                    "Muse Spark DSpark drafter on ROCm"
                )
            if spec.quantization in ("fp8", "fp8_per_tensor"):
                raise ValueError(
                    "The Muse Spark DSpark drafter does not support per-tensor "
                    f"FP8 (speculative_config.quantization={spec.quantization!r}); "
                    "use 'fp8_per_channel'"
                )

        if spec.draft_lm_head_quantization is not None:
            # Other drafters may read lm_head.weight directly. The ROCm Muse
            # Spark drafter builds its own vocabulary heads quantized instead.
            supported = {"DSparkDraftModel", "DSparkV41DraftModel"}
            is_fp8 = str(spec.draft_lm_head_quantization) == "fp8_per_channel_static"
            if current_platform.is_rocm() and is_fp8:
                supported.add("MuseSparkDSparkModel")
            if not supported & set(draft.architectures):
                raise ValueError(
                    "draft_lm_head_quantization is only supported by the "
                    "DeepSeek-V4/V4.1 DSpark drafters, and as 'fp8' by the Muse "
                    "Spark DSpark drafter on ROCm"
                )

        if (
            spec.dspark_tree_beam_widths is not None
            and spec.dspark_tree_num_drafts is None
        ):
            raise ValueError(
                "dspark_tree_beam_widths requires dspark_tree_num_drafts to be set."
            )

        trained_width_for_omni = spec.num_speculative_tokens
        if spec.dspark_tree_num_drafts is not None:
            from vllm.config.parallel import ParallelGroup

            target_pc = getattr(spec, "target_parallel_config", None)
            pcp_groups = getattr(target_pc, "prefill_context_parallel_group_sizes", {})
            max_dcp = (
                getattr(target_pc, "max_dcp_size", 1) if target_pc is not None else 1
            )
            pcp_size = (
                getattr(target_pc, "prefill_context_parallel_size", 1)
                if target_pc is not None
                else 1
            )
            tree_checks = (
                (not current_platform.is_cuda(), "non-CUDA platforms (CUDA only)"),
                (
                    dspark_draft_topk is not None,
                    f"dspark_draft_topk={dspark_draft_topk}",
                ),
                (
                    spec.draft_sample_method == "probabilistic",
                    "draft_sample_method='probabilistic'",
                ),
                (
                    spec.rejection_sample_method != "standard",
                    f"rejection_sample_method={spec.rejection_sample_method!r}",
                ),
                (max_dcp > 1, "decode context parallelism (DCP > 1)"),
                (
                    pcp_size > 1 or pcp_groups.get(ParallelGroup.Q_PROJ, 1) > 1,
                    "prefill context parallelism (PCP > 1 or -pcp.q_proj > 1)",
                ),
            )
            for bad, reason in tree_checks:
                if bad:
                    raise ValueError(
                        f"dspark_tree_num_drafts does not support {reason}."
                    )
            _, trained_width_for_omni, _ = cls.resolve_tree_layout(spec)

        assert spec.target_model_config is not None
        if spec.target_lm_head_quantization is not None and (
            not current_platform.is_rocm()
            or not current_platform.is_device_capability((9, 5))
            or "DSparkV41DraftModel" not in draft.architectures
            or str(spec.draft_lm_head_quantization) != "fp8_per_channel_static"
            or spec.target_model_config.head_dtype != spec.target_model_config.dtype
            or spec.target_parallel_config.tensor_parallel_size != 2
            or spec.target_parallel_config.enable_elastic_ep
        ):
            raise ValueError(
                "target_lm_head_quantization needs the DeepSeek-V4.1 DSpark "
                "drafter on ROCm gfx950, draft_lm_head_quantization 'fp8' (the "
                "target shares that lm_head copy), an lm_head that runs in the "
                "model dtype, a target tensor_parallel_size of 2 and no Elastic EP"
            )
        _validate_qwen3_omni_dspark(
            spec.target_model_config, draft, trained_width_for_omni
        )

    @property
    def num_query_tokens(self) -> int:
        if self.spec_config.dspark_tree_num_drafts is not None:
            num_query_tokens, _, _ = self.resolve_tree_layout(self.spec_config)
            return num_query_tokens
        return super().num_query_tokens

    @property
    def sample_from_anchor(self) -> bool:
        hf_config = self.spec_config.draft_model_config.hf_config
        return self._resolve_sample_from_anchor(hf_config)

    def hash_factors(self) -> list[Any]:
        # Adaptive verification, tree speculation, and draft TP change the draft graph.
        # Keep non-tree DSpark factors identical to upstream so existing compile
        # caches and hash-factor contracts are unchanged when tree mode is off.
        factors: list[Any] = [
            self.spec_config.enable_adaptive_verification,
            self.spec_config.draft_tensor_parallel_size,
        ]
        tree_num_drafts = self.spec_config.dspark_tree_num_drafts
        if tree_num_drafts is not None:
            factors.extend(
                [
                    tree_num_drafts,
                    self.spec_config.dspark_tree_beam_widths,
                ]
            )
        return factors

    def pcp_unsupported_reason(self, parallel_config: "ParallelConfig") -> str | None:
        if self.spec_config.dspark_tree_num_drafts is not None:
            return "DSpark tree speculation does not support PCP > 1 yet."
        dcp_size = parallel_config.max_dcp_size
        pcp_size = parallel_config.prefill_context_parallel_size
        if (
            dcp_size not in (1, pcp_size)
            and self.spec_config.draft_decode_context_parallel_size != 1
        ):
            return (
                "MRV2 PCP DSpark requires DCP=1 or DCP=PCP; got "
                f"DCP={dcp_size}, PCP={pcp_size}."
            )
        return super().pcp_unsupported_reason(parallel_config)
