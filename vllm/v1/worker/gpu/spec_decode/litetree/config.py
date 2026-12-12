# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.lilicorr.config import LiLiCorrSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class LiteTreeSpeculatorConfig(LiLiCorrSpeculatorConfig):
    """A LiLiCorr drafter whose checkpoint ships a tree head: the
    `dflash_config` of its config sets `litetree_enabled` (see
    `LiLiCorrSpeculatorConfig.specialize`)."""

    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.litetree.speculator.LiteTreeSpeculator"
    )
    proposes_draft_trees = True
    # The tree head models the target's sampler at the temperature of the
    # request, which the runner hands it as the draft temperature.
    supported_options = LiLiCorrSpeculatorConfig.supported_options - {
        "draft_temperature_scale"
    }

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        """Raise `ValueError` unless LiteTree supports this config. A draft
        checkpoint that declares a tree head always proposes draft trees, so
        a config outside the supported scope is refused."""
        super().apply_options(spec)
        draft_model = spec.draft_model_config.model
        dflash_config = spec.draft_model_config.hf_config.dflash_config
        num_drafts = dflash_config.get("litetree_num_drafts")
        # A bool is an int in Python; the entry is a count.
        if (
            isinstance(num_drafts, bool)
            or not isinstance(num_drafts, int)
            or num_drafts < 1
        ):
            raise ValueError(
                "LiteTree requires a positive integer as 'litetree_num_drafts' "
                f"in the dflash_config of the draft model {draft_model!r}, got "
                f"{num_drafts!r}"
            )
        requirements = {
            # The tree head is trained for this number of draft tokens.
            (
                f"num_speculative_tokens={num_drafts}, the 'litetree_num_drafts' "
                "of the draft checkpoint"
            ): spec.num_speculative_tokens == num_drafts,
            "enable_adaptive_verification=False": not spec.enable_adaptive_verification,
            "no num_speculative_tokens_per_batch_size": (
                not spec.uses_dynamic_speculative_decoding()
            ),
            # The tree nodes are one-hot drafts, and sample-and-match takes the
            # place of the rejection sampler's acceptance test.
            "draft_sample_method='greedy'": spec.draft_sample_method == "greedy",
            "rejection_sample_method='standard'": (
                spec.rejection_sample_method == "standard"
            ),
            # Such an instance proposes no drafts: no tree is ever verified.
            "prefill_context_kv_only=False": not spec.prefill_context_kv_only,
            # Such an instance schedules no draft rows for the target.
            "prefill_skip_draft_verification=False": (
                not spec.prefill_skip_draft_verification
            ),
            # The tree head reads the fill-in layout: the pending token, then
            # one mask slot per draft token.
            "sample_from_anchor=False in the draft checkpoint": (
                not cls(spec).sample_from_anchor
            ),
            "'litetree_scorer' 'network' (default) or 'correlator'": (
                dflash_config.get("litetree_scorer", "network")
                in ("network", "correlator")
            ),
        }
        if unmet := [name for name, met in requirements.items() if not met]:
            raise ValueError(
                f"LiteTree requires {'; '.join(unmet)}. The draft model "
                f"{draft_model!r} turns LiteTree on: its dflash_config sets "
                "'litetree_enabled'."
            )
