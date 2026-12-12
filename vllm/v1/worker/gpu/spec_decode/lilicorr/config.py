# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class LiLiCorrSpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.lilicorr.speculator.LiLiCorrSpeculator"
    )
    # Draft-side watermarking doesn't cover candidate-head drafting yet.
    supports_watermarking = False

    @classmethod
    def specialize(cls, spec: "SpeculativeConfig") -> type[SpeculatorConfig]:
        # A draft checkpoint that ships a LiteTree tree head sets
        # `litetree_enabled` in the `dflash_config` of its config. The drafter
        # then proposes a draft tree instead of a chain, the target verifies
        # the tree in one forward pass and drafts are accepted by
        # sample-and-match.
        hf_config = getattr(spec.draft_model_config, "hf_config", None)
        dflash_config = getattr(hf_config, "dflash_config", None)
        if not (
            isinstance(dflash_config, dict)
            and dflash_config.get("litetree_enabled") is True
        ):
            return cls
        # Imported lazily since it imports this module.
        from vllm.v1.worker.gpu.spec_decode.litetree.config import (
            LiteTreeSpeculatorConfig,
        )

        return LiteTreeSpeculatorConfig
