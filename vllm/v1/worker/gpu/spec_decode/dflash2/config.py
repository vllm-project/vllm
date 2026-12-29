# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig
    from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig


class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )
    supports_watermarking = True
    supported_options = DFlashSpeculatorConfig.supported_options | frozenset(
        {
            "dflash2_selector",
            "dflash2_tau",
            "dflash2_beta0",
            "dflash2_beta_deep",
            "dflash2_gamma",
        }
    )

    @classmethod
    def specialize(cls, spec: "SpeculativeConfig") -> type["SpeculatorConfig"]:
        if cls is DFlash2SpeculatorConfig and spec.dflash2_selector == "tree":
            return DFlash2TreeSpeculatorConfig
        return cls

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        if spec.dflash2_selector != "tree" and (
            spec.dflash2_tau is not None or spec.dflash2_gamma is not None
        ):
            raise ValueError(
                "dflash2_tau and dflash2_gamma require dflash2_selector='tree'."
            )


class DFlash2TreeSpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2TreeSpeculator"
    )
    drafts_trees = True
    supports_watermarking = False

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        num_spec = spec.num_speculative_tokens
        if num_spec is None or not (1 <= num_spec <= 62):
            raise ValueError(
                "dflash2_selector='tree' requires num_speculative_tokens in "
                f"[1, 62], got {num_spec}."
            )
