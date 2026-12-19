# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class Inkling2DSparkSpeculatorConfig(DSparkSpeculatorConfig):
    speculator_class = "vllm.models.inkling2.speculator.Inkling2DSparkSpeculator"

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        # Not `adapt_draft_model_config`: with an explicit method="dspark",
        # that hook runs on the generic DSpark config, not this one.
        super().apply_options(spec)
        # The draft cache stays in BF16 unless FP8 is asked for here: the FP8
        # cache is unit-scale and clipped at 448, which holds only for drafts
        # whose cached keys and values stay in range. Opt-in, SM90 only.
        if spec.kv_cache_dtype is None:
            spec.kv_cache_dtype = "auto"
        elif spec.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            if not current_platform.is_device_capability_family(90):
                raise ValueError(
                    "Inkling2 DSpark FP8 draft KV is only supported on SM90"
                )
        elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("Inkling2 DSpark requires BF16 (or FP8 on SM90) draft KV")
