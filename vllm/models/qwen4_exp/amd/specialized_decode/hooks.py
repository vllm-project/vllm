# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's hooks on `Qwen4ExpForCausalLM`, kept here so the
model only calls them: `init_specialized_decode` in `__init__` (the config
check, before any module allocates weights), then `plan_specialized_decode`
and `run_specialized_decode` in `forward` (and in the multimodal wrapper's
`forward`, through its language model), and `after_specialized_decode_step`
in `compute_logits`. The model state (`Qwen4ExpModelState`) builds the
executor after load."""

from typing import TYPE_CHECKING

import torch

from vllm.models.qwen4_exp.amd.specialized_decode.runtime import (
    DecodeConfig,
    specialized_decode_config,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

if TYPE_CHECKING:
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpModel
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.decode import (
        SpecializedDecode,
        Step,
    )


class SpecializedDecodeMixin:
    """`self.model` is the `Qwen4ExpModel` the executor runs over."""

    model: "Qwen4ExpModel"
    specialized_decode_config: DecodeConfig | None
    specialized_decode: "SpecializedDecode | None"

    def init_specialized_decode(self, vllm_config) -> None:
        """Raises for `--monokernel` on a deployment the kernels cannot
        serve."""
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        self.specialized_decode = None

    def build_specialized_decode(self) -> None:
        """The executor; None if `runtime.one` cannot serve the loaded model."""
        from vllm.models.qwen4_exp.amd.specialized_decode.runtime import one
        from vllm.models.qwen4_exp.amd.specialized_decode.runtime.decode import (
            SpecializedDecode,
        )

        config = self.specialized_decode_config
        if config is None:
            raise RuntimeError(
                "build_specialized_decode called without specialized_decode_config"
            )
        build = SpecializedDecode if config.model == L.FLASH_NEXT else one.build
        self.specialized_decode = build(self.model, config)

    def check_specialized_decode_weight_reload(self) -> None:
        decode = getattr(self, "specialized_decode", None)
        if decode is not None:
            raise RuntimeError(
                f"{decode.name} caches weight pointers at build time and does not "
                "support reloading weights after initialization."
            )

    def plan_specialized_decode(
        self, input_ids, positions: torch.Tensor, intermediate_tensors
    ) -> "Step | None":
        """This step's plan, None for the stock forward."""
        decode = self.specialized_decode
        if decode is None:
            return None
        return decode.plan(input_ids, positions, intermediate_tensors)

    def after_specialized_decode_step(self) -> None:
        if self.specialized_decode is not None:
            self.specialized_decode.after_step()

    def run_specialized_decode(
        self, step: "Step", input_ids, positions, inputs_embeds, kwargs
    ) -> torch.Tensor | None:
        """The planned step's hidden states; None if vLLM's forward has to run
        too (`runtime.one`, in a graph's warm-up)."""
        decode = self.specialized_decode
        if decode is None:
            raise RuntimeError(
                "run_specialized_decode called before build_specialized_decode"
            )
        return decode.run(
            step,
            input_ids,
            positions,
            inputs_embeds,
            kwargs.get("query_start_loc"),
            kwargs.get("ngram_context"),
        )
