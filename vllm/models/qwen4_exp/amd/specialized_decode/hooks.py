# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's hooks on `Qwen4ExpForCausalLM`: the config check in
`__init__`, before any module allocates weights, and the plan and run calls in
`forward`. `Qwen4ExpModelState` builds the executor and calls its `after_step`."""

from typing import TYPE_CHECKING

import torch

from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (
    DecodeConfig,
    specialized_decode_config,
)

if TYPE_CHECKING:
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpModel
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.decode import (
        SpecializedDecode,
        Step,
    )


class SpecializedDecodeMixin(WeightReloadValidator):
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
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.decode import (
            SpecializedDecode,
        )

        if self.specialized_decode_config is None:
            raise RuntimeError(
                "build_specialized_decode called without specialized_decode_config"
            )
        self.specialized_decode = SpecializedDecode(
            self.model, self.specialized_decode_config
        )

    def validate_weight_reload(self) -> None:
        """Refuses a reload before any weight is written: a reload resets the
        layers before it calls `load_weights`."""
        if self.specialized_decode is not None:
            raise RuntimeError(
                "Qwen3.8-Flash-Next specialized decode (--monokernel) caches "
                "weight pointers at build time and does not support reloading "
                "weights after initialization."
            )

    def plan_specialized_decode(
        self, input_ids, positions: torch.Tensor, intermediate_tensors
    ) -> "Step | None":
        """This step's plan, None for the stock forward."""
        decode = self.specialized_decode
        if decode is None:
            return None
        return decode.plan(input_ids, positions, intermediate_tensors)

    def run_specialized_decode(
        self, step: "Step", input_ids, positions, inputs_embeds, kwargs
    ) -> torch.Tensor | None:
        """The planned step's hidden states; None if vLLM's forward has to run
        too (`SpecializedDecode.capture_warmup`)."""
        decode = self.specialized_decode
        if decode is None:
            raise RuntimeError(
                "run_specialized_decode called before build_specialized_decode"
            )
        hidden_states = decode.run(
            step,
            input_ids,
            positions,
            inputs_embeds,
            kwargs.get("query_start_loc"),
            kwargs.get("ngram_context"),
        )
        return None if decode.capture_warmup() else hidden_states
