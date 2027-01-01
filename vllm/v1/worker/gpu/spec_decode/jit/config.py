# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class JITSpeculatorConfig(SpeculatorConfig):
    base_method = "jit"
    speculator_class = "vllm.v1.worker.gpu.spec_decode.jit.speculator.JITSpeculator"
    uses_target_hidden_states = True
    supported_options = frozenset({"speculator_options"})

    @property
    def budget(self) -> int:
        return (self.spec_config.speculator_options or {}).get("budget", 256)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        options = spec.speculator_options or {}
        if options.keys() - {"budget"}:
            raise ValueError("JIT only supports the 'budget' speculator option")
        if spec.model not in (None, "jit"):
            raise ValueError("JIT does not use a draft checkpoint")
        if spec.draft_sample_method != "greedy" or spec.enable_adaptive_verification:
            raise ValueError("JIT requires greedy drafts and fixed verification")
        budget = cls(spec).budget
        steps = spec.num_speculative_tokens
        if type(budget) is not int or (steps is not None and budget < 2 * (steps + 1)):
            raise ValueError("JIT budget must fit two full verification steps")
