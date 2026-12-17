# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field, TypeAdapter

from vllm.config.utils import CompileFactors, config, get_compile_factors

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig


@dataclass(frozen=True)
class ProbeOutput:
    name: str
    score_type: Literal["logit"]


@dataclass(frozen=True)
class ProbeSpec:
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[ProbeOutput, ...]
    architecture: Literal["linear"] = "linear"

    def tap_layers(self, num_hidden_layers: int) -> tuple[int, ...]:
        layers: list[int] = []
        for tap in self.tap_ids:
            if tap == "model.final_residual":
                layers.append(num_hidden_layers)
            elif (
                tap.startswith("layer.")
                and tap.endswith(".input")
                and (idx := tap[6:-6]).isascii()
                and idx.isdigit()
                and int(idx) < num_hidden_layers
            ):
                layers.append(int(idx))
            else:
                raise ValueError(f"Invalid activation monitor tap: {tap!r}")
        if not layers or len(set(layers)) != len(layers):
            raise ValueError(f"Invalid activation monitor taps: {self.tap_ids}")
        return tuple(layers)


@config
class ActivationMonitorConfig:
    model: str = Field(min_length=1)
    """Local probe directory containing `config.json` and safetensors weights."""
    spec: ProbeSpec = Field(init=False, exclude=True)
    """Parsed probe specification loaded from `model/config.json`."""

    def __post_init__(self) -> None:
        raw = (Path(self.model).expanduser() / "config.json").read_bytes()
        self.spec = TypeAdapter(ProbeSpec).validate_json(raw)
        if not self.spec.outputs:
            raise ValueError("Activation monitor needs at least one output")

    def verify_with_vllm_config(self, vllm_config: "VllmConfig") -> None:
        from vllm.platforms import current_platform

        if not current_platform.is_cuda_alike():
            raise NotImplementedError("Activation monitors require CUDA or ROCm")
        if vllm_config.cache_config.kv_sharing_fast_prefill:
            raise NotImplementedError(
                "Activation monitors do not support kv_sharing_fast_prefill"
            )
        mc, sc = vllm_config.model_config, vllm_config.speculative_config
        if sc is not None and sc.enable_adaptive_verification:
            raise NotImplementedError(
                "Activation monitors do not support enable_adaptive_verification"
            )
        if mc is not None:
            t = sc.target_model_config if sc and mc is sc.draft_model_config else mc
            self.spec.tap_layers(t.hf_text_config.num_hidden_layers)

    def compile_factors(self) -> CompileFactors:
        factors = get_compile_factors(self, {"model", "spec"})
        factors["tap_ids"] = sorted(self.spec.tap_ids)
        return factors
