# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register the example JetSpec++ method without importing the GPU worker."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    SpeculatorConfig,
    register_speculative_method,
)

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

METHOD = "jetspecpp"
SPEC_TOKENS = 15
TAP_LAYERS = (6, 20, 34, 48, 62)


@dataclass(frozen=True)
class DraftOptions:
    reference_root: str
    release_root: str
    device: str = "cuda:2"
    overlap: bool = True
    schedule: str = "J1-R1"
    dataset: str = "math500"
    rows: int = 4
    seed: int = 9504
    batch_rows: bool = True
    publish_first: bool = True

    @classmethod
    def parse(cls, options: dict[str, Any] | None) -> DraftOptions:
        try:
            values = dict(options or {})
            values.setdefault("batch_rows", values.get("schedule", "J1-R1") == "J1-R1")
            values.setdefault(
                "publish_first",
                values.get("overlap", True) is True and values["batch_rows"] is True,
            )
            result = cls(**values)
        except TypeError as exc:
            raise ValueError(f"invalid JetSpec++ options: {exc}") from exc
        for key in ("reference_root", "release_root"):
            value = getattr(result, key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"JetSpec++ requires a local {key}")
        if (
            result.device != "cuda:2"
            or type(result.overlap) is not bool
            or result.schedule not in ("J0-R0", "J1-R1", "J3-R3")
            or not isinstance(result.dataset, str)
            or not result.dataset
            or type(result.rows) is not int
            or not 1 <= result.rows <= SPEC_TOKENS + 1
            or type(result.seed) is not int
            or result.seed < 0
            or type(result.batch_rows) is not bool
            or type(result.publish_first) is not bool
            or (result.batch_rows and result.schedule != "J1-R1")
        ):
            raise ValueError("invalid JetSpec++ device, schedule or forecast options")
        if result.publish_first and not (result.overlap and result.batch_rows):
            raise ValueError(
                "JetSpec++ publish_first requires overlap and batched J1-R1"
            )
        return result


class JetSpecPPConfig(SpeculatorConfig):
    speculator_class = "vllm_jetspecpp.worker.JetSpecPPSpeculator"
    supported_options = frozenset({"speculator_options"})
    uses_target_hidden_states = True
    adaptive_verification_uses_draft_logits = False

    @classmethod
    def configure(cls, spec: SpeculativeConfig) -> None:
        super().configure(spec)
        draft_config = copy.copy(spec.draft_model_config)
        draft_config.hf_config = copy.copy(draft_config.hf_config)
        draft_config.hf_config.eagle_aux_hidden_state_layer_ids = list(TAP_LAYERS)
        spec.draft_model_config = draft_config

    @classmethod
    def apply_options(cls, spec: SpeculativeConfig) -> None:
        DraftOptions.parse(spec.speculator_options)
        if (
            spec.num_speculative_tokens != SPEC_TOKENS
            or spec.draft_sample_method != "greedy"
            or spec.rejection_sample_method != "standard"
            or spec.enable_adaptive_verification
            or spec.uses_dynamic_speculative_decoding()
        ):
            raise ValueError(
                "JetSpec++ requires B16, greedy drafting and standard verification"
            )

    @property
    def uses_aux_hidden_states(self) -> bool:
        return True

    def hash_factors(self) -> list[Any]:
        return [TAP_LAYERS]


def register() -> None:
    register_speculative_method(METHOD, JetSpecPPConfig)
