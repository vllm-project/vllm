# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register the example JetSpec++ method without importing the GPU worker."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from filecmp import cmp
from pathlib import Path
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
    device: str | None = None
    overlap: bool = True
    schedule: str = "J1-R1"
    dataset: str = "math500"
    rows: int = 4
    rows_min: int = 0
    seed: int = 9504
    batch_rows: bool = True
    publish_first: bool = True
    draft_decoder_root: str | None = None
    native_j3: bool = False
    native_early_j0: bool = False
    transfer_target_tail: bool = False

    @classmethod
    def parse(cls, options: dict[str, Any] | None) -> DraftOptions:
        try:
            values = dict(options or {})
            if values.get("native_j3") is True:
                values.setdefault("schedule", "J3-R3")
                values.setdefault("rows_min", 4)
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
        path = result.draft_decoder_root
        if path is not None and (not isinstance(path, str) or not path):
            raise ValueError("JetSpec++ draft_decoder_root must be a local path")
        if (
            result.device not in (None, "cuda:0", "cuda:1", "cuda:2")
            or type(result.overlap) is not bool
            or result.schedule not in ("J0-R0", "J1-R1", "J3-R3")
            or not isinstance(result.dataset, str)
            or not result.dataset
            or type(result.rows) is not int
            or not 1 <= result.rows <= SPEC_TOKENS + 1
            or type(result.rows_min) is not int
            or not 0 <= result.rows_min <= result.rows
            or type(result.seed) is not int
            or result.seed < 0
            or type(result.batch_rows) is not bool
            or type(result.publish_first) is not bool
            or type(result.native_j3) is not bool
            or type(result.native_early_j0) is not bool
            or type(result.transfer_target_tail) is not bool
            or (result.batch_rows and result.schedule != "J1-R1")
        ):
            raise ValueError("invalid JetSpec++ device, schedule or forecast options")
        if result.device == "cuda:0" and result.overlap:
            raise ValueError("JetSpec++ co-located drafting requires overlap=false")
        if result.publish_first and not (result.overlap and result.batch_rows):
            raise ValueError(
                "JetSpec++ publish_first requires overlap and batched J1-R1"
            )
        if result.native_j3 and (
            result.device == "cuda:0"
            or result.schedule != "J3-R3"
            or not result.overlap
            or result.rows != 4
            or result.rows_min != 4
            or result.dataset != "math500"
        ):
            raise ValueError(
                "Native JetSpec++ requires dedicated J3-R3 drafting with 4 rows "
                "and MATH-500 calibration"
            )
        if result.native_early_j0 and not result.native_j3:
            raise ValueError("Native early J0 requires native JetSpec++")
        if result.transfer_target_tail and not result.native_j3:
            raise ValueError("Target-tail transfer requires native JetSpec++")
        return result

    def resolve_decoder_root(self, model_path: str, *, fp8: bool) -> Path:
        """Resolve the pinned BF16 source for the frozen draft decoder."""
        verifier = Path(model_path).resolve(strict=True)
        if not fp8:
            if self.draft_decoder_root is not None:
                raise ValueError(
                    "JetSpec++ draft_decoder_root requires an FP8 verifier"
                )
            return verifier
        if self.draft_decoder_root is None:
            raise ValueError(
                "JetSpec++ FP8 requires draft_decoder_root pointing to the "
                "pinned BF16 Qwen3.8-27B checkpoint"
            )
        decoder = Path(self.draft_decoder_root).resolve(strict=True)
        verifier_config = json.loads((verifier / "config.json").read_text("utf-8"))
        decoder_config = json.loads((decoder / "config.json").read_text("utf-8"))
        if (
            verifier_config.get("quantization_config", {}).get("quant_method") != "fp8"
            or "quantization_config" in decoder_config
            or verifier_config["architectures"] != decoder_config["architectures"]
            or verifier_config["text_config"] != decoder_config["text_config"]
            or not cmp(
                verifier / "tokenizer.json", decoder / "tokenizer.json", shallow=False
            )
        ):
            raise ValueError(
                "JetSpec++ FP8 verifier and BF16 decoder must have matching "
                "Qwen3.8-27B text configurations and tokenizers"
            )
        return decoder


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
