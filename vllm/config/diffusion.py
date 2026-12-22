# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for discrete diffusion (dLLM) models."""

from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from vllm.config.utils import config

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.sampling_params import SamplingParams


@config
class DiffusionModelOptions:
    """Base class for model-specific `DiffusionConfig.model_options`."""

    supports_seed: ClassVar[bool] = False
    """Whether the model draws a request's noise from `SamplingParams.seed`."""

    def validate_request(self, params: "SamplingParams") -> None:
        """Reject request options the model's sampler does not support."""

    def pad_prompt(
        self, prompt_token_ids: list[int], hf_config: "PreTrainedConfig"
    ) -> list[int]:
        """Lay out a prompt as the model was trained on."""
        return prompt_token_ids


@config
class DiffusionConfig:
    """Configuration for discrete diffusion language models (dLLMs).

    dLLMs generate tokens via iterative denoising over a fixed-length canvas
    rather than left-to-right autoregressive decoding. They reuse the
    speculative-decoding data path (draft token ids, scheduled spec decode
    tokens) with overloaded semantics for block-based generation.
    """

    canvas_length: int = Field(default=None, gt=0)  # type: ignore[assignment]
    """Length of the denoising canvas (block).  Also determines the number of
    speculative tokens scheduled per step."""

    max_denoising_steps: int | None = None
    """Maximum number of denoising iterations per canvas block.
    If not set, read from the model's generation_config.json."""

    model_options: dict[str, Any] | DiffusionModelOptions = Field(default_factory=dict)
    """Model-specific options. The accepted keys depend on the model and are
    validated once the model is known, e.g. `NemotronDiffusionOptions` or
    `DiffusionGemmaDiffusionOptions` in `vllm.model_executor.models.config`."""
