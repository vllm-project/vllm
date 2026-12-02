# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
        FusedMoERouter,
    )

logger = init_logger(__name__)


# An adapter folder can hold the settings its adapter was trained with.
SETTINGS_FILE = "solospec_config.json"


class SoloSpecOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter_path: str = Field(min_length=1)
    """PEFT adapter that turns the target model into the block drafter."""
    mask_token_id: int | None = Field(default=None, ge=0)
    """Token that fills the draft positions without a carried distribution.
    Required here or in the adapter folder's settings file."""
    carry_top_k: int = Field(default=8, ge=0)
    """Width of the verifier distributions carried into the next draft block.
    0 drafts from mask tokens only."""
    carry_last_verify_row: bool = True
    """Whether the carry also seeds the draft position that the last verify
    row predicts. False leaves that position a mask token, for an adapter
    trained that way."""
    moe_routing: Literal["per_token", "shared"] = "per_token"
    """How the draft pass selects MoE experts: for each token, as the target
    does, or one set for all rows of a draft block, which costs less MoE time."""
    moe_top_k: int | None = Field(default=None, ge=1)
    """Experts for each token (`per_token`) or each block (`shared`) in the
    draft pass. Default: as many as the target routes to."""
    moe_shared_row_weights: list[float] | None = Field(default=None, min_length=1)
    """`shared` routing: the weight of each block row in the block's expert
    score, the pending token's row first. Default: the pending token has
    none, and the first draft rows weigh most."""
    moe_shared_reserved: list[tuple[int, int]] = []
    """`shared` routing: (row, count) pairs. The block's set holds the `count`
    best experts of each `row`; an earlier pair has priority."""
    moe_shared_weight_power: float = Field(default=1.0, gt=0)
    """`shared` routing: each row weights the experts of the set by its router
    probability to this power."""
    skip_layers: list[str] = []
    """Module names of decoder blocks of the target that the draft pass
    skips, for an adapter that was trained without them. Only a target whose
    model folder has a SoloSpec draft forward can skip blocks (Nemotron-H)."""


def load_options(options: SoloSpecOptions, adapter_dir: str) -> SoloSpecOptions:
    """The options for the adapter in `adapter_dir`: the settings file of that
    folder, with the options the user set on top."""
    path = Path(adapter_dir) / SETTINGS_FILE
    settings = json.loads(path.read_text()) if path.is_file() else {}
    merged = SoloSpecOptions.model_validate(
        {**settings, **options.model_dump(exclude_unset=True)}
    )
    if merged.mask_token_id is None:
        raise ValueError(
            f"SoloSpec needs mask_token_id, in speculator_options or in {path}."
        )
    return merged


@cache
def _adapter_dir(adapter_path: str) -> str:
    # vllm.lora imports torch, and every process imports this module.
    from vllm.lora.utils import get_adapter_absolute_path

    return get_adapter_absolute_path(adapter_path)


class SoloSpecSpeculatorConfig(SpeculatorConfig):
    """The target model drafts for itself through a LoRA adapter.

    There is no draft checkpoint: the draft pass runs the target's own layers
    over its KV cache, with the adapter active and without committing state.
    """

    base_method = "solospec"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.solospec.speculator.SoloSpecSpeculator"
    )
    supported_options = frozenset({"speculator_options"})

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        if spec.model not in (None, cls.base_method):
            raise ValueError(
                "SoloSpec drafts with the target model; do not set a draft model."
            )
        if spec.num_speculative_tokens is None:
            raise ValueError("SoloSpec requires num_speculative_tokens.")
        super().configure(spec)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        options = SoloSpecOptions.model_validate(spec.speculator_options or {})
        # Only what the user set: the adapter's settings file fills the rest.
        spec.speculator_options = options.model_dump(exclude_unset=True)

    @property
    def options(self) -> SoloSpecOptions:
        """The user's options on top of the settings file of the adapter folder."""
        options = SoloSpecOptions.model_validate(self.spec_config.speculator_options)
        return load_options(options, _adapter_dir(options.adapter_path))

    @property
    def replayssm_draft_state_blocks(self) -> int:
        # The draft pass reads the committed SSM state from one more slot.
        return 1

    def routes_moe_in_draft(self, router: "FusedMoERouter") -> bool:
        options = self.options
        if options.moe_routing != "shared" and options.moe_top_k is None:
            return False
        # vllm.v1.worker imports torch; only workers build MoE layers.
        from vllm.v1.worker.gpu.spec_decode.solospec.routing import (
            router_unsupported_reason,
        )

        if router_unsupported_reason(router, options.moe_routing == "shared"):
            return False
        logger.info_once(
            "SoloSpec selects the experts of the MoE layers in its draft pass, "
            "so those layers use an expert kernel that takes the selected "
            "experts, also in the target's own passes."
        )
        return True

    @property
    def num_lookahead_tokens(self) -> int:
        # The draft block is the pending token plus one row per draft token.
        return self.num_speculative_tokens + 1

    @property
    def num_prefill_lookahead_tokens(self) -> int:
        # Mid-prefill, the block starts at the next prompt token.
        return 1

    def max_num_draft_seqs(self, max_num_batched_tokens: int) -> int:
        return max_num_batched_tokens // self.num_lookahead_tokens
