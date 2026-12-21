# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from typing import TYPE_CHECKING, Any, ClassVar

from vllm.config.quantization import QuantSpec
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticChannelSym,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


_SCALE_KEYS = ("draft_temperature_scale", "draft_temperature_scale_table")
# 1 is off; values outside this range are taken for a mistake
_MIN_SCALE, _MAX_SCALE = 0.05, 20.0


def _check_scale(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not (math.isfinite(value) and _MIN_SCALE <= value <= _MAX_SCALE):
        raise ValueError(
            f"{name} must lie in [{_MIN_SCALE}, {_MAX_SCALE}], got {value}"
        )
    return float(value)


def draft_temperature_scales(
    options: dict[str, Any] | None, num_steps: int
) -> list[list[float]] | None:
    """The draft calibration's scale `tau` per (drafts accepted in the previous
    step, draft step), `[num_steps + 1][num_steps]`; None when every scale is 1.

    Drafts are sampled from softmax((head logits + Markov bias) / (tau * T)),
    and the same scaled logits are what the rejection sampler verifies
    against, so the output distribution stays the target's. A scale below 1
    sharpens the draft distribution.

    Options: `draft_temperature_scale` (one scale) or
    `draft_temperature_scale_table` (a scale per previous accepted count and
    draft step).
    """
    options = options or {}
    scale = _check_scale(
        options.get("draft_temperature_scale", 1.0), "draft_temperature_scale"
    )
    table = options.get("draft_temperature_scale_table")
    if table is None:
        rows = [[scale] * num_steps for _ in range(num_steps + 1)]
    else:
        if scale != 1.0:
            raise ValueError(
                "Set draft_temperature_scale or draft_temperature_scale_table, not both"
            )
        if not (
            isinstance(table, list | tuple)
            and len(table) == num_steps + 1
            and all(
                isinstance(row, list | tuple) and len(row) == num_steps for row in table
            )
        ):
            raise ValueError(
                "draft_temperature_scale_table must be "
                f"{num_steps + 1} rows (drafts accepted in the previous step, "
                f"0..{num_steps}) of {num_steps} scales (draft steps)"
            )
        rows = [
            [_check_scale(x, "draft_temperature_scale_table") for x in row]
            for row in table
        ]
    if all(x == 1.0 for row in rows for x in row):
        return None
    return rows


# The scales calibrated for the ZAYA1.5 diffusion checkpoints per method (draft
# logits divided by the scale before sampling and verification), used when
# neither the options nor the checkpoint's `single_forward` block set one
DEFAULT_DRAFT_TEMPERATURE_SCALE = {"single_forward": 0.6, "double_forward": 0.8}


def draft_temperature_settings(
    options: dict[str, Any] | None,
    single_forward: dict[str, Any] | None,
    method: str,
) -> tuple[dict[str, Any], str]:
    """The draft calibration keys in force and where they come from.

    The scale is fitted per checkpoint, so a checkpoint carries its default in
    the `single_forward` block of its `config.json` (same keys as the options).
    Any calibration key in `speculator_options` overrides the checkpoint's
    keys, including `{"draft_temperature_scale": 1.0}` to turn it off; with
    neither, the scale is the method's `DEFAULT_DRAFT_TEMPERATURE_SCALE`,
    ZAYA1.5's calibration. Other `single_forward` keys are not read here.
    """
    for source, values in (
        ("speculator_options", options),
        ("checkpoint single_forward config", single_forward),
    ):
        values = values or {}
        chosen = {k: values[k] for k in _SCALE_KEYS if k in values}
        if chosen:
            return chosen, source
    scale = DEFAULT_DRAFT_TEMPERATURE_SCALE[method]
    return {"draft_temperature_scale": scale}, "default"


def resolve_draft_temperature_scales(
    options: dict[str, Any] | None,
    single_forward: dict[str, Any] | None,
    method: str,
    num_steps: int,
) -> tuple[list[list[float]] | None, dict[str, Any], str]:
    """`draft_temperature_scales` of the settings in force
    (`draft_temperature_settings`), with those settings and their source."""
    settings, source = draft_temperature_settings(options, single_forward, method)
    try:
        return draft_temperature_scales(settings, num_steps), settings, source
    except ValueError as e:
        raise ValueError(f"{e} (from {source})") from e


def _fp8_draft_heads_default() -> bool:
    """FP8 draft heads unless asked otherwise: on CUDA, and on gfx950 (MI355X),
    where they decode faster."""
    if current_platform.is_cuda():
        return True
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950()
    return False


class SingleForwardSpeculatorConfig(SpeculatorConfig):
    """Single-forward drafting: the target model drafts from a mask canvas it
    runs alongside each step's verify rows, so there is no draft model."""

    base_method = "single_forward"
    # `speculator_options`: the draft calibration options (see
    # `draft_temperature_scales`), which default to the same keys in the
    # checkpoint's `single_forward` config block (`draft_temperature_settings`).
    # draft_lm_head_quantization="fp8" keeps the draft heads (vocabulary
    # projection and Markov bias) as FP8 rows
    supported_options = frozenset({"speculator_options", "draft_lm_head_quantization"})
    speculator_class = (
        "vllm.models.zaya.xpu.single_forward_speculator.SingleForwardSpeculator"
        if current_platform.is_xpu()
        else "vllm.models.zaya.nvidia.single_forward_speculator.SingleForwardSpeculator"
    )
    OPTIONS: ClassVar[frozenset[str]] = frozenset(_SCALE_KEYS)
    # Drafts per step unless num_speculative_tokens is set
    NUM_SPECULATIVE_TOKENS: ClassVar[int] = 7

    @classmethod
    def matches(cls, spec: "SpeculativeConfig") -> bool:
        target = spec.target_model_config
        return target is not None and hasattr(target.hf_config, "single_forward")

    @property
    def _block_size(self) -> int:
        target = self.spec_config.target_model_config
        assert target is not None
        return target.hf_config.single_forward["block_size"]

    def max_num_target_forward_tokens(
        self, max_num_batched_tokens: int, max_num_seqs: int
    ) -> int:
        # A canvas per request after the scheduled rows; this also covers a
        # step without one, which drafts in a forward of its own
        return max_num_batched_tokens + max_num_seqs * self._block_size

    @classmethod
    def apply_defaults(cls, spec: "SpeculativeConfig") -> None:
        """The qualified configuration for settings left at their stock
        defaults: FP8 draft heads, probabilistic drafts with block verification
        and the method's number of drafts."""
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = cls.NUM_SPECULATIVE_TOKENS
        if spec.draft_lm_head_quantization is None and _fp8_draft_heads_default():
            spec.draft_lm_head_quantization = QuantSpec(weight=kFp8StaticChannelSym)
        # Greedy drafts verified against sampled targets accept far less;
        # greedy requests (temperature 0) still verify greedily
        if spec.draft_sample_method == "greedy":
            spec.draft_sample_method = "probabilistic"
        if spec.rejection_sample_method == "standard":
            spec.rejection_sample_method = "block"

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        super().configure(spec)
        cls.apply_defaults(spec)
        options = spec.speculator_options or {}
        unknown = set(options) - cls.OPTIONS
        if unknown:
            raise ValueError(
                f"Unknown {cls.base_method} speculator_options {sorted(unknown)}; "
                f"supported: {sorted(cls.OPTIONS)}"
            )
        target = spec.target_model_config
        block = getattr(target.hf_config, "single_forward", None) if target else None
        assert cls.base_method is not None
        resolve_draft_temperature_scales(
            options, block, cls.base_method, spec.num_speculative_tokens
        )


class DoubleForwardSpeculatorConfig(SingleForwardSpeculatorConfig):
    """Double-forward drafting: the canvas runs in a second, canvas-only forward
    after verification instead of alongside the verify rows."""

    base_method = "double_forward"
    # `speculator_options` also take "ar_seed" (sample the first draft from
    # the target head at the draft forward's causal row, see
    # `SingleForwardSpeculator`) and "draft_canvas_rows" (the draft forward's
    # mask rows, default the block size, at least num_speculative_tokens)
    OPTIONS = frozenset({"ar_seed", "draft_canvas_rows", *_SCALE_KEYS})
    NUM_SPECULATIVE_TOKENS = 15

    def max_num_target_forward_tokens(
        self, max_num_batched_tokens: int, max_num_seqs: int
    ) -> int:
        # Verification runs no canvas; drafting runs each request's newest
        # token and canvas in a forward of its own
        options = self.spec_config.speculator_options or {}
        rows = int(options.get("draft_canvas_rows", self._block_size))
        return max(max_num_batched_tokens, max_num_seqs * (rows + 1))

    @classmethod
    def apply_defaults(cls, spec: "SpeculativeConfig") -> None:
        """With the default number of drafts, also the AR seed and a canvas of
        the checkpoint's block size."""
        if spec.num_speculative_tokens is None:
            options = dict(spec.speculator_options or {})
            options.setdefault("ar_seed", True)
            target = spec.target_model_config
            block = (
                getattr(target.hf_config, "single_forward", None) if target else None
            )
            if block and "block_size" in block:
                options.setdefault("draft_canvas_rows", block["block_size"])
            spec.speculator_options = options
        super().apply_defaults(spec)

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        super().configure(spec)
        if (spec.speculator_options or {}).get("ar_seed") and (
            spec.num_speculative_tokens < 2
        ):
            raise ValueError(
                'double_forward "ar_seed" needs num_speculative_tokens >= 2'
            )
