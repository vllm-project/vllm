# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route activation rows without changing the checkpoint weight layout."""

from collections.abc import Callable

import torch

from vllm.config import ModelConfig
from vllm.config.quantization import ActivationPhases, QuantizationConfigArgs
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey


def activation_phase(kind: str) -> ActivationPhases | None:
    config = get_current_vllm_config_or_none()
    if config is None or config.model_config is None:
        return None
    args = getattr(config.model_config, "quantization_config", None)
    if isinstance(args, QuantizationConfigArgs):
        spec = getattr(args, kind)
        if spec is not None:
            return spec.phase
    return None


def run_by_phase(
    phase: ActivationPhases | None,
    x: torch.Tensor,
    run: Callable[[QuantKey | None, torch.Tensor | None], torch.Tensor],
) -> torch.Tensor:
    """Run a row-local kernel on flat tokens. None indices select all rows."""
    if phase is None or phase.prefill == phase.decode:
        return run(None if phase is None else phase.decode, None)
    ctx = get_forward_context() if is_forward_context_available() else None
    if ctx is None or ctx.is_prefill is None:
        # Only decode batches can replay a captured graph.
        return run(phase.decode, None)
    mask = ctx.is_prefill
    if mask.numel() != x.shape[0]:
        raise ValueError("Activation phases require one mask entry per input row")
    count = ctx.num_prefill_rows
    if count == 0 or count == x.shape[0]:
        return run(phase.prefill if count else phase.decode, None)
    order = ctx.phase_order
    assert order is not None
    prefill = run(phase.prefill, order[:count])
    decode = run(phase.decode, order[count:])
    out = prefill.new_empty((x.shape[0], prefill.shape[1]))
    out.index_copy_(0, order[:count], prefill)
    return out.index_copy_(0, order[count:], decode)


def validate_activation_phases(
    model: torch.nn.Module, config: ModelConfig, pp_size: int
) -> None:
    """Require support on every quantized layer of each requested kind."""
    from vllm.model_executor.layers.fused_moe import (
        FusedMoEMethodBase,
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.linear import (
        LinearMethodBase,
        UnquantizedLinearMethod,
    )

    for kind, base, unquantized in (
        ("linear", LinearMethodBase, UnquantizedLinearMethod),
        ("moe", FusedMoEMethodBase, UnquantizedFusedMoEMethod),
    ):
        spec = getattr(config.quantization_config, kind)
        if spec is None or spec.phase is None:
            continue
        found = False
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            if not isinstance(method, base) or isinstance(method, unquantized):
                continue
            if getattr(method, "activation_phase_kind", None) != kind:
                raise ValueError(
                    f"{name} ({type(method).__name__}) does not support phases"
                )
            found = True
        if not found and pp_size == 1:
            raise ValueError(
                f"No quantized {kind} layers for the requested activation phases"
            )
