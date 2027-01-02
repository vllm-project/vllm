# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch

from vllm.utils.import_utils import resolve_obj_by_qualname

# Keep this light: vllm.config imports the speculator configs in this package.
if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm.v1.worker.gpu.states import RequestState


def init_speculator(
    vllm_config: "VllmConfig",
    device: torch.device,
    req_states: "RequestState",
):
    """Build the speculator named by `speculative_config.speculator_config`.

    The speculator is constructed with `(vllm_config, device)`, plus
    `req_states` if its constructor accepts it.
    """
    from vllm.v1.worker.gpu.spec_decode.speculator import (
        BaseSpeculator,
        DraftModelSpeculator,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    speculator_config = speculative_config.speculator_config
    qualname = speculator_config.speculator_class
    if qualname is None:
        raise NotImplementedError(f"{speculative_config.method} is not supported yet.")
    speculator_cls = resolve_obj_by_qualname(qualname)
    # DraftModelSpeculator builds tree verification.
    base = DraftModelSpeculator if speculator_config.drafts_trees else BaseSpeculator
    if not (isinstance(speculator_cls, type) and issubclass(speculator_cls, base)):
        raise TypeError(
            f"speculator_class '{qualname}' of {type(speculator_config).__name__} "
            f"must be a subclass of {base.__module__}.{base.__qualname__}."
        )
    # BaseSpeculator doesn't define the constructor signature.
    factory = cast(Callable[..., "BaseSpeculator"], speculator_cls)
    if speculative_config.suffix_cascade_min_match > 0:
        import copy

        from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
        from vllm.v1.worker.gpu.spec_decode.suffix.cascade import (
            SuffixCascadeSpeculator,
        )
        from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

        k_neural = (
            speculative_config.suffix_cascade_neural_tokens
            or speculative_config.num_speculative_tokens
        )
        inner_vllm_config = copy.copy(vllm_config)
        inner_spec = copy.copy(speculative_config)
        inner_spec.num_speculative_tokens = k_neural
        inner_spec.suffix_cascade_min_match = 0
        inner_spec.suffix_cascade_neural_tokens = None
        schedule = getattr(inner_spec, "num_speculative_tokens_per_batch_size", None)
        if schedule is not None:
            inner_spec.num_speculative_tokens_per_batch_size = [
                (lo, hi, min(k, k_neural)) for lo, hi, k in schedule
            ]
        inner_vllm_config.speculative_config = inner_spec
        comp_cfg = getattr(vllm_config, "compilation_config", None)
        if comp_cfg is not None:
            inner_comp = copy.copy(comp_cfg)
            inner_comp.cudagraph_capture_sizes = None
            inner_comp.max_cudagraph_capture_size = None
            inner_vllm_config.compilation_config = inner_comp
            if hasattr(inner_vllm_config, "_set_cudagraph_sizes"):
                inner_vllm_config._set_cudagraph_sizes()

        if "req_states" in inspect.signature(factory).parameters:
            neural = factory(inner_vllm_config, device, req_states=req_states)
        else:
            neural = factory(inner_vllm_config, device)
        if not isinstance(neural, DraftModelSpeculator):
            raise TypeError(
                "suffix_cascade_min_match > 0 requires a DraftModelSpeculator, "
                f"got {type(neural).__name__}."
            )
        suffix = SuffixSpeculator(vllm_config, device, req_states=req_states)
        return SuffixCascadeSpeculator(
            vllm_config=vllm_config,
            device=device,
            req_states=req_states,
            neural=neural,
            suffix=suffix,
        )
    if "req_states" in inspect.signature(factory).parameters:
        return factory(vllm_config, device, req_states=req_states)
    return factory(vllm_config, device)
