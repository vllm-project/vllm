# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whether a deployment runs GLM-5.4's specialized decode.

`additional_config["decode_backend"]`, as in GLM-5.3: `auto` (default) where
the deployment supports it, else the stock decode; `stock`; or
`latency_specialized`, which raises where it is unsupported.
"""

from dataclasses import dataclass

import vllm.envs as envs
from vllm.platforms import current_platform

BACKENDS = ("auto", "stock", "latency_specialized")


@dataclass(frozen=True)
class DecodeConfig:
    # Steps of up to this many tokens take the fused boundaries.
    boundary_max_tokens: int = 64
    # Raise instead of falling back when a rank cannot build the boundary.
    required: bool = False


def unsupported(vllm_config) -> list[str]:
    """Why this deployment cannot run the specialized decode."""
    parallel = vllm_config.parallel_config
    reasons = []
    if not current_platform.is_device_capability_family(100):
        reasons.append("it needs an SM100-family GPU")
    if parallel.tensor_parallel_size < 2:
        reasons.append("it fuses the TP all-reduce (needs TP >= 2)")
    if parallel.data_parallel_size > 1 or parallel.enable_expert_parallel:
        reasons.append("it runs without data or expert parallelism")
    if getattr(parallel, "pipeline_parallel_size", 1) > 1:
        reasons.append("its fused boundaries span the whole slot schedule (PP 1)")
    if envs.VLLM_BATCH_INVARIANT:
        reasons.append("it picks kernels by the step's token count")
    return reasons


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode."""
    extra = vllm_config.additional_config
    backend = (extra if isinstance(extra, dict) else {}).get("decode_backend", "auto")
    if backend not in BACKENDS:
        raise ValueError(
            f"decode_backend must be one of {', '.join(BACKENDS)}, got {backend!r}"
        )
    if backend == "stock":
        return None
    reasons = unsupported(vllm_config)
    if reasons:
        if backend == "auto":
            return None
        raise ValueError(
            "GLM Loop specialized decode is unsupported: " + "; ".join(reasons)
        )
    return DecodeConfig(required=backend == "latency_specialized")
