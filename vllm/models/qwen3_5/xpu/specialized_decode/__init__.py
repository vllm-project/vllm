# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Specialized decode of the Qwen3.5 XPU eager backbone.

Both implementations are providers of the specialized decode seam
(``vllm.model_executor.specialized_decode``), selected by ``decode_backend`` /
``--monokernel``:

- the **fused MoE** of this package (``FUSED_MOE``): the routed and the gated
  shared experts of a small decode step in one fused kernel. Post-load hooks
  bind qualified weights; ineligible steps use the stock layer. It does not
  replace the model's whole decode step.
- an out-of-tree **mono decode** (the ``vllm-xpu-mono`` plugin): one kernel per
  decoder layer. The backbone's layer loop gives it every layer of a step it
  serves (``specialized_decode_layers``).

One provider runs per deployment; the plugin's has the higher priority.
"""

MAX_DECODE_ROWS = 8
MAX_ROUTED_ROWS = 512

# name of the in-tree fused MoE provider (``provider.py``)
FUSED_MOE = "qwen3_5_xpu_fused_moe"


def is_requested(vllm_config) -> bool:
    """Whether the fused MoE is the selected specialized decode provider.

    The seam refuses a deployment no provider can serve before the model is
    built, so a True here is already qualified by ``config.deployment_reasons``.
    Asked for by name, it is selected without further resolution;
    ``latency_specialized`` is the fused MoE only when no higher-priority
    provider (a plugin's mono decode) can serve the deployment.
    """
    from vllm.model_executor.specialized_decode import (
        LATENCY_SPECIALIZED,
        decode_backend,
        selected_decode_provider,
    )

    backend = decode_backend(vllm_config)
    if backend == FUSED_MOE:
        return True
    if backend != LATENCY_SPECIALIZED:  # auto, or another provider's name
        return False
    return selected_decode_provider(vllm_config) == FUSED_MOE
