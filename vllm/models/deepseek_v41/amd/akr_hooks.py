# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Post-load hook of the DeepSeek-V4.1 amd_kernels routes: weight layouts,
static workspaces and kernel warm-ups, all before CUDA graph capture.

It runs for the target and for the DSpark draft model. A route module whose
`post_load` raises takes its routes out (`ROUTES.fail`), so the stock kernels
run.
"""

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd import (
    akr_attn,
    akr_draft,
    akr_experts,
    akr_indexer,
    akr_mhc,
    akr_mla,
    akr_moe,
    akr_sample,
)
from vllm.models.deepseek_v41.amd.akr_routes import ROUTES

logger = init_logger(__name__)

# whether a DeepSeek-V4.1 model of this process ran the post-load hook
loaded = False


def is_draft(model: torch.nn.Module) -> bool:
    """The DSpark draft model. `ROUTES.fail` is process-wide, so only the
    target model may take a route out for lacking eligible layers."""
    return hasattr(getattr(model, "model", None), "markov_head")


def run_post_load(model: torch.nn.Module) -> None:
    global loaded
    if not ROUTES.routes():
        return
    loaded = True
    is_reload = getattr(model, "_akr_post_load_done", False)
    draft = is_draft(model)
    # (load function, the routes it binds), in dependency order
    steps = (
        (akr_moe.post_load, ("router", "draft_router", "shared_expert")),
        (akr_attn.post_load, akr_attn.INPUT_ROUTES),
        *([] if is_reload else [(akr_indexer.post_load, ("indexer",))]),
        (akr_mla.post_load, ("sparse_mla", "wo_a", "wo_b")),
        (akr_experts.post_load, ("fused_ep8",)),
        (akr_mhc.post_load, akr_mhc.MHC_ROUTES),
        (akr_draft.post_load, ("lm_head", "main_proj")),
        *([] if is_reload else [(akr_sample.post_load, ("markov",))]),
    )
    # allocate fp32 unless a kernel asks for another dtype explicitly
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        for load, routes in steps:
            if not any(ROUTES.on(r) for r in routes):
                continue
            try:
                load(model, draft)
            except Exception as e:
                logger.exception("amd_kernels post_load of %s failed", routes)
                for r in routes:
                    ROUTES.fail(r, f"post_load: {type(e).__name__}: {e}")
        model._akr_post_load_done = True
    finally:
        torch.set_default_dtype(prev)
