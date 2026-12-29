# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the AITER MXFP4 W4A16 routed experts' Triton kernels before serving."""

import time

import torch

from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import triton_compile_only
from vllm.tracing import startup_timing

logger = init_logger(__name__)


@torch.inference_mode()
def rocm_aiter_mxfp4_w4a16_moe_warmup(model: torch.nn.Module, max_tokens: int) -> None:
    """Compile the kernels `model`'s AITER W4A16 routed experts launch at 1 to
    `max_tokens` tokens.

    This covers every model whose routed experts run
    `AiterW4A16ExpertsMonolithic` without DP/EP. aiter picks the tile size of
    its routing and a16w4 GEMM kernels from the token count, and Triton
    specializes them on the counts, strides and index widths that follow from
    it, so which variants a step launches is known only to aiter's own
    wrappers. Each token count therefore goes through them once, compile-only:
    aiter's kernels are not launched, so a count whose variants are already
    compiled costs only the wrappers' host time.
    """
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
        AiterW4A16ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    runners: dict[tuple, MoERunner] = {}
    for module in model.modules():
        if not isinstance(module, MoERunner):
            continue
        experts = module.routed_experts
        moe_kernel = getattr(experts.quant_method, "moe_kernel", None)
        if moe_kernel is None or not isinstance(
            moe_kernel.fused_experts, AiterW4A16ExpertsMonolithic
        ):
            continue
        # The DP/EP prepare steps and the routed-experts capture read the
        # forward context, which warmup does not have.
        if (
            not isinstance(
                moe_kernel.prepare_finalize, MoEPrepareAndFinalizeNoDPEPMonolithic
            )
            or experts.routing_sink is not None
        ):
            continue
        # Layers of one geometry and routing launch the same variants.
        key = (
            experts.w13_weight.shape,
            experts.w2_weight.shape,
            experts.top_k,
            experts.hash_indices_table is None,
        )
        runners.setdefault(key, module)
    if not runners:
        return

    logger.info(
        "Compiling the AITER MXFP4 W4A16 routed experts' kernels for 1 to %d "
        "tokens (%d layer geometries); this takes minutes while the Triton "
        "cache is cold.",
        max_tokens,
        len(runners),
    )
    start = time.perf_counter()
    with startup_timing.phase("AITER W4A16 MoE warmup"), triton_compile_only():
        for runner in runners.values():
            experts = runner.routed_experts
            device = experts.w13_weight.device
            input_ids = None
            if experts.hash_indices_table is not None:
                input_ids = torch.zeros(max_tokens, dtype=torch.int32, device=device)
            for n in range(max_tokens, 0, -1):
                # Allocated per count, like a step's activations: Triton also
                # specializes a pointer on the size of the storage behind it.
                x = torch.empty(
                    (n, experts.hidden_size), dtype=experts.params_dtype, device=device
                )
                logits = torch.empty(
                    (n, experts.global_num_experts),
                    dtype=experts.moe_config.router_logits_dtype,
                    device=device,
                )
                experts.forward_monolithic(
                    x,
                    runner.router.prepare_monolithic_logits(logits),
                    None if input_ids is None else input_ids[:n],
                )
    logger.info(
        "Compiled the AITER MXFP4 W4A16 routed experts' kernels for 1 to %d "
        "tokens in %.1fs.",
        max_tokens,
        time.perf_counter() - start,
    )
