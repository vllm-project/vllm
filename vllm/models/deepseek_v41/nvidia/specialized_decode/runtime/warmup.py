# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tuning and compiling the specialized decode's kernels.

The model state calls `warm_up` once the executors are built, before memory
profiling and CUDA graph capture, so no kernel compiles or tunes inside a
capture. FlashInfer's tuner times each tactic on every TP rank and reduces the
timings over the TP group, so every rank makes the same calls in the same
order.
"""

from collections.abc import Callable, Sequence
from contextlib import nullcontext

import torch

import vllm.utils.flashinfer as fi_utils
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer

from ...ops.o_proj import precompile_dsv41_o_proj_early_trigger
from .. import FUSED_MHC_MAX_ROWS, LOW_BATCH_MAX_ROWS, WIDE_LOW_LATENCY_MAX_ROWS
from ..attention import decode_topk_cute, sparse_mla_cute, sparse_topk_small
from ..attention.aux_projections import warmup_aux_projection_gemms
from ..attention.mxfp8 import (
    compile_pinned,
    pinned_tactics,
    run_zeros,
    shape_representatives,
)
from ..attention.step import AttentionStep, key_weight, side_weights
from ..logits.lm_head import autotune_low_batch_lm_head, warmup_low_batch_lm_head
from ..moe.step import deferred_finalize
from .decode import SpecializedDecode
from .draft import DraftDecode


def warm_up(
    decode: SpecializedDecode,
    vllm_config: VllmConfig,
    drafts: Sequence[DraftDecode] = (),
) -> Callable[[], None] | None:
    """Warm up for memory profiling and return the tuner for kernel warmup."""
    steps = [plan.attention for plan in decode.plans]
    steps += [plan.attention for draft in drafts for plan in draft.plans]
    linears = shape_representatives(
        linear
        for step in steps
        for linear in (step.attn.fused_wqa_wkv, step.attn.wq_b, step.attn.wo_b)
    )
    if decode.config.autotune:
        # DSpark projects short prefill tails outside the captured decode graph.
        linears += shape_representatives(
            proj
            for draft in drafts
            for proj in (draft.backbone.main_proj, draft.backbone.context_wkv_proj)
        )
    rows = min(vllm_config.scheduler_config.max_num_batched_tokens, FUSED_MHC_MAX_ROWS)

    def compile_gemms() -> None:
        for linear in linears:
            for m in range(1, LOW_BATCH_MAX_ROWS + 1):
                run_zeros(linear, m)
        # The publishing wo_b compiles the currently selected tactic per shape.
        publishing = {
            tuple(step.attn.wo_b.weight.shape): step
            for step in steps
            if step.publisher is not None
        }
        for step in publishing.values():
            assert step.publisher is not None
            for m in range(1, LOW_BATCH_MAX_ROWS + 1):
                step.publisher.precompile(step.attn.wo_b, m)
        warmup_low_batch_lm_head(decode.lm_head)

    with torch.inference_mode():
        # FlashInfer caches the runner and its tactic selector on first use.
        with pinned_tactics() if decode.config.autotune else nullcontext():
            compile_gemms()
        _deferred_moe(decode, vllm_config, rows, tune=False)
        for linear in linears:
            compile_pinned(linear)
        warmup_aux_projection_gemms(_aux_weights(steps))
        device = torch.accelerator.current_device_index()
        for has_sinks in {step.attn.attn_sink is not None for step in steps}:
            sparse_mla_cute.precompile(device, has_sinks)
        for width, k, block_mode, pdl in _decode_topk_variants(steps):
            decode_topk_cute.precompile(device, width, k, block_mode, pdl)
        sparse_topk_small.build(device)
        # The fused WO-A variant the steps' o_proj launches (early_trigger);
        # one layer per shape compiles every layer's kernels.
        for attn in {
            (a.n_local_groups, a.n_local_heads, a.o_lora_rank): a
            for a in (step.attn for step in steps)
        }.values():
            precompile_dsv41_o_proj_early_trigger(attn, WIDE_LOW_LATENCY_MAX_ROWS)
    if decode.config.jit_warmup:
        _warm_up_mhc(decode, vllm_config, rows)

    if not decode.config.autotune:
        return None

    @torch.inference_mode()
    def autotune() -> None:
        with fi_utils.autotune(tune_mode=True):
            with pinned_tactics():
                for linear in linears:
                    run_zeros(linear, LOW_BATCH_MAX_ROWS)
            autotune_low_batch_lm_head(decode.lm_head)
            _deferred_moe(decode, vllm_config, rows, tune=True)
        # The saved or newly tuned tactics may differ from the profiling defaults.
        compile_gemms()

    return autotune


def _decode_topk_variants(
    steps: list[AttentionStep],
) -> set[tuple[int, int, bool, bool]]:
    """(logits width, k, block mode, PDL) of every `decode_topk` call the
    dense indexers can make: the paged MQA logits are `max_model_len` wide."""
    variants: set[tuple[int, int, bool, bool]] = set()
    for step in steps:
        op = None if step.attn.indexer is None else step.attn.indexer.indexer_op
        if not isinstance(op, SparseAttnIndexer) or op.topk_backend != "auto":
            continue
        variants.add((op.max_model_len, op.topk_tokens, False, True))
        if op.candidate_blocks is not None and op.candidate_block_size == 8:
            k = op.candidate_blocks.shape[1]
            variants.add((op.max_model_len, k, True, True))
            # The selection deferred to the candidate stream runs without PDL.
            variants.add((op.max_model_len, k, True, False))
    return variants


def _aux_weights(steps: list[AttentionStep]) -> list[torch.Tensor]:
    """The weights the layers run on `ll_bf16`."""
    weights = [w for step in steps if step.aux_gemm for w in side_weights(step.attn)]
    for step in steps:
        wk = key_weight(step.attn)
        if wk is not None and step.key_gemm:
            weights.append(wk)
    return weights


def _deferred_moe(
    decode: SpecializedDecode, vllm_config: VllmConfig, rows: int, tune: bool
) -> None:
    """One deferring MoE layer on `rows` random rows with the finalize
    deferred, as the executor runs it above the routed-expert GEMMs' rows:
    tunes its experts over the serving buckets, and allocates what the
    deferred launch allocates on first use before memory profiling."""
    moe = next((plan.moe for plan in decode.plans if plan.moe.deferrable), None)
    if moe is None:
        return
    runner = moe.runner
    weight = next(p for p in runner.parameters() if p.is_cuda)
    hidden = torch.randn(
        rows,
        decode.backbone.config.hidden_size,
        dtype=torch.bfloat16,
        device=weight.device,
    )
    input_ids = torch.zeros(rows, dtype=torch.int64, device=weight.device)
    tuning = (
        fi_utils.autotune(
            tuning_buckets=fi_utils.flashinfer_get_hybrid_num_tokens_buckets(rows),
            round_up=True,
        )
        if tune
        else nullcontext()
    )
    with (
        set_forward_context(None, vllm_config),
        deferred_finalize(runner.moe_config, rows),
        tuning,
    ):
        runner._forward_impl(hidden, hidden, hidden, input_ids)


def _warm_up_mhc(decode: SpecializedDecode, vllm_config: VllmConfig, rows: int) -> None:
    """Compile the split mHC pre-norm kernels the boundaries run, for every row
    count the executor takes; the layers register them for fewer rows."""
    from vllm.model_executor.kernels.mhc.tilelang_kernels import (
        mhc_fused_post_pre_splits,
    )
    from vllm.model_executor.kernels.mhc.warmup import MHC_PRE_NORM_KERNEL

    layer = decode.plans[0].layer
    hidden, hc_mult = layer.hidden_size, layer.hc_mult
    hc_stream = {
        "rms_numel": hc_mult * hidden,
        "extra_splits": mhc_fused_post_pre_splits(hidden, hc_mult),
    }
    variants = [
        {"rms_numel": hidden, "use_pre_mix_in": False, "extra_splits": ()},
        {**hc_stream, "use_pre_mix_in": False},
        {**hc_stream, "use_pre_mix_in": True},
    ]
    if vllm_config.speculative_config is not None:
        variants.append({**hc_stream, "use_pre_mix_in": True, "write_aux": True})
    for variant in variants:
        for split_mode in ("stats", "input"):
            MHC_PRE_NORM_KERNEL.warmup(
                split_mode=split_mode,
                max_tokens=rows,
                hidden_size=hidden,
                rms_eps=layer.rms_norm_eps,
                hc_pre_eps=layer.hc_eps,
                hc_sinkhorn_eps=layer.hc_eps,
                hc_post_mult_value=layer.hc_post_alpha,
                sinkhorn_repeat=layer.hc_sinkhorn_iters,
                norm_eps=layer.rms_norm_eps,
                hc_mult=hc_mult,
                **variant,
            )
