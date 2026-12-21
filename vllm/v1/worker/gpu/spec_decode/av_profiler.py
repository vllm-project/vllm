# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup profiling orchestration for adaptive verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_dp_group
from vllm.distributed.utils import all_reduce_int
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.spec_decode.cost_surface import extract_ctx_windows
from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
    build_dummy_mamba_slot_plan,
    get_dummy_pool0_capacities,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def run_adaptive_verification_profiling(runner: GPUModelRunner) -> None:
    """Seed adaptive verification's cost curves from timed dummy runs."""
    assert runner.adaptive_verification is not None
    assert runner.cudagraph_manager is not None
    local_committed_blocks = runner._num_committed_kv_blocks()
    committed_blocks = local_committed_blocks
    probe_max_model_len = int(runner.max_model_len)
    if runner.dp_size > 1 and not should_skip_dp_coordination():
        dp_cpu_group = get_dp_group().cpu_group
        committed_blocks = all_reduce_int(dp_cpu_group, committed_blocks)
        probe_max_model_len = all_reduce_int(dp_cpu_group, probe_max_model_len)
    kv_groups = runner.kv_cache_config.kv_cache_groups
    max_probe_reqs = runner._max_spec_dummy_reqs()
    decode_width = (
        runner.adaptive_verification.num_speculative_steps
        + runner.adaptive_verification.num_bonus_tokens
    )
    env_l1 = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
    ref_l0 = min(64, max(0, min(env_l1, probe_max_model_len - decode_width - 1)))

    # One static pool-0 partition shared by sizing, every probe, and cleanup
    # using DP-min committed_blocks: keeps overlaid Mamba groups disjoint from
    # each other and reserves full L0 Attention pages per request.
    mamba_plan = build_dummy_mamba_slot_plan(
        kv_groups,
        committed_blocks,
        max_probe_reqs,
        ref_context_len=ref_l0,
        decode_width=decode_width,
    )
    if mamba_plan is not None:
        max_probe_reqs = mamba_plan.max_num_reqs
    reserved_pool0 = mamba_plan.reserved_pool0_blocks if mamba_plan else 1
    kv_group_capacities = get_dummy_pool0_capacities(
        kv_groups,
        committed_blocks,
        reserved_blocks=reserved_pool0,
        ref_context_len=ref_l0,
        decode_width=decode_width,
    )
    ctx_windows, draft_ctx_windows = extract_ctx_windows(
        kv_groups,
        runner.compilation_config.static_forward_context,
        draft_layer_names=(
            runner.speculator.draft_attn_layer_names
            if isinstance(runner.speculator, DraftModelSpeculator)
            else None
        ),
    )
    kv_block_size = min(
        (c[1] for c in kv_group_capacities),
        default=min(runner.block_tables.block_sizes, default=16),
    )
    max_swa_window = max(
        (w for _, w in ctx_windows if w is not None and w > 0),
        default=0,
    )
    has_full_attn = (not ctx_windows) or any(w is None for _, w in ctx_windows)
    has_mamba_groups = bool(kv_groups) and any(
        not g.host_resident
        and any(isinstance(s, MambaSpec) for s in g.kv_cache_specs.values())
        for g in kv_groups
    )
    mamba_reset_tensors: list[torch.Tensor] = []
    mamba_scale_tensors: list[torch.Tensor] = []
    if has_mamba_groups:
        from vllm.model_executor.layers.mamba.abstract import MambaBase
        from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2

        for layer in runner.compilation_config.static_forward_context.values():
            if not isinstance(layer, MambaBase):
                continue
            for tensor in layer.kv_cache:
                if tensor.numel():
                    mamba_reset_tensors.append(tensor)
            if (
                isinstance(layer, MambaMixer2)
                and layer.ssm_state_quantized
                and layer.ssm_state_scale.numel()
            ):
                mamba_scale_tensors.append(layer.ssm_state_scale)
    if mamba_plan is not None and mamba_scale_tensors:
        for tensor in mamba_scale_tensors:
            hi = min(mamba_plan.reserved_pool0_blocks, tensor.shape[0])
            if hi > 1:
                tensor[1:hi].fill_(1.0)
    touched_ranges: dict[int, int] = {}
    runner._probe_kv_touched_ranges = touched_ranges
    runner._probe_mamba_plan = mamba_plan
    runner._probe_pool0_ref_shape = (ref_l0, decode_width)
    try:
        with runner.step_timing.collect() as timings:
            if not (has_mamba_groups and mamba_plan is None):
                for batch in runner.adaptive_verification.batches_to_profile(
                    runner.cudagraph_manager.captured_token_counts(),
                    max_probe_reqs=max_probe_reqs,
                    enable_skip_probes=(
                        runner.dp_size == 1
                        and runner.adaptive_verification.supports_skip_drafts
                    ),
                    committed_kv_blocks=committed_blocks,
                    kv_block_size=kv_block_size,
                    kv_group_capacities=kv_group_capacities or None,
                    max_model_len=probe_max_model_len,
                    max_swa_window=max_swa_window,
                    has_full_attn=has_full_attn,
                ):
                    runner._dummy_run(
                        **batch,
                        skip_eplb=True,
                        valid_dummy_state_slots=mamba_plan is not None,
                        randomize_inputs=True,
                        dummy_is_padding=False,
                    )
    finally:
        runner._probe_kv_touched_ranges = None
        runner._probe_mamba_plan = None
        runner._probe_pool0_ref_shape = (0, 1)
        if mamba_plan is not None:
            runner.block_tables.get_dummy_block_tables(mamba_plan.max_num_reqs)
        if has_mamba_groups:
            clear_hi = mamba_plan.reserved_pool0_blocks if mamba_plan else 1
            for tensor in mamba_reset_tensors:
                hi = min(clear_hi, tensor.shape[0])
                if hi > 0:
                    tensor[:hi].zero_()
        block_ids = [
            b
            for lo, hi in sorted(touched_ranges.items())
            for b in range(lo, min(hi, local_committed_blocks))
        ]
        if block_ids:
            (runner.kv_block_zeroer or runner._build_kv_block_zeroer()).zero_block_ids(
                block_ids
            )
    runner.adaptive_verification.set_initial_cost_curves(
        timings, ctx_windows=ctx_windows, draft_ctx_windows=draft_ctx_windows
    )
    if runner.dp_size > 1 and not should_skip_dp_coordination():
        cost_tables, cost_surface = get_dp_group().broadcast_object(
            (
                runner.adaptive_verification.cost_tables,
                runner.adaptive_verification._cost_surface,
            ),
            src=0,
        )
        runner.adaptive_verification.cost_tables = cost_tables
        runner.adaptive_verification._cost_surface = cost_surface
