# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup profiling orchestration for adaptive & tree verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_dp_group
from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.spec_decode.cost_surface import extract_ctx_windows
from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
    build_dummy_mamba_slot_plan,
    collect_touched_pool0_blocks,
    get_dummy_pool0_capacities,
    resolve_pool0_attn_caps,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.tree_core import build_dummy_branching_parents

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def run_adaptive_verification_profiling(runner: GPUModelRunner) -> None:
    """Seed adaptive verification's cost curves from timed dummy runs."""
    from vllm.v1.worker.gpu.model_runner import _DummyRunOptions

    assert runner.adaptive_verification is not None
    assert runner.cudagraph_manager is not None
    local_blocks = committed_blocks = runner._num_committed_kv_blocks()
    probe_max_model_len = int(runner.max_model_len)
    if runner.dp_size > 1 and not should_skip_dp_coordination():
        dp_cpu_group = get_dp_group().cpu_group
        committed_blocks = all_reduce_int(dp_cpu_group, committed_blocks)
        probe_max_model_len = all_reduce_int(dp_cpu_group, probe_max_model_len)
    kv_groups = (
        runner.kv_cache_config.kv_cache_groups if runner.kv_cache_config else None
    )
    max_probe_reqs = runner._max_spec_dummy_reqs()
    decode_width = (
        runner.adaptive_verification.num_speculative_steps
        + runner.adaptive_verification.num_bonus_tokens
    )
    env_l1 = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
    ref_l0 = min(64, max(0, min(env_l1, probe_max_model_len - decode_width - 1)))
    pc = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
    max_dcp_size = getattr(pc, "max_dcp_size", 1) if pc is not None else 1
    draft_layer_names = (
        runner.speculator.draft_attn_layer_names
        if isinstance(runner.speculator, DraftModelSpeculator)
        else None
    )
    spec_q_per_req = getattr(runner.speculator, "num_query_per_req", 0)
    draft_extra_query = (
        int(spec_q_per_req)
        if isinstance(spec_q_per_req, int) and spec_q_per_req > 0
        else 0
    )
    extra_write_tokens = (
        runner._dummy_probe_extra_write_tokens()
        if runner.spec_tree_inputs is not None
        else 0
    )
    mamba_plan = build_dummy_mamba_slot_plan(
        kv_groups,
        committed_blocks,
        max_probe_reqs,
        ref_context_len=ref_l0,
        decode_width=decode_width,
        dcp_size=max_dcp_size,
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
        dcp_size=max_dcp_size,
        draft_layer_names=draft_layer_names,
        draft_extra_query=draft_extra_query,
        extra_write_tokens=extra_write_tokens,
        max_model_len=probe_max_model_len,
    )
    has_kv_attn = bool(kv_group_capacities) or not kv_groups
    ctx_windows, draft_ctx_windows = extract_ctx_windows(
        kv_groups,
        runner.compilation_config.static_forward_context,
        draft_layer_names=draft_layer_names,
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
    has_state_groups = has_mamba_groups or (
        bool(kv_groups)
        and any(
            not g.host_resident
            and getattr(g, "manager_cls", None) is not None
            and issubclass(g.manager_cls, CircularBufferManager)
            for g in kv_groups
        )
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
    spec_tree_inputs = runner.spec_tree_inputs
    dummy_tree_parents: list[int] | None = None
    tree_max_depth = 1
    if spec_tree_inputs is not None:
        assert runner.speculator is not None
        tree_cfg = runner.speculator.tree_spec_config
        num_rows = spec_tree_inputs.num_rows
        tree_max_depth = (
            len(tree_cfg.beam_widths) + 1
            if tree_cfg is not None
            else max(1, num_rows - 1)
        )
        dummy_tree_parents = build_dummy_branching_parents(num_rows, tree_max_depth)
        spec_tree_inputs.reset_parents(
            torch.tensor(dummy_tree_parents, dtype=torch.int32, device=runner.device)
        )

    touched_ranges: dict[int, int] = {}
    runner._probe_kv_touched_ranges = touched_ranges
    runner._probe_mamba_plan = mamba_plan
    runner._probe_pool0_ref_shape = (ref_l0, decode_width)
    ran_probes = False
    try:
        with runner.step_timing.collect() as timings:
            if not (has_state_groups and mamba_plan is None):
                for probe_idx, batch in enumerate(
                    runner.adaptive_verification.batches_to_profile(
                        runner.cudagraph_manager.captured_token_counts(),
                        max_probe_reqs=max_probe_reqs,
                        enable_skip_probes=(
                            runner.dp_size == 1
                            and runner.adaptive_verification.supports_skip_drafts
                        ),
                        committed_kv_blocks=committed_blocks,
                        kv_block_size=kv_block_size,
                        kv_group_capacities=kv_group_capacities or None,
                        kv_cap_resolver=(
                            (
                                lambda ctx_len, q_len: resolve_pool0_attn_caps(
                                    kv_groups,
                                    committed_blocks,
                                    reserved_blocks=reserved_pool0,
                                    ctx_len=ctx_len,
                                    query_len=q_len,
                                    dcp_size=max_dcp_size,
                                    draft_layer_names=draft_layer_names,
                                    draft_extra_query=draft_extra_query,
                                    extra_write_tokens=extra_write_tokens,
                                    max_model_len=probe_max_model_len,
                                )
                            )
                            if kv_group_capacities
                            else None
                        ),
                        kv_skip_cap_resolver=(
                            (
                                lambda ctx_len, q_len: resolve_pool0_attn_caps(
                                    kv_groups,
                                    committed_blocks,
                                    reserved_blocks=reserved_pool0,
                                    ctx_len=ctx_len,
                                    query_len=q_len,
                                    dcp_size=max_dcp_size,
                                    draft_layer_names=draft_layer_names,
                                    draft_extra_query=0,
                                    extra_write_tokens=0,
                                    max_model_len=probe_max_model_len,
                                )
                            )
                            if kv_group_capacities
                            else None
                        ),
                        max_model_len=probe_max_model_len,
                        max_swa_window=max_swa_window,
                        has_full_attn=has_full_attn and has_kv_attn,
                    )
                ):
                    probe_reqs = max(
                        1,
                        min(
                            int(batch.get("num_reqs", batch["num_tokens"])),
                            int(batch["num_tokens"]),
                            max_probe_reqs,
                        ),
                    )
                    is_tree = spec_tree_inputs is not None
                    is_skip = bool(batch.get("allow_skip_drafts", False))
                    if is_tree and not runner._can_stage_dummy_writable_blocks(
                        probe_reqs,
                        max(1, cdiv(int(batch["num_tokens"]), probe_reqs)),
                        int(batch.get("context_len", 0)),
                        extra_write_tokens=0 if is_skip else extra_write_tokens,
                        committed_blocks=committed_blocks,
                        max_model_len=probe_max_model_len,
                        skip_drafts=is_skip,
                    ):
                        continue
                    ran_probes = True
                    runner._dummy_run(
                        **batch,
                        skip_eplb=True,
                        valid_dummy_state_slots=mamba_plan is not None,
                        randomize_inputs=True,
                        dummy_opts=_DummyRunOptions(
                            is_padding=False,
                            tree_verify=(
                                is_tree
                                and not bool(batch.get("allow_skip_drafts", False))
                                and int(batch["num_tokens"]) > probe_reqs
                                and int(batch["num_tokens"])
                                <= probe_reqs * spec_tree_inputs.num_rows
                            ),
                            tree_parents=dummy_tree_parents,
                            tree_max_depth=tree_max_depth,
                            tree_path_variant=probe_idx,
                            avoid_null_block=is_tree,
                            is_av_probe=True,
                        ),
                    )
    finally:
        runner._probe_kv_touched_ranges = None
        runner._probe_mamba_plan = None
        runner._probe_pool0_ref_shape = (0, 1)
        if spec_tree_inputs is not None:
            spec_tree_inputs.reset_parents()
        if mamba_plan is not None:
            runner.block_tables.get_dummy_block_tables(mamba_plan.max_num_reqs)
        if has_mamba_groups:
            clear_hi = mamba_plan.reserved_pool0_blocks if mamba_plan else 1
            for tensor in mamba_reset_tensors:
                hi = min(clear_hi, tensor.shape[0])
                if hi > 0:
                    tensor[:hi].zero_()
        block_ids = collect_touched_pool0_blocks(
            touched_ranges,
            mamba_plan,
            local_blocks,
            include_null_block=ran_probes and bool(kv_groups),
        )
        if block_ids:
            runner._zero_probe_blocks(0, 0, block_ids=block_ids)
    if (
        not timings
        and runner.extensible_kv_cache is not None
        and runner._num_committed_kv_blocks() < runner.kv_cache_config.num_blocks
    ):
        logger.debug(
            "Deferring tree AV profiling until extensible KV cache commits "
            "enough blocks for non-null writable probe pages."
        )
        return
    runner.adaptive_verification.set_initial_cost_curves(
        timings,
        ctx_windows=ctx_windows,
        draft_ctx_windows=draft_ctx_windows,
        has_kv_attn=has_kv_attn,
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
