# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recurrent-state (Mamba / GDN / ShortConv) checkpoint & rollback manager
for StandaloneARSpeculator.

Encapsulates per-request step-wise state checkpointing, optional all-accepted
pre-step execution (with DP coordination), and step-0 state restoration so
attention-only standalone draft models pay zero memory or runtime overhead.
"""

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.cache import QUANTIZED_MAMBA_SSM_DTYPES
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_dp_group
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.utils import AttentionGroup


def build_non_spec_draft_vllm_config(base_cfg: VllmConfig) -> VllmConfig:
    """Return a shallow execution view of `base_cfg` with speculation and
    ReplaySSM disabled, without re-running target-only `VllmConfig.__post_init__`
    validation (e.g. Engram or per-request spec-decode metrics guards).
    """
    cfg = copy(base_cfg)
    cfg.speculative_config = None
    cache_cfg = copy(base_cfg.cache_config)
    cache_cfg.use_replayssm = False
    if cache_cfg.mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES:
        cache_cfg.mamba_ssm_cache_dtype = "auto"
    cfg.cache_config = cache_cfg
    return cfg


@dataclass(slots=True)
class Step0RollbackContext:
    total_expanded: int
    query_start_loc_cpu: np.ndarray
    req_state_idx_np: np.ndarray
    valid_req_np: np.ndarray
    q_lens_np: np.ndarray


class MambaDraftRollbackManager:
    """Manages recurrent-state checkpoints for standalone AR draft models."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        draft_attn_layer_names: set[str],
        preallocated_ckpts: dict[str, list[torch.Tensor]],
        max_num_reqs: int,
        num_speculative_steps: int,
        max_model_len: int,
        device: torch.device,
    ) -> None:
        self.vllm_config = vllm_config
        self.draft_attn_layer_names = draft_attn_layer_names
        self.max_num_reqs = max_num_reqs
        self.num_speculative_steps = num_speculative_steps
        self.max_model_len = max_model_len
        self.device = device

        self._preallocated_ckpts = preallocated_ckpts
        self._layer_groups: list[tuple[int, MambaSpec, list[tuple[str, Any]]]] = []
        self._bound_checkpoints: (
            list[tuple[int, MambaSpec, list[torch.Tensor], list[torch.Tensor]]] | None
        ) = None

        self._has_checkpoint_cpu = np.zeros(max_num_reqs, dtype=np.bool_)
        self._num_saved_steps_cpu = np.zeros(max_num_reqs, dtype=np.int32)
        self._prestep_input_ids = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self._prestep_positions = torch.zeros(
            max_num_reqs, dtype=torch.int64, device=device
        )
        self._prestep_seq_lens = torch.ones(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self._prestep_idx_mapping = torch.full(
            (max_num_reqs,), -1, dtype=torch.int64, device=device
        )
        self._needs_prestep = torch.zeros(
            max_num_reqs, dtype=torch.bool, device=device
        )
        self._num_accepted = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )

    @classmethod
    def maybe_create(
        cls,
        vllm_config: VllmConfig,
        attn_vllm_config: VllmConfig,
        draft_attn_layer_names: set[str],
        max_num_reqs: int,
        num_speculative_steps: int,
        max_model_len: int,
        device: torch.device,
    ) -> "MambaDraftRollbackManager | None":
        """Create manager and pre-allocate checkpoint buffers if the draft model
        has any recurrent (MambaSpec) layers.

        Called during `load_model()` (before KV-cache sizing) so persistent
        checkpoint memory is accounted for even when `enforce_eager=True`.
        """
        static_ctx = vllm_config.compilation_config.static_forward_context
        num_slots = max(1, num_speculative_steps)
        preallocated_ckpts: dict[str, list[torch.Tensor]] = {}
        for layer_name in sorted(draft_attn_layer_names):
            layer = static_ctx.get(layer_name)
            if layer is None or not hasattr(layer, "get_kv_cache_spec"):
                continue
            spec = layer.get_kv_cache_spec(attn_vllm_config)
            if not isinstance(spec, MambaSpec):
                continue
            preallocated_ckpts[layer_name] = [
                torch.empty(
                    (max_num_reqs, num_slots, prod(shape)),
                    dtype=dtype,
                    device=device,
                )
                for shape, dtype in zip(spec.shapes, spec.dtypes)
            ]
        if not preallocated_ckpts:
            return None
        return cls(
            vllm_config=vllm_config,
            draft_attn_layer_names=draft_attn_layer_names,
            preallocated_ckpts=preallocated_ckpts,
            max_num_reqs=max_num_reqs,
            num_speculative_steps=num_speculative_steps,
            max_model_len=max_model_len,
            device=device,
        )

    def add_request(self, req_index: int) -> None:
        self._has_checkpoint_cpu[req_index] = False
        self._num_saved_steps_cpu[req_index] = 0

    def reset_state(self) -> None:
        self._has_checkpoint_cpu[:] = False
        self._num_saved_steps_cpu[:] = 0

    def set_attn(self, kv_cache_config: KVCacheConfig) -> None:
        self._layer_groups = []
        self._bound_checkpoints = None
        self.reset_state()
        static_ctx = self.vllm_config.compilation_config.static_forward_context
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            layers: list[tuple[str, Any]] = []
            group_spec: MambaSpec | None = None
            for layer_name, spec in group.kv_cache_specs.items():
                if not isinstance(spec, MambaSpec):
                    continue
                if layer_name not in self.draft_attn_layer_names:
                    continue
                layer = static_ctx.get(layer_name)
                if layer is not None:
                    layers.append((layer_name, layer))
                    group_spec = spec
            if layers and group_spec is not None:
                self._layer_groups.append((group_id, group_spec, layers))

    def _ensure_checkpoints(
        self,
    ) -> list[tuple[int, MambaSpec, list[torch.Tensor], list[torch.Tensor]]]:
        if self._bound_checkpoints is not None:
            return self._bound_checkpoints
        num_slots = max(1, self.num_speculative_steps)
        resolved: list[
            tuple[int, MambaSpec, list[torch.Tensor], list[torch.Tensor]]
        ] = []
        for group_id, spec, layers in self._layer_groups:
            state_tensors: list[torch.Tensor] = []
            ckpt_tensors: list[torch.Tensor] = []
            for layer_name, layer in layers:
                raw_cache = getattr(layer, "kv_cache", None)
                if not raw_cache:
                    continue
                tensors: list[torch.Tensor] = []
                items = (
                    raw_cache if isinstance(raw_cache, (tuple, list)) else (raw_cache,)
                )
                for item in items:
                    if isinstance(item, (tuple, list)):
                        tensors.extend(
                            t
                            for t in item
                            if isinstance(t, torch.Tensor) and t.numel() > 0
                        )
                    elif isinstance(item, torch.Tensor) and item.numel() > 0:
                        tensors.append(item)
                prealloc = self._preallocated_ckpts.get(layer_name, [])
                for idx, state_t in enumerate(tensors):
                    state_2d = state_t.flatten(1)
                    assert state_2d.stride(1) == 1, (
                        "Expected contiguous per-block recurrent state rows"
                    )
                    state_tensors.append(state_2d)
                    if (
                        idx < len(prealloc)
                        and prealloc[idx].shape[2] == state_2d.shape[1]
                        and prealloc[idx].dtype == state_2d.dtype
                    ):
                        ckpt_tensors.append(prealloc[idx])
                    else:
                        ckpt_tensors.append(
                            torch.empty(
                                (self.max_num_reqs, num_slots, state_2d.shape[1]),
                                dtype=state_2d.dtype,
                                device=self.device,
                            )
                        )
            if state_tensors:
                resolved.append((group_id, spec, state_tensors, ckpt_tensors))
        self._bound_checkpoints = resolved
        return resolved

    def _resolve_live_blocks(
        self,
        block_tables: BlockTables,
        group_id: int,
        spec: MambaSpec,
        seq_lens: torch.Tensor,
        num_reqs: int,
    ) -> torch.Tensor:
        block_table = block_tables.input_block_tables[group_id][:num_reqs]
        state_indices = mamba_get_block_table_tensor(
            block_table,
            seq_lens,
            spec,
            self.vllm_config.cache_config.enable_prefix_caching,
            num_speculative_blocks=0,
        )
        if state_indices.dim() > 1:
            return state_indices[:, 0]
        return state_indices

    def sync_decode_block_boundary(
        self,
        block_tables: BlockTables,
        idx_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        step_gpu: torch.Tensor,
    ) -> None:
        """Copy previous-step checkpoint into a new Mamba block on crossings."""
        num_reqs = idx_mapping.shape[0]
        if num_reqs == 0 or not self.vllm_config.cache_config.enable_prefix_caching:
            return
        prev_seq_lens = (seq_lens - 1).clamp(min=1)
        BLOCK_SIZE = 1024
        for group_id, spec, state_tensors, ckpt_tensors in self._ensure_checkpoints():
            prev_blocks = self._resolve_live_blocks(
                block_tables, group_id, spec, prev_seq_lens, num_reqs
            )
            cur_blocks = self._resolve_live_blocks(
                block_tables, group_id, spec, seq_lens, num_reqs
            )
            for state_2d, ckpt_3d in zip(state_tensors, ckpt_tensors):
                row_elems = state_2d.shape[1]
                grid = (num_reqs, cdiv(row_elems, BLOCK_SIZE))
                _copy_mamba_on_block_crossing_kernel[grid](
                    state_2d,
                    ckpt_3d,
                    idx_mapping,
                    prev_blocks,
                    cur_blocks,
                    step_gpu,
                    state_2d.stride(0),
                    ckpt_3d.stride(0),
                    ckpt_3d.stride(1),
                    row_elems,
                    BLOCK_SIZE=BLOCK_SIZE,
                )

    def save_checkpoints(
        self,
        block_tables: BlockTables,
        idx_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        step_gpu: torch.Tensor,
    ) -> None:
        num_reqs = idx_mapping.shape[0]
        if num_reqs == 0:
            return
        BLOCK_SIZE = 1024
        for group_id, spec, state_tensors, ckpt_tensors in self._ensure_checkpoints():
            live_blocks = self._resolve_live_blocks(
                block_tables, group_id, spec, seq_lens, num_reqs
            )
            for state_2d, ckpt_3d in zip(state_tensors, ckpt_tensors):
                row_elems = state_2d.shape[1]
                grid = (num_reqs, cdiv(row_elems, BLOCK_SIZE))
                _save_mamba_state_kernel[grid](
                    state_2d,
                    ckpt_3d,
                    idx_mapping,
                    live_blocks,
                    step_gpu,
                    state_2d.stride(0),
                    ckpt_3d.stride(0),
                    ckpt_3d.stride(1),
                    row_elems,
                    BLOCK_SIZE=BLOCK_SIZE,
                )

    def prepare_step0(
        self,
        *,
        input_batch: InputBatch,
        input_buffers: InputBuffers,
        last_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        idx_mapping: torch.Tensor,
        expanded_input_ids: torch.Tensor,
        expanded_positions: torch.Tensor,
        expanded_slot_mappings: torch.Tensor,
        last_token_indices: torch.Tensor,
        arange_gpu: torch.Tensor,
        block_tables: BlockTables,
        kv_cache_config: KVCacheConfig,
        attn_groups: list[list[AttentionGroup]],
        draft_is_prefilling: torch.Tensor,
        draft_max_seq_len: int,
        draft_seq_lens_cpu_upper_bound: torch.Tensor,
        dp_size: int,
        dp_rank: int,
        dummy_run: bool,
        run_model: Callable[..., torch.Tensor],
    ) -> Step0RollbackContext | None:
        """Coordinate optional pre-step across DP ranks and prepare step-0.

        Returns `None` for `dummy_run` (after participating in any DP-agreed
        pre-step forward) so the caller falls back to standard dummy prefill.
        """
        num_reqs = input_batch.num_reqs
        if dummy_run:
            local_potential_prestep = False
            req_state_idx_np = np.empty(0, dtype=np.int64)
            valid_req_np = np.empty(0, dtype=np.bool_)
            is_cont_cpu = np.empty(0, dtype=np.bool_)
            q_lens_np = np.empty(0, dtype=np.int32)
            is_cont_gpu = None
            saved_steps_gpu = None
        else:
            req_state_idx_np = input_batch.idx_mapping_np[:num_reqs]
            valid_req_np = req_state_idx_np >= 0
            safe_req_idx_np = np.maximum(req_state_idx_np, 0)
            is_cont_cpu = (
                valid_req_np
                & (~input_batch.is_prefilling_np[:num_reqs])
                & self._has_checkpoint_cpu[safe_req_idx_np]
            )
            saved_steps_cpu = np.where(
                is_cont_cpu,
                self._num_saved_steps_cpu[safe_req_idx_np],
                0,
            ).astype(np.int32)
            qsl_np = input_batch.query_start_loc_np[: num_reqs + 1]
            q_lens_np = qsl_np[1:] - qsl_np[:-1]
            local_potential_prestep = bool(
                np.any(
                    is_cont_cpu
                    & (saved_steps_cpu > 0)
                    & ((q_lens_np - 1) >= saved_steps_cpu)
                )
            )
            is_cont_gpu = async_tensor_h2d(
                is_cont_cpu.astype(np.int32).tolist(),
                dtype=torch.int32,
                device=self.device,
            )
            saved_steps_gpu = async_tensor_h2d(
                saved_steps_cpu.tolist(),
                dtype=torch.int32,
                device=self.device,
            )
            _prepare_mamba_prestep_kernel[(num_reqs,)](
                input_batch.input_ids,
                input_batch.positions,
                input_batch.idx_mapping,
                input_batch.query_start_loc,
                input_batch.seq_lens,
                num_rejected.int(),
                is_cont_gpu,
                saved_steps_gpu,
                self._needs_prestep,
                self._num_accepted,
                self._prestep_idx_mapping,
                self._prestep_input_ids,
                self._prestep_positions,
                self._prestep_seq_lens,
                self.max_model_len,
            )

        any_potential_prestep = local_potential_prestep
        if dp_size > 1:
            flag = torch.tensor(
                [1 if local_potential_prestep else 0],
                dtype=torch.int32,
                device="cpu",
            )
            if not should_skip_dp_coordination():
                get_dp_group().cpu_all_reduce_(flag)
            any_potential_prestep = bool(flag.item() > 0)

        prestep_live_blocks_by_group: dict[int, torch.Tensor] = {}
        if any_potential_prestep:
            prestep_live_blocks_by_group = self._execute_prestep(
                num_reqs=num_reqs,
                saved_steps_gpu=saved_steps_gpu,
                arange_gpu=arange_gpu,
                block_tables=block_tables,
                kv_cache_config=kv_cache_config,
                attn_groups=attn_groups,
                expanded_slot_mappings=expanded_slot_mappings,
                draft_is_prefilling=draft_is_prefilling,
                draft_max_seq_len=draft_max_seq_len,
                draft_seq_lens_cpu_upper_bound=draft_seq_lens_cpu_upper_bound,
                dp_size=dp_size,
                dp_rank=dp_rank,
                dummy_run=dummy_run,
                run_model=run_model,
            )

        if dummy_run:
            return None

        assert is_cont_gpu is not None
        total_expanded, query_start_loc_cpu = self._prepare_step0_inputs(
            input_batch=input_batch,
            input_buffers=input_buffers,
            last_sampled=last_sampled,
            num_rejected=num_rejected,
            is_cont_cpu=is_cont_cpu,
            is_cont_gpu=is_cont_gpu,
            expanded_input_ids=expanded_input_ids,
            expanded_positions=expanded_positions,
            last_token_indices=last_token_indices,
        )
        self._restore_step0_states(
            input_batch=input_batch,
            block_tables=block_tables,
            idx_mapping=idx_mapping,
            step0_seq_lens=input_buffers.seq_lens[:num_reqs],
            is_cont_gpu=is_cont_gpu,
            prestep_live_blocks_by_group=prestep_live_blocks_by_group,
        )
        return Step0RollbackContext(
            total_expanded=total_expanded,
            query_start_loc_cpu=query_start_loc_cpu,
            req_state_idx_np=req_state_idx_np,
            valid_req_np=valid_req_np,
            q_lens_np=q_lens_np,
        )

    def _execute_prestep(
        self,
        *,
        num_reqs: int,
        saved_steps_gpu: torch.Tensor | None,
        arange_gpu: torch.Tensor,
        block_tables: BlockTables,
        kv_cache_config: KVCacheConfig,
        attn_groups: list[list[AttentionGroup]],
        expanded_slot_mappings: torch.Tensor,
        draft_is_prefilling: torch.Tensor,
        draft_max_seq_len: int,
        draft_seq_lens_cpu_upper_bound: torch.Tensor,
        dp_size: int,
        dp_rank: int,
        dummy_run: bool,
        run_model: Callable[..., torch.Tensor],
    ) -> dict[int, torch.Tensor]:
        num_reqs_slice = slice(0, num_reqs)
        if dummy_run:
            self._needs_prestep[num_reqs_slice].zero_()
            self._prestep_idx_mapping[num_reqs_slice].fill_(-1)
            self._prestep_input_ids[num_reqs_slice].zero_()
            self._prestep_positions[num_reqs_slice].zero_()
            self._prestep_seq_lens[num_reqs_slice].fill_(1)

        needs_prestep = self._needs_prestep[num_reqs_slice]
        prestep_idx_mapping = self._prestep_idx_mapping[num_reqs_slice]
        prestep_seq_lens = self._prestep_seq_lens[num_reqs_slice]

        BLOCK_SIZE = 1024
        prestep_live_blocks_by_group: dict[int, torch.Tensor] = {}
        mamba_group_ids: set[int] = set()
        for group_id, spec, state_tensors, ckpt_tensors in self._ensure_checkpoints():
            mamba_group_ids.add(group_id)
            live_blocks = self._resolve_live_blocks(
                block_tables, group_id, spec, prestep_seq_lens, num_reqs
            )
            prestep_live_blocks_by_group[group_id] = live_blocks
            if dummy_run or saved_steps_gpu is None:
                continue
            for state_2d, ckpt_3d in zip(state_tensors, ckpt_tensors):
                row_elems = state_2d.shape[1]
                grid = (num_reqs, cdiv(row_elems, BLOCK_SIZE))
                _restore_mamba_prestep_kernel[grid](
                    state_2d,
                    ckpt_3d,
                    prestep_idx_mapping,
                    live_blocks,
                    saved_steps_gpu,
                    state_2d.stride(0),
                    ckpt_3d.stride(0),
                    ckpt_3d.stride(1),
                    row_elems,
                    BLOCK_SIZE=BLOCK_SIZE,
                )

        # Coordinate pre-step as its own DP forward so DPMetadata receives
        # `num_reqs` per rank instead of the target forward's token counts.
        _, prestep_dp_sync = dispatch_cg_and_sync_dp(
            None,
            num_reqs,
            num_reqs,
            uniform_token_count=None,
            dp_size=dp_size,
            dp_rank=dp_rank,
            need_eager=True,
        )
        prestep_num_tokens_across_dp = (
            prestep_dp_sync.num_tokens_across_dp
            if prestep_dp_sync is not None
            else None
        )

        # Direct non-prestep rows to the reserved null block (0) in Mamba
        # groups and PAD_SLOT_ID in attention groups (via idx_mapping == -1).
        prestep_qsl_gpu = arange_gpu[: num_reqs + 1]
        prestep_qsl_cpu = torch.arange(num_reqs + 1, dtype=torch.int32)
        prestep_slot_mappings = block_tables.compute_slot_mappings(
            prestep_idx_mapping,
            prestep_qsl_gpu,
            self._prestep_positions[num_reqs_slice],
            num_reqs,
            out=expanded_slot_mappings,
        )
        prestep_block_tables = [
            torch.where(needs_prestep.unsqueeze(1), bt[:num_reqs], 0)
            if gid in mamba_group_ids
            else bt[:num_reqs]
            for gid, bt in enumerate(block_tables.input_block_tables)
        ]
        prestep_attn_md = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_reqs,
            query_start_loc_gpu=prestep_qsl_gpu,
            query_start_loc_cpu=prestep_qsl_cpu,
            max_query_len=1,
            seq_lens=prestep_seq_lens,
            max_seq_len=min(draft_max_seq_len, self.max_model_len),
            block_tables=prestep_block_tables,
            slot_mappings=prestep_slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=draft_seq_lens_cpu_upper_bound,
            positions=self._prestep_positions[num_reqs_slice],
            is_prefilling=draft_is_prefilling[:num_reqs],
        )
        prestep_slot_maps_by_layer = build_slot_mappings_by_layer(
            prestep_slot_mappings, kv_cache_config
        )
        run_model(
            self._prestep_input_ids[num_reqs_slice],
            self._prestep_positions[num_reqs_slice],
            prestep_attn_md,
            prestep_slot_maps_by_layer,
            prestep_num_tokens_across_dp,
            CUDAGraphMode.NONE,
            None,
        )
        return prestep_live_blocks_by_group

    def _restore_step0_states(
        self,
        *,
        input_batch: InputBatch,
        block_tables: BlockTables,
        idx_mapping: torch.Tensor,
        step0_seq_lens: torch.Tensor,
        is_cont_gpu: torch.Tensor,
        prestep_live_blocks_by_group: dict[int, torch.Tensor],
    ) -> None:
        num_reqs = idx_mapping.shape[0]
        if num_reqs == 0:
            return
        BLOCK_SIZE = 1024
        needs_prestep = self._needs_prestep[:num_reqs]
        num_accepted = self._num_accepted[:num_reqs]
        enable_prefix_caching = self.vllm_config.cache_config.enable_prefix_caching
        if enable_prefix_caching:
            q_lens = (
                input_batch.query_start_loc[1 : num_reqs + 1]
                - input_batch.query_start_loc[:num_reqs]
            )
            prefix_lens = (input_batch.seq_lens[:num_reqs] - q_lens).clamp(min=0)
            has_prefix_gpu = prefix_lens > 0
            safe_prefix_lens = prefix_lens.clamp(min=1)
        else:
            has_prefix_gpu = None
            safe_prefix_lens = None
        for group_id, spec, state_tensors, ckpt_tensors in self._ensure_checkpoints():
            step0_live_blocks = self._resolve_live_blocks(
                block_tables, group_id, spec, step0_seq_lens, num_reqs
            )
            prestep_live_blocks = prestep_live_blocks_by_group.get(
                group_id, step0_live_blocks
            )
            prefix_live_blocks = (
                self._resolve_live_blocks(
                    block_tables, group_id, spec, safe_prefix_lens, num_reqs
                )
                if safe_prefix_lens is not None
                else None
            )
            for state_2d, ckpt_3d in zip(state_tensors, ckpt_tensors):
                row_elems = state_2d.shape[1]
                grid = (num_reqs, cdiv(row_elems, BLOCK_SIZE))
                _restore_mamba_step0_kernel[grid](
                    state_2d,
                    ckpt_3d,
                    idx_mapping,
                    step0_live_blocks,
                    prestep_live_blocks,
                    is_cont_gpu,
                    needs_prestep,
                    num_accepted,
                    state_2d.stride(0),
                    ckpt_3d.stride(0),
                    ckpt_3d.stride(1),
                    row_elems,
                    BLOCK_SIZE=BLOCK_SIZE,
                )
                if prefix_live_blocks is not None and has_prefix_gpu is not None:
                    _copy_mamba_prefix_state_kernel[grid](
                        state_2d,
                        idx_mapping,
                        prefix_live_blocks,
                        step0_live_blocks,
                        is_cont_gpu,
                        has_prefix_gpu,
                        state_2d.stride(0),
                        row_elems,
                        BLOCK_SIZE=BLOCK_SIZE,
                    )

    def _prepare_step0_inputs(
        self,
        *,
        input_batch: InputBatch,
        input_buffers: InputBuffers,
        last_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        is_cont_cpu: np.ndarray,
        is_cont_gpu: torch.Tensor,
        expanded_input_ids: torch.Tensor,
        expanded_positions: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> tuple[int, np.ndarray]:
        num_reqs = input_batch.num_reqs
        qsl_np = input_batch.query_start_loc_np[: num_reqs + 1]
        q_lens_np = qsl_np[1:] - qsl_np[:-1]
        out_lens_np = np.where(is_cont_cpu, 1, q_lens_np + 1).astype(np.int32)
        out_qsl_cpu = np.empty(num_reqs + 1, dtype=np.int32)
        out_qsl_cpu[0] = 0
        np.cumsum(out_lens_np, out=out_qsl_cpu[1:])
        total_expanded = int(out_qsl_cpu[-1])

        out_qsl_gpu = async_tensor_h2d(
            out_qsl_cpu.tolist(), dtype=torch.int32, device=self.device
        )
        input_buffers.query_start_loc[: num_reqs + 1].copy_(
            out_qsl_gpu, non_blocking=True
        )
        input_buffers.query_start_loc[num_reqs + 1 :].fill_(total_expanded)

        max_out_len = int(out_lens_np.max()) + 1
        BLOCK_SIZE = min(512, next_power_of_2(max_out_len))
        _prepare_mamba_step0_inputs_kernel[(num_reqs,)](
            input_batch.input_ids,
            input_batch.positions,
            last_sampled.int(),
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.seq_lens,
            num_rejected.int(),
            is_cont_gpu,
            input_buffers.query_start_loc,
            expanded_input_ids,
            expanded_positions,
            last_token_indices,
            input_buffers.seq_lens,
            self.max_num_reqs,
            self.max_model_len,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return total_expanded, out_qsl_cpu

    def finish_step0(
        self,
        *,
        ctx: Step0RollbackContext,
        input_batch: InputBatch,
        block_tables: BlockTables,
        idx_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        step_gpu: torch.Tensor,
        num_speculative_tokens: int,
    ) -> None:
        num_reqs = input_batch.num_reqs
        self.save_checkpoints(block_tables, idx_mapping, seq_lens, step_gpu)
        finished_prefill = ctx.valid_req_np & (
            (input_batch.num_computed_prefill_tokens_np[:num_reqs] + ctx.q_lens_np)
            >= input_batch.prefill_len_np[:num_reqs]
        )
        saved_slots = max(
            1, min(num_speculative_tokens, self.num_speculative_steps)
        )
        done_req_ids = ctx.req_state_idx_np[finished_prefill]
        self._has_checkpoint_cpu[done_req_ids] = True
        self._num_saved_steps_cpu[done_req_ids] = saved_slots


@triton.jit
def _copy_mamba_on_block_crossing_kernel(
    state_ptr,
    ckpt_ptr,
    idx_mapping_ptr,
    prev_block_ids_ptr,
    cur_block_ids_ptr,
    step_ptr,
    state_stride_b,
    ckpt_stride_r,
    ckpt_stride_s,
    row_elems,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    req_idx = tl.load(idx_mapping_ptr + row)
    prev_blk = tl.load(prev_block_ids_ptr + row)
    cur_blk = tl.load(cur_block_ids_ptr + row)
    if req_idx < 0 or cur_blk < 0 or cur_blk == prev_blk:
        return
    slot = tl.load(step_ptr) - 1
    if slot < 0:
        return
    idx = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < row_elems
    src_base = (
        req_idx.to(tl.int64) * ckpt_stride_r + slot.to(tl.int64) * ckpt_stride_s
    )
    dst_base = cur_blk.to(tl.int64) * state_stride_b
    val = tl.load(ckpt_ptr + src_base + idx, mask=mask)
    tl.store(state_ptr + dst_base + idx, val, mask=mask)


@triton.jit
def _save_mamba_state_kernel(
    state_ptr,
    ckpt_ptr,
    idx_mapping_ptr,
    block_ids_ptr,
    step_ptr,
    state_stride_b,
    ckpt_stride_r,
    ckpt_stride_s,
    row_elems,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    req_idx = tl.load(idx_mapping_ptr + row)
    blk_id = tl.load(block_ids_ptr + row)
    if req_idx < 0 or blk_id < 0:
        return
    step = tl.load(step_ptr)
    idx = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < row_elems
    src_base = blk_id.to(tl.int64) * state_stride_b
    dst_base = (
        req_idx.to(tl.int64) * ckpt_stride_r + step.to(tl.int64) * ckpt_stride_s
    )
    val = tl.load(state_ptr + src_base + idx, mask=mask)
    tl.store(ckpt_ptr + dst_base + idx, val, mask=mask)


@triton.jit
def _restore_mamba_prestep_kernel(
    state_ptr,
    ckpt_ptr,
    prestep_idx_mapping_ptr,
    block_ids_ptr,
    saved_steps_ptr,
    state_stride_b,
    ckpt_stride_r,
    ckpt_stride_s,
    row_elems,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    req_idx = tl.load(prestep_idx_mapping_ptr + row)
    blk_id = tl.load(block_ids_ptr + row)
    if req_idx < 0 or blk_id < 0:
        return
    slot = tl.load(saved_steps_ptr + row) - 1
    idx = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < row_elems
    src_base = (
        req_idx.to(tl.int64) * ckpt_stride_r + slot.to(tl.int64) * ckpt_stride_s
    )
    dst_base = blk_id.to(tl.int64) * state_stride_b
    val = tl.load(ckpt_ptr + src_base + idx, mask=mask)
    tl.store(state_ptr + dst_base + idx, val, mask=mask)


@triton.jit
def _restore_mamba_step0_kernel(
    state_ptr,
    ckpt_ptr,
    idx_mapping_ptr,
    step0_block_ids_ptr,
    prestep_block_ids_ptr,
    is_cont_ptr,
    needs_prestep_ptr,
    num_accepted_ptr,
    state_stride_b,
    ckpt_stride_r,
    ckpt_stride_s,
    row_elems,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    is_cont = tl.load(is_cont_ptr + row) != 0
    if not is_cont:
        return
    req_idx = tl.load(idx_mapping_ptr + row)
    dst_blk = tl.load(step0_block_ids_ptr + row)
    if req_idx < 0 or dst_blk < 0:
        return
    needs_prestep = tl.load(needs_prestep_ptr + row) != 0
    idx = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < row_elems
    dst_base = dst_blk.to(tl.int64) * state_stride_b
    if needs_prestep:
        src_blk = tl.load(prestep_block_ids_ptr + row)
        if src_blk < 0 or src_blk == dst_blk:
            return
        src_base = src_blk.to(tl.int64) * state_stride_b
        val = tl.load(state_ptr + src_base + idx, mask=mask)
        tl.store(state_ptr + dst_base + idx, val, mask=mask)
    else:
        slot = tl.load(num_accepted_ptr + row)
        src_base = (
            req_idx.to(tl.int64) * ckpt_stride_r
            + slot.to(tl.int64) * ckpt_stride_s
        )
        val = tl.load(ckpt_ptr + src_base + idx, mask=mask)
        tl.store(state_ptr + dst_base + idx, val, mask=mask)


@triton.jit
def _copy_mamba_prefix_state_kernel(
    state_ptr,
    idx_mapping_ptr,
    prefix_block_ids_ptr,
    dst_block_ids_ptr,
    is_cont_ptr,
    has_prefix_ptr,
    state_stride_b,
    row_elems,
    BLOCK_SIZE: tl.constexpr,
):
    """Migrate cached prefix Mamba state into the new destination block for
    non-continuation (new / resumed / chunked-prefill) requests."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    is_cont = tl.load(is_cont_ptr + row) != 0
    has_prefix = tl.load(has_prefix_ptr + row) != 0
    if is_cont or not has_prefix:
        return
    req_idx = tl.load(idx_mapping_ptr + row)
    src_blk = tl.load(prefix_block_ids_ptr + row)
    dst_blk = tl.load(dst_block_ids_ptr + row)
    if req_idx < 0 or src_blk < 0 or dst_blk < 0 or src_blk == dst_blk:
        return
    idx = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < row_elems
    src_base = src_blk.to(tl.int64) * state_stride_b
    dst_base = dst_blk.to(tl.int64) * state_stride_b
    val = tl.load(state_ptr + src_base + idx, mask=mask)
    tl.store(state_ptr + dst_base + idx, val, mask=mask)


@triton.jit
def _prepare_mamba_prestep_kernel(
    target_input_ids_ptr,
    target_positions_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    num_rejected_ptr,
    is_cont_ptr,
    saved_steps_ptr,
    needs_prestep_out_ptr,
    num_accepted_out_ptr,
    prestep_idx_mapping_ptr,
    prestep_input_ids_ptr,
    prestep_positions_ptr,
    prestep_seq_lens_ptr,
    max_model_len,
):
    row = tl.program_id(0)
    req_idx = tl.load(idx_mapping_ptr + row)
    q_start = tl.load(query_start_loc_ptr + row)
    q_next = tl.load(query_start_loc_ptr + row + 1)
    q_len = q_next - q_start
    rej = tl.load(num_rejected_ptr + row)
    is_cont = tl.load(is_cont_ptr + row) != 0
    saved_steps = tl.load(saved_steps_ptr + row)

    num_accepted = tl.maximum(0, q_len - 1 - rej)
    needs_prestep = (
        is_cont
        & (req_idx >= 0)
        & (saved_steps > 0)
        & (num_accepted >= saved_steps)
        & (q_len > saved_steps)
    )
    tl.store(needs_prestep_out_ptr + row, needs_prestep)
    tl.store(num_accepted_out_ptr + row, num_accepted)
    if needs_prestep:
        src_pos = q_start + saved_steps
        tok = tl.load(target_input_ids_ptr + src_pos)
        pos = tl.load(target_positions_ptr + src_pos)
        seq_len = tl.load(seq_lens_ptr + row)
        tl.store(prestep_idx_mapping_ptr + row, req_idx)
        tl.store(prestep_input_ids_ptr + row, tok)
        tl.store(prestep_positions_ptr + row, pos)
        tl.store(
            prestep_seq_lens_ptr + row,
            tl.minimum(tl.maximum(1, seq_len - rej), max_model_len),
        )
    else:
        tl.store(prestep_idx_mapping_ptr + row, -1)
        tl.store(prestep_input_ids_ptr + row, 0)
        tl.store(prestep_positions_ptr + row, 0)
        tl.store(prestep_seq_lens_ptr + row, 1)


@triton.jit
def _prepare_mamba_step0_inputs_kernel(
    target_input_ids_ptr,
    target_positions_ptr,
    last_sampled_ptr,
    idx_mapping_ptr,
    target_qsl_ptr,
    target_seq_lens_ptr,
    num_rejected_ptr,
    is_cont_ptr,
    out_qsl_ptr,
    expanded_input_ids_ptr,
    expanded_positions_ptr,
    last_token_indices_ptr,
    out_seq_lens_ptr,
    max_num_reqs,
    max_model_len,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    num_reqs = tl.num_programs(0)
    req_idx = tl.load(idx_mapping_ptr + row)
    safe_req_idx = tl.maximum(req_idx, 0)
    correction_token = tl.load(last_sampled_ptr + safe_req_idx).to(tl.int32)

    q_start = tl.load(target_qsl_ptr + row)
    q_next = tl.load(target_qsl_ptr + row + 1)
    q_len = q_next - q_start
    seq_len = tl.load(target_seq_lens_ptr + row)
    rej = tl.load(num_rejected_ptr + row)
    out_start = tl.load(out_qsl_ptr + row)
    is_cont = tl.load(is_cont_ptr + row) != 0

    if is_cont:
        num_valid = tl.maximum(1, q_len - rej)
        last_pos = tl.load(target_positions_ptr + q_start + num_valid - 1)
        corr_pos = tl.minimum(last_pos + 1, max_model_len - 1)
        tl.store(expanded_input_ids_ptr + out_start, correction_token)
        tl.store(expanded_positions_ptr + out_start, corr_pos)
        tl.store(last_token_indices_ptr + row, out_start)
        tl.store(
            out_seq_lens_ptr + row,
            tl.minimum(tl.maximum(1, seq_len - rej + 1), max_model_len),
        )
    else:
        for i in range(0, q_len, BLOCK_SIZE):
            j = i + tl.arange(0, BLOCK_SIZE)
            mask = j < q_len
            tok = tl.load(target_input_ids_ptr + q_start + j, mask=mask, other=0)
            pos = tl.load(target_positions_ptr + q_start + j, mask=mask, other=0)
            tl.store(expanded_input_ids_ptr + out_start + j, tok, mask=mask)
            tl.store(expanded_positions_ptr + out_start + j, pos, mask=mask)
        last_pos = tl.load(target_positions_ptr + q_start + tl.maximum(q_len - 1, 0))
        corr_pos = tl.minimum(last_pos + 1, max_model_len - 1)
        tl.store(expanded_input_ids_ptr + out_start + q_len, correction_token)
        tl.store(expanded_positions_ptr + out_start + q_len, corr_pos)
        tl.store(last_token_indices_ptr + row, out_start + q_len)
        tl.store(out_seq_lens_ptr + row, tl.minimum(seq_len + 1, max_model_len))

    if row == num_reqs - 1:
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(out_seq_lens_ptr + block, 0, mask=mask)
            tl.store(last_token_indices_ptr + block, 0, mask=mask)
