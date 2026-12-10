# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek V4.1 step state, run by the model's hooks on top of its
kind's state."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.parallel_state import get_dp_group, get_pcp_group, get_pp_group
from vllm.forward_context import BatchDescriptor, DPMetadata, create_forward_context
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
    DecoderReplayCudaGraphManager,
)
from vllm.models.model import Model
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadataBuilder
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.pcp_manager import PCPBatchMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup


@triton.jit
def _gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    positions_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    # One program per lookback row; rows past the batch are filled with -1.
    batch_idx = tl.program_id(0)
    in_batch = batch_idx < num_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0)
    begin = tl.load(query_start_loc_ptr + batch_idx, mask=in_batch, other=0)
    end = tl.load(query_start_loc_ptr + batch_idx + 1, mask=in_batch, other=0)
    in_batch = in_batch & (end > begin)
    num_computed = tl.load(positions_ptr + begin, mask=in_batch, other=0)

    offs = tl.arange(0, BLOCK_DEPTH)
    pos = num_computed - 1 - offs
    valid = in_batch & (offs < DEPTH) & (pos >= 0)
    ids = tl.load(
        all_token_ids_ptr + req_state_idx.to(tl.int64) * all_token_ids_stride + pos,
        mask=valid,
        other=-1,
    )
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


@triton.jit
def _pad_replayed_slots_kernel(
    slot_mappings_ptr,  # [num_groups, num_tokens_padded]
    group_stride,
    cacheable_groups_ptr,  # [NUM_GROUPS] indices of the prefix-cacheable groups
    query_start_loc_ptr,  # [num_reqs + 1]
    positions_ptr,  # [num_tokens]
    replay_start_ptr,  # [num_reqs]
    window,
    pad_slot_id,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(replay_start_ptr + req)
    if start == 0:
        return
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    for tok in range(begin, end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        pos = tl.load(positions_ptr + offs, mask=offs < end, other=0)
        replayed = (offs < end) & (pos >= start) & (pos < start + window)
        for i in tl.static_range(NUM_GROUPS):
            group = tl.load(cacheable_groups_ptr + i)
            tl.store(
                slot_mappings_ptr + group * group_stride + offs,
                pad_slot_id,
                mask=replayed,
            )


@triton.jit
def _gather_replay_batch_kernel(
    query_start_loc_ptr,  # [num_reqs + 1]
    dropped_before_ptr,  # [num_reqs + 1] rows trimmed before each boundary
    kv_floor_ptr,  # [num_reqs] lowest replay-layer window KV position to read
    replay_start_ptr,  # [num_reqs] the encoder-side replay start
    positions_ptr,
    slot_mappings_ptr,  # [num_groups, num_tokens]
    slot_mappings_stride,
    rows_ptr,  # out: [num_kept] batch row of every kept row
    kept_query_start_loc_ptr,  # out: [num_reqs + 1]
    kept_positions_ptr,  # out: [num_kept]
    kept_slot_mappings_ptr,  # out: [num_groups, num_kept]
    kept_slot_mappings_stride,
    kept_kv_start_ptr,  # out: [num_reqs]
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per request: its kept rows are the last ones before its
    boundary, and land at that boundary minus the rows trimmed before it."""
    req = tl.program_id(0)
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    kept_begin = begin - tl.load(dropped_before_ptr + req)
    kept_end = end - tl.load(dropped_before_ptr + req + 1)
    if req == 0:
        tl.store(kept_query_start_loc_ptr, kept_begin)
    tl.store(kept_query_start_loc_ptr + req + 1, kept_end)

    kv_start = tl.maximum(tl.load(replay_start_ptr + req), tl.load(kv_floor_ptr + req))
    tl.store(kept_kv_start_ptr + req, kv_start)

    first_row = end - (kept_end - kept_begin)
    for tok in range(kept_begin, kept_end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        mask = offs < kept_end
        row = first_row + (offs - kept_begin)
        tl.store(rows_ptr + offs, row.to(tl.int64), mask=mask)
        tl.store(
            kept_positions_ptr + offs,
            tl.load(positions_ptr + row, mask=mask),
            mask=mask,
        )
        for g in tl.static_range(NUM_GROUPS):
            tl.store(
                kept_slot_mappings_ptr + g * kept_slot_mappings_stride + offs,
                tl.load(slot_mappings_ptr + g * slot_mappings_stride + row, mask=mask),
                mask=mask,
            )


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Hands the batch's replay starts to the sliding-window builders."""

    def __init__(self, replay_start: torch.Tensor) -> None:
        self.replay_start = replay_start

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if isinstance(attn_metadata_builder, DeepseekSparseSWAMetadataBuilder):
            return {"replay_start": self.replay_start[:num_reqs]}
        return {}


def _skip_tail_min_remaining(vllm_config: VllmConfig, window: int) -> int | None:
    """How many of a prompt's last tokens replay; None turns this off. A chunk ending
    before them replays one row (DeepInfer's clip_prefix), and rows they hold read
    none before them. A chunk whose window reaches back past them must miss every
    CUDA graph (only the replay batch's metadata hides those rows): the last chunk
    then holds over max_graph_tokens + window tokens, and a chunk cut short shares
    its step with the smallest prefill cap. Encoder inputs can cut one anywhere and
    priority preemption can return its step's budget. The second window covers the
    few tokens MTP lookahead or max_model_len shave off a chunk."""
    if (
        vllm_config.model_config.supports_multimodal_inputs
        or vllm_config.scheduler_config.policy == "priority"
    ):
        return None
    compilation = vllm_config.compilation_config
    max_graph_tokens = 0
    if compilation.cudagraph_mode != CUDAGraphMode.NONE:
        max_graph_tokens = compilation.max_cudagraph_capture_size or 0
    scheduler = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    draft_slots = dropped_drafts = 0
    if spec is not None:
        draft_slots = spec.max_num_new_slots_for_drafting
        if spec.enable_adaptive_verification:
            dropped_drafts = spec.num_speculative_tokens
    # Each scheduled request takes draft_slots off the input budget, and
    # adaptive verification may drop every draft before graph dispatch.
    max_reqs = scheduler.max_num_seqs
    min_cut_step = (
        min(
            scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens,
            scheduler.max_num_batched_tokens - max_reqs * draft_slots,
        )
        - max_reqs * dropped_drafts
    )
    if scheduler.long_prefill_token_threshold > 0:
        min_cut_step = min(min_cut_step, scheduler.long_prefill_token_threshold)
    if min_cut_step <= max_graph_tokens + window:
        return None
    return max_graph_tokens + 2 * window


class DeepseekV41StepState:
    """The engram lookback window and SWA bounded replay, on top of the model
    kind's state.

    The engram n-gram hash needs the ids of the `depth` tokens preceding
    each request's chunk start (see `common/engram.py`). The runner keeps
    the full token history on device, so the window is gathered there every
    step: exact for prompt and generated tokens alike, whatever instance
    produced their KV.

    SWA bounded replay (`CacheConfig.swa_bounded_replay`) keeps the
    sliding-window KV out of prefix caching and rebuilds it after a prefix hit
    by recomputing the hit's last window; the scheduler tells each request the
    position from which it holds window KV (`NewRequestData.replay_start`).
    `prepare_attn` gathers those per batch, pads the replayed tokens' slots
    in the prefix-cacheable groups so the cached KV stays as is, and hands the
    starts to the sliding-window metadata builders, whose kernels read no
    window KV below them. With the decoder side on
    (`model.decoder_replay_layers`) it also prepares the replay layers'
    batch in eager steps: each prefill's last `window` rows (one row for a
    chunk far from its prompt's end) as a sub-batch with metadata and a forward
    context of its own, like a microbatch.
    """

    def __init__(
        self, model: Model, vllm_config: VllmConfig, default: Callable[..., Any]
    ):
        # `default(name, ...)` runs the model kind's hook `name`.
        self._default = default
        self.model = model
        self.vllm_config = vllm_config
        self.device = device = model.device
        self.max_num_reqs = model.max_num_reqs
        self.max_num_tokens = model.max_num_tokens
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        max_local_reqs = self.max_num_reqs * (2 if self.pcp_size > 1 else 1)
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full(
                (max_local_reqs, depth), -1, dtype=torch.int32, device=device
            )

        # Per request state index; batches gather from it (see prepare_attn).
        self._replay_start_np = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._replay_start = torch.zeros(
            max_local_reqs, dtype=torch.int32, device=device
        )
        self._replay_start_staging = UvaBufferPool(max_local_reqs, torch.int32)
        # The replay window and the indices of the prefix-cacheable groups, from
        # the KV cache config on first use; None until then.
        self._replay: tuple[int, torch.Tensor] | None = None

        self.decoder_replay_layers: DecoderReplayLayers | None = getattr(
            model, "decoder_replay_layers", None
        )
        if self.decoder_replay_layers is not None:
            if self.pcp_size > 1:
                assert self.decoder_replay_layers.window >= 2 * self.pcp_size, (
                    "PCP replay requires window >= 2 * PCP size so each trimmed "
                    "request is represented on every rank."
                )
            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._dropped_before = UvaBufferPool(max_local_reqs + 1, torch.int32)
            self._kv_floor = UvaBufferPool(max_local_reqs, torch.int32)
            # The replay batch's inputs: its rows of the batch, query offsets,
            # positions, MoE padding mask, slot mappings (sized with the KV cache
            # groups on first use) and the position from which each request holds
            # replay-layer window KV.
            self._kept_rows = torch.zeros(
                self.max_num_tokens, dtype=torch.int64, device=device
            )
            self._kept_query_start_loc = torch.zeros(
                max_local_reqs + 1, dtype=torch.int32, device=device
            )
            self._kept_positions = torch.zeros(
                self.max_num_tokens, dtype=torch.int64, device=device
            )
            self._kept_is_padding = torch.ones(
                self.max_num_tokens, dtype=torch.bool, device=device
            )
            self._kept_slot_mappings: torch.Tensor | None = None
            self._kept_kv_start = torch.zeros(
                max_local_reqs, dtype=torch.int32, device=device
            )
            # The replay layers' and the first one's SWA attention groups.
            self._replay_attn_groups: (
                tuple[list[list[AttentionGroup]], list[list[AttentionGroup]]] | None
            ) = None
        layers = self.decoder_replay_layers
        compilation_config = vllm_config.compilation_config
        self.replay_cudagraphs: DecoderReplayCudaGraphManager | None = None
        if (
            layers is not None
            and compilation_config.cudagraph_decoder_replay
            and compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
            and is_breakable_cudagraph_enabled(compilation_config)
            and get_pp_group().is_first_rank
            # The graphs' fixed inputs hold no LoRA mapping and no None input ids.
            and vllm_config.lora_config is None
            and not vllm_config.model_config.enable_prompt_embeds
        ):
            threshold = compilation_config.decoder_replay_trim_threshold
            if threshold <= layers.window:
                raise ValueError(
                    "decoder_replay_trim_threshold must exceed the replay window "
                    f"of {layers.window} tokens: smaller graphs have nothing to trim"
                )
            self.replay_cudagraphs = DecoderReplayCudaGraphManager(
                vllm_config, device, layers
            )
            layers.trim_threshold = threshold
        self._skip_tail_min_remaining: int | None = None
        if layers is not None:
            self._skip_tail_min_remaining = _skip_tail_min_remaining(
                vllm_config, layers.window
            )

    @property
    def max_model_len(self) -> int:
        # Auto-fit can reduce the limit after warmup.
        return self.vllm_config.model_config.max_model_len

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        self._default("initialize_kv_cache", kv_cache_config, block_tables)

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        self._default(
            "preprocess_state",
            input_batch,
            block_tables,
            kv_cache_config,
            num_computed_tokens,
        )

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        return self._default("custom_sampler", sampler)

    def full_graph_returns_outputs(self) -> bool:
        return self._default("full_graph_returns_outputs")

    def update_draft_decode_metadata(
        self, attn_groups: list[list[AttentionGroup]], attn_metadata: dict[str, Any]
    ) -> bool:
        return self._default("update_draft_decode_metadata", attn_groups, attn_metadata)

    def prepare_draft_inputs(
        self, shared: dict[str, Any], groups: list[dict[str, Any]]
    ) -> bool:
        return self._default("prepare_draft_inputs", shared, groups)

    def select_sample_hidden_states(
        self, hidden_states: torch.Tensor, input_batch: InputBatch
    ) -> torch.Tensor:
        return self._default("select_sample_hidden_states", hidden_states, input_batch)

    def take_draft_counts(
        self, input_batch: InputBatch
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self._default("take_draft_counts", input_batch)

    def post_update_done(self, sampled_tokens: torch.Tensor) -> bool:
        return self._default("post_update_done", sampled_tokens)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        self._default("add_request", req_index, new_req_data)
        self._replay_start_np[req_index] = new_req_data.replay_start
        if self.decoder_replay_layers is not None:
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (
                params is not None
                and (
                    params.prompt_logprobs is not None
                    or params.prompt_logprob_token_ids is not None
                )
            ) or self.vllm_config.aux_output_config.enable_return_routed_experts

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
        scheduled_encoder_inputs: dict[str, list[int]] | None,
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = self._default(
            "prepare_inputs", input_batch, req_states, scheduled_encoder_inputs
        )
        if self.lookback_token_ids is None:
            return model_inputs
        self._fill_lookback(input_batch, req_states)
        model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def _fill_lookback(self, input_batch: InputBatch, req_states: RequestState) -> None:
        """Gather the batch's lookback windows into `lookback_token_ids`."""
        window = self.lookback_token_ids
        assert window is not None
        all_token_ids = req_states.all_token_ids.gpu
        depth = window.shape[1]
        _gather_lookback_kernel[(window.shape[0],)](
            window,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            all_token_ids,
            all_token_ids.stride(0),
            input_batch.idx_mapping.shape[0],
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = self._default("prepare_dummy_inputs", num_reqs, num_tokens)
        if self.lookback_token_ids is not None:
            # The captured graph reads this buffer; replays refill it in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        if self._replay is None:
            groups = kv_cache_config.kv_cache_groups
            self._replay = (
                max(group.prefix_replay_tokens for group in groups),
                torch.tensor(
                    [i for i, group in enumerate(groups) if group.prefix_cacheable],
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
            if self.decoder_replay_layers is not None:
                self._kept_slot_mappings = torch.zeros(
                    len(groups),
                    self.max_num_tokens,
                    dtype=torch.int64,
                    device=self.device,
                )
            self._warm_up_replay_kernels(input_batch, slot_mappings)
        if self.decoder_replay_layers is not None and self._replay_attn_groups is None:
            # Builder init uploads to the device: build on the first (warmup) batch.
            self._init_replay_attn_groups(attn_groups, kv_cache_config)
        window, cacheable_groups = self._replay
        replay_start: torch.Tensor | None = None
        if window or self.decoder_replay_layers is not None:
            num_reqs = input_batch.num_reqs
            # Decode rows sit above the hit, so only prefills carry a replay
            # start; dummy batches (captures, profiling) carry none.
            replay_start_np = np.where(
                input_batch.is_prefilling_np[:num_reqs],
                self._replay_start_np[input_batch.idx_mapping_np[:num_reqs]],
                0,
            ).astype(np.int32)
            replay_start = self._upload_replay_start(replay_start_np, num_reqs)
            local_slot_mappings = slot_mappings
            if window and self.pcp_size > 1:
                local_slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                    get_pcp_group().rank_in_group
                ]
            if window and replay_start_np.any():
                # The replayed tokens rebuild window KV only: their slots in the
                # prefix-cacheable groups are padded so the cached KV stays as is.
                _pad_replayed_slots_kernel[(num_reqs,)](
                    local_slot_mappings,
                    local_slot_mappings.stride(0),
                    cacheable_groups,
                    input_batch.query_start_loc,
                    input_batch.positions,
                    replay_start,
                    window,
                    PAD_SLOT_ID,
                    NUM_GROUPS=cacheable_groups.numel(),
                    BLOCK=1024,
                )
            if window and self.pcp_size > 1:
                # Peers may have no replay rows. All ranks publish their masked
                # cacheable slots in the same order as the gathered KV payload.
                slot_mappings[cacheable_groups] = get_pcp_group().all_gather(
                    local_slot_mappings[cacheable_groups], dim=1
                )
            assert model_specific_attn_metadata is None
            model_specific_attn_metadata = ReplayAttnMetadata(replay_start)
        attn_metadata = self._build_attn_metadata(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if self.decoder_replay_layers is not None:
            assert replay_start is not None
            self._prepare_replay_batch(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
            )
        return attn_metadata

    def _upload_replay_start(self, values: np.ndarray, num_reqs: int) -> torch.Tensor:
        """Copy the batch's replay starts to their device buffer."""
        return self._replay_start_staging.copy_to_gpu(
            values, out=self._replay_start[:num_reqs]
        )

    def _build_attn_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The step's attention-metadata build (the kind's `prepare_attn`)."""
        return self._default("prepare_attn", *args, **kwargs)

    def _warm_up_replay_kernels(
        self, input_batch: InputBatch, slot_mappings: torch.Tensor
    ) -> None:
        """Compile the replay kernels on the buffers they run on: the startup
        dummy batches never replay or trim, so they would not launch them."""
        assert self._replay is not None
        window, cacheable_groups = self._replay
        # Pad warmup is prefix-cache SWA. A zero window must not skip the gather warmup.
        if window:
            _pad_replayed_slots_kernel.warmup(
                slot_mappings,
                slot_mappings.stride(0),
                cacheable_groups,
                input_batch.query_start_loc,
                input_batch.positions,
                self._replay_start,
                window,
                PAD_SLOT_ID,
                NUM_GROUPS=cacheable_groups.numel(),
                BLOCK=1024,
                grid=(1,),
            )
        if self.decoder_replay_layers is None:
            return
        assert self._kept_slot_mappings is not None
        _gather_replay_batch_kernel.warmup(
            input_batch.query_start_loc,
            self._dropped_before.copy_to_uva(np.zeros(1, dtype=np.int32)),
            self._kv_floor.copy_to_uva(np.zeros(1, dtype=np.int32)),
            self._replay_start,
            input_batch.positions,
            slot_mappings,
            slot_mappings.stride(0),
            self._kept_rows,
            self._kept_query_start_loc,
            self._kept_positions,
            self._kept_slot_mappings,
            self._kept_slot_mappings.stride(0),
            self._kept_kv_start,
            NUM_GROUPS=slot_mappings.shape[0],
            BLOCK=1024,
            grid=(1,),
        )

    def _prepare_replay_batch(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor,
        capture_desc: BatchExecutionDescriptor | None = None,
    ) -> None:
        """Set the replay layers' batch for this forward, or none. Eager steps trim;
        captures and PIECEWISE graphs at the trim threshold or above break out to a
        replay batch, trimmed or not; FULL and smaller PIECEWISE graphs keep the
        whole batch. Under DP every rank replays if any does."""
        layers = self.decoder_replay_layers
        assert layers is not None
        layers.replay_batch = None
        force_replay_batch = capture_desc is not None or (
            cudagraph_mode == CUDAGraphMode.PIECEWISE
            and layers.graph_uses_replay_batch(input_batch.num_tokens_after_padding)
        )
        if cudagraph_mode != CUDAGraphMode.NONE and not force_replay_batch:
            return

        num_reqs = input_batch.num_reqs
        prefilling = input_batch.is_prefilling_np[:num_reqs]
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
        query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        seq_lens = input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy()
        keeps_rows = self._keeps_rows_np[idx_mapping_np]
        pcp = input_batch.pcp
        num_padded: int | None = None
        if pcp is not None and pcp.global_query_lens_np is not None:
            assert pcp.global_num_tokens is not None
            assert pcp.global_seq_lens_cpu_upper_bound_np is not None
            # Every trimmed request spans all ranks, so each rank can derive
            # the same global kept count from its local request segments.
            global_dropped_lens = np.where(
                keeps_rows, 0, np.maximum(pcp.global_query_lens_np - layers.window, 0)
            )
            kv_floor = np.where(
                global_dropped_lens > 0,
                pcp.global_seq_lens_cpu_upper_bound_np - layers.window,
                0,
            )
            kept_lens = np.clip(seq_lens - kv_floor, 0, query_lens)
            _, first_indices = np.unique(idx_mapping_np, return_index=True)
            num_dropped_tokens = int(global_dropped_lens[first_indices].sum())
            num_padded = pcp.global_num_tokens - num_dropped_tokens
            needs_replay_batch = (
                force_replay_batch or num_padded < input_batch.num_tokens_after_padding
            )
        else:
            # A trimmed request holds no replay-layer window KV below its kept rows.
            # A prefill keeps only rows in its prompt's tail, at least its last.
            kv_floor = np.where(
                ~keeps_rows & (query_lens > layers.window),
                seq_lens - layers.window,
                0,
            )
            if self._skip_tail_min_remaining is not None:
                tail_start = (
                    input_batch.prefill_len_np[:num_reqs]
                    - self._skip_tail_min_remaining
                )
                kv_floor = np.where(
                    prefilling & ~keeps_rows,
                    np.minimum(np.maximum(kv_floor, tail_start), seq_lens - 1),
                    kv_floor,
                )
            kept_lens = np.where(
                keeps_rows, query_lens, np.minimum(seq_lens - kv_floor, query_lens)
            )
            computed = input_batch.num_computed_prefill_tokens_np[:num_reqs]
            floored = kv_floor > np.maximum(computed - layers.window + 1, 0)
            # Idle DP batches have stale request slots and no context; keep one row.
            is_dummy = not prefilling.any() and bool((seq_lens == query_lens).all())
            if is_dummy and capture_desc is None:
                kept_lens = np.zeros_like(kept_lens)
                kept_lens[0] = 1
            needs_replay_batch = force_replay_batch or bool(
                ((kept_lens < query_lens) | floored)[prefilling].any()
            )
        num_tokens = int(kept_lens.sum())
        if num_padded is None:
            num_padded = num_tokens
        dp_tokens = None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            needs_replay_batch, dp_tokens = self._agree_across_dp(
                needs_replay_batch, num_padded
            )
        if not needs_replay_batch:
            return

        cudagraphs, run_graph = self.replay_cudagraphs, None
        cg_mode = CUDAGraphMode.NONE
        if cudagraphs is not None:
            # Every rank runs the graph that fits the largest rank's batch.
            dp_max_tokens = num_padded if dp_tokens is None else int(dp_tokens.max())
            desc = capture_desc or cudagraphs.dispatch(num_reqs, dp_max_tokens, None, 0)
            if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                num_padded, cg_mode = desc.num_tokens, desc.cg_mode
                run_graph = cudagraphs.run
                if dp_tokens is not None:
                    dp_tokens.fill_(num_padded)
        dp_metadata = None
        if dp_tokens is not None:
            dp_metadata = DPMetadata.make(
                self.vllm_config.parallel_config, num_padded, dp_tokens
            )
        kept_batch, kept_slot_mappings = self._kept_input_batch(
            input_batch,
            slot_mappings,
            replay_start,
            kept_lens,
            kv_floor.astype(np.int32),
            num_padded,
        )
        assert self._replay_attn_groups is not None
        replay_groups, first_swa_groups = self._replay_attn_groups
        attn_metadata = self._default(
            "prepare_attn",
            kept_batch,
            CUDAGraphMode.NONE,
            block_tables,
            kept_slot_mappings,
            replay_groups,
            kv_cache_config,
            model_specific_attn_metadata=ReplayAttnMetadata(
                self._kept_kv_start[:num_reqs]
            ),
        )
        # The first replay layer wrote every row's window KV: its window starts
        # are the batch's.
        first_swa = layers.first_swa_prefix
        attn_metadata[first_swa] = self._default(
            "prepare_attn",
            kept_batch,
            CUDAGraphMode.NONE,
            block_tables,
            kept_slot_mappings,
            first_swa_groups,
            kv_cache_config,
            model_specific_attn_metadata=ReplayAttnMetadata(replay_start),
        )[first_swa]
        if self.pcp_size > 1:
            is_padding = kept_batch.is_padding
        else:
            # Dummy batches and graph-padding rows are padding, as in the outer
            # batch. Filled in place: replay graphs read the captured buffer.
            num_real = 0 if is_dummy else num_tokens
            is_padding = self._kept_is_padding[:num_padded]
            is_padding[:num_real].fill_(False)
            is_padding[num_real:].fill_(True)
        layers.replay_batch = ReplayBatch(
            self._kept_rows[:num_tokens],
            create_forward_context(
                attn_metadata,
                self.vllm_config,
                dp_metadata=dp_metadata,
                is_padding=is_padding,
                cudagraph_runtime_mode=cg_mode,
                batch_descriptor=BatchDescriptor(num_tokens=num_padded),
                slot_mapping=build_slot_mappings_by_layer(
                    kept_slot_mappings, kv_cache_config
                ),
            ),
            run_graph,
            num_padded if self.pcp_size > 1 else None,
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        def prepare(desc: BatchExecutionDescriptor) -> None:
            # Capture reuses the runtime path on a dummy batch, so the graph reads
            # the buffers a real step fills.
            num_reqs = min(desc.num_tokens, self.max_num_reqs)
            self._prepare_replay_batch(
                InputBatch.make_dummy(num_reqs, desc.num_tokens, input_buffers),
                CUDAGraphMode.NONE,
                block_tables.get_dummy_block_tables(num_reqs),
                block_tables.get_dummy_slot_mappings(desc.num_tokens),
                attn_groups,
                kv_cache_config,
                self._replay_start[:num_reqs].zero_(),
                capture_desc=desc,
            )

        if self.decoder_replay_layers is not None:
            # profile_only captures use pre-KV-cache groups: rebuild the copies.
            self._init_replay_attn_groups(attn_groups, kv_cache_config)
        if self.replay_cudagraphs is not None:
            self.replay_cudagraphs.capture_replay_graphs(prepare, stream)

    def _kept_input_batch(
        self,
        input_batch: InputBatch,
        slot_mappings: torch.Tensor,
        replay_start: torch.Tensor,
        kept_lens: np.ndarray,
        kv_floor: np.ndarray,
        num_padded: int,
    ) -> tuple[InputBatch, torch.Tensor]:
        """Build the sub-`InputBatch` of each request's last `kept_lens`
        rows, and its slot mappings.

        The kept rows follow the device boundaries minus the rows trimmed before
        them: adaptive verification resizes the decodes on the GPU alone, and
        decodes never trim. Like a microbatch's, the sub-batch describes the
        forward only; its sampling fields are carried over and must not be read.
        """
        num_reqs = input_batch.num_reqs
        num_tokens = int(kept_lens.sum())
        kept_query_start_loc_np = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(kept_lens, out=kept_query_start_loc_np[1:])
        dropped_before = self._dropped_before.copy_to_uva(
            input_batch.query_start_loc_np[: num_reqs + 1] - kept_query_start_loc_np
        )
        assert self._kept_slot_mappings is not None
        if input_batch.pcp is not None:
            slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                get_pcp_group().rank_in_group
            ]
        kept_slot_mappings = self._kept_slot_mappings[:, :num_padded]
        kept_slot_mappings[:, num_tokens:].fill_(PAD_SLOT_ID)
        _gather_replay_batch_kernel[(num_reqs,)](
            input_batch.query_start_loc,
            dropped_before,
            self._kv_floor.copy_to_uva(kv_floor),
            replay_start,
            input_batch.positions,
            slot_mappings,
            slot_mappings.stride(0),
            self._kept_rows,
            self._kept_query_start_loc,
            self._kept_positions,
            kept_slot_mappings,
            kept_slot_mappings.stride(0),
            self._kept_kv_start,
            NUM_GROUPS=slot_mappings.shape[0],
            BLOCK=1024,
        )
        # Adaptive verification may lengthen the decodes on the device, up to
        # the batch's bound.
        max_query_len = max(int(kept_lens.max()), input_batch.max_query_len or 0)
        is_padding = input_batch.is_padding
        if self.pcp_size > 1:
            self._kept_positions[num_tokens:num_padded].zero_()
            is_padding = torch.arange(num_padded, device=self.device) >= num_tokens
            kept_slot_mappings = get_pcp_group().all_gather(
                kept_slot_mappings.contiguous(), dim=1
            )
            if not self.vllm_config.parallel_config.enable_expert_parallel:
                is_padding = (
                    get_pcp_group().all_gather(is_padding.to(torch.uint8), dim=0).bool()
                )
        kept_batch = replace(
            input_batch,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_padded,
            query_start_loc=self._kept_query_start_loc[: num_reqs + 1],
            query_start_loc_np=kept_query_start_loc_np,
            max_query_len=max_query_len,
            positions=self._kept_positions[:num_padded],
            is_padding=is_padding,
            fast_prefill=None,
            pcp=input_batch.pcp or (PCPBatchMetadata() if self.pcp_size > 1 else None),
        )
        return kept_batch, kept_slot_mappings

    def _agree_across_dp(
        self, needs_replay_batch: bool, num_tokens: int
    ) -> tuple[bool, torch.Tensor | None]:
        """Whether any rank needs a replay batch and, if so, each rank's token count."""
        parallel_config = self.vllm_config.parallel_config
        agreed = torch.zeros(2, parallel_config.data_parallel_size, dtype=torch.int32)
        agreed[:, parallel_config.data_parallel_rank] = torch.tensor(
            [needs_replay_batch, num_tokens]
        )
        if not should_skip_dp_coordination():
            dist.all_reduce(agreed, group=get_dp_group().cpu_group)
        if not agreed[0].any():
            return False, None
        return True, agreed[1]

    def _init_replay_attn_groups(
        self,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        layers = self.decoder_replay_layers
        assert layers is not None
        self._replay_attn_groups = (
            self._copy_attn_groups(
                attn_groups, kv_cache_config, layers.metadata_prefixes
            ),
            self._copy_attn_groups(
                attn_groups, kv_cache_config, {layers.first_swa_prefix}
            ),
        )

    def _copy_attn_groups(
        self,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        prefixes: set[str],
    ) -> list[list[AttentionGroup]]:
        """Copies of the groups holding any of `prefixes`, with builders of their
        own like a microbatch's: a builder keeps the metadata it built."""
        own_groups = []
        for groups, kv_cache_group in zip(attn_groups, kv_cache_config.kv_cache_groups):
            copies = []
            for group in groups:
                if prefixes.isdisjoint(group.layer_names):
                    continue
                copy = replace(group, metadata_builders=[])
                copy.create_metadata_builders(
                    self.vllm_config,
                    self.device,
                    group.kernel_block_size,
                    kv_cache_group=kv_cache_group,
                )
                copies.append(copy)
            own_groups.append(copies)
        return own_groups


class DeepseekV41StepHooks(Model):
    """Model hooks running the `step_state_cls()` state, or the kind's defaults
    when it returns None. Built in `warmup()`."""

    vllm_config: VllmConfig
    _step_state: DeepseekV41StepState | None = None

    def step_state_cls(self) -> type[DeepseekV41StepState] | None:
        return DeepseekV41StepState

    def warmup(self) -> None:
        super().warmup()
        cls = self.step_state_cls()
        if cls is not None:
            self._step_state = cls(self, self.vllm_config, self._call_default)

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        if (state := self._step_state) is None:
            return super().initialize_kv_cache(kv_cache_config, block_tables)
        state.initialize_kv_cache(kv_cache_config, block_tables)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        if (state := self._step_state) is None:
            return super().add_request(req_index, new_req_data)
        state.add_request(req_index, new_req_data)

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        if (state := self._step_state) is None:
            return super().preprocess_state(
                input_batch, block_tables, kv_cache_config, num_computed_tokens
            )
        state.preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
        scheduled_encoder_inputs: dict[str, list[int]] | None,
    ) -> dict[str, Any]:
        if (state := self._step_state) is None:
            return super().prepare_inputs(
                input_batch, req_states, scheduled_encoder_inputs
            )
        return state.prepare_inputs(input_batch, req_states, scheduled_encoder_inputs)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        if (state := self._step_state) is None:
            return super().prepare_dummy_inputs(num_reqs, num_tokens)
        return state.prepare_dummy_inputs(num_reqs, num_tokens)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        state = self._step_state
        prepare_attn = super().prepare_attn if state is None else state.prepare_attn
        return prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        state = self._step_state
        capture = (
            super().capture_inner_cudagraphs
            if state is None
            else state.capture_inner_cudagraphs
        )
        capture(input_buffers, block_tables, attn_groups, kv_cache_config, stream)

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        if (state := self._step_state) is None:
            return super().custom_sampler(sampler)
        return state.custom_sampler(sampler)

    def full_graph_returns_outputs(self) -> bool:
        if (state := self._step_state) is None:
            return super().full_graph_returns_outputs()
        return state.full_graph_returns_outputs()

    def update_draft_decode_metadata(
        self, attn_groups: list[list[AttentionGroup]], attn_metadata: dict[str, Any]
    ) -> bool:
        if (state := self._step_state) is None:
            return super().update_draft_decode_metadata(attn_groups, attn_metadata)
        return state.update_draft_decode_metadata(attn_groups, attn_metadata)

    def prepare_draft_inputs(
        self, shared: dict[str, Any], groups: list[dict[str, Any]]
    ) -> bool:
        if (state := self._step_state) is None:
            return super().prepare_draft_inputs(shared, groups)
        return state.prepare_draft_inputs(shared, groups)

    def select_sample_hidden_states(
        self, hidden_states: torch.Tensor, input_batch: InputBatch
    ) -> torch.Tensor:
        if (state := self._step_state) is None:
            return super().select_sample_hidden_states(hidden_states, input_batch)
        return state.select_sample_hidden_states(hidden_states, input_batch)

    def take_draft_counts(
        self, input_batch: InputBatch
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (state := self._step_state) is None:
            return super().take_draft_counts(input_batch)
        return state.take_draft_counts(input_batch)

    def post_update_done(self, sampled_tokens: torch.Tensor) -> bool:
        if (state := self._step_state) is None:
            return super().post_update_done(sampled_tokens)
        return state.post_update_done(sampled_tokens)
