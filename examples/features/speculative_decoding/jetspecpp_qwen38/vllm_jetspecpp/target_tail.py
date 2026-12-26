# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport verified BF16 target cache state to the dedicated JetSpec++ GPU."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from .config import SPEC_TOKENS

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode.speculator import DeferredVerifierContext

    from .draft_runtime import DraftRuntime, DraftSequence
    from .worker import JetSpecPPSpeculator

VERIFY_WIDTH = SPEC_TOKENS + 1
INDEX_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True, eq=False)
class TargetTailPacket:
    batch: InputBatch
    request_id: str
    first: int
    count: torch.Tensor
    recurrent: torch.Tensor
    conv_history: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    ready: torch.cuda.Event

    def offer(
        self,
        runtime: DraftRuntime,
        sequence: DraftSequence,
        control_stream: torch.cuda.Stream,
        committed: int,
        rows: int,
    ) -> bool:
        """On the draft control stream, install the accepted prefix of this packet."""
        if self.first + rows != committed or not 0 < rows <= self.key.shape[0]:
            return False
        control_stream.wait_event(self.ready)
        for tensor in (
            self.count,
            self.recurrent,
            self.conv_history,
            self.key,
            self.value,
        ):
            tensor.record_stream(control_stream)
        torch._assert_async(
            (self.count == rows).all(), "Target tail sample count differs"
        )
        return runtime.accept_target_tail(
            sequence,
            committed=committed,
            recurrent=self.recurrent,
            conv_history=self.conv_history,
            key_delta=self.key[:rows],
            value_delta=self.value[:rows],
        )


def _find_target_layers(config: VllmConfig):
    model, parallel, cache = (
        config.model_config,
        config.parallel_config,
        config.cache_config,
    )
    if (
        model.dtype != torch.bfloat16
        or model.quantization not in (None, "fp8")
        or model.hf_text_config.model_type != "qwen3_5_text"
        or model.hf_text_config.num_hidden_layers != 64
        or cache.enable_prefix_caching
        or cache.use_replayssm
        or (
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.data_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
        )
        != (1, 1, 1, 1, 1)
    ):
        return None
    layers = config.compilation_config.static_forward_context
    gdn = [name for name in layers if name.endswith("layers.62.linear_attn")]
    attn = [name for name in layers if name.endswith("layers.63.self_attn.attn")]
    if len(gdn) != 1 or len(attn) != 1:
        return None
    return gdn[0], layers[gdn[0]], attn[0], layers[attn[0]]


def _gather_tail(
    conv: torch.Tensor,
    recurrent: torch.Tensor,
    attention: torch.Tensor,
    state_ids: torch.Tensor,
    slots: torch.Tensor,
    sampled: torch.Tensor,
    *,
    prefill: bool,
    history_width: int,
) -> tuple[torch.Tensor, ...]:
    rows = slots.shape[0]
    lanes = torch.arange(rows, device=slots.device)
    count = torch.full_like(sampled, rows) if prefill else sampled
    offset = (count - 1).clamp(0, rows - 1).long()
    valid = (
        (sampled == 1).all() if prefill else ((sampled >= 1) & (sampled <= rows)).all()
    )
    accepted = lanes < count
    keys, values = attention.transpose(1, 2).chunk(2, dim=-1)
    block_size = keys.shape[1]
    valid_slots = (slots >= 0) & (slots < keys.shape[0] * block_size)
    valid = valid & ((~accepted) | valid_slots).all()
    safe_slots = torch.where(accepted & valid_slots, slots, 0).long()
    block, position = safe_slots // block_size, safe_slots % block_size
    key = keys[block, position].masked_fill(~accepted[:, None, None], 0)
    value = values[block, position].masked_fill(~accepted[:, None, None], 0)

    # The conv kernel writes a sliding history in state lane 0. The recurrent
    # kernel writes separate states after each token, including the input anchor.
    conv_slot = state_ids[:1].long()
    if prefill:
        recurrent_slot = conv_slot
        offset = torch.zeros_like(offset)
    else:
        recurrent_slot = state_ids.index_select(0, offset).long()
        lower = lanes[:, None] > lanes[None, :]
        aliased = (slots[:, None] == slots[None, :]) | (
            state_ids[:, None] == state_ids[None, :]
        )
        valid = valid & ~(lower & aliased).any()
    valid = valid & ((conv_slot > 0) & (conv_slot < conv.shape[0])).all()
    valid = valid & ((recurrent_slot > 0) & (recurrent_slot < recurrent.shape[0])).all()
    torch._assert_async(valid, "Invalid committed target cache descriptors")

    history = torch.arange(history_width, device=slots.device) + offset
    conv_history = conv.index_select(0, conv_slot.clamp(0, conv.shape[0] - 1))
    conv_history = conv_history.index_select(-1, history).contiguous()
    selected = recurrent.index_select(
        0, recurrent_slot.clamp(0, recurrent.shape[0] - 1)
    )
    selected = selected.transpose(-1, -2).contiguous().float()
    return count.clone(), selected, conv_history, key.contiguous(), value.contiguous()


def produce_target_tail(
    spec: JetSpecPPSpeculator,
    input_batch: InputBatch,
    verifier_context: DeferredVerifierContext,
) -> TargetTailPacket | None:
    """Gather on the verifier stream before postprocessing can move GDN states."""
    config = getattr(spec, "_target_tail_config", None)
    send, receive = spec.tap_send, spec.tap_receive
    if config is None or send is None or receive is None or input_batch.num_reqs != 1:
        return None
    if input_batch.has_structured_output_reqs:
        return None
    index = int(input_batch.idx_mapping_np[0])
    request = spec.requests.get(index)
    if (
        request is None
        or not request.eligible
        or request.request_id != input_batch.req_ids[0]
    ):
        return None
    sequence = request.sequence
    prefill = sequence is None
    first = 0 if prefill else request.committed
    rows = int(input_batch.query_start_loc_np[1])
    if int(input_batch.query_start_loc_np[0]) != 0 or rows <= 0:
        return None
    if prefill:
        if (
            not input_batch.has_prefill
            or input_batch.num_draft_tokens
            or rows != len(request.prompt_tokens)
        ):
            return None
    elif (
        sequence.target_tail is None
        or sequence.target_tail_disabled
        or input_batch.has_prefill
        or rows != VERIFY_WIDTH
        or input_batch.num_draft_tokens != SPEC_TOKENS
    ):
        return None
    native = getattr(spec.runtime, "_native_j3", None)
    limit = min(spec.req_states.max_seq_len[index], spec.req_states.max_model_len)
    if (
        native is None
        or first + rows > native.max_context
        or limit - (rows if prefill else first) <= VERIFY_WIDTH
    ):
        return None

    if not hasattr(spec, "_target_tail_refs"):
        spec._target_tail_refs = _find_target_layers(config)
    layers = getattr(spec, "_target_tail_refs", None)
    if (
        layers is None
        or not isinstance(verifier_context.attn_metadata, Mapping)
        or not isinstance(verifier_context.slot_mappings, Mapping)
    ):
        return None
    gdn_name, gdn, attn_name, attn = layers
    metadata = verifier_context.attn_metadata.get(gdn_name)
    slots = verifier_context.slot_mappings.get(attn_name)
    if (
        not isinstance(metadata, GDNAttentionMetadata)
        or slots is None
        or slots.ndim != 1
        or slots.shape[0] < rows
        or attn.attn_backend.get_name() != "FLASH_ATTN"
    ):
        return None
    if prefill:
        state_ids = metadata.non_spec_state_indices_tensor
        if metadata.num_prefills != 1 or metadata.num_spec_decodes or state_ids is None:
            return None
        state_ids = state_ids[:1]
    else:
        state_ids = metadata.spec_state_indices_tensor
        if (
            metadata.num_spec_decodes != 1
            or metadata.num_actual_tokens != rows
            or state_ids is None
            or state_ids.ndim != 2
            or state_ids.shape[0] < 1
        ):
            return None
        state_ids = state_ids[0, :rows]

    if len(gdn.kv_cache) != 2:
        return None
    conv, recurrent = gdn.kv_cache
    attention, sampled = attn.kv_cache, verifier_context.num_sampled[:1]
    width = gdn.conv_kernel_size - 1
    if conv.ndim != 3 or recurrent.ndim != 4 or width <= 0:
        return None
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    if (
        conv.shape[0] <= 1
        or recurrent.shape[0] <= 1
        or conv.shape[-1] < width + (0 if prefill else rows - 1)
        or conv.dtype != torch.bfloat16
        or recurrent.dtype not in (torch.float32, torch.bfloat16)
        or attention.ndim != 4
        or attention.shape[0] == 0
        or attention.shape[2] == 0
        or attention.shape[-1] != 2 * attn.head_size
        or attention.dtype != torch.bfloat16
        or state_ids.shape != (1 if prefill else rows,)
        or sampled.shape != (1,)
        or any(t.dtype not in INDEX_DTYPES for t in (slots, state_ids, sampled))
        or any(
            t.device != spec.device
            for t in (conv, recurrent, attention, slots, state_ids, sampled)
        )
    ):
        return None

    positions = input_batch.positions[:rows]
    if positions.shape != (rows,) or positions.device != spec.device:
        return None
    expected = torch.arange(first, first + rows, device=positions.device)
    torch._assert_async((positions == expected).all(), "Target tail chronology differs")
    tensors = _gather_tail(
        conv,
        recurrent,
        attention,
        state_ids,
        slots[:rows],
        sampled,
        prefill=prefill,
        history_width=width,
    )
    gathered = torch.cuda.current_stream(spec.device).record_event()
    with torch.cuda.stream(send):
        send.wait_event(gathered)
        with torch.cuda.stream(receive):
            copies = [
                tensor.to(spec.draft_device, non_blocking=True) for tensor in tensors
            ]
            ready = receive.record_event()
        # The source allocator may recycle these new tensors after the P2P copy.
        send.wait_event(ready)
        for tensor in tensors:
            tensor.record_stream(send)
    return TargetTailPacket(input_batch, request.request_id, first, *copies, ready)
