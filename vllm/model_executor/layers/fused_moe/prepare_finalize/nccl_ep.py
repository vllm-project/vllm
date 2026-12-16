# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.config.nccl_ep import NcclEPAlgorithmLayout, NcclEPGroupConfig
from vllm.distributed import get_ep_group, get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    restore_dispatched_scale_layout,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import MXFP8_BLOCK_SIZE
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    get_mk_alignment_for_contiguous_layout,
    is_deep_gemm_e8m0_used,
)
from vllm.utils.torch_utils import aux_stream
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_current_ubatch_token_offset,
    dbo_enabled,
    dbo_maybe_run_recv_hook,
    dbo_switch_to_comm_sync,
    dbo_switch_to_compute,
)

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.nccl_ep import (
        NcclEPGroup,
        NcclEPGroups,
        NcclEPHandle,
    )

logger = init_logger(__name__)

_LAYOUT_ABBREVIATIONS = {"flat": "FLAT", "rank_major": "RM", "expert_major": "EM"}


@dataclass
class _Invocation:
    recv_shape: tuple[int, ...]
    source_weights: torch.Tensor
    source_padding: torch.Tensor | None


@dataclass
class _HandleState:
    handle: "NcclEPHandle"
    invocation: _Invocation | None = None
    stream: torch.cuda.Stream | None = None
    done: torch.cuda.Event | None = None


def _fp8_scale_count(quant_config: FusedMoEQuantConfig, hidden_size: int) -> int:
    if quant_config.quant_dtype == "mxfp8":
        if hidden_size % MXFP8_BLOCK_SIZE:
            raise ValueError("NCCL-EP MXFP8 requires a hidden size divisible by 32.")
        return hidden_size // MXFP8_BLOCK_SIZE

    block_shape = quant_config.block_shape
    if (
        quant_config.quant_dtype != current_platform.fp8_dtype()
        or block_shape is None
        or block_shape[1] != 128
        or hidden_size % 128
    ):
        raise ValueError(
            "NCCL-EP quantized dispatch requires MXFP8 or group-128 FP8 "
            "activations with a hidden size divisible by the group size."
        )
    return hidden_size // block_shape[1]


def _transport_input(
    tokens: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    defer_input_quant: bool,
    use_native_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    if not quant_config.is_quantized or defer_input_quant:
        return tokens.contiguous(), None, 0

    num_scales = _fp8_scale_count(quant_config, tokens.size(1))
    if use_native_fp8:
        return tokens.contiguous(), None, num_scales
    scale_dtype = torch.uint8 if quant_config.quant_dtype == "mxfp8" else torch.float32
    if tokens.size(0) == 0:
        quantized = torch.empty_like(tokens, dtype=torch.float8_e4m3fn)
        scales = tokens.new_empty((0, num_scales), dtype=scale_dtype)
    else:
        quantized, scales = moe_kernel_quantize_input(
            tokens,
            quant_config.a1_scale,
            quant_dtype=quant_config.quant_dtype,
            per_act_token_quant=quant_config.per_act_token_quant,
            block_shape=quant_config.block_shape,
            is_scale_swizzled=False,
            mx_alignment=quant_config.mx_alignment,
        )
        assert scales is not None and scales.dtype == scale_dtype
        scales = scales.reshape(tokens.size(0), num_scales)
    # NCCL EP forwards scale rows padded to 16 bytes.
    alignment = 16 // scales.element_size()
    if num_scales % alignment:
        scales = F.pad(scales, (0, -num_scales % alignment))
    return quantized.contiguous(), scales.contiguous(), num_scales


@triton.jit
def _ht_expert_major_ids_kernel(
    offsets_ptr,
    counts_ptr,
    total_ptr,
    weights_ptr,
    ids_ptr,
    capacity,
    rank_expert_offset,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_capacity = rows < capacity
    active = in_capacity & (rows < tl.load(total_ptr))

    # Find the rightmost start <= row, including repeated offsets for empty experts.
    expert = tl.full((BLOCK,), -1, tl.int32)
    for step in tl.static_range(SEARCH_STEPS):
        candidate = expert + (1 << (SEARCH_STEPS - 1 - step))
        in_range = active & (candidate < NUM_LOCAL_EXPERTS)
        start = tl.load(offsets_ptr + candidate, mask=in_range, other=0)
        expert = tl.where(in_range & (start <= rows), candidate, expert)

    has_expert = active & (expert >= 0)
    start = tl.load(offsets_ptr + expert, mask=has_expert, other=0)
    count = tl.load(counts_ptr + expert, mask=has_expert, other=0)
    valid = has_expert & (rows < start + count)
    ids = tl.where(valid, expert + rank_expert_offset, -1)
    tl.store(ids_ptr + rows, ids, in_capacity)
    tl.store(weights_ptr + rows, 0, in_capacity & ~valid)


def _make_ht_expert_major_ids(
    recv_offsets: torch.Tensor,
    recv_counts: torch.Tensor,
    recv_total: torch.Tensor,
    recv_weights: torch.Tensor,
    rank_expert_offset: int,
) -> torch.Tensor:
    """Generate global expert IDs and mask weights for HT expert-major rows."""
    capacity = recv_weights.numel()
    num_local_experts = recv_offsets.numel()
    ids = torch.empty(capacity, dtype=torch.int64, device=recv_weights.device)
    block = 256
    _ht_expert_major_ids_kernel[(triton.cdiv(capacity, block),)](
        recv_offsets,
        recv_counts,
        recv_total,
        recv_weights,
        ids,
        capacity,
        rank_expert_offset,
        NUM_LOCAL_EXPERTS=num_local_experts,
        SEARCH_STEPS=num_local_experts.bit_length(),
        BLOCK=block,
    )
    return ids


@triton.jit
def _mask_ht_flat_padding_kernel(
    ids_ptr,
    weights_ptr,
    recv_total_ptr,
    num_routes,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    routes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    padding = (routes >= tl.load(recv_total_ptr) * TOPK) & (routes < num_routes)
    tl.store(ids_ptr + routes, -1, padding)
    tl.store(weights_ptr + routes, 0, padding)


def _mask_ht_flat_padding(
    recv_ids: torch.Tensor,
    recv_weights: torch.Tensor,
    recv_total: torch.Tensor,
) -> None:
    """Mark the unwritten suffix of HT/FLAT receive metadata as padding."""
    num_routes = recv_ids.numel()
    block = 1024
    _mask_ht_flat_padding_kernel[(triton.cdiv(num_routes, block),)](
        recv_ids,
        recv_weights,
        recv_total,
        num_routes,
        TOPK=recv_ids.size(-1),
        BLOCK=block,
    )


class NcclEPPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """Bridge NCCL EP receive layouts to vLLM modular experts."""

    def __init__(
        self,
        groups: "NcclEPGroups",
        *,
        activation_format: mk.FusedMoEActivationFormat,
        num_dispatchers: int,
        num_local_experts: int,
        num_topk: int,
        num_ubatches: int = 1,
        enable_dbo: bool = False,
        data_parallel_size: int,
        sequence_parallel_size: int = 1,
        routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        super().__init__()
        self._num_dispatchers = num_dispatchers
        self._num_local_experts = num_local_experts
        self._num_topk = num_topk
        self._async_enabled = enable_dbo or all(
            (group.algorithm, group.layout) == ("ht", "flat")
            for group in (groups.prefill, groups.decode)
            if group is not None
        )
        self._data_parallel_size = data_parallel_size
        self._sequence_parallel_size = sequence_parallel_size
        self._device: torch.device | None = None
        self._activation_format = activation_format
        self._global_to_physical = None
        if routing_tables is not None:
            global_to_physical, _, local_global_ids = routing_tables
            self._global_to_physical = global_to_physical.to(torch.int32)
            if not activation_format.is_batched:
                # Expose the same physical IDs to GEMMs that use rank offsets
                # and to GEMMs that look up local weights through an expert map.
                physical_to_local = torch.full_like(self._global_to_physical, -1)
                physical_to_local[global_to_physical[local_global_ids]] = torch.arange(
                    num_local_experts,
                    dtype=torch.int32,
                    device=global_to_physical.device,
                )
                self.dispatched_expert_map = physical_to_local

        prefill = groups.prefill
        decode = groups.decode
        if decode is not None and not (
            0 < decode.max_tokens_per_rank < prefill.max_tokens_per_rank
        ):
            raise ValueError(
                "NCCL-EP decode Group requires a positive per-rank capacity "
                "smaller than the prefill capacity."
            )

        # Handle creation may grow group buffers referenced by CUDA graphs.
        with ExitStack() as cleanup:

            def init_handle_states(group: "NcclEPGroup") -> tuple[_HandleState, ...]:
                states = []
                for _ in range(num_ubatches):
                    handle = group.init_handle(num_topk)
                    cleanup.callback(handle.destroy)
                    states.append(_HandleState(handle))
                return tuple(states)

            self._prefill_handle_states = init_handle_states(prefill)
            self._decode_handle_states = (
                init_handle_states(decode) if decode is not None else ()
            )
            cleanup.pop_all()
        if decode is not None:
            logger.info_once(
                "NCCL-EP prefill and decode Group capacities are %d and %d "
                "tokens per rank",
                prefill.max_tokens_per_rank,
                decode.max_tokens_per_rank,
            )

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return self._activation_format

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        if (
            fused_experts.quant_config.is_quantized
            and not fused_experts.expects_unquantized_inputs
        ):
            _fp8_scale_count(
                fused_experts.quant_config, fused_experts.moe_config.hidden_dim
            )
        if self.activation_format.is_batched:
            assert isinstance(fused_experts, mk.FusedMoEExpertsModular)
            for states in (self._prefill_handle_states, self._decode_handle_states):
                if states:
                    capacity = states[0].handle.group.recv_capacity
                    self._validate_batched_output(fused_experts, capacity)

    def topk_indices_dtype(self) -> torch.dtype:
        return torch.int32

    def max_num_tokens_per_rank(self) -> int:
        return self._prefill_handle_states[0].handle.group.max_tokens_per_rank

    def num_dispatchers(self) -> int:
        return self._num_dispatchers

    def output_is_reduced(self) -> bool:
        return True

    def supports_async(self) -> bool:
        return self._async_enabled

    def _validate_batched_output(
        self, fused_experts: mk.FusedMoEExpertsModular, capacity: int
    ) -> None:
        from vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
            BatchedDeepGemmExperts,
        )

        # Batched combine addresses each expert's output using this Group's stride.
        moe = fused_experts.moe_config
        _, _, output_shape = fused_experts.workspace_shapes(
            M=capacity,
            N=moe.intermediate_size_per_partition * moe.w13_num_shards,
            K=moe.hidden_dim,
            topk=self._num_topk,
            global_num_experts=moe.num_experts,
            local_num_experts=self._num_local_experts,
            expert_tokens_meta=None,
            activation=moe.activation,
        )
        if output_shape[:2] != (self._num_local_experts, capacity):
            raise ValueError(
                f"{type(fused_experts).__name__} returns batched expert output "
                f"{output_shape}, but the NCCL-EP Group requires "
                f"{capacity} rows per expert. Use a single NCCL-EP Group."
            )
        if current_platform.is_device_capability_family(100) and isinstance(
            fused_experts, BatchedDeepGemmExperts
        ):
            # SM100 masked GEMMs write full tiles into each expert's rows.
            block_m = get_mk_alignment_for_contiguous_layout()[0]
            if capacity % block_m:
                raise ValueError(
                    f"NCCL-EP LL/EM receive stride ({capacity}) must be a multiple "
                    f"of BLOCK_M ({block_m}) for SM100 BatchedDeepGemmExperts."
                )

    def _get_ubatch_handle_states(self) -> tuple[_HandleState, _HandleState | None]:
        ubatch_id = dbo_current_ubatch_id()
        return (
            self._prefill_handle_states[ubatch_id],
            self._decode_handle_states[ubatch_id]
            if self._decode_handle_states
            else None,
        )

    def _prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
        asynchronous: bool,
    ) -> tuple[Callable[[], None] | None, mk.ReceiverType]:
        handle_state, decode_handle_state = self._get_ubatch_handle_states()
        if handle_state.invocation is not None or (
            decode_handle_state is not None
            and decode_handle_state.invocation is not None
        ):
            raise RuntimeError("NCCL EP dispatch has an unfinished invocation.")

        if decode_handle_state is not None:
            decode_capacity = decode_handle_state.handle.group.max_tokens_per_rank
            if self._data_parallel_size == 1:
                # PCP and sequence-parallel peers pad their shards to equal sizes.
                fits_decode = a1.size(0) <= decode_capacity
            else:
                # Sequence parallelism splits each padded DP batch into equal
                # shards. Compare the full batch with their combined capacity.
                dp_metadata = (
                    get_forward_context().dp_metadata
                    if is_forward_context_available()
                    else None
                )
                dp_capacity = decode_capacity * self._sequence_parallel_size
                fits_decode = (
                    dp_metadata is not None
                    and int(dp_metadata.num_tokens_across_dp_cpu.max()) <= dp_capacity
                )
            if fits_decode:
                handle_state = decode_handle_state

        group = handle_state.handle.group
        algorithm, layout = group.algorithm, group.layout
        max_tokens = group.max_tokens_per_rank
        num_tokens, hidden_size = a1.shape
        if num_tokens > max_tokens:
            raise ValueError(
                f"NCCL EP token count {num_tokens} exceeds per-rank capacity "
                f"{max_tokens}."
            )
        if topk_ids.shape != (num_tokens, self._num_topk):
            raise ValueError("NCCL EP dispatch requires the configured top-k.")
        if apply_router_weight_on_input:
            if self._num_topk != 1:
                raise ValueError("NCCL EP input weighting requires top-k=1.")
            a1 = a1 * topk_weights.to(a1.dtype)

        self._device = a1.device
        routing = topk_ids.contiguous()
        if self._global_to_physical is not None:
            routing = torch.where(routing >= 0, self._global_to_physical[routing], -1)
        # A valid route carries unit weight once the input has been weighted.
        weights = (
            (routing >= 0).to(dtype=torch.float32)
            if apply_router_weight_on_input
            else topk_weights.to(dtype=torch.float32).contiguous()
        )
        padding = None
        if is_forward_context_available():
            is_padding = get_forward_context().is_padding
            if is_padding is not None:
                if self._sequence_parallel_size > 1:
                    # Follow the model's contiguous TP chunk and mask the extra
                    # rows added to make the full sequence divisible by TP.
                    start = get_tensor_model_parallel_rank() * num_tokens
                    padding = is_padding[start : start + num_tokens]
                    padding = F.pad(padding, (0, num_tokens - padding.numel()), value=1)
                elif is_padding.size(0) == num_tokens:
                    padding = is_padding
                elif dbo_enabled():
                    offset = dbo_current_ubatch_token_offset()
                    if offset + num_tokens <= is_padding.size(0):
                        padding = is_padding[offset : offset + num_tokens]
        if padding is not None:
            routing = routing.masked_fill(padding[:, None], -1)
            weights = weights.masked_fill(padding[:, None], 0)

        is_ht = algorithm == "ht"
        expert_major = layout == "expert_major"
        rank_major = layout == "rank_major"
        combine_applies_router_weights = group.combine_applies_router_weights
        if self.activation_format.is_batched and quant_config.quant_dtype == "mxfp8":
            # Batched CuTeDSL experts quantize only the valid rows after dispatch.
            defer_input_quant = True
        use_native_fp8 = (
            envs.VLLM_NCCL_EP_USE_NATIVE_FP8_DISPATCH
            and not is_ht
            and a1.dtype == torch.bfloat16
            and hidden_size % 512 == 0
            and not defer_input_quant
            and quant_config.quant_dtype == torch.float8_e4m3fn
        )
        tokens, scales, num_scales = _transport_input(
            a1, quant_config, defer_input_quant, use_native_fp8
        )

        recv_shape: tuple[int, ...]
        if is_ht:
            recv_shape = (group.recv_capacity, hidden_size)
        elif rank_major:
            recv_shape = (self._num_dispatchers, max_tokens, hidden_size)
        else:
            recv_shape = (
                self._num_local_experts,
                group.recv_capacity,
                hidden_size,
            )

        leading_shape = recv_shape[:-1]
        recv_counts = None
        recv_offsets = None
        recv_total = None
        if is_ht:
            recv_total = tokens.new_empty((1,), dtype=torch.int32)
            if expert_major:
                recv_counts = tokens.new_empty(
                    (self._num_local_experts,), dtype=torch.int32
                )
                recv_offsets = torch.empty_like(recv_counts)
        elif combine_applies_router_weights:
            recv_counts = tokens.new_empty((leading_shape[0],), dtype=torch.int32)

        recv_ids = None
        recv_weights = None
        if not combine_applies_router_weights:
            if expert_major:
                recv_weights = weights.new_empty(leading_shape)
            else:
                route_shape = (*leading_shape, self._num_topk)
                recv_weights = weights.new_empty(route_shape)
                recv_ids = routing.new_empty(
                    route_shape, dtype=torch.int32 if rank_major else torch.int64
                )

        # LL/EM dispatch writes each expert's valid prefix, reported in recv_counts.
        recv_dtype = torch.float8_e4m3fn if use_native_fp8 else tokens.dtype
        recv_tokens = tokens.new_empty(recv_shape, dtype=recv_dtype)
        recv_scales = None
        if num_scales:
            scale_width = scales.size(-1) if scales is not None else num_scales
            scale_dtype = scales.dtype if scales is not None else torch.float32
            scale_shape = (*leading_shape, scale_width)
            # Batched DeepGEMM's UE8M0 packing checks even unused scale rows.
            recv_scales = (
                tokens.new_ones(scale_shape, dtype=torch.float32)
                if combine_applies_router_weights
                else tokens.new_empty(scale_shape, dtype=scale_dtype)
            )

        compute_stream = torch.cuda.current_stream(a1.device)
        capturing = torch.cuda.is_current_stream_capturing()
        if decode_handle_state is not None:
            logger.info_once(
                "NCCL-EP %s/%s selected capacity %d during %s",
                algorithm.upper(),
                _LAYOUT_ABBREVIATIONS[layout],
                max_tokens,
                "CUDA Graph capture" if capturing else "eager",
            )
        overlap = asynchronous and dbo_enabled("dispatch-combine-overlap")
        if overlap:
            dbo_switch_to_comm_sync("dispatch-combine-overlap")
        stream = torch.cuda.current_stream(a1.device)
        if (
            not capturing
            and handle_state.done is not None
            and stream != handle_state.stream
        ):
            stream.wait_event(handle_state.done)
        handle_state.stream = stream

        if stream != compute_stream:
            for tensor in (
                tokens,
                routing,
                weights,
                scales,
                recv_tokens,
                recv_scales,
                recv_ids,
                recv_weights,
                recv_counts,
                recv_offsets,
                recv_total,
            ):
                if tensor is not None:
                    tensor.record_stream(stream)

        handle_state.invocation = _Invocation(recv_shape, weights, padding)
        handle_state.handle.dispatch(
            routing,
            tokens,
            topk_weights=weights,
            scales=scales,
            recv_tokens=recv_tokens,
            recv_weights=recv_weights,
            recv_ids=recv_ids,
            recv_scales=recv_scales,
            recv_counts=recv_counts,
            recv_offsets=recv_offsets,
            recv_total=recv_total,
            use_native_fp8=use_native_fp8,
            round_scales=use_native_fp8 and is_deep_gemm_e8m0_used(),
            staged=overlap and not is_ht,
            stream=stream,
        )
        if overlap:
            dbo_switch_to_compute()

        def receive() -> mk.PrepareResultType:
            handle_state.handle.complete()
            consumer = torch.cuda.current_stream(a1.device)
            if stream != consumer:
                consumer.wait_stream(stream)

            expert_scales = (
                recv_scales[..., :num_scales].contiguous()
                if recv_scales is not None
                else None
            )
            if combine_applies_router_weights:
                metadata = mk.ExpertTokensMetadata(recv_counts, None)
                return recv_tokens, expert_scales, metadata, None, None

            assert recv_weights is not None
            if rank_major and expert_scales is not None:
                expert_scales = expert_scales.flatten(0, 1)
            expert_scales = restore_dispatched_scale_layout(
                expert_scales, quant_config.quant_dtype, quant_config.is_scale_swizzled
            )
            if rank_major:
                assert recv_ids is not None
                # NCCL-EP marks nonlocal routes and unwritten rows with -1.
                return (
                    recv_tokens.flatten(0, 1),
                    expert_scales,
                    None,
                    recv_ids.flatten(0, 1),
                    recv_weights.flatten(0, 1),
                )

            assert recv_total is not None
            torch._assert_async(
                (recv_total >= 0) & (recv_total <= group.recv_capacity),
                "NCCL EP receive count exceeds the allocated capacity.",
            )
            metadata = mk.ExpertTokensMetadata(None, None, recv_total)
            if expert_major:
                assert recv_offsets is not None and recv_counts is not None
                offset = get_ep_group().rank_in_group * self._num_local_experts
                ids = _make_ht_expert_major_ids(
                    recv_offsets, recv_counts, recv_total, recv_weights, offset
                )
                return (
                    recv_tokens,
                    expert_scales,
                    metadata,
                    ids[:, None],
                    recv_weights[:, None],
                )

            assert recv_ids is not None
            _mask_ht_flat_padding(recv_ids, recv_weights, recv_total)
            return recv_tokens, expert_scales, metadata, recv_ids, recv_weights

        return (handle_state.handle.complete if overlap else None), receive

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        _, receive = self._prepare(
            a1,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
            asynchronous=False,
        )
        return receive()

    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.ReceiverType | tuple[Callable[[], None], mk.ReceiverType]:
        hook, receive = self._prepare(
            a1,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
            asynchronous=True,
        )
        return (hook, receive) if hook is not None else receive

    def _combine(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
        asynchronous: bool,
    ) -> tuple[Callable[[], None] | None, Callable[[], None]]:
        handle_state, decode_handle_state = self._get_ubatch_handle_states()
        if (
            decode_handle_state is not None
            and decode_handle_state.invocation is not None
        ):
            handle_state = decode_handle_state
        invocation = handle_state.invocation
        if invocation is None:
            raise RuntimeError("NCCL EP combine requires a matching dispatch.")

        group = handle_state.handle.group
        combine_weights = None
        if group.combine_applies_router_weights:
            if not isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
                raise ValueError("NCCL EP expert-major LL combine applies the weights.")
            expert_output = fused_expert_output
            combine_weights = invocation.source_weights
        else:
            if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
                weight_and_reduce_impl = TopKWeightAndReduceContiguous()
            expert_output = weight_and_reduce_impl.apply(
                output=None,
                fused_expert_output=fused_expert_output,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

        if expert_output.dtype != output.dtype:
            raise ValueError(
                "NCCL EP combine requires matching input and output dtypes."
            )
        if not output.is_contiguous():
            raise ValueError("NCCL EP combine requires a contiguous output buffer.")
        expert_output = expert_output.reshape(invocation.recv_shape).contiguous()

        compute_stream = torch.cuda.current_stream(output.device)
        capturing = torch.cuda.is_current_stream_capturing()
        overlap = asynchronous and dbo_enabled("dispatch-combine-overlap")
        if overlap:
            # Complete the partner's staged receive before reusing the Group.
            dbo_maybe_run_recv_hook()
            dbo_switch_to_comm_sync("dispatch-combine-overlap")
            stream = torch.cuda.current_stream(output.device)
        else:
            # The modular kernel runs shared experts before joining the combine.
            stream = aux_stream() if asynchronous and not capturing else None
            if stream is None:
                stream = compute_stream
            elif stream != compute_stream:
                stream.wait_stream(compute_stream)
        handle_state.stream = stream

        if stream != compute_stream:
            expert_output.record_stream(stream)
            output.record_stream(stream)
            if combine_weights is not None:
                combine_weights.record_stream(stream)
        handle_state.handle.combine(
            expert_output,
            output,
            weights=combine_weights,
            staged=overlap and group.algorithm == "ll",
            stream=stream,
        )
        if overlap:
            dbo_switch_to_compute()

        def receive() -> None:
            handle_state.handle.complete()
            if not capturing:
                if handle_state.done is None:
                    handle_state.done = torch.cuda.Event()
                handle_state.done.record(stream)
            consumer = torch.cuda.current_stream(output.device)
            if stream != consumer:
                consumer.wait_stream(stream)
            if invocation.source_padding is not None:
                output.masked_fill_(invocation.source_padding[:, None], 0)
            handle_state.invocation = None

        return (handle_state.handle.complete if overlap else None), receive

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        _, receive = self._combine(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            asynchronous=False,
        )
        receive()

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> Callable[[], None] | tuple[Callable[[], None], Callable[[], None]]:
        hook, receive = self._combine(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            asynchronous=True,
        )
        return (hook, receive) if hook is not None else receive

    def destroy(self) -> None:
        handle_states = self._prefill_handle_states + self._decode_handle_states
        for handle_state in handle_states:
            handle_state.handle.complete()
        if self._device is not None:
            # Graph replay can enqueue work without entering the adapter.
            torch.accelerator.synchronize(self._device)
        for handle_state in handle_states:
            handle_state.handle.destroy()
        self._prefill_handle_states = ()
        self._decode_handle_states = ()


def resolve_nccl_ep_layer(
    *,
    mode: NcclEPAlgorithmLayout,
    max_num_tokens: int,
    hidden_size: int,
    input_dtype: torch.dtype,
    num_topk: int,
) -> tuple[NcclEPGroupConfig, NcclEPGroupConfig | None, int]:
    """Validate the layer's transport and resolve its Group inputs."""
    prefill = mode.prefill or NcclEPGroupConfig(
        algorithm=mode.algorithm,
        layout=mode.layout,
        max_tokens_per_rank=max_num_tokens,
    )
    decode = mode.decode if mode.decode != prefill else None
    modes = {
        (cfg.algorithm, cfg.layout) for cfg in (prefill, decode) if cfg is not None
    }

    if input_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("NCCL-EP transport requires BF16, FP16, or FP32 inputs.")
    # A block-FP8 row, including aligned scales, fits in its unquantized row.
    token_bytes = hidden_size * input_dtype.itemsize

    if any(algorithm == "ll" for algorithm, _ in modes) and (
        hidden_size % 16 or num_topk > 32
    ):
        raise ValueError(
            "NCCL-EP LL requires a hidden size divisible by 16 and top-k <= 32."
        )

    return prefill, decode, token_bytes
