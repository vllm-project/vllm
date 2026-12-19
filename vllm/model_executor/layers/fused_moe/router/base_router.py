# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
from collections.abc import Callable

import torch

import vllm.envs as envs
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.eplb_triton import eplb_map_and_record
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if current_platform.is_cuda() and has_cutedsl():
    from .eplb_cute import map_and_record as _CUTE_MAP_AND_RECORD
else:
    _CUTE_MAP_AND_RECORD = None

if current_platform.is_cuda_alike() or current_platform.is_xpu():

    @triton.jit
    def _eplb_map_and_record_i32_kernel(
        topk_ids_ptr,
        logical_replica_count_ptr,
        logical_to_physical_ptr,
        out_ids_ptr,
        out_ptr,
        record_enabled_ptr,
        num_unpadded_tokens_ptr,
        num_logical_experts,
        map_slots,
        out_size,
        numel,
        num_active_experts,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel

        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)

        # TODO(bowen): When using `FusedMoEModularKernel`, this
        # can be done in a more unified way, since
        # `FusedMoEPrepareAndFinalize` will return the expert
        # token count, in some cases directly from the kernel.
        # However, now there are many code paths not using
        # the modular kernel, e.g. calling `fused_experts`,
        # so we decide to keep the logic here.
        #
        # If later refactor moved all the MoE kernel calls
        # to the modular kernel, we can move this logic there
        # to achieve better efficiency.
        physical_id = eplb_map_and_record(
            expert_id,
            offs // num_active_experts,
            mask,
            logical_to_physical_ptr,
            logical_replica_count_ptr,
            num_logical_experts,
            map_slots,
            out_ptr,
            out_size,
            record_enabled_ptr,
            num_unpadded_tokens_ptr,
        )
        tl.store(out_ids_ptr + offs, physical_id, mask=mask)

    @triton.jit
    def _eplb_k0_map_and_record_i32_kernel(
        topk_ids_ptr,
        logical_to_physical_ptr,
        out_ids_ptr,
        out_ptr,
        record_enabled_ptr,
        num_unpadded_tokens_ptr,
        num_logical_experts,
        out_size,
        numel,
        num_active_experts,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
        valid = mask & (expert_id >= 0) & (expert_id < num_logical_experts)
        physical_id = tl.load(
            logical_to_physical_ptr + tl.where(valid, expert_id, 0),
            mask=valid,
            other=-1,
        )
        tl.store(out_ids_ptr + offs, physical_id, mask=mask)
        if tl.load(record_enabled_ptr) != 0:
            record = valid & (physical_id >= 0) & (physical_id < out_size)
            if num_unpadded_tokens_ptr is not None:
                record &= (offs // num_active_experts) < tl.load(
                    num_unpadded_tokens_ptr
                )
            tl.atomic_add(out_ptr + tl.where(record, physical_id, 0), 1, mask=record)

    def _eplb_map_and_record_triton(
        topk_ids: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        expert_load_view: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        topk_ids_in = topk_ids
        if topk_ids_in.dtype != torch.int32:
            topk_ids_in = topk_ids_in.to(dtype=torch.int32)
        if not topk_ids_in.is_contiguous():
            topk_ids_in = topk_ids_in.contiguous()
        numel = topk_ids_in.numel()
        if numel == 0:
            return topk_ids
        num_active_experts = topk_ids_in.shape[-1]
        out_flat = torch.empty((numel,), device=topk_ids.device, dtype=topk_ids.dtype)
        assert expert_load_view.is_contiguous()
        l2p = (
            logical_to_physical_map
            if logical_to_physical_map.is_contiguous()
            else logical_to_physical_map.contiguous()
        )
        map_slots = l2p.shape[1]
        if map_slots == 1:
            if (
                _CUTE_MAP_AND_RECORD is not None
                and topk_ids.is_cuda
                and topk_ids.dtype == torch.int32
                and topk_ids.ndim == 2
                and num_active_experts in (6, 8)
                and l2p.shape[0] in (256, 384)
                and l2p.dtype == torch.int64
                and record_enabled.dtype == torch.bool
                and (
                    num_unpadded_tokens is None
                    or num_unpadded_tokens.dtype == torch.int32
                )
                and expert_load_view.dtype == torch.int32
                and expert_load_view.shape[0] == l2p.shape[0]
            ):
                _CUTE_MAP_AND_RECORD(
                    topk_ids_in,
                    l2p,
                    out_flat,
                    expert_load_view,
                    record_enabled,
                    num_unpadded_tokens,
                )
                return out_flat.view_as(topk_ids)
            _eplb_k0_map_and_record_i32_kernel[(triton.cdiv(numel, 1024),)](
                topk_ids_in,
                l2p,
                out_flat,
                expert_load_view,
                record_enabled,
                num_unpadded_tokens,
                logical_replica_count.shape[0],
                expert_load_view.shape[0],
                numel,
                num_active_experts,
                BLOCK_SIZE=1024,
            )
            return out_flat.reshape(topk_ids.shape)
        grid = lambda meta: (triton.cdiv(numel, meta["BLOCK_SIZE"]),)
        _eplb_map_and_record_i32_kernel[grid](
            topk_ids_in,
            logical_replica_count.contiguous(),
            l2p,
            out_flat,
            expert_load_view,
            record_enabled,
            num_unpadded_tokens,
            logical_replica_count.shape[0],
            map_slots,
            expert_load_view.shape[0],
            numel,
            num_active_experts,
            BLOCK_SIZE=256,
        )
        return out_flat.reshape(topk_ids.shape)

    def eplb_map_to_physical_and_record(
        topk_ids: torch.Tensor,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Fused triton implementation: mapping + optional recording in one kernel.
        return _eplb_map_and_record_triton(
            topk_ids=topk_ids,
            logical_to_physical_map=logical_to_physical_map,
            logical_replica_count=logical_replica_count,
            expert_load_view=expert_load_view,
            record_enabled=record_enabled,
            num_unpadded_tokens=num_unpadded_tokens,
        )
else:

    def eplb_map_to_physical_and_record(
        topk_ids: torch.Tensor,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return topk_ids


def get_moe_padding_mask(num_tokens: int) -> torch.Tensor | None:
    """Rows of the current batch that are CUDA graph or DP padding.

    Routers set these rows' expert ids to -1 so the dispatch and experts skip
    them; None when VLLM_MOE_SKIP_PADDING is off, the runner does not mark
    padding, or the router sees more rows than the mask covers (naive DP
    dispatch all-gathers rows from every DP rank before routing).
    """
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding
        if is_padding is not None and is_padding.shape[0] >= num_tokens:
            return is_padding[:num_tokens]
    return None


class BaseRouter(FusedMoERouter):
    """Base class providing common functionality for all router implementations.

    This class implements the template method pattern where select_experts() handles
    common pre-processing and post-processing, delegating the actual routing logic
    to the abstract _compute_routing() method.
    """

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        eplb_state: EplbLayerState | None = None,
    ):
        """Args:
        top_k: Number of experts to select per token
        global_num_experts: Total number of experts
        eplb_state: Optional EPLBLayerState for load balancing

        """
        super().__init__(eplb_state=eplb_state)
        self.top_k = top_k
        self.global_num_experts = global_num_experts
        self.capture_fn: Callable[[torch.Tensor], None] | None = None
        self._eplb_applied_in_routing: bool = False

    def set_capture_fn(self, capture_fn: Callable[[torch.Tensor], None] | None) -> None:
        """Set a capture callback for logical routed expert IDs."""
        self.capture_fn = capture_fn

    def _validate_eplb_state(self) -> None:
        """Validate that EPLB state is properly initialized if EPLB is enabled."""
        if self.eplb_state is not None:
            eplb_state = self.eplb_state
            if eplb_state.expert_load_view is None:
                raise ValueError("EPLB requires expert_load_view != None")
            if eplb_state.logical_to_physical_map is None:
                raise ValueError("EPLB requires logical_to_physical_map != None")
            if eplb_state.logical_replica_count is None:
                raise ValueError("EPLB requires logical_replica_count != None")
            if eplb_state.should_record_tensor is None:
                raise ValueError("EPLB requires should_record_tensor != None")
            if eplb_state.num_unpadded_tokens_tensors is None:
                raise ValueError("EPLB requires num_unpadded_tokens_tensors != None")

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Apply EPLB mapping to convert logical expert IDs to physical expert IDs."""
        if self.eplb_state is not None:
            eplb_state = self.eplb_state
            assert eplb_state.expert_load_view is not None
            assert eplb_state.logical_to_physical_map is not None
            assert eplb_state.logical_replica_count is not None
            assert eplb_state.should_record_tensor is not None
            assert eplb_state.num_unpadded_tokens_tensors is not None
            return eplb_map_to_physical_and_record(
                topk_ids=topk_ids,
                logical_to_physical_map=eplb_state.logical_to_physical_map,
                logical_replica_count=eplb_state.logical_replica_count,
                expert_load_view=eplb_state.expert_load_view,
                record_enabled=eplb_state.should_record_tensor,
                num_unpadded_tokens=eplb_state.num_unpadded_tokens_tensors[
                    dbo_current_ubatch_id()
                ],
            )
        return topk_ids

    def _convert_indices_dtype(
        self, topk_ids: torch.Tensor, indices_type: torch.dtype | None
    ) -> torch.Tensor:
        """Convert topk_ids to the desired dtype if needed."""
        if (indices_type is not None) and topk_ids.dtype != indices_type:
            topk_ids = topk_ids.to(dtype=indices_type)

        assert topk_ids.dtype == indices_type or indices_type is None
        return topk_ids

    @abstractmethod
    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the actual routing logic.

        This method must be implemented by subclasses to provide the specific
        routing algorithm (e.g., grouped_topk, fused_topk, custom routing, etc.).

        Args:
            hidden_states: Input hidden states
            router_logits: Router logits for expert selection
            indices_type: Desired dtype for expert indices (may be None)
            input_ids: Token ids, for routers that condition on them

        Returns:
            tuple of (topk_weights, topk_ids)

        """
        raise NotImplementedError

    def _select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_indices_dtype: torch.dtype | None = None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route the input hidden states to the top-k experts based on the
        router logits.

        This method implements the template method pattern:
        1. Validates EPLB state
        2. Calls _compute_routing() to get topk_weights and topk_ids
        3. Applies EPLB mapping if enabled
        4. Converts indices dtype if needed

        Returns:
            (topk_weights, topk_ids)
            (tuple[torch.Tensor, torch.Tensor]):
            The weights and expert ids computation result.

            **Compatibility**: When EPLB is not enabled, the returned ids are
            equivalent to global logical ids, so should be compatible with
            plain MoE implementations without redundant experts.

        """
        # Step 1: Validate EPLB state
        self._validate_eplb_state()

        # Step 2: Compute routing (delegated to subclass)
        self._eplb_applied_in_routing = False
        topk_weights, topk_ids = self._compute_routing(
            hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids
        )

        # Capture logical ids before EPLB mapping.
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        # Step 3: Apply EPLB mapping (skip if fused inside custom routing kernel)
        if not self._eplb_applied_in_routing:
            topk_ids = self._apply_eplb_mapping(topk_ids)

        # Step 4: Convert indices dtype
        topk_ids = self._convert_indices_dtype(topk_ids, topk_indices_dtype)

        return topk_weights, topk_ids
