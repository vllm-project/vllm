# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local split routing for replicated Inkling TP8 gate decisions."""

import torch

from vllm.model_executor.layers.fused_moe.modular_kernel import (
    ExpertTokensMetadata,
    PrepareResultType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.utils.math_utils import cdiv


def pack_local_split_descriptor(inverse: torch.Tensor, width: int) -> torch.Tensor:
    """Pack the two active slots and both directions of the split index on CPU."""
    first, second = inverse.T
    (split,) = torch.where(second >= 0)
    if (first[split] // width >= second[split] // width).any():
        raise ValueError("Split experts must have two distinct hosts in rank order")
    desc = torch.full((801,), -1, dtype=torch.int32, device="cpu")
    desc[:512].view(2, 256).copy_(inverse.T)
    desc[512 + split] = torch.arange(len(split), dtype=torch.int32, device="cpu")
    desc[768 : 768 + len(split)] = split
    desc[800] = len(split)
    return desc


class LocalDispatch:
    """Fixed graph buffers shared by a layer's router and DeepGEMM prepare."""

    def __init__(
        self, mapping: torch.Tensor, rank: int, width: int, max_num_tokens: int
    ):
        self.mapping = mapping
        self.rank = rank
        self.out = mapping.new_empty((max_num_tokens, 6), dtype=torch.int32)
        self.chunks = self.out.new_empty((cdiv(self.out.numel(), 512), 256))
        self.q0 = self.out.new_empty(256)
        self.counts = self.out.new_empty(width)
        self.metadata = ExpertTokensMetadata(self.counts, None)
        self.pending: torch.Tensor | None = None

    def __call__(
        self,
        ids: torch.Tensor,
        record: torch.Tensor,
        cutoff: torch.Tensor,
        load: torch.Tensor,
    ) -> torch.Tensor:
        out = self.out[: ids.size(0)]
        torch.ops._moe_C.eplb_local_split_dispatch(
            ids,
            self.mapping,
            record,
            cutoff,
            self.rank,
            load,
            self.counts,
            self.chunks,
            self.q0,
            out,
        )
        self.pending = out
        return out

    def take_metadata(self, ids: torch.Tensor) -> ExpertTokensMetadata | None:
        pending, self.pending = self.pending, None
        if pending is None:
            return None
        if pending is not ids:
            raise RuntimeError(
                "Expert IDs changed between routing and DeepGEMM prepare"
            )
        return self.metadata


class _LocalDispatchRouter(CustomRoutingRouter):
    def __init__(self, router: CustomRoutingRouter, dispatch: LocalDispatch):
        super().__init__(
            router.top_k,
            router.global_num_experts,
            router.custom_routing_function,
            router.eplb_state,
            router.renormalize,
        )
        self.set_capture_fn(router.capture_fn)
        self._routing_replay_out = router._routing_replay_out
        self._dispatch = dispatch

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        state = self.eplb_state
        assert state is not None and state.num_unpadded_tokens_tensors is not None
        assert (
            state.should_record_tensor is not None
            and state.expert_load_view is not None
        )
        return self._dispatch(
            topk_ids,
            state.should_record_tensor,
            state.num_unpadded_tokens_tensors[0],
            state.expert_load_view,
        )


class _LocalCountPrepareFinalize(MoEPrepareAndFinalizeNoDPEPModular):
    def __init__(self, dispatch: LocalDispatch):
        self._dispatch = dispatch

    def prepare(self, a1, topk_weights, topk_ids, *args, **kwargs) -> PrepareResultType:
        x, scale, _, ids, weights = super().prepare(
            a1, topk_weights, topk_ids, *args, **kwargs
        )
        return x, scale, self._dispatch.take_metadata(topk_ids), ids, weights


def bind_local_dispatch(layer: MoERunner, mapping: torch.Tensor, rank: int) -> None:
    cfg = layer.moe_config
    kernel = layer.routed_experts.quant_method.moe_kernel
    if (
        (cfg.ep_rank, cfg.ep_size) != (rank, 8)
        or not isinstance(layer.router, CustomRoutingRouter)
        or kernel is None
        or not isinstance(kernel.prepare_finalize, MoEPrepareAndFinalizeNoDPEPModular)
    ):
        raise ValueError("Inkling TP8 requires local modular expert dispatch")
    dispatch = LocalDispatch(mapping, rank, cfg.num_local_experts, cfg.max_num_tokens)
    layer.router = _LocalDispatchRouter(layer.router, dispatch)
    kernel.impl.prepare_finalize = _LocalCountPrepareFinalize(dispatch)
