# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident expert weights, active routes and split dispatch."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY

from .eplb_communicator import SymmMemEplbCommunicator
from .policy.resident import (
    _MIN_FULL_STEPS,
    _MIN_TILE_GAIN,
    _PRIMARY_M,
    ResidentStats,
    primary_mask,
)
from .policy_process import EplbPolicyProcessError
from .rebalance_execute import (
    ResidentTransfer,
    TransferMetadata,
    copy_rows,
    move_from_buffer,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig
    from vllm.model_executor.models.interfaces import MixtureOfExperts

    from .eplb_state import EplbModelState
    from .eplb_utils import CpuGpuEvent

logger = init_logger(__name__)


def configure_resident(pc: "ParallelConfig") -> None:
    eplb = pc.eplb_config
    if eplb.communicator is None:
        eplb.communicator = "torch_gloo"
    dp_only = (
        pc.tensor_parallel_size == 1
        and 2 <= pc.data_parallel_size <= 8
        and eplb.num_redundant_experts
        and eplb.communicator in ("symm_mem", "torch_gloo")
    )
    local_tp8 = (
        pc.tensor_parallel_size == 8
        and pc.data_parallel_size == pc.decode_context_parallel_size == 1
        and pc.all2all_backend == "allgather_reducescatter"
        and eplb.communicator == "symm_mem"
        and eplb.num_redundant_experts in (0, 8, 16)
    )
    if (
        not (dp_only or local_tp8)
        or not (eplb.use_async and eplb.rebalance)
        or eplb.enable_migration_batching
        or pc.enable_elastic_ep
        or pc.enable_fault_tolerance
        or eplb.initial_placement is not None
        or pc.use_ubatching
        or pc.nnodes != 1
        or pc.pipeline_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        or pc.expert_placement_strategy != "linear"
    ):
        raise ValueError(
            "Resident EPLB requires single-node async linear placement with "
            "DP-only EP (2-8 ranks, spares, symm_mem or torch_gloo) or Inkling "
            "TP8 (DP1, allgather_reducescatter, symm_mem, 0/8/16 spares)"
        )
    if pc.enable_ep_weight_filter:
        logger.warning_once("Disabling EP weight filtering to load resident primaries")
        pc.enable_ep_weight_filter = False


def supports_split_route(layer: Any) -> bool:
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        _MXFP8_WEIGHT,
        MEGA_MOE_MXFP4,
    )

    return (
        getattr(layer, "weight_format", None) == MEGA_MOE_MXFP4
        and layer.activation.name == "swiglu"
        and layer.shared_spec == _MXFP8_WEIGHT
        and layer.num_shared_experts == 1
        and layer.post_expert_norm_eps is None
        and layer._block_m_from_mean_tokens
        and layer.num_experts == 400
        and (layer.top_k, layer.max_num_tokens) == (6, 8192)
        and (layer.hidden_size, layer.intermediate_size) == (5120, 2304)
    )


def _plan_block_m(layer: Any, num_tokens: int, ep_size: int) -> int:
    """Compute MegaMoE planning BLOCK_M before symmetric buffer allocation."""
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        DeepGemmMegaMoEExperts,
    )

    if not isinstance(layer, DeepGemmMegaMoEExperts):
        return layer.get_block_m(num_tokens)
    from vllm.utils.deep_gemm import _import_deep_gemm

    deep_gemm = _import_deep_gemm()
    alignment = deep_gemm._C.get_token_alignment_for_mega_moe()
    capacity = round_up(layer.max_num_tokens, alignment)
    args = (ep_size, layer.num_experts, capacity, num_tokens, layer.top_k)
    if layer.weight_format.uses_nvfp4_api:
        return deep_gemm.get_block_m_for_nvfp4_mega_moe(*args)
    return deep_gemm.get_block_m_for_mega_moe(*args, layer.weight_format.mma_type)


@dataclass(slots=True)
class ResidentResult:
    layer_idx: int
    consumed_event: "CpuGpuEvent"
    publish: Callable[[], None]


def plan_resident_transfer(
    old_map: torch.Tensor,
    new_map: torch.Tensor,
    start: int,
    rank: int,
    num_local: int,
) -> ResidentTransfer:
    """Pack the longest layer prefix that fits on every destination rank."""
    old, new = old_map.numpy(), new_map.numpy()
    num_layers, size = old.shape
    ranks = size // num_local
    positions = np.arange(size)
    hosts = positions // num_local
    slots = [0] * ranks
    plan = ResidentTransfer(start, {}, [])
    for layer in range(start, num_layers):
        dst = np.flatnonzero(old[layer] != new[layer])
        counts = np.bincount(hosts[dst], minlength=ranks)
        if (counts + slots > num_local).any():
            break
        plan.end = layer + 1
        if not dst.size:
            continue

        # Dormant copies remain valid sources. Prefer the lowest local slot,
        # then the lowest global slot across all ranks.
        local = np.full((ranks, size), size, dtype=np.int64)
        np.minimum.at(local, (hosts, old[layer]), positions)
        wanted = new[layer, dst]
        src = local[hosts[dst], wanted]
        missing = src == size
        if missing.any():
            src[missing] = local.min(axis=0)[wanted[missing]]
        if (src == size).any():
            raise ValueError(f"Layer {layer} target expert has no resident source")

        rows = []
        first = slots[rank]
        for i, j in zip(src.tolist(), dst.tolist()):
            peer, row = divmod(j, num_local)
            if i // num_local == rank:
                plan.sends.append((layer, i % num_local, peer, slots[peer]))
            if peer == rank:
                rows.append(row)
            slots[peer] += 1
        if rows:
            plan.rows[layer] = rows, list(range(first, slots[rank]))
    plan.has_transfers = any(slots)
    return plan


def init_resident_weights(
    model: "MixtureOfExperts", config: "VllmConfig"
) -> torch.Tensor:
    """Load contiguous primaries followed by weights from the next rank."""
    inner = getattr(model, "model", None)
    if (
        inner is None
        or not getattr(inner, "use_native_mega_moe", False)
        or config.parallel_config.tensor_parallel_size != 1
        or config.speculative_config is not None
    ):
        raise ValueError("Resident EPLB needs TP1 native MegaMoE without a draft")
    ranks = config.parallel_config.data_parallel_size
    width, extra = divmod(model.num_logical_experts, ranks)
    capacity = model.num_local_physical_experts
    r = torch.arange(ranks, device="cpu")
    starts = r * width + r.clamp(max=extra)
    slots = starts[:, None] + torch.arange(capacity, device="cpu")
    slots %= model.num_logical_experts
    for layer in model.moe_layers:
        layer.resident_local_experts = slots[layer.experts_start_idx // capacity]
        layer.eplb_protect_tail = layer.layer_id >= inner.decoder_replay_start
    return slots.flatten()


class ResidentState:
    def __init__(
        self,
        model: "MixtureOfExperts",
        ranks: int,
        rank: int,
        model_config: "ModelConfig",
    ):
        self.ranks = ranks
        self.rank = rank
        self.max_splits = model.num_redundant_experts
        self.num_logical = model.num_logical_experts
        layers = model.moe_layers
        self.lag0: tuple[bool, ...] = (False,) * len(layers)
        self.full_routes = 0
        local_slots = getattr(model, "resident_local_slots", None)
        self.local_dispatch = local_slots is not None
        if local_slots is not None:
            # Inkling loads all primaries first, then modulo copies.
            self.host_map = local_slots.repeat(len(layers), 1)
            self.active_slot_mask = torch.zeros_like(self.host_map, dtype=torch.bool)
            self.active_slot_mask[:, : self.num_logical] = True
            self.protect = (False,) * len(layers)
            self.primary_m = 128
            self.plan_m = (self.primary_m,) * len(layers)
            return

        slots = getattr(model, "resident_initial", None)
        if slots is None or not all(
            hasattr(layer, "eplb_protect_tail") for layer in layers
        ):
            raise ValueError("Resident EPLB requires native MegaMoE or Inkling FP8 TP8")
        if self.max_splits > self.num_logical:
            raise ValueError("Resident EPLB allows at most one spare per expert")

        self.primary = torch.from_numpy(
            primary_mask(self.num_logical, model.num_physical_experts, ranks)
        )
        self.host_map = slots.repeat(len(layers), 1)
        self.active_slot_mask = self.primary.repeat(len(layers), 1)
        self.protect = tuple(layer.eplb_protect_tail for layer in layers)
        self.primary_m = _PRIMARY_M
        plan = []
        for layer, row, tail in zip(layers, self.host_map, self.protect):
            layer.resident_local_experts = row.view(ranks, -1)[rank]
            n = layer.max_num_tokens
            tokens = min(model_config.hf_text_config.sliding_window, n) if tail else n
            plan.append(_plan_block_m(layer, tokens, ranks))
        self.plan_m = tuple(plan)

    def maps(
        self, physical: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .eplb_state import compute_logical_maps

        # Dormant copies are migration sources only.
        return compute_logical_maps(
            physical.masked_fill(~active, -1),
            self.num_logical,
            max_replicas=2 if self.max_splits else 1,
        )

    def _split_cfg(self, inverse: torch.Tensor) -> torch.Tensor:
        if self.local_dispatch:
            from .local_dispatch import pack_local_split_descriptor

            return pack_local_split_descriptor(
                inverse, self.host_map.size(1) // self.ranks
            )

        from .symm_dispatch import pack_split_route_cfg

        swap = (inverse[:, 1] >= 0) & ~self.primary[inverse[:, 0]]
        pairs = torch.where(swap[:, None], inverse.flip(1), inverse)
        gain = 255 if (pairs[:, 1] < 0).all().item() else _MIN_TILE_GAIN
        return pack_split_route_cfg(
            pairs, self.ranks, self.rank, self.max_splits, min_tile_gain=gain
        )

    def bind_split_routes(
        self, model: "MixtureOfExperts", inverse: torch.Tensor, load: torch.Tensor
    ) -> torch.Tensor | None:
        if self.local_dispatch:
            from .local_dispatch import bind_local_dispatch

            for layer, row in zip(model.moe_layers, inverse):
                bind_local_dispatch(layer, resident_inverse=row)
            if self.max_splits:
                self.lag0 = (True,) * len(model.moe_layers)
                self.full_routes = 8192 * 6  # Only the owner records each route.
            return None

        if (self.ranks, self.num_logical, self.max_splits) != (8, 384, 16):
            return None
        from .symm_dispatch import SymmSplitDispatch

        layers = model.moe_layers
        bound = tuple(
            not tail and supports_split_route(layer)
            for layer, tail in zip(layers, self.protect)
        )
        if not any(bound):
            return None
        workspace = SymmSplitDispatch.create(self.rank, load.device)
        if workspace is None:
            return None
        self.lag0 = bound
        self.full_routes = self.ranks * 8192 * 6
        for i, layer in enumerate(layers):
            if not bound[i]:
                continue
            state = layer.eplb_state
            assert state is not None
            state.symm_split_dispatch = workspace
            state.split_route_cfg = self._split_cfg(inverse[i]).to(load.device)
            state.split_recv_stats = load[i].view(self.ranks, -1)[self.rank]
        return load

    def stats(
        self, history: torch.Tensor, topology: tuple[int, int, int, int]
    ) -> ResidentStats:
        return ResidentStats(
            history,
            *topology,
            self.active_slot_mask,
            self.plan_m,
            self.protect,
            self.lag0,
            self.full_routes,
            self.primary_m,
        )

    def warmup(self, solve: Callable) -> None:
        """Compile the conservative and bound planners before serving."""
        idx = self.lag0.index(True) if any(self.lag0) else 0
        layer = slice(idx, idx + 1)
        mask = self.active_slot_mask[layer]
        topology = mask.size(1), 1, 1, self.ranks

        def run(steps: int, routes: int, *, use_lag0: bool) -> None:
            x = torch.zeros(steps, 1, self.num_logical, dtype=torch.int32, device="cpu")
            x[:, 0, 0] = routes
            stats = ResidentStats(
                x,
                *topology,
                mask,
                self.plan_m[layer],
                self.protect[layer],
                (use_lag0,),
                self.full_routes,
                self.primary_m,
            )
            solve(stats, self.host_map[layer])

        run(1, 0, use_lag0=False)
        if self.lag0[idx]:
            run(_MIN_FULL_STEPS, self.full_routes, use_lag0=True)

    def unpack_rebalance(
        self,
        ms: "EplbModelState",
        old_map: torch.Tensor,
        raw_output: torch.Tensor,
        *,
        is_profile: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[..., ResidentTransfer] | None]:
        if raw_output.shape != (old_map.shape[0], 2 * old_map.shape[1]):
            raise EplbPolicyProcessError("Invalid resident output shape")
        new_map, mask = raw_output.chunk(2, dim=1)
        active = mask.bool()
        communicator = ms.communicator
        if is_profile or not isinstance(communicator, SymmMemEplbCommunicator):
            return new_map, active, None

        # Reject bad policy output before any peer enters the transfer vote.
        num_local = ms.expert_buffer[0].shape[0]
        if old_map.shape[1] != num_local * self.ranks or not old_map.numel():
            raise EplbPolicyProcessError("Invalid packed transfer dimensions")
        if any(m.min() < 0 or m.max() >= self.num_logical for m in (old_map, new_map)):
            raise EplbPolicyProcessError("Invalid resident expert ID")

        def transfer(*, layer_idx: int, **_kwargs: Any) -> ResidentTransfer:
            plan = plan_resident_transfer(
                old_map, new_map, layer_idx, self.rank, num_local
            )
            if plan.has_transfers:
                communicator.execute_packed(plan.sends, ms.model.expert_weights)
            return plan

        return new_map, active, transfer

    def prepare(
        self,
        ms: "EplbModelState",
        start: int,
        mapping: torch.Tensor,
        active: torch.Tensor,
        metadata: TransferMetadata | ResidentTransfer,
        event: "CpuGpuEvent",
    ) -> ResidentResult:
        end = metadata.end if isinstance(metadata, ResidentTransfer) else start + 1
        span = slice(start, end)
        physical, mask = mapping[span], active[span]
        inverse, counts = self.maps(physical, mask)
        if isinstance(metadata, TransferMetadata):
            indices = physical[0].numpy()
        cfgs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for offset, layer in enumerate(range(start, end)):
            state = ms.model.moe_layers[layer].eplb_state
            assert state is not None
            dst = state.split_route_cfg
            if dst is not None:
                cfg = self._split_cfg(inverse[offset])
                if PIN_MEMORY:
                    cfg = cfg.pin_memory()
                cfgs.append((dst, cfg))
        if PIN_MEMORY:
            physical = physical.pin_memory()
            inverse, counts = inverse.pin_memory(), counts.pin_memory()

        def publish() -> None:
            weights = ms.model.expert_weights
            if isinstance(metadata, ResidentTransfer):
                for layer, (dst, src) in metadata.rows.items():
                    copy_rows(weights[layer], dst, ms.expert_buffer, src)
            else:
                move_from_buffer(
                    weights[start], ms.expert_buffer, metadata, indices, self.rank
                )
            self.host_map[span].copy_(physical)
            self.active_slot_mask[span].copy_(mask)
            ms.physical_to_logical_map[span].copy_(physical, non_blocking=True)
            ms.logical_to_physical_map[span].copy_(inverse, non_blocking=True)
            ms.logical_replica_count[span].copy_(counts, non_blocking=True)
            for dst, cfg in cfgs:
                dst.copy_(cfg, non_blocking=True)

        return ResidentResult(end - 1, event, publish)
