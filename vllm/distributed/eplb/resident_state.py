# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident expert weights, active routes and MegaMoE receive counters."""

from collections.abc import Callable
from dataclasses import dataclass, field
from inspect import signature
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY

from .eplb_communicator import SymmMemEplbCommunicator
from .policy.resident import (
    _MIN_FULL_STEPS,
    _MIN_TILE_GAIN,
    ResidentStats,
    primary_mask,
)
from .rebalance_execute import (
    AsyncEplbLayerResult,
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
    """Validate single-node DP-only constraints and disable modulo filtering."""
    eplb = pc.eplb_config
    if eplb.communicator is None:
        eplb.communicator = "torch_gloo"
    if (
        not (eplb.use_async and eplb.rebalance and eplb.num_redundant_experts)
        or eplb.communicator not in ("symm_mem", "torch_gloo")
        or eplb.initial_placement is not None
        or eplb.enable_migration_batching
        or pc.enable_elastic_ep
        or pc.enable_fault_tolerance
        or pc.use_ubatching
        or pc.nnodes != 1
        or pc.pipeline_parallel_size != 1
        or pc.tensor_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        or not 2 <= pc.data_parallel_size <= 8
        or pc.expert_placement_strategy != "linear"
    ):
        raise ValueError(
            "Resident EPLB requires async rebalancing with redundant "
            "experts, linear placement, single-node DP-only EP (2-8 "
            "ranks) and symm_mem or torch_gloo. Disable elastic EP, "
            "fault tolerance, microbatching and migration batching."
        )
    if pc.enable_ep_weight_filter:
        logger.warning_once(
            "Disabling EP weight filtering for resident EPLB because "
            "the modulo filter can skip required primary weights."
        )
        pc.enable_ep_weight_filter = False


def get_split_route_packer() -> Callable | None:
    from vllm.utils.deep_gemm import _import_deep_gemm

    deep_gemm = _import_deep_gemm()
    pack = getattr(deep_gemm, "pack_split_route_cfg", None)
    if pack is None or not envs.VLLM_MOE_SKIP_PADDING:
        return None
    if current_platform.is_device_capability(100) and deep_gemm.get_num_sms() == 148:
        return pack
    return None


def supports_split_route(layer: Any) -> bool:
    """Whether ``layer`` matches the SM100 Lag-0 MegaMoE kernel contract."""
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        _MXFP8_WEIGHT,
        MEGA_MOE_MXFP4,
    )

    return (
        getattr(layer, "weight_format", None) == MEGA_MOE_MXFP4
        and getattr(getattr(layer, "activation", None), "name", None) == "swiglu"
        and getattr(layer, "shared_spec", None) == _MXFP8_WEIGHT
        and getattr(layer, "num_shared_experts", None) == 1
        and getattr(layer, "post_expert_norm_eps", None) is None
        and bool(getattr(layer, "_block_m_from_mean_tokens", False))
        and getattr(layer, "num_experts", None) in (392, 400)
        and (getattr(layer, "top_k", None), getattr(layer, "max_num_tokens", None))
        == (6, 8192)
        and (
            getattr(layer, "hidden_size", None),
            getattr(layer, "intermediate_size", None),
        )
        == (5120, 2304)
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
class PackedTransfer:
    """Whole resident layers sharing one layer's receive buffer."""

    end: int
    rows: dict[int, tuple[list[int], list[int]]]
    sends: list[tuple[int, int, int, int]]
    """(layer, local source row, destination rank, buffer row)."""
    has_transfers: bool = False


def plan_packed_transfer(
    old_map: torch.Tensor,
    new_map: torch.Tensor,
    start: int,
    rank: int,
    num_local: int,
    *,
    num_ranks: int | None = None,
    num_logical: int | None = None,
) -> PackedTransfer:
    """Pack the longest layer prefix that fits on every destination rank."""
    old, new = old_map.numpy(), new_map.numpy()
    if old.ndim != 2 or old.shape != new.shape:
        raise ValueError(f"Expected equal 2-D maps, got {old.shape} and {new.shape}")
    num_layers, size = old.shape
    if (
        num_local <= 0
        or size <= 0
        or size % num_local != 0
        or not (0 <= start < num_layers)
    ):
        raise ValueError(
            f"Invalid packed transfer range start={start}, layers={num_layers}, "
            f"size={size}, num_local={num_local}"
        )
    inferred_ranks = size // num_local
    if num_ranks is not None and inferred_ranks != num_ranks:
        raise ValueError(
            f"Packed map width {size} with num_local={num_local} implies "
            f"{inferred_ranks} ranks, expected {num_ranks}"
        )
    ranks = inferred_ranks
    if not (0 <= rank < ranks):
        raise ValueError(f"Rank {rank} out of range for {ranks} ranks")
    bound = size if num_logical is None else num_logical
    if (
        bound <= 0
        or bound > size
        or old.min(initial=0) < 0
        or old.max(initial=-1) >= bound
        or new.min(initial=0) < 0
        or new.max(initial=-1) >= bound
    ):
        raise ValueError(f"Physical map expert IDs must lie in [0, {bound})")
    positions = np.arange(size)
    hosts = positions // num_local
    slots = [0] * ranks
    plan = PackedTransfer(start, {}, [], False)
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
        local = np.full((ranks, bound), size, dtype=np.int64)
        np.minimum.at(local, (hosts, old[layer]), positions)
        wanted = new[layer, dst]
        src = local[hosts[dst], wanted]
        missing = src == size
        if missing.any():
            src[missing] = local.min(axis=0)[wanted[missing]]
        if (src == size).any():
            raise ValueError(f"Layer {layer} target expert has no resident source")

        # Stage local moves in destination order alongside remote pushes.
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
    assert start < plan.end <= num_layers
    plan.has_transfers = any(slots)
    return plan


@dataclass(slots=True)
class _PackedTransferContext:
    """Cycle-scoped packed SymmMem staging and range publication."""

    resident: "ResidentState"
    ms: "EplbModelState"
    old_map: torch.Tensor
    new_map: torch.Tensor
    active: torch.Tensor
    communicator: SymmMemEplbCommunicator
    plan: PackedTransfer = field(init=False)

    @property
    def last_layer(self) -> int:
        return self.plan.end - 1

    def stage(self, *, layer_idx: int, **_unused: Any) -> TransferMetadata | None:
        self.plan = plan_packed_transfer(
            self.old_map,
            self.new_map,
            layer_idx,
            self.resident.rank,
            self.ms.expert_buffer[0].shape[0],
            num_ranks=self.resident.ranks,
            num_logical=self.resident.num_logical,
        )
        if self.plan.has_transfers:
            self.communicator.execute_packed(
                self.plan.sends, self.ms.model.expert_weights
            )
        return None

    def prepare(
        self,
        ms: "EplbModelState",
        layer: int,
        _physical: torch.Tensor,
        _active: torch.Tensor,
        _transfer_metadata: TransferMetadata | None,
        consumed_event: "CpuGpuEvent",
    ) -> AsyncEplbLayerResult:
        last = self.plan.end - 1
        publish = self.resident.prepare_range(
            ms, layer, self.plan.end, self.new_map, self.active, self.plan.rows
        )
        return AsyncEplbLayerResult(
            layer_idx=last,
            new_physical_to_logical_map=self.new_map[last],
            transfer_metadata=None,
            consumed_event=consumed_event,
            publish=publish,
        )


def init_resident_weights(
    model: "MixtureOfExperts", ranks_or_config: "int | VllmConfig"
) -> torch.Tensor:
    """Load contiguous primaries followed by weights from the next rank."""
    replay_start: int | None = None
    if isinstance(ranks_or_config, int):
        ranks = ranks_or_config
    else:
        inner = getattr(model, "model", None)
        if (
            inner is None
            or not getattr(inner, "use_native_mega_moe", False)
            or ranks_or_config.speculative_config is not None
        ):
            raise ValueError("Resident EPLB needs native MegaMoE without a draft")
        ranks = ranks_or_config.parallel_config.data_parallel_size
        replay_start = inner.decoder_replay_start
    width, extra = divmod(model.num_logical_experts, ranks)
    capacity = model.num_local_physical_experts
    r = torch.arange(ranks, device="cpu")
    starts = r * width + r.clamp(max=extra)
    slots = starts[:, None] + torch.arange(capacity, device="cpu")
    slots %= model.num_logical_experts
    for layer in model.moe_layers:
        layer.resident_local_experts = slots[layer.experts_start_idx // capacity]
        if replay_start is not None:
            layer.eplb_protect_tail = layer.layer_id >= replay_start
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
        slots = getattr(model, "resident_initial", None)
        if slots is None or not all(
            hasattr(layer, "eplb_protect_tail") for layer in layers
        ):
            raise ValueError("Resident EPLB requires DeepSeek-V4.1 with native MegaMoE")
        if self.max_splits > self.num_logical:
            raise ValueError("Resident EPLB allows at most one spare per expert")

        self.primary = torch.from_numpy(
            primary_mask(self.num_logical, model.num_physical_experts, ranks)
        )
        self.host_map = slots.repeat(len(layers), 1)
        self.active_slot_mask = self.primary.repeat(len(layers), 1)
        self.protect = tuple(layer.eplb_protect_tail for layer in layers)
        self.lag0: tuple[bool, ...] = (False,) * len(layers)
        self.full_routes = 0
        self._pack_transfers = False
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
            physical.masked_fill(~active, -1), self.num_logical, max_replicas=2
        )

    def _split_cfg(self, inverse: torch.Tensor) -> torch.Tensor:
        # Keep hash routing in physical order. Only Lag-0 needs primary first.
        swap = (inverse[:, 1] >= 0) & ~self.primary[inverse[:, 0]]
        pairs = torch.where(swap[:, None], inverse.flip(1), inverse)
        return self.pack(
            pairs, self.ranks, self.rank, self.max_splits, min_tile_gain=_MIN_TILE_GAIN
        )

    def bind_split_routes(
        self, model: "MixtureOfExperts", inverse: torch.Tensor, load: torch.Tensor
    ) -> torch.Tensor | None:
        if (self.ranks, self.num_logical) != (8, 384) or self.max_splits not in (8, 16):
            return None
        pack = get_split_route_packer()
        if pack is None or "min_tile_gain" not in signature(pack).parameters:
            return None
        self.pack = pack
        bound = [False] * len(self.protect)
        full_routes = 0
        for i, layer in enumerate(model.moe_layers):
            if self.protect[i] or not supports_split_route(layer):
                continue
            state = layer.eplb_state
            assert state is not None
            cfg = self._split_cfg(inverse[i])
            state.split_route_cfg = cfg.to(load.device)
            bound[i] = True
            state.split_recv_stats = load[i].view(self.ranks, -1)[self.rank]
            full_routes = self.ranks * layer.top_k * layer.max_num_tokens
        self.lag0 = tuple(bound)
        self.full_routes = full_routes
        return load if any(bound) else None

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
        )

    def warmup(self, solve: Callable) -> None:
        """Compile the conservative and bound planners before serving."""
        idx = self.lag0.index(True) if any(self.lag0) else 0
        layer = slice(idx, idx + 1)
        mask = self.active_slot_mask[layer]
        topology = mask.size(1), 1, 1, self.ranks

        def run(steps: int, routes: int) -> None:
            x = torch.zeros(steps, 1, self.num_logical, dtype=torch.int32, device="cpu")
            x[:, 0, 0] = routes
            stats = ResidentStats(
                x,
                *topology,
                mask,
                self.plan_m[layer],
                self.protect[layer],
                self.lag0[layer],
                self.full_routes,
            )
            solve(stats, self.host_map[layer])

        run(1, 0)
        if self.lag0[idx] and self.full_routes > 0:
            run(_MIN_FULL_STEPS, self.full_routes)

    def enable_packed_transfers(self, communicator: object | None = None) -> None:
        self._pack_transfers = communicator is None or isinstance(
            communicator, SymmMemEplbCommunicator
        )

    def unpack_rebalance(
        self,
        ms: "EplbModelState",
        old_map: torch.Tensor,
        raw_output: torch.Tensor,
        *,
        is_profile: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, _PackedTransferContext | None]:
        """Split ``[L, 2P]`` policy output into maps, mask and optional packer."""
        if (
            old_map.ndim != 2
            or raw_output.ndim != 2
            or raw_output.shape != (old_map.shape[0], 2 * old_map.shape[1])
        ):
            raise ValueError(
                f"Invalid resident rebalance output shape {tuple(raw_output.shape)}"
            )
        new_map, mask = raw_output.chunk(2, dim=1)
        active = mask.bool()
        packed = self.packed_transfer(
            ms, old_map, new_map, active, is_profile=is_profile
        )
        return new_map, active, packed

    def packed_transfer(
        self,
        ms: "EplbModelState",
        old_map: torch.Tensor,
        new_map: torch.Tensor,
        active: torch.Tensor,
        *,
        is_profile: bool,
    ) -> _PackedTransferContext | None:
        if not (
            self._pack_transfers
            and not is_profile
            and isinstance(ms.communicator, SymmMemEplbCommunicator)
            and len(ms.expert_buffer) > 0
        ):
            return None
        num_local = ms.expert_buffer[0].shape[0]
        if (
            old_map.ndim != 2
            or old_map.shape != new_map.shape
            or old_map.shape != active.shape
            or num_local <= 0
            or num_local * self.ranks != old_map.shape[1]
        ):
            raise ValueError(
                f"Invalid packed transfer dimensions: old={tuple(old_map.shape)}, "
                f"new={tuple(new_map.shape)}, active={tuple(active.shape)}, "
                f"num_local={num_local}, ranks={self.ranks}"
            )
        if (
            old_map.numel() == 0
            or int(old_map.min().item()) < 0
            or int(old_map.max().item()) >= self.num_logical
            or int(new_map.min().item()) < 0
            or int(new_map.max().item()) >= self.num_logical
        ):
            raise ValueError(
                f"Packed physical map expert IDs must lie in [0, {self.num_logical})"
            )
        return _PackedTransferContext(
            self, ms, old_map, new_map, active, ms.communicator
        )

    def prepare(
        self,
        ms: "EplbModelState",
        layer: int,
        physical: torch.Tensor,
        active: torch.Tensor,
        transfer_metadata: TransferMetadata | None = None,
        consumed_event: "CpuGpuEvent | None" = None,
    ) -> AsyncEplbLayerResult:
        """Stage routes on the worker even when only the active mask changes."""
        from .eplb_utils import CpuGpuEvent

        inverse, counts = self.maps(physical, active)
        state = ms.model.moe_layers[layer].eplb_state
        assert state is not None
        dst = state.split_route_cfg
        if dst is not None:
            cfg = self._split_cfg(inverse)
            if PIN_MEMORY:
                cfg = cfg.pin_memory()
        new_indices = physical.numpy() if transfer_metadata is not None else None
        if PIN_MEMORY:
            physical = physical.pin_memory()
            inverse, counts = inverse.pin_memory(), counts.pin_memory()

        def publish() -> None:
            if transfer_metadata is not None:
                assert new_indices is not None
                move_from_buffer(
                    expert_weights=ms.model.expert_weights[layer],
                    expert_weights_buffers=ms.expert_buffer,
                    transfer_metadata=transfer_metadata,
                    new_indices=new_indices,
                    ep_rank=self.rank,
                )
            self.host_map[layer].copy_(physical)
            self.active_slot_mask[layer].copy_(active)
            ms.physical_to_logical_map[layer].copy_(physical, non_blocking=True)
            ms.logical_to_physical_map[layer].copy_(inverse, non_blocking=True)
            ms.logical_replica_count[layer].copy_(counts, non_blocking=True)
            if dst is not None:
                dst.copy_(cfg, non_blocking=True)

        return AsyncEplbLayerResult(
            layer_idx=layer,
            new_physical_to_logical_map=physical,
            transfer_metadata=transfer_metadata,
            consumed_event=consumed_event or CpuGpuEvent(),
            publish=publish,
        )

    def prepare_range(
        self,
        ms: "EplbModelState",
        start: int,
        end: int,
        mapping: torch.Tensor,
        active: torch.Tensor,
        rows: dict[int, tuple[list[int], list[int]]],
    ) -> Callable[[], None]:
        """Stage a packed range so weights copy back before any route updates."""
        span = slice(start, end)
        physical, mask = mapping[span], active[span]
        inverse, counts = self.maps(physical, mask)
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
            for layer, (dst_rows, src_rows) in rows.items():
                copy_rows(
                    ms.model.expert_weights[layer],
                    dst_rows,
                    ms.expert_buffer,
                    src_rows,
                )
            self.host_map[span].copy_(physical)
            self.active_slot_mask[span].copy_(mask)
            ms.physical_to_logical_map[span].copy_(physical, non_blocking=True)
            ms.logical_to_physical_map[span].copy_(inverse, non_blocking=True)
            ms.logical_replica_count[span].copy_(counts, non_blocking=True)
            for dst, cfg in cfgs:
                dst.copy_(cfg, non_blocking=True)

        return publish
