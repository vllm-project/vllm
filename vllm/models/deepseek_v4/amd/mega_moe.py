# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER MegaMoE experts (fused dispatch, MXFP4 GEMMs, combine) for DeepSeek V4."""

import dataclasses
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.config.quantization import quant_key_name
from vllm.distributed import get_ep_group
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.eplb_triton import eplb_map_and_record
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    resolve_default_moe_activation_key,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.online.base import (
    ONLINE_SHARED_EXPERT_QUANTIZERS,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2, prev_power_of_2
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)


def on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942 as _rocm_on_gfx942

    return _rocm_on_gfx942()


@triton.jit
def _append_shared_expert_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    out_ids_ptr,
    out_weights_ptr,
    num_tokens,
    shared_expert_id,
    TOPK: tl.constexpr,
    ROUTED_PER_RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < num_tokens
    for k in tl.static_range(TOPK):
        e = tl.load(topk_ids_ptr + rows * TOPK + k, mask=mask, other=0)
        w = tl.load(topk_weights_ptr + rows * TOPK + k, mask=mask, other=0.0)
        e = tl.where(e >= 0, e + e // ROUTED_PER_RANK, e)
        tl.store(out_ids_ptr + rows * (TOPK + 1) + k, e, mask=mask)
        tl.store(out_weights_ptr + rows * (TOPK + 1) + k, w, mask=mask)
    tl.store(
        out_ids_ptr + rows * (TOPK + 1) + TOPK,
        tl.zeros_like(rows) + shared_expert_id,
        mask=mask,
    )
    tl.store(
        out_weights_ptr + rows * (TOPK + 1) + TOPK,
        tl.full([BLOCK_M], 1.0, tl.float32),
        mask=mask,
    )


@triton.jit
def _eplb_place_experts_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    out_ids_ptr,
    out_weights_ptr,
    num_tokens,
    logical_to_physical,
    replica_count,
    num_logical,
    map_stride,
    expert_load,
    num_physical,
    record_enabled,
    num_unpadded_tokens,
    shared_expert_id,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    ROUTED_PER_RANK: tl.constexpr,
    FUSE_SHARED: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """EPLB replica mapping and load recording, plus the shared-expert route
    of `_append_shared_expert_kernel` when `FUSE_SHARED`, in one launch."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    ks = tl.arange(0, TOPK_P2)
    row_mask = rows < num_tokens
    mask = row_mask[:, None] & (ks[None, :] < TOPK)
    out_k = TOPK + FUSE_SHARED
    # Map all routes of a row in one [BLOCK_M, TOPK_P2] tile so their dependent
    # loads (id -> replica count -> map) overlap; decode has few row blocks.
    e = tl.load(topk_ids_ptr + rows[:, None] * TOPK + ks[None, :], mask=mask, other=-1)
    p = eplb_map_and_record(
        e,
        rows[:, None],
        mask,
        logical_to_physical,
        replica_count,
        num_logical,
        map_stride,
        expert_load,
        num_physical,
        record_enabled,
        num_unpadded_tokens,
    )
    if FUSE_SHARED:
        p = tl.where(p >= 0, p + p // ROUTED_PER_RANK, p)
        w = tl.load(
            topk_weights_ptr + rows[:, None] * TOPK + ks[None, :], mask=mask, other=0.0
        )
        tl.store(out_weights_ptr + rows[:, None] * out_k + ks[None, :], w, mask=mask)
        tl.store(
            out_ids_ptr + rows * out_k + TOPK,
            tl.zeros_like(rows) + shared_expert_id,
            mask=row_mask,
        )
        tl.store(
            out_weights_ptr + rows * out_k + TOPK,
            tl.full([BLOCK_M], 1.0, tl.float32),
            mask=row_mask,
        )
    tl.store(out_ids_ptr + rows[:, None] * out_k + ks[None, :], p, mask=mask)


# MegaMoEV2 quant of each supported MoE activation key; weights are MXFP4.
_MEGA_MOE_QUANTS = {kMxfp8Dynamic: "a8w4", kMxfp4Dynamic: "a4w4"}


# AITER's tuned MegaMoE profile for DeepSeek-V4.1-Flash on EP8 is keyed on 48
# experts per rank; one replica slot per rank (49, or 50 with the fused shared
# expert slot) runs the same tuning.
_AITER_PROFILE = "v41_flash_ep8"
_AITER_PROFILE_EPR = (49, 50)


def _register_aiter_profile(experts_per_rank: int, hidden: int, inter: int) -> bool:
    """Give MegaMoE's replica-slot geometry (49 or 50 experts per rank) AITER's
    tuned EP8 profile of DeepSeek-V4.1-Flash, which AITER keys on 48 experts
    per rank only. Runs before the MegaMoE runtimes are built; a no-op for
    other geometries or an AITER that already matches (ROCm/aiter#8453 adds
    49 to the profile; drop this once the pinned AITER has it)."""
    if experts_per_rank not in _AITER_PROFILE_EPR:
        return False
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as mc

    if not hasattr(mc, "_match_network") or not hasattr(mc, "_NETWORKS"):
        logger.warning(
            "MegaMoE: this AITER has no profile table to extend; %d experts per "
            "rank run AITER's untuned MegaMoE configs",
            experts_per_rank,
        )
        return False
    if mc._match_network(experts_per_rank, hidden, inter) is not None:
        return False
    base = next((p for p in mc._NETWORKS if p.name == _AITER_PROFILE), None)
    if base is None or (base.model_dim, base.inter_dim) != (hidden, inter):
        return False
    mc._NETWORKS = mc._NETWORKS + (
        dataclasses.replace(
            base,
            name=f"{_AITER_PROFILE}_e{experts_per_rank}",
            experts_per_rank=experts_per_rank,
            family_experts_per_rank=(),
        ),
    )
    mc.build_mega_moe_bundle_plan.cache_clear()
    logger.info(
        "MegaMoE: AITER profile %s registered for %d experts per rank",
        _AITER_PROFILE,
        experts_per_rank,
    )
    return True


def _validate_gfx942_mega_moe_config(
    *,
    ep_size: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    quant: str = "a8w4",
) -> None:
    if quant != "a8w4":
        raise NotImplementedError(
            "AITER MegaMoE on gfx942 only supports mxfp8 activations (a8w4), "
            f"got {quant!r}."
        )
    from aiter.ops.flydsl.kernels.mega_moe_gfx942.protocol import (
        EP_SIZES,
        layer_takes,
    )

    if (
        ep_size in EP_SIZES
        and experts % ep_size == 0
        and layer_takes(model_dim, inter_dim, experts, topk)
    ):
        return
    raise NotImplementedError(
        "AITER MegaMoE on gfx942 requires EP4 or EP8 and a layer geometry "
        "supported by MegaMoEGfx942; got "
        f"ep_size={ep_size}, model_dim={model_dim}, inter_dim={inter_dim}, "
        f"experts={experts}, topk={topk}. Use a supported configuration or "
        "the auto MoE backend."
    )


class DeepseekV4AiterMegaMoEExperts(nn.Module):
    # MegaMoEV2 owns large symmetric-heap buffers, so every layer shares one
    # instance and passes its own weights per call.
    _runtime_cache: dict[tuple, Any] = {}
    # DeepSeek-V4.1 amd_kernels route `fused_ep8` (akr_experts), set at load
    akr: Any = None
    # Distinct large-input protocol slot per layer sharing one runtime. Layers
    # with the same runtime shape (num_experts, top_k, hidden, inter, swiglu)
    # share a `MegaMoEV2`, so slots are counted per shape, not globally: an
    # MTP/DSpark drafter has its own runtime shape and must not inflate the
    # target's `large_m_state_slots` (which would push the large-input route
    # arena over budget and silently drop the route). Maps shape -> count.
    _layer_slot_counts: dict[tuple, int] = {}

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float | None,
        fuse_shared_expert: bool = False,
        num_logical_experts: int | None = None,
        phys2log: np.ndarray | None = None,
        prefix: str = "",
    ):
        """`num_experts` counts physical routed experts across EP ranks,
        EPLB redundant slots included; `num_logical_experts` the checkpoint's.
        `phys2log`: the logical expert of every physical slot in the EPLB
        initial placement the weights load in; None is the default placement
        (physical `p` holds `p % num_logical`).
        """
        super().__init__()
        ep_group = get_ep_group()
        self.ep_rank = ep_group.rank_in_group
        self.ep_size = ep_group.world_size
        self.num_logical_experts = (
            num_experts if num_logical_experts is None else num_logical_experts
        )
        self.num_routed_local_experts = num_experts // self.ep_size
        self.experts_start_idx = self.ep_rank * self.num_routed_local_experts
        # A fused shared expert is one extra local expert per rank and one
        # extra route per token, to the token's own rank.
        self.fuse_shared_expert = fuse_shared_expert
        self.num_local_experts = self.num_routed_local_experts + fuse_shared_expert
        self.num_experts = self.num_local_experts * self.ep_size
        self.routed_top_k = top_k
        self.top_k = top_k + fuse_shared_expert
        self.shared_expert_id = (
            self.ep_rank * self.num_local_experts + self.num_routed_local_experts
        )
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.swiglu_limit = swiglu_limit or 0.0
        from vllm.compilation.backends import model_tag

        # The model tag is the only target/draft signal at construction: a
        # speculative draft is built with the target's VllmConfig (its
        # `quantization_config` included, and no field marks the draft) under
        # its speculator's tag (`set_model_tag` in v1/worker/gpu/spec_decode),
        # while the target keeps the default "backbone" tag.
        is_target = model_tag == "backbone"
        # MXFP8 activations unless `--quantization-config.moe.activation` says
        # otherwise for the target model; a draft keeps them. MegaMoEV2
        # quantizes its BF16 input itself.
        activation = (
            resolve_default_moe_activation_key(kMxfp8Dynamic)
            if is_target
            else kMxfp8Dynamic
        )
        if activation not in _MEGA_MOE_QUANTS:
            raise ValueError(
                "AITER MegaMoE supports quantization_config.moe.activation "
                f"mxfp8 (default) or mxfp4, got {quant_key_name(activation)}."
            )
        self.quant = _MEGA_MOE_QUANTS[activation]
        logger.info_once(
            "AITER MegaMoE runs %s for the %s.",
            self.quant,
            "target model" if is_target else f"draft model ({model_tag})",
        )
        self.max_num_tokens = next_power_of_2(
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.prefix = prefix
        self.eplb_state = EplbLayerState()
        # This layer's slot within the group of layers that share its runtime
        # shape; the group's running count is also its `large_m_state_slots`.
        key = self._slot_group_key()
        counts = DeepseekV4AiterMegaMoEExperts._layer_slot_counts
        self.layer_slot = counts.get(key, 0)
        counts[key] = self.layer_slot + 1
        self.phys2log = phys2log
        # Keyed on the slots AITER sees, the fused shared expert's included.
        if (
            not on_gfx942()
            and self.num_local_experts != self.num_logical_experts // self.ep_size
        ):
            _register_aiter_profile(
                self.num_local_experts, hidden_size, intermediate_size
            )
        self._count_experts = bool(envs.VLLM_DSV41_EXPERT_COUNTS)

        def make_param(rows: int, cols: int) -> nn.Parameter:
            param = nn.Parameter(
                torch.zeros(self.num_local_experts, rows, cols, dtype=torch.uint8),
                requires_grad=False,
            )
            set_weight_attrs(param, {"weight_loader": self.weight_loader})
            return param

        self.w13_weight = make_param(2 * intermediate_size, hidden_size // 2)
        self.w13_weight_scale = make_param(2 * intermediate_size, hidden_size // 32)
        self.w2_weight = make_param(hidden_size, intermediate_size // 2)
        self.w2_weight_scale = make_param(hidden_size, intermediate_size // 32)
        # Capacities needing a runtime, set by finalize_weights(); runtimes
        # are built lazily, see `_ensure_runtimes`.
        self._capacities: list[int] = []
        # (max_tok_per_rank, runtime), ascending by capacity.
        self._runtimes: list[tuple[int, Any]] = []

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        local_expert_ids = self._map_global_expert_id(expert_id)
        if not local_expert_ids:
            return False if return_success else None
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unsupported expert shard id: {shard_id}")
        for local_expert_id in local_expert_ids:
            expert_data = param.data[local_expert_id]
            if shard_id != "w2":
                shard_offset = 0 if shard_id == "w1" else self.intermediate_size
                expert_data = expert_data.narrow(
                    0, shard_offset, self.intermediate_size
                )
            expert_data.copy_(loaded_weight.view(torch.uint8))
        return True if return_success else None

    def _map_global_expert_id(self, expert_id: int) -> list[int]:
        """Local slots that logical expert `expert_id` occupies on this rank."""
        state = self.eplb_state
        if (
            state.logical_to_physical_map is not None
            and state.logical_replica_count is not None
        ):
            cached = getattr(self, "_reload_log2local", None)
            if cached is None:
                mapping = state.logical_to_physical_map.cpu()
                counts = state.logical_replica_count.cpu()
                start = self.experts_start_idx
                end = start + self.num_routed_local_experts
                cached = [
                    [
                        p - start
                        for p in mapping[e, : int(counts[e])].tolist()
                        if start <= p < end
                    ]
                    for e in range(self.num_logical_experts)
                ]
                self._reload_log2local = cached
            return cached[expert_id]
        start = self.experts_start_idx
        return [
            p - start
            for p in range(start, start + self.num_routed_local_experts)
            if (
                self.phys2log[p]
                if self.phys2log is not None
                else p % self.num_logical_experts
            )
            == expert_id
        ]

    def load_shared_expert(self, shared_experts: nn.Module) -> None:
        quantize = ONLINE_SHARED_EXPERT_QUANTIZERS[kMxfp4Static]
        slot = self.num_routed_local_experts
        for linear, weight, weight_scale in (
            (shared_experts.gate_up_proj, self.w13_weight, self.w13_weight_scale),
            (shared_experts.down_proj, self.w2_weight, self.w2_weight_scale),
        ):
            packed, scale = quantize(
                get_and_maybe_dequant_weights(linear, torch.bfloat16)
            )
            weight.data[slot].copy_(packed.view(torch.uint8))
            weight_scale.data[slot].copy_(scale.view(torch.uint8))

    def finalize_weights(self) -> None:
        """Shuffle the checkpoint-layout weights for the kernels; reruns after
        every weight update."""
        self._reload_log2local = None
        n = self.num_local_experts
        gfx942 = on_gfx942()
        if gfx942:
            if self._capacities:
                raise NotImplementedError(
                    "Reloading weights is not supported with MegaMoEGfx942."
                )
            _validate_gfx942_mega_moe_config(
                ep_size=self.ep_size,
                model_dim=self.hidden_size,
                inter_dim=self.intermediate_size,
                experts=self.num_experts,
                topk=self.top_k,
                quant=self.quant,
            )
        for name, is_w13, k_dim in (
            ("w13_weight", True, self.hidden_size),
            ("w2_weight", False, self.intermediate_size),
        ):
            gate_up = is_w13 and not gfx942
            weight = getattr(self, name).data
            replace_parameter(
                self, name, rocm_aiter_ops.shuffle_weight_a16w4(weight, 16, gate_up)
            )
            scale = getattr(self, f"{name}_scale").data
            replace_parameter(
                self,
                f"{name}_scale",
                rocm_aiter_ops.shuffle_scale_a16w4(
                    scale.view(-1, k_dim // 32), n, gate_up
                ),
            )
        if gfx942:
            from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

            w1, w1_s, w2, w2_s = MegaMoEGfx942.prepare_weights(
                self.w13_weight.data,
                self.w13_weight_scale.data,
                self.w2_weight.data,
                self.w2_weight_scale.data,
            )
            replace_parameter(self, "w13_weight", w1)
            replace_parameter(self, "w13_weight_scale", w1_s)
            replace_parameter(self, "w2_weight", w2)
            replace_parameter(self, "w2_weight_scale", w2_s)
            # MegaMoEGfx942 holds small_M, main, and hybrid in one instance.
            self._capacities = [self.max_num_tokens]
            return
        if self._capacities:
            return
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            FIXED_SLOT_MAX_MTPR,
        )

        # MegaMoEV2 takes fixed-slot dispatch up to FIXED_SLOT_MAX_MTPR (255 by
        # default, raised via AITER_MEGA_FIXED_SLOT_MAX_MTPR); max_tok_per_rank
        # must also be a power of two.
        fixed_slot_max_tokens = prev_power_of_2(FIXED_SLOT_MAX_MTPR)
        capacities = [self.max_num_tokens]
        if self.max_num_tokens > fixed_slot_max_tokens and self._uses_fixed_slot(
            fixed_slot_max_tokens
        ):
            capacities.insert(0, fixed_slot_max_tokens)
        self._capacities = capacities

    def _uses_fixed_slot(self, max_tok_per_rank: int) -> bool:
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            build_mega_moe_bundle_plan,
        )

        return build_mega_moe_bundle_plan(
            max_tok_per_rank,
            a_dtype="fp4" if self.quant == "a4w4" else "fp8",
            experts_per_rank=self.num_local_experts,
            model_dim=self.hidden_size,
            inter_dim=self.intermediate_size,
            world_size=self.ep_size,
        ).fixed_slot_dispatch

    def _slot_group_key(self) -> tuple:
        """The runtime shape that layers sharing one `MegaMoEV2` have in common
        (part of `get_runtime`'s cache key). Used to count slots per runtime,
        so a drafter's distinct shape does not inflate the target's
        `large_m_state_slots`."""
        return (
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            self.swiglu_limit,
            self.quant,
        )

    def get_runtime(self, max_tok_per_rank: int) -> Any:
        key = (
            id(get_ep_group().cpu_group),
            torch.accelerator.current_device_index(),
            max_tok_per_rank,
            *self._slot_group_key(),
        )
        runtime = self._runtime_cache.get(key)
        if runtime is None:
            kwargs: dict[str, Any] = dict(
                rank=self.ep_rank,
                world_size=self.ep_size,
                model_dim=self.hidden_size,
                inter_dim=self.intermediate_size,
                experts=self.num_experts,
                topk=self.top_k,
                quant=self.quant,
                w1=self.w13_weight,
                w1_scale=self.w13_weight_scale,
                w2=self.w2_weight,
                w2_scale=self.w2_weight_scale,
                max_tok_per_rank=max_tok_per_rank,
                swiglu_limit=self.swiglu_limit,
            )
            if on_gfx942():
                from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
                    FIXED_SLOT_MAX_MTPR,
                )
                from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

                kwargs["small_m_mtprs"] = (
                    min(max_tok_per_rank, prev_power_of_2(FIXED_SLOT_MAX_MTPR)),
                )
                runtime = MegaMoEGfx942(**kwargs)
            else:
                from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

                # Builds the fused routes; see _ensure_runtimes for why
                # large_m_state_slots is read here, not per layer. Counted only
                # over layers that share this runtime shape (not a global count),
                # so a drafter's layers don't inflate it and drop the route.
                kwargs["routed"] = True
                kwargs["large_m_state_slots"] = max(
                    self._layer_slot_counts.get(self._slot_group_key(), 1), 1
                )
                runtime = MegaMoEV2(**kwargs)
            self._runtime_cache[key] = runtime
        return runtime

    def _ensure_runtimes(self) -> None:
        """Build this layer's runtimes from `self._capacities`, once.

        Not built eagerly in `finalize_weights()`: an MTP/DSpark drafter's
        MoE layers claim their large-input slot only after the target's
        `finalize_weights()` runs, so `large_m_state_slots` would undercount
        them. Deferred to first use instead, once every sharing layer exists.
        """
        if not self._runtimes:
            self._runtimes = [(c, self.get_runtime(c)) for c in self._capacities]

    def select_runtime(self, num_tokens: int) -> tuple[Any, int | None]:
        """Return the runtime and the EP-wide max rows of this call, or None
        when the DP group's row counts are unknown."""
        self._ensure_runtimes()
        # Dispatch is collective, so every EP rank must pick the same runtime.
        max_tokens = None
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                num_tokens = max(
                    num_tokens, int(dp_metadata.num_tokens_across_dp_cpu.max())
                )
                max_tokens = num_tokens
        for max_tok_per_rank, runtime in self._runtimes:
            if num_tokens <= max_tok_per_rank:
                return runtime, max_tokens
        raise ValueError(
            f"{num_tokens} tokens exceeds MegaMoE capacity {self.max_num_tokens}"
        )

    def set_eplb_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.eplb_state.set_layer_state(
            moe_layer_idx,
            expert_load_view,
            logical_to_physical_map,
            logical_replica_count,
        )

    def get_expert_weights(self) -> list[torch.Tensor]:
        """Routed-expert views EPLB migrates in place.

        AITER's MXFP4 shuffles keep each expert's bytes contiguous, so an
        expert-major view moves a whole expert; the fused shared slot is left
        out since it is not an EPLB expert. On gfx942, `prepare_weights()`
        packs 1-D `fd2` scales as `[all experts' delta bytes | all experts'
        int32 tail exponents]`, so those two regions are exposed separately.
        """
        views = []
        for prefix in ("w13", "w2"):
            weight = getattr(self, f"{prefix}_weight")
            scale = getattr(self, f"{prefix}_weight_scale")
            assert weight.is_contiguous(), (
                f"MegaMoE EPLB {prefix}_weight is not contiguous"
            )
            assert scale.is_contiguous(), (
                f"MegaMoE EPLB {prefix}_weight_scale is not contiguous"
            )
            views.append(weight.view(self.num_local_experts, -1))
            if scale.ndim == 1:
                delta_nbytes = weight.numel() // 16
                tail_nbytes = weight.shape[0] * weight.shape[1] * 4
                assert scale.numel() == delta_nbytes + tail_nbytes
                views.extend(
                    (
                        scale[:delta_nbytes].view(self.num_local_experts, -1),
                        scale[delta_nbytes:]
                        .view(torch.int32)
                        .view(self.num_local_experts, -1),
                    )
                )
            else:
                views.append(scale.view(self.num_local_experts, -1))
        return [view[: self.num_routed_local_experts] for view in views]

    def update_expert_map(self) -> None:
        pass

    @property
    def layer_id(self) -> int:
        return extract_layer_index(self.prefix)

    def place_experts(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map logical routes to EPLB physical replicas, record their load and,
        with a fused shared expert, move to the per-rank (routed + shared)
        layout and append the shared route."""
        state = self.eplb_state
        mapping = state.logical_to_physical_map
        assert mapping is not None
        assert state.logical_replica_count is not None
        assert state.expert_load_view is not None
        assert state.should_record_tensor is not None
        unpadded = state.num_unpadded_tokens_tensors
        num_tokens = topk_ids.shape[0]
        out_k = self.top_k
        out_ids = torch.empty(
            (num_tokens, out_k), dtype=topk_ids.dtype, device=topk_ids.device
        )
        if self.fuse_shared_expert:
            out_weights = torch.empty(
                (num_tokens, out_k), dtype=torch.float32, device=topk_ids.device
            )
        else:
            out_weights = topk_weights
        if num_tokens:
            block_m = 64
            _eplb_place_experts_kernel[(triton.cdiv(num_tokens, block_m),)](
                topk_ids.contiguous(),
                topk_weights.to(torch.float32).contiguous()
                if self.fuse_shared_expert
                else topk_weights,
                out_ids,
                out_weights,
                num_tokens,
                mapping,
                state.logical_replica_count,
                mapping.shape[0],
                mapping.stride(0),
                state.expert_load_view,
                state.expert_load_view.numel(),
                state.should_record_tensor,
                None if unpadded is None else unpadded[dbo_current_ubatch_id()],
                self.shared_expert_id,
                TOPK=self.routed_top_k,
                TOPK_P2=triton.next_power_of_2(self.routed_top_k),
                ROUTED_PER_RANK=self.num_routed_local_experts,
                FUSE_SHARED=int(self.fuse_shared_expert),
                BLOCK_M=block_m,
            )
        return out_weights, out_ids

    @staticmethod
    def route_hint(runtime: Any, max_tokens: int | None) -> dict[str, Any]:
        """forward() kwargs that let MegaMoEV2 pick its staged, small-input or
        large-input route. Every rank passes the same hint, so every rank takes
        the same route; the large-input route is never graph-captured."""
        if max_tokens is None:
            return {}
        if torch.cuda.is_current_stream_capturing() and (
            max_tokens > runtime.small_m_mtpr
        ):
            return {}
        return {"max_tokens": max_tokens}

    def append_shared_expert(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Remap routed ids to the per-rank (routed + shared) layout and append
        a weight-1.0 route to this rank's shared slot."""
        num_tokens = topk_ids.shape[0]
        out_ids = torch.empty(
            (num_tokens, self.top_k), dtype=topk_ids.dtype, device=topk_ids.device
        )
        out_weights = torch.empty(
            (num_tokens, self.top_k), dtype=torch.float32, device=topk_ids.device
        )
        if num_tokens:
            block_m = 64
            _append_shared_expert_kernel[(triton.cdiv(num_tokens, block_m),)](
                topk_ids.contiguous(),
                topk_weights.to(torch.float32).contiguous(),
                out_ids,
                out_weights,
                num_tokens,
                self.shared_expert_id,
                TOPK=self.routed_top_k,
                ROUTED_PER_RANK=self.num_routed_local_experts,
                BLOCK_M=block_m,
            )
        return out_weights, out_ids

    def router_eplb_args(self) -> tuple | None:
        """The EPLB tables for a router that maps its routes to physical
        replicas and records their load itself, or None when `place_experts`
        has to (no EPLB, a fused shared expert slot, or logical-id counting)."""
        state = self.eplb_state
        if (
            state.logical_to_physical_map is None
            or self.fuse_shared_expert
            or self._count_experts
        ):
            return None
        unpadded = state.num_unpadded_tokens_tensors
        return (
            state.logical_to_physical_map,
            state.logical_replica_count,
            state.expert_load_view,
            state.should_record_tensor,
            None if unpadded is None else unpadded[dbo_current_ubatch_id()],
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        x_quant: QuantizedActivation | None = None,
        placed: bool = False,
    ) -> torch.Tensor:
        """`placed`: `topk_ids` are already EPLB physical slots (the router
        applied `router_eplb_args`)."""
        assert self._capacities, "finalize_weights() must run before forward()"
        if self._count_experts:
            from vllm.models.deepseek_v41.amd import expert_counts

            expert_counts.count(self.prefix, self.num_logical_experts, topk_ids)
        if self.eplb_state.logical_to_physical_map is not None:
            if not placed:
                topk_weights, topk_ids = self.place_experts(topk_weights, topk_ids)
        elif self.fuse_shared_expert:
            topk_weights, topk_ids = self.append_shared_expert(topk_weights, topk_ids)
        if self.akr is not None:
            from vllm.models.deepseek_v41.amd import akr_experts

            # amd_kernels route `fused_ep8` (moe.expert_parallel)
            out = akr_experts.forward(
                self, hidden_states, topk_weights, topk_ids, x_quant
            )
            if out is not None:
                return out
        runtime, max_tokens = self.select_runtime(hidden_states.shape[0])
        if on_gfx942():
            runtime.bind_weights(
                self.w13_weight,
                self.w13_weight_scale,
                self.w2_weight,
                self.w2_weight_scale,
            )
        else:
            # MegaMoEV2 reads these per launch; rebind to this layer's experts.
            runtime._s1_w1 = self.w13_weight
            runtime._s1_w1_scale = self.w13_weight_scale
            runtime.w2 = self.w2_weight
            runtime.w2_scale = self.w2_weight_scale
        # A no-op on a build without the large-input route.
        runtime.select_layer_state(self.layer_slot)
        return runtime.forward(
            hidden_states.contiguous(),
            topk_weights,
            topk_ids,
            **self.route_hint(runtime, max_tokens),
        )


DeepseekV4AiterMegaMoEExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]


def finalize_mega_moe_weights(model: nn.Module) -> None:
    for module in list(model.modules()):
        experts = getattr(module, "experts", None)
        if isinstance(experts, DeepseekV4AiterMegaMoEExperts):
            if experts.fuse_shared_expert:
                experts.load_shared_expert(module.shared_experts)
                module.shared_experts = None
            experts.finalize_weights()
