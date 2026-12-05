# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER MegaMoE experts (fused dispatch, MXFP4 GEMMs, combine) for DeepSeek V4."""

import functools
import inspect
from typing import Any

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.eplb_triton import eplb_map_and_record
from vllm.model_executor.layers.quantization.online.base import (
    ONLINE_SHARED_EXPERT_QUANTIZERS,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
    kMxfp4Static,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2, prev_power_of_2
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)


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
    ROUTED_PER_RANK: tl.constexpr,
    FUSE_SHARED: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """EPLB replica mapping and load recording, plus the shared-expert route
    of `_append_shared_expert_kernel` when `FUSE_SHARED`, in one launch."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < num_tokens
    out_k = TOPK + FUSE_SHARED
    for k in tl.static_range(TOPK):
        e = tl.load(topk_ids_ptr + rows * TOPK + k, mask=mask, other=-1)
        p = eplb_map_and_record(
            e,
            rows,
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
            w = tl.load(topk_weights_ptr + rows * TOPK + k, mask=mask, other=0.0)
            tl.store(out_weights_ptr + rows * out_k + k, w, mask=mask)
        tl.store(out_ids_ptr + rows * out_k + k, p, mask=mask)
    if FUSE_SHARED:
        tl.store(
            out_ids_ptr + rows * out_k + TOPK,
            tl.zeros_like(rows) + shared_expert_id,
            mask=mask,
        )
        tl.store(
            out_weights_ptr + rows * out_k + TOPK,
            tl.full([BLOCK_M], 1.0, tl.float32),
            mask=mask,
        )


@functools.cache
def _takes_shared_in(mega_cls: Any) -> bool:
    """Whether MegaMoEV2 computes a shared expert in its routed call
    (forward(shared_in=), ROCm/aiter#8878)."""
    return "shared_in" in inspect.signature(mega_cls.forward).parameters


def _block_scales(linear: nn.Module) -> torch.Tensor | None:
    """The 32 x 32-block E8M0 scales [N / 32, K / 32] of an MXFP8 linear whose
    row-major [N, K / 32] scales repeat each block over its 32 rows, else None."""
    n, k = linear.weight.shape
    scale = linear.weight_scale.data.view(torch.uint8)
    if tuple(scale.shape) != (n, k // 32) or n % 32:
        return None
    blocks = scale[::32].contiguous()
    repeated = blocks.unsqueeze(1).expand(-1, 32, -1)
    if not torch.equal(scale.view(n // 32, 32, -1), repeated):
        return None
    return blocks


def _preshuffled_block_weights(
    linear: nn.Module,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """An MXFP8 linear's E4M3 weight in AITER's (16, 16) preshuffle and its
    32 x 32-block E8M0 scales [N / 32, K / 32], where its kernel keeps both:
    RocmDotScaledMxfp8LinearKernel on AITER's block-scaled GEMM (32 x 32
    checkpoints with tuned rows), or AiterFlyDSLMxfp8LinearKernel (row-major
    [N, K / 32] scales repeating each block). Else (None, None)."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    if isinstance(kernel, RocmDotScaledMxfp8LinearKernel):
        w = getattr(linear, "weight_preshuffled", None)
        n, k = linear.weight.shape
        scale = linear.weight_scale.data
        if w is None or tuple(scale.shape) != (n // 32, k // 32):
            return None, None
        return w, scale.view(torch.uint8).contiguous()
    if isinstance(kernel, AiterFlyDSLMxfp8LinearKernel):
        return linear.weight.data, _block_scales(linear)
    return None, None


def _shared_in_weights(
    mlp: nn.Module, hidden_size: int, intermediate_size: int, swiglu_limit: float
) -> tuple[tuple[torch.Tensor, ...] | None, str | None]:
    """(gate_up, its block scales, down, its block scales) as
    SharedExpertInput reads them: E4M3 in AITER's (16, 16) preshuffle with
    32 x 32-block E8M0 scales. Else (None, why not)."""
    if getattr(mlp, "_gateup_scale", None) is not None:
        return None, "gate_up runs the group-128 FP8 preshuffle GEMM"
    if getattr(mlp.act_fn, "swiglu_limit", 0.0) != swiglu_limit:
        return None, "its SwiGLU clamp differs from the routed experts'"
    weights: list[torch.Tensor] = []
    for linear, shape in (
        (mlp.gate_up_proj, (2 * intermediate_size, hidden_size)),
        (mlp.down_proj, (hidden_size, intermediate_size)),
    ):
        if getattr(linear, "bias", None) is not None:
            return None, f"{linear.prefix} has a bias"
        w = getattr(linear, "weight", None)
        if w is None or w.dtype != torch.float8_e4m3fn or tuple(w.shape) != shape:
            return None, f"{linear.prefix} is not an E4M3 {shape} weight"
        w, blocks = _preshuffled_block_weights(linear)
        if w is None or blocks is None:
            return None, (
                f"{linear.prefix} is not on AITER's preshuffled 32 x 32-block "
                "MXFP8 GEMM"
            )
        weights += [w, blocks]
    return tuple(weights), None


class DeepseekV4AiterMegaMoEExperts(nn.Module):
    # MegaMoEV2 owns large symmetric-heap buffers, so every layer shares one
    # instance and passes its own weights per call.
    _runtime_cache: dict[tuple, Any] = {}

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
        prefix: str = "",
    ):
        """`num_experts` counts physical routed experts across EP ranks,
        EPLB redundant slots included; `num_logical_experts` the checkpoint's.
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
        self.max_num_tokens = next_power_of_2(
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.prefix = prefix
        self.eplb_state = EplbLayerState()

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
        # (max_tok_per_rank, runtime), ascending by capacity.
        self._runtimes: list[tuple[int, Any]] = []
        # The unfused shared expert every routed call hands to MegaMoEV2
        # (attach_shared_in), kept off the module tree, and its weights.
        self.shared_in: tuple[nn.Module, tuple[torch.Tensor, ...]] | None = None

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
        """Local slots that logical expert `expert_id` occupies on this rank
        under EPLB's initial placement (physical `p` holds `p % num_logical`).
        """
        start = self.experts_start_idx
        return [
            p - start
            for p in range(start, start + self.num_routed_local_experts)
            if p % self.num_logical_experts == expert_id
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

    def attach_shared_in(self, mlp: nn.Module) -> str | None:
        """Hand `mlp` to every routed call as MegaMoEV2's shared_in; returns
        why it stays a separate dense expert instead, or None."""
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

        if not _takes_shared_in(MegaMoEV2):
            return "this AITER's MegaMoEV2 has no forward(shared_in=)"
        from aiter.ops.flydsl.kernels.mega_moe.v41_shared_expert import (
            v41_shared_in_layout,
        )

        # AITER computes shared_in in its kernels on these layouts only and
        # runs it dense on every other (the DSpark draft layers among them).
        if not v41_shared_in_layout(
            self.ep_size,
            self.num_local_experts,
            self.hidden_size,
            self.intermediate_size,
        ):
            return "not a DeepSeek-V4.1-Flash main-model MegaMoE layout"
        weights, reason = _shared_in_weights(
            mlp, self.hidden_size, self.intermediate_size, self.swiglu_limit
        )
        if weights is None:
            return reason
        self.shared_in = (mlp, weights)
        return None

    def _shared_input(self, hidden_states: torch.Tensor) -> Any:
        from aiter.ops.flydsl.kernels.mega_moe.weights import SharedExpertInput

        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )
        from vllm.models.deepseek_v4.amd.model import mxfp8_input

        assert self.shared_in is not None
        mlp, (gate_up, gate_up_scale, down, down_scale) = self.shared_in
        rows = hidden_states.shape[0]
        # The mHC seam's MXFP8 copy, which the dense gate_up would read too.
        qa = mxfp8_input(hidden_states)
        if (
            qa is not None
            and qa.quant_key == kMxfp8Dynamic
            and qa.data.shape == hidden_states.shape
        ):
            x_fp8, x_scale = qa.data, qa.scale
        else:
            x_fp8, x_scale = mxfp8_e4m3_quantize(hidden_states)
        return SharedExpertInput(
            x_fp8=x_fp8.contiguous(),
            x_scale=x_scale.view(torch.uint8)
            .reshape(rows, self.hidden_size // 32)
            .contiguous(),
            gate_up=gate_up,
            gate_up_scale=gate_up_scale,
            down=down,
            down_scale=down_scale,
            dense=lambda: mlp(hidden_states),
        )

    def finalize_weights(self) -> None:
        if self._runtimes:
            return
        n = self.num_local_experts
        self.w13_weight.data = rocm_aiter_ops.shuffle_weight_a16w4(
            self.w13_weight.data, 16, True
        )
        self.w13_weight_scale.data = rocm_aiter_ops.shuffle_scale_a16w4(
            self.w13_weight_scale.data.view(-1, self.hidden_size // 32), n, True
        )
        self.w2_weight.data = rocm_aiter_ops.shuffle_weight_a16w4(
            self.w2_weight.data, 16, False
        )
        self.w2_weight_scale.data = rocm_aiter_ops.shuffle_scale_a16w4(
            self.w2_weight_scale.data.view(-1, self.intermediate_size // 32), n, False
        )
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
        self._runtimes = [(c, self.get_runtime(c)) for c in capacities]

    def _uses_fixed_slot(self, max_tok_per_rank: int) -> bool:
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            build_mega_moe_bundle_plan,
        )

        return build_mega_moe_bundle_plan(
            max_tok_per_rank,
            experts_per_rank=self.num_local_experts,
            model_dim=self.hidden_size,
            inter_dim=self.intermediate_size,
            world_size=self.ep_size,
        ).fixed_slot_dispatch

    def get_runtime(self, max_tok_per_rank: int) -> Any:
        key = (
            id(get_ep_group().cpu_group),
            torch.accelerator.current_device_index(),
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            max_tok_per_rank,
            self.swiglu_limit,
        )
        runtime = self._runtime_cache.get(key)
        if runtime is None:
            from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

            runtime = MegaMoEV2(
                rank=self.ep_rank,
                world_size=self.ep_size,
                model_dim=self.hidden_size,
                inter_dim=self.intermediate_size,
                experts=self.num_experts,
                topk=self.top_k,
                quant="a8w4",
                w1=self.w13_weight,
                w1_scale=self.w13_weight_scale,
                w2=self.w2_weight,
                w2_scale=self.w2_weight_scale,
                max_tok_per_rank=max_tok_per_rank,
                swiglu_limit=self.swiglu_limit,
            )
            self._runtime_cache[key] = runtime
        return runtime

    def select_runtime(self, num_tokens: int) -> Any:
        # Dispatch is collective, so every EP rank must pick the same runtime.
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                num_tokens = max(
                    num_tokens, int(dp_metadata.num_tokens_across_dp_cpu.max())
                )
        for max_tok_per_rank, runtime in self._runtimes:
            if num_tokens <= max_tok_per_rank:
                return runtime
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
        out since it is not an EPLB expert.
        """
        views = []
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            param = getattr(self, name)
            assert param.is_contiguous(), f"MegaMoE EPLB {name} is not contiguous"
            views.append(
                param.view(self.num_local_experts, -1)[: self.num_routed_local_experts]
            )
        return views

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
                ROUTED_PER_RANK=self.num_routed_local_experts,
                FUSE_SHARED=int(self.fuse_shared_expert),
                BLOCK_M=block_m,
            )
        return out_weights, out_ids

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

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        assert self._runtimes
        runtime = self.select_runtime(hidden_states.shape[0])
        if self.eplb_state.logical_to_physical_map is not None:
            topk_weights, topk_ids = self.place_experts(topk_weights, topk_ids)
        elif self.fuse_shared_expert:
            topk_weights, topk_ids = self.append_shared_expert(topk_weights, topk_ids)
        # MegaMoEV2 reads these per launch; rebind to this layer's experts.
        runtime._s1_w1 = self.w13_weight
        runtime._s1_w1_scale = self.w13_weight_scale
        runtime.w2 = self.w2_weight
        runtime.w2_scale = self.w2_weight_scale
        extra = {}
        if self.shared_in is not None and hidden_states.shape[0]:
            # routed + shared: in the kernels where AITER can, else dense
            extra["shared_in"] = self._shared_input(hidden_states)
        return runtime.forward(
            hidden_states.contiguous(), topk_weights, topk_ids, **extra
        )


DeepseekV4AiterMegaMoEExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]


def finalize_mega_moe_weights(model: nn.Module) -> None:
    shared_in = 0
    dense: list[str] = []
    for module in list(model.modules()):
        experts = getattr(module, "experts", None)
        if isinstance(experts, DeepseekV4AiterMegaMoEExperts):
            if experts.fuse_shared_expert:
                experts.load_shared_expert(module.shared_experts)
                module.shared_experts = None
            elif (
                envs.VLLM_ROCM_AITER_MEGA_MOE_SHARED_IN
                and getattr(module, "shared_experts", None) is not None
                and experts.shared_in is None
            ):
                reason = experts.attach_shared_in(module.shared_experts)
                if reason is None:
                    shared_in += 1
                else:
                    dense.append(reason)
            experts.finalize_weights()
    if envs.VLLM_ROCM_AITER_MEGA_MOE_SHARED_IN:
        logger.info(
            "AITER MegaMoE shared_in: the shared expert goes to the routed call "
            "on %d layers, stays dense on %d%s",
            shared_in,
            len(dense),
            f" (first: {dense[0]})" if dense else "",
        )
