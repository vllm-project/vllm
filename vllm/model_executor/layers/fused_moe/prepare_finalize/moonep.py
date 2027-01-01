# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoonEP (https://github.com/MoonshotAI/MoonEP) prepare/finalize.

BF16 correctness-first proof of concept on top of vLLM's modular kernel
interface.

MoonEP differs from DeepEP-style backends in two ways that shape this
integration:

- `dispatch` returns tokens already grouped by expert *row* (a fixed
  `[NvS, H]` layout with `NvS = S x K` real slots plus padding) together
  with a `cu_seqlens[E+B]` segment table and an opaque `plan`. There is
  no per-token topk id tensor after dispatch; the expert compute must be a
  grouped GEMM over `cu_seqlens` segments.
- Rows `[E, E+B)` of the weight/segment space are dynamic redundant-expert
  prefetch slots. `plan.experts_to_copy` names the source expert of each
  slot and `Buffer.prefetch_weight` must run between dispatch and expert
  compute.

PoC limitations:
- BF16 / unquantized only, eager only.
- Expert weights are replicated in global-expert order on every rank
  (memory-heavy). Production Kimi-K3 serving requires sharded
  symmetric-memory expert ownership, where rows `[0, E)` physically alias
  each home rank's parameter memory.
- The default path applies route weights in the experts. A backend with
  weighted combine can instead keep FP32 weights on the source rank.
  Both paths require `TopKWeightAndReduceNoOP`.
"""

import inspect
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.v1.worker.ubatching import dbo_enabled

MOONEP_DEFAULT_NUM_PREFETCH_SLOTS = 4
MOONEP_DEFAULT_TOKEN_PADDING = 128
MOONEP_DEFAULT_NUM_SMS = 32
# MoonEP's weight-prefetch kernel tiles hidden and intermediate dims by 128.
MOONEP_WEIGHT_TILE = 128


class MoonEPWeightedCombineMetadata(mk.ExpertTokensMetadata):
    """Defer per-route weighting to source-side FP32 combine."""

    __slots__ = ()


class MoonEPExpertWeightLayout(NamedTuple):
    """Contiguous BF16 expert weights in MoonEP `[E+B, ...]` layout.

    Rows `[0, E)` hold expert weights in global expert order; rows
    `[E, E+B)` are mutable prefetch slots filled by
    `Buffer.prefetch_weight`.

    The prefetch slots never need re-zeroing between calls: the planner
    marks unused slots with `-1` in `plan.experts_to_copy` (skipped by
    `prefetch_weight`) and gives them an empty `cu_seqlens` segment, so
    stale slot contents are never read; used slots are fully overwritten.
    """

    full_gate_weight: torch.Tensor
    full_up_weight: torch.Tensor
    full_down_weight: torch.Tensor
    num_prefetch_slots: int


def make_moonep_weight_layout(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    num_prefetch_slots: int,
) -> MoonEPExpertWeightLayout:
    """Build the replicated `[E+B, ...]` PoC weight layout.

    `w13_weight` must be `[E, 2I, H]` (gate rows first) and `w2_weight`
    `[E, H, I]`, both BF16 in global expert order.
    """
    if num_prefetch_slots <= 0:
        raise ValueError(
            f"num_prefetch_slots must be positive, got {num_prefetch_slots}"
        )
    if w13_weight.dtype != torch.bfloat16 or w2_weight.dtype != torch.bfloat16:
        raise NotImplementedError("MoonEP PoC supports BF16 weights only.")
    num_experts, two_i, hidden_size = w13_weight.shape
    intermediate_size = two_i // 2
    if tuple(w2_weight.shape) != (num_experts, hidden_size, intermediate_size):
        raise ValueError(
            f"w2_weight shape {tuple(w2_weight.shape)} does not match "
            f"w13_weight shape {tuple(w13_weight.shape)}"
        )
    if hidden_size % MOONEP_WEIGHT_TILE or intermediate_size % MOONEP_WEIGHT_TILE:
        raise ValueError(
            "MoonEP weight prefetch requires hidden_size and intermediate_size "
            f"to be multiples of {MOONEP_WEIGHT_TILE}; got H={hidden_size}, "
            f"I={intermediate_size}"
        )

    full_gate_weight = torch.empty(
        num_experts + num_prefetch_slots,
        intermediate_size,
        hidden_size,
        dtype=torch.bfloat16,
        device=w13_weight.device,
    )
    full_up_weight = torch.empty_like(full_gate_weight)
    full_down_weight = torch.empty(
        num_experts + num_prefetch_slots,
        hidden_size,
        intermediate_size,
        dtype=torch.bfloat16,
        device=w2_weight.device,
    )

    full_gate_weight[:num_experts].copy_(w13_weight[:, :intermediate_size, :])
    full_up_weight[:num_experts].copy_(w13_weight[:, intermediate_size:, :])
    full_down_weight[:num_experts].copy_(w2_weight)
    full_gate_weight[num_experts:].zero_()
    full_up_weight[num_experts:].zero_()
    full_down_weight[num_experts:].zero_()

    return MoonEPExpertWeightLayout(
        full_gate_weight=full_gate_weight.contiguous(),
        full_up_weight=full_up_weight.contiguous(),
        full_down_weight=full_down_weight.contiguous(),
        num_prefetch_slots=num_prefetch_slots,
    )


def gather_moonep_weight_layout(
    w13_local: torch.Tensor,
    w2_local: torch.Tensor,
    num_global_experts: int,
    num_prefetch_slots: int,
) -> MoonEPExpertWeightLayout:
    """Build the replicated `[E+B, ...]` layout from this rank's local experts.

    PoC bridge: each EP rank loads only its own experts (linear placement),
    so all-gather them once at load time into global expert order on every
    rank. Production MoonEP instead maps rows `[0, E)` onto each home
    rank's parameter memory via symmetric memory (RFC #52095 item 5).
    """
    from vllm.distributed import get_ep_group

    ep_group = get_ep_group()
    ep_size = ep_group.world_size
    if ep_size == 1:
        return make_moonep_weight_layout(w13_local, w2_local, num_prefetch_slots)
    if w13_local.size(0) * ep_size != num_global_experts:
        raise NotImplementedError(
            "MoonEP PoC requires num_experts to be evenly divisible across EP "
            f"ranks: {num_global_experts} experts, {ep_size} ranks"
        )
    w13_global = ep_group.all_gather(w13_local.contiguous(), dim=0)
    w2_global = ep_group.all_gather(w2_local.contiguous(), dim=0)
    return make_moonep_weight_layout(w13_global, w2_global, num_prefetch_slots)


MOONEP_MIN_DISPATCH_TOKENS = 128


class MoonEPBufferPool:
    """Lazily creates `moonep.Buffer` instances at power-of-two capacities.

    `Buffer` fixes its token capacity `S` at construction, so a single
    full-capacity buffer would pad every dispatch to
    `max_num_batched_tokens`. The pool instead serves the smallest
    power-of-two capacity that fits the step's token count, so decode-sized
    batches dispatch a few hundred slots rather than the full capacity.

    Selection must be identical on every EP rank (dispatch is collective and
    `Buffer` construction is itself a collective): callers derive the token
    count from `dp_metadata` (the max across DP ranks) so all ranks create
    and pick the same buffer at the same step.
    """

    def __init__(self, buffer_kwargs: dict[str, Any], max_tokens_per_rank: int):
        self._kwargs = {k: v for k, v in buffer_kwargs.items() if k != "S"}
        self.max_tokens_per_rank = max_tokens_per_rank
        self._buffers: dict[int, Any] = {}
        self.supports_shard_views = False
        self._active = False
        self._stream: torch.cuda.Stream | None = None

    def begin_step(self, stream: torch.cuda.Stream | None) -> None:
        # Layers of the same shape share this pool. Even a copying dispatch
        # would overwrite a shard borrowed by a previous layer.
        if self._active:
            raise RuntimeError("MoonEP buffer pool already has an unfinished step")
        if stream is not None and self._stream is not None and self._stream != stream:
            stream.wait_stream(self._stream)
        self._stream = stream
        self._active = True

    def end_step(self) -> None:
        self._active = False

    def capacity_for(self, num_tokens: int) -> int:
        if num_tokens >= self.max_tokens_per_rank:
            return self.max_tokens_per_rank
        cap = 1 << max(num_tokens - 1, 0).bit_length()
        return min(max(cap, MOONEP_MIN_DISPATCH_TOKENS), self.max_tokens_per_rank)

    def get(self, num_tokens: int) -> tuple[int, Any]:
        """Return `(capacity, buffer)` for the given step token count."""
        from moonep import Buffer  # type: ignore[import-not-found]

        capacity = self.capacity_for(num_tokens)
        buffer = self._buffers.get(capacity)
        if buffer is None:
            buffer = Buffer(S=capacity, **self._kwargs)
            self.supports_shard_views = all(
                "zero_copy" in inspect.signature(fn).parameters
                for fn in (buffer.dispatch, buffer.combine)
            )
            self._buffers[capacity] = buffer
        return capacity, buffer

    def destroy(self) -> None:
        for buffer in self._buffers.values():
            buffer.destroy()
        self._buffers.clear()
        self._stream = None
        self._active = False


class MoonEPPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """Prepare/Finalize using MoonEP balanced dispatch/combine.

    `prepare` pads the batch to the selected buffer's static token
    capacity, dispatches, runs `prefetch_weight` for the planned redundant
    experts, and stashes the `plan` for `finalize` (the same pattern
    DeepEP-HT uses for its handle). Downstream expert compute must consume
    the expert-grouped `[NvS, H]` layout via `cu_seqlens`.
    """

    def __init__(
        self,
        buffer_pool: "MoonEPBufferPool",
        max_tokens_per_rank: int,
        num_dispatchers: int,
        num_global_experts: int,
        weight_layout: MoonEPExpertWeightLayout | None = None,
        *,
        use_shard_views: bool = False,
    ):
        super().__init__()
        self.buffer_pool = buffer_pool
        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_dispatchers_ = num_dispatchers
        self.num_global_experts = num_global_experts
        self.weight_layout = weight_layout
        self._fused_experts: Any = None
        self._use_shard_views = use_shard_views
        self._shard: torch.Tensor | None = None
        self._source_weights: torch.Tensor | None = None

        # dispatch state consumed by finalize (and the expert runner)
        self._plan: Any = None
        self._cu_seqlens: torch.Tensor | None = None
        self._num_tokens: int = 0
        self._buffer: Any = None  # the pool buffer used by the current step

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        from vllm.model_executor.layers.fused_moe.experts.moonep_experts import (
            MoonEPExperts,
        )

        self._use_shard_views &= isinstance(fused_experts, MoonEPExperts)
        # The [E+B] weight layout is attached to the experts by their
        # process_weights_after_loading hook (after this runs), so keep the
        # reference and resolve the layout lazily in prepare().
        self._fused_experts = fused_experts

    def _resolve_weight_layout(self) -> MoonEPExpertWeightLayout:
        if self.weight_layout is None and self._fused_experts is not None:
            layout = getattr(self._fused_experts, "weight_layout", None)
            if isinstance(layout, MoonEPExpertWeightLayout):
                self.weight_layout = layout
        # Redundant experts' weights must be in rows [E, E+B) before the
        # expert compute reads them; skipping prefetch silently corrupts
        # output.
        assert self.weight_layout is not None, (
            "MoonEPPrepareAndFinalize: weight layout not available (the "
            "experts' process_weights_after_loading has not run)"
        )
        return self.weight_layout

    @property
    def num_dispatched_slots(self) -> int:
        """`NvS` of the buffer selected by the current step's prepare()."""
        assert self._buffer is not None, "prepare() has not been called"
        return int(self._buffer._ctx["NvS"])

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        # combine returns the fully weighted+reduced token-major output
        return True

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_tokens_per_rank

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def supports_async(self) -> bool:
        return False

    def allocate_fused_expert_output(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> torch.Tensor | None:
        # MoonEPExperts reads the input for gate and up before writing the
        # down projection. The original activations are dead at that point.
        shard = self._shard
        if (
            shard is not None
            and isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP)
            and shard.shape == shape
            and shard.dtype == dtype
            and shard.device == device
            and shard.is_contiguous()
        ):
            return shard
        return None

    @property
    def cu_seqlens(self) -> torch.Tensor:
        assert self._cu_seqlens is not None, "prepare() has not been called"
        return self._cu_seqlens

    @property
    def plan(self) -> Any:
        assert self._plan is not None, "prepare() has not been called"
        return self._plan

    def _pad_to_capacity(
        self,
        a1: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        capacity: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        num_tokens = a1.shape[0]
        if num_tokens > capacity:
            raise ValueError(
                f"MoonEP static buffer capacity exceeded: {num_tokens} tokens "
                f"> S={capacity}."
            )
        a1 = a1.contiguous()
        topk_ids = topk_ids.to(dtype=torch.int32)
        topk_weights = topk_weights.to(dtype=torch.float32)
        # MoonEP's planner has no sentinel for invalid expert ids, so map
        # negative ids (padded/invalid slots from the engine) to expert 0
        # with zero route weight — the same convention as the capacity
        # padding rows below. Wasted compute, never wrong output.
        invalid = topk_ids < 0
        topk_ids = torch.where(invalid, torch.zeros_like(topk_ids), topk_ids)
        topk_weights = torch.where(
            invalid, torch.zeros_like(topk_weights), topk_weights
        ).contiguous()
        topk_ids = topk_ids.contiguous()
        if num_tokens == capacity:
            return a1, topk_ids, topk_weights, num_tokens
        pad = capacity - num_tokens
        return (
            F.pad(a1, (0, 0, 0, pad)),
            F.pad(topk_ids, (0, 0, 0, pad)),
            F.pad(topk_weights, (0, 0, 0, pad)),
            num_tokens,
        )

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
        if a1.dtype != torch.bfloat16:
            raise NotImplementedError("MoonEP PoC supports BF16 hidden states only.")
        if quant_config.quant_dtype is not None:
            raise NotImplementedError("MoonEP PoC does not support quantized dispatch.")
        assert num_experts == self.num_global_experts
        assert self._plan is None, (
            "MoonEPPrepareAndFinalize.prepare() called again before finalize()"
        )
        if apply_router_weight_on_input:
            assert topk_ids.size(1) == 1, (
                "apply_router_weight_on_input requires top-1 routing"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        # Buffer choice must be rank-symmetric: use the max token count
        # across DP ranks (every rank sees the same dp_metadata), falling
        # back to the local count outside a forward context (tests).
        num_tokens = a1.shape[0]
        try:
            dp_meta = get_forward_context().dp_metadata
        except AssertionError:
            dp_meta = None
        if dp_meta is not None:
            num_tokens = int(dp_meta.num_tokens_across_dp_cpu.max())
        capacity, self._buffer = self.buffer_pool.get(num_tokens)

        a1, topk_ids, topk_weights, self._num_tokens = self._pad_to_capacity(
            a1, topk_ids, topk_weights, capacity
        )
        tokens_per_expert = torch.bincount(
            topk_ids.reshape(-1).to(dtype=torch.int64),
            minlength=num_experts,
        ).to(dtype=torch.int32)

        borrow = (
            self._use_shard_views
            and self.buffer_pool.supports_shard_views
            and torch.is_inference_mode_enabled()
            and not dbo_enabled()
        )
        weight_layout = self._resolve_weight_layout()
        # Weighted combine must preserve every top-k contribution, even if
        # dispatch deduplicates the activation sent to a destination rank.
        weighted = (
            borrow
            and not apply_router_weight_on_input
            and callable(getattr(self._buffer, "combine_weighted", None))
        )
        self.buffer_pool.begin_step(
            torch.cuda.current_stream(a1.device) if a1.is_cuda else None
        )
        try:
            hidden_nvsh, route_weights_nvs, cu_seqlens, plan = self._buffer.dispatch(
                a1,
                None if weighted else topk_weights,
                topk_ids,
                tokens_per_expert,
                **({"zero_copy": True} if borrow else {}),
            )
            self._buffer.prefetch_weight(
                plan=plan,
                full_gate_weight=weight_layout.full_gate_weight,
                full_up_weight=weight_layout.full_up_weight,
                full_down_weight=weight_layout.full_down_weight,
            )
            expert_num_tokens = torch.diff(cu_seqlens, prepend=cu_seqlens.new_zeros(1))
            metadata = (
                MoonEPWeightedCombineMetadata if weighted else mk.ExpertTokensMetadata
            )
            expert_tokens_meta = metadata(
                expert_num_tokens=expert_num_tokens,
                expert_num_tokens_cpu=None,
            )
        except Exception:
            self.buffer_pool.end_step()
            raise
        # Both the hidden and route-weight views expire at combine.
        self._shard = hidden_nvsh if borrow else None
        self._source_weights = topk_weights if weighted else None
        self._plan = plan
        self._cu_seqlens = cu_seqlens

        return hidden_nvsh, None, expert_tokens_meta, None, route_weights_nvs

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        plan = self.plan  # Only the layer owning the step can release it.
        try:
            assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP), (
                "MoonEP requires TopKWeightAndReduceNoOP, got "
                f"{type(weight_and_reduce_impl).__name__}"
            )
            in_shard = fused_expert_output is self._shard
            if self._source_weights is not None:
                combined, _, _ = self._buffer.combine_weighted(
                    plan=plan,
                    hidden_nvsh=fused_expert_output,
                    source_topk_weights_sk=self._source_weights,
                    num_tokens=self._num_tokens,
                    zero_copy=in_shard,
                )
            else:
                combined, _, _ = self._buffer.combine(
                    plan=plan,
                    hidden_nvsh=fused_expert_output,
                    route_weights_nvs=None,
                    **({"zero_copy": True} if in_shard else {}),
                )
            output.copy_(combined[: self._num_tokens])
        finally:
            self._shard = None
            self._source_weights = None
            self._plan = None
            self._cu_seqlens = None
            self.buffer_pool.end_step()
