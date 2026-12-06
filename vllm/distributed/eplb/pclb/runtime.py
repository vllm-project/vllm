# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime step protocol for predict-and-correct EPLB (`EPLBConfig.mode="pclb"`)."""

import time
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import CUDAGraphMode
from vllm.distributed.eplb.pclb import ops
from vllm.distributed.eplb.pclb.layout import (
    EPOCH_MASK,
    PclbTopology,
    board_layout,
    router_workspace_numel,
)
from vllm.distributed.eplb.pclb.peer_memory import (
    SymmetricBoard,
    collect_storage_aliases,
    migrate_expert_weights,
    slot_bytes_view,
)
from vllm.distributed.eplb.pclb.settings import resolve_pclb_settings
from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ParallelConfig
    from vllm.model_executor.models.interfaces import MixtureOfExperts

logger = init_logger(__name__)

_INT32 = torch.int32
_INT64 = torch.int64
_DIR_FLUSHED_BIT = -(1 << 63)
_STATS_POLL_INTERVAL_STEPS = 64
_STATS_LOG_INTERVAL_S = 60.0
_DP_TIMEOUT_WARN_INTERVAL_S = 60.0


def _layer_name(layer: object) -> str:
    return str(
        getattr(layer, "layer_name", None)
        or getattr(layer, "prefix", None)
        or type(layer).__name__
    )


def _check_layers(layers: list[Any]) -> int:
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_NVFP4,
        DeepGemmMegaMoEExperts,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    top_ks: set[int] = set()
    for layer in layers:
        if isinstance(layer, DeepGemmMegaMoEExperts):
            if layer.weight_format == MEGA_MOE_NVFP4:
                raise ValueError(
                    f"PCLB does not support NVFP4 DeepGemmMegaMoEExperts "
                    f"({_layer_name(layer)}): w13_weight_scale_2 cannot be "
                    "migrated in place."
                )
            top_ks.add(layer.top_k)
            continue
        name = _layer_name(layer)
        if not isinstance(layer, MoERunner):
            raise ValueError(f"PCLB does not support {name} ({type(layer).__name__}).")
        if layer.is_monolithic:
            raise ValueError(f"PCLB requires a modular MoE kernel for {name}.")
        if layer.eplb_state is None:
            raise ValueError(f"MoE layer {name} has no EPLB state.")
        if layer.do_naive_dispatch_combine or layer.moe_config.is_sequence_parallel:
            raise ValueError(
                "PCLB requires per-rank MoE dispatch without sequence parallelism "
                f"({name})."
            )
        top_ks.add(layer.moe_config.experts_per_token)
    if len(top_ks) != 1:
        raise ValueError(
            f"PCLB requires uniform top-k across layers, got {sorted(top_ks)}."
        )
    return top_ks.pop()


def _check_topology(topology: PclbTopology, top_k: int, tp: bool) -> None:
    num_experts = topology.num_experts
    if top_k % 2:
        raise ValueError(f"PCLB requires even top-k, got {top_k}.")
    if not ops.pclb_ops_available():
        raise RuntimeError(
            "PCLB kernels unavailable (requires SM100 and CUDA >= 12.9)."
        )
    if not ops.pclb_supported(topology.ep_size, num_experts):
        raise ValueError(
            f"PCLB kernels not built for ep_size={topology.ep_size}, "
            f"num_experts={num_experts}."
        )
    if tp and num_experts != 256:
        raise ValueError(
            f"TP PCLB router requires 256 routed experts, got {num_experts}."
        )


def _check_slot_sizes(
    layers: list[Any],
    weights: list[list[torch.Tensor]],
    physical_slots_per_rank: int,
) -> None:
    expected: list[int] | None = None
    for layer, layer_weights in zip(layers, weights):
        sizes = [
            slot_bytes_view(w[:physical_slots_per_rank]).shape[1] for w in layer_weights
        ]
        if expected is None:
            expected = sizes
        elif sizes != expected:
            raise ValueError(
                f"PCLB requires uniform expert slot sizes across layers: "
                f"{_layer_name(layer)} has {sizes} vs {expected}."
            )


class PclbRuntime:
    """Per-model predict-and-correct prefill load balancing runtime."""

    def __init__(
        self,
        model: "MixtureOfExperts",
        parallel_config: "ParallelConfig",
        device: torch.device,
    ) -> None:
        assert isinstance(model, torch.nn.Module)
        start_time = time.perf_counter()
        ep_group = get_ep_group()
        layers = list(model.moe_layers)
        ep_size = ep_group.world_size
        experts_per_rank = model.num_logical_experts // ep_size
        replica_slots_per_rank = model.num_local_physical_experts - experts_per_rank
        topology = PclbTopology(
            ep_size=ep_size,
            num_experts=model.num_logical_experts,
            num_layers=len(layers),
            replica_slots_per_rank=replica_slots_per_rank,
        )
        settings = resolve_pclb_settings(
            parallel_config.eplb_config.pclb,
            ep_size=ep_size,
            ep_rank=ep_group.rank_in_group,
            data_parallel_size=parallel_config.data_parallel_size,
            num_layers=len(layers),
            replica_slots_per_rank=replica_slots_per_rank,
        )
        top_k = _check_layers(layers)
        _check_topology(topology, top_k, tp=settings.mode == "tp")

        self.settings = settings
        self.topology = topology
        self.board_layout = board_layout(
            topology.num_layers,
            topology.num_experts,
            replica_slots_per_rank=topology.replica_slots_per_rank,
        )
        self.device = device

        weights = [list(layer.get_expert_weights()) for layer in layers]
        _check_slot_sizes(layers, weights, topology.physical_slots_per_rank)
        balanced_weights = weights[: settings.active_layers]
        self.peer_weights = migrate_expert_weights(
            balanced_weights,
            collect_storage_aliases(balanced_weights, [model]),
            routed_slots=topology.physical_slots_per_rank,
            experts_per_rank=topology.experts_per_rank,
            group=ep_group,
            device=device,
            num_table_rows=topology.num_layers,
        )
        del weights, balanced_weights
        self.board = SymmetricBoard(self.board_layout.num_words, device, ep_group)
        self._init_state()

        self.copy_stream = torch.cuda.Stream(device=device, priority=0)
        self.main_stream = torch.cuda.current_stream(device)
        self._post_event = torch.cuda.Event()
        self._plan_done = torch.cuda.Event()
        self._plan_done.record(self.copy_stream)
        self._stats_event = torch.cuda.Event()
        self._stats_host = torch.zeros(8, dtype=_INT32, pin_memory=True)
        self._stats_pending = False
        self._prefill_steps = 0
        self._logged_dp_timeouts = 0
        self._last_timeout_warn_time = 0.0
        self._log_balancedness = parallel_config.eplb_config.log_balancedness
        self._stats_poll_interval = (
            max(1, parallel_config.eplb_config.log_balancedness_interval)
            if self._log_balancedness
            else _STATS_POLL_INTERVAL_STEPS
        )
        self._logged_plans = 0
        self._last_stats_log_time = 0.0

        moe_ops = torch.ops._moe_C
        self._route_home = moe_ops.pclb_route_home.default
        self._route_tp = moe_ops.pclb_route_tp.default
        self._route_dp = moe_ops.pclb_route_dp.default
        self._plan_and_pull = moe_ops.pclb_plan_and_pull.default

        num_layers = topology.num_layers
        self._tp = settings.mode == "tp"
        self._rank = settings.ep_rank
        self._num_layers = num_layers
        self._last_layer = num_layers - 1
        self._active_layers = settings.active_layers
        self._prefill_min_tokens = settings.prefill_min_tokens
        self._router_block_m = settings.router_block_m
        self._router_mtile = settings.router_mtile
        self._min_move_tokens = settings.min_move_tokens
        self._dp_timeout_us = settings.dp_timeout_us
        self._board_ptrs = self.board.ptrs_tensor

        self.board_epoch = 0
        self.dir_epoch = 0
        self._step_active = False
        self._prev_was_prefill = False
        self._plan_pending = False

        torch.accelerator.synchronize(device)
        ep_group.barrier()
        if self._rank == 0:
            logger.info(
                "PCLB enabled: mode=%s R=%d E=%d LP=%d NL=%d active=%d top_k=%d "
                "(%.2f s)",
                settings.mode,
                topology.ep_size,
                topology.num_experts,
                topology.physical_slots_per_rank,
                num_layers,
                settings.active_layers,
                top_k,
                time.perf_counter() - start_time,
            )

    def _init_state(self) -> None:
        topology = self.topology
        device = self.device
        num_layers = topology.num_layers
        num_experts = topology.num_experts
        num_physical = topology.num_physical
        rank = self.settings.ep_rank
        k_slots = topology.replica_slots_per_rank
        residents = topology.initial_replica_residents()
        first = k_slots * rank
        own_residents = residents[first : first + k_slots]
        self.cnt = torch.zeros((num_layers, num_physical), dtype=_INT32, device=device)
        self.ema = torch.zeros(
            (num_layers, num_experts), dtype=torch.float32, device=device
        )
        self.cur_all = torch.tensor(
            [residents] * num_layers, dtype=_INT32, device=device
        )
        self.own_cur = torch.tensor(
            [own_residents] * num_layers, dtype=_INT32, device=device
        )
        self.plan = torch.zeros((num_layers, 8), dtype=_INT32, device=device)
        self.stats = torch.zeros(8, dtype=_INT32, device=device)
        self.workspace = torch.zeros(
            router_workspace_numel(num_experts, topology.ep_size),
            dtype=_INT32,
            device=device,
        )
        self.home_map = torch.tensor(
            topology.home_slot_map(), dtype=_INT32, device=device
        )
        self.cnt_rows = list(self.cnt.unbind(0))
        self.cur_all_rows = list(self.cur_all.unbind(0))

        dir_offset = self.board_layout.dir_offset
        dir_words = 2 * num_layers * k_slots * 2
        self._dir = (
            self.board.local[dir_offset : dir_offset + dir_words]
            .view(_INT64)
            .view(2, num_layers, k_slots)
        )
        self._dir.copy_(self.own_cur.to(_INT64).expand(2, -1, -1))

    def attach(self, model: "MixtureOfExperts") -> None:
        """Attach per-layer `PclbLayer` handles to `model.moe_layers`."""
        layers = model.moe_layers
        if len(layers) != self.topology.num_layers:
            raise ValueError(
                f"Expected {self.topology.num_layers} MoE layers, got {len(layers)}."
            )
        for index, layer in enumerate(layers):
            if layer.eplb_state is None:
                raise ValueError(f"MoE layer {_layer_name(layer)} has no EPLB state.")
            layer.eplb_state.pclb = PclbLayer(self, index)

    def begin_step(
        self,
        num_tokens: int,
        *,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_mode: CUDAGraphMode,
    ) -> None:
        """Classify the step (prefill vs home-routed decode) and update step state."""
        if torch.cuda.is_current_stream_capturing():
            self._step_active = False
            return
        if num_tokens_across_dp is None and not self._tp:
            raise RuntimeError("DP PCLB requires num_tokens_across_dp.")
        if cudagraph_mode != CUDAGraphMode.NONE:
            self._begin_decode()
            return
        max_tokens = (
            num_tokens
            if num_tokens_across_dp is None
            else int(num_tokens_across_dp.max())
        )
        if max_tokens < self._prefill_min_tokens:
            self._begin_decode()
            return

        self.main_stream = torch.cuda.current_stream(self.device)
        was_prefill = self._prev_was_prefill
        self._prev_was_prefill = True
        self._step_active = True
        self.board_epoch = self.board_epoch % EPOCH_MASK + 1
        self.dir_epoch = self.dir_epoch % EPOCH_MASK + 1
        if not was_prefill:
            self.cnt.zero_()
            self._plan_pending = False
            slot_buf = self._dir[self.dir_epoch & 1]
            same_epoch = ((slot_buf >> 32) & EPOCH_MASK) == self.dir_epoch
            prev_flushed = torch.where(same_epoch & (slot_buf < 0), _DIR_FLUSHED_BIT, 0)
            slot_buf.copy_(
                self.own_cur.to(_INT64) | (self.dir_epoch << 32) | prev_flushed
            )
        self.poll_stats()

    def _begin_decode(self) -> None:
        self._step_active = False
        if self._prev_was_prefill:
            self._prev_was_prefill = False
            main = torch.cuda.current_stream(self.device)
            self.main_stream = main
            main.wait_stream(self.copy_stream)
            self._plan_pending = False

    def route(self, layer: int, topk_ids: torch.Tensor) -> torch.Tensor:
        """Map one layer's logical expert ids to physical expert slots."""
        dtype = topk_ids.dtype
        if not (dtype is _INT32 or dtype is _INT64) or not topk_ids.is_contiguous():
            ids = topk_ids.to(_INT32).contiguous()
            return self.route(layer, ids).to(dtype)
        if not self._step_active or layer >= self._active_layers:
            self._route_home(topk_ids, self.home_map)
            return topk_ids
        if self._plan_pending:
            self._plan_pending = False
            self.main_stream.wait_event(self._plan_done)
        if not self._tp:
            self._route_dp(
                topk_ids,
                self._board_ptrs,
                self.cur_all_rows[layer],
                self.cnt_rows[layer],
                self.stats,
                self.workspace,
                self._rank,
                layer,
                self._num_layers,
                self.board_epoch,
                self.dir_epoch,
                self._router_block_m,
                self._min_move_tokens,
                self._dp_timeout_us,
            )
        else:
            self._route_tp(
                topk_ids,
                self.cur_all_rows[layer],
                self.cnt_rows[layer],
                self.workspace,
                self._router_block_m,
                self._router_mtile,
            )
        return topk_ids

    def after_experts(self) -> None:
        """Launch async end-of-step planner and NVLink pull after the last layer."""
        if not self._step_active:
            return
        copy = self.copy_stream
        self._post_event.record(self.main_stream)
        copy.wait_event(self._post_event)
        settings = self.settings
        peer_weights = self.peer_weights
        self._prefill_steps += 1
        with torch.cuda.stream(copy):
            self._plan_and_pull(
                self.cnt,
                self.ema,
                self.own_cur,
                self.cur_all,
                self.plan,
                self.stats,
                self._dir,
                peer_weights.mirror_ptrs,
                peer_weights.dst_ptrs,
                peer_weights.slot_nbytes,
                self._rank,
                self._active_layers,
                self.dir_epoch % EPOCH_MASK + 1,
                settings.planner_block_m,
                settings.planner_mtile,
                settings.planner_whole_expert,
                settings.min_move_tokens,
                settings.swap_cost,
                settings.swap_cost_floor,
            )
            should_poll = self._prefill_steps == 1 or (
                self._prefill_steps % self._stats_poll_interval == 0
            )
            if (
                (not self._tp or self._rank == 0)
                and not self._stats_pending
                and (
                    should_poll
                    or (
                        not self._tp
                        and self._prefill_steps % _STATS_POLL_INTERVAL_STEPS == 0
                    )
                )
            ):
                self._stats_host.copy_(self.stats, non_blocking=True)
                self._stats_event.record(copy)
                self._stats_pending = True
        self._plan_done.record(copy)
        self._plan_pending = True
        self._step_active = False

    def poll_stats(self) -> None:
        """Consume completed non-blocking stats snapshots and emit logs."""
        if not self._stats_pending or not self._stats_event.query():
            return
        self._stats_pending = False
        plans, kept, copies, _stamps, skipped, timeouts = (
            int(v) for v in self._stats_host[:6].tolist()
        )
        now = time.monotonic()
        if (
            not self._tp
            and timeouts > self._logged_dp_timeouts
            and (
                self._last_timeout_warn_time == 0.0
                or now - self._last_timeout_warn_time >= _DP_TIMEOUT_WARN_INTERVAL_S
            )
        ):
            delta = timeouts - self._logged_dp_timeouts
            logger.warning(
                "PCLB rank %d: %d DP peer-sync timeout(s) (%d total, "
                "timeout=%d us); fell back to home routing and resynced "
                "planner state.",
                self._rank,
                delta,
                timeouts,
                self._dp_timeout_us,
            )
            self._logged_dp_timeouts = timeouts
            self._last_timeout_warn_time = now
        if (
            self._rank == 0
            and plans > self._logged_plans
            and (
                self._log_balancedness
                or self._last_stats_log_time == 0.0
                or now - self._last_stats_log_time >= _STATS_LOG_INTERVAL_S
            )
        ):
            logger.info(
                "PCLB stats: steps=%d plans=%d swapped=%d kept=%d "
                "copies=%d skipped=%d dp_timeouts=%d",
                self._prefill_steps,
                plans,
                plans - kept,
                kept,
                copies,
                skipped,
                timeouts,
            )
            self._logged_plans = plans
            self._last_stats_log_time = now

    def quiesce(self) -> None:
        """Order the current stream after in-flight PCLB copy-stream work."""
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        self._plan_pending = False


class PclbLayer:
    """Per-layer PCLB handle stored in `EplbLayerState.pclb`."""

    __slots__ = ("_runtime", "_layer")

    def __init__(self, runtime: PclbRuntime, layer: int) -> None:
        self._runtime = runtime
        self._layer = layer

    def map_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        return self._runtime.route(self._layer, topk_ids)

    def after_experts(self) -> None:
        if self._layer == self._runtime._last_layer:
            self._runtime.after_experts()
