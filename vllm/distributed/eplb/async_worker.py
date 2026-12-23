# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The async worker that transfers experts in the background."""

import threading
import time
from typing import TYPE_CHECKING

import torch
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import get_eplb_group
from vllm.logger import init_logger

from .eplb_utils import CpuGpuEvent, device_stream
from .migration_scheduler import schedule_migration_batches_for_layers
from .policy import PhasedEplbStats
from .policy.abstract import WindowContext, WindowPlan
from .policy_process import EplbPolicyProcess, EplbPolicyProcessError
from .rebalance_execute import (
    AsyncEplbLayerResult,
    plan_packed_transfer,
    transfer_layer,
)
from .resident_state import ResidentPlan

if TYPE_CHECKING:
    from .eplb_state import EplbModelState, EplbState

logger = init_logger(__name__)


def start_async_worker(
    state: "EplbState",
    is_profile: bool = False,
) -> threading.Thread:
    rank = get_eplb_group().device_group.rank()
    device_index = state.device_index
    assert state.is_async

    policy_process = EplbPolicyProcess(state.policy) if not is_profile else None
    state.policy_process = policy_process

    def thread_target() -> None:
        try:
            assert device_index is not None
            torch.accelerator.set_device_index(device_index)
            stream = torch.Stream(device=torch.accelerator.current_accelerator())
            transfer_run_periodically(
                state=state,
                stream=stream,
                is_profile=is_profile,
            )
        except Exception as exc:
            state.async_worker_fatal_error = exc
            logger.exception("async loop error (Rank %d): %s", rank, str(exc))
        finally:
            if policy_process is not None:
                policy_process.close()

    thread = threading.Thread(target=thread_target, daemon=True)
    try:
        if (
            policy_process is not None
            and state.parallel_config.eplb_config.use_resident_placement
        ):
            for ms in state.model_states.values():
                if ms.resident is not None:
                    ms.resident.warmup(policy_process.rebalance_experts)
        thread.start()
    except BaseException:
        if policy_process is not None:
            policy_process.close()
        state.policy_process = None
        raise
    return thread


def run_rebalance_experts(
    model_state: "EplbModelState",
    eplb_state: "EplbState",
    physical_to_logical_map_cpu: torch.Tensor,
    stream: torch.Stream,
    group: ProcessGroup | None = None,
) -> torch.Tensor | WindowPlan | None:
    assert model_state.eplb_stats is not None
    eplb_stats = model_state.eplb_stats
    policy = eplb_state.policy_process or eplb_state.policy
    if isinstance(eplb_stats, WindowContext):
        planner = model_state.resident or eplb_state.policy.window_planner
        host, snapshot = model_state.host_window, model_state.window_snapshot
        assert planner is not None and group is not None
        assert host is not None and snapshot is not None
        with device_stream(stream):
            host.copy_(snapshot, non_blocking=True)
            if stream is not None:
                stream.synchronize()
        solve = policy.rebalance_experts
        return planner.plan(
            host, physical_to_logical_map_cpu, ctx=eplb_stats, group=group, solve=solve
        )

    # Move the global expert load window to CPU for computation.
    with device_stream(stream):
        eplb_stats.global_expert_load_window = (
            eplb_stats.global_expert_load_window.cpu()
        )
        if isinstance(eplb_stats, PhasedEplbStats):
            eplb_stats.prefill_expert_load_window = (
                eplb_stats.prefill_expert_load_window.cpu()
            )
    new_physical_to_logical_map = policy.rebalance_experts(
        eplb_stats,
        physical_to_logical_map_cpu,
    )
    assert new_physical_to_logical_map.device == torch.device("cpu")

    return new_physical_to_logical_map


def transfer_run_periodically(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool = False,
) -> None:
    rank = get_eplb_group().device_group.rank()
    while True:
        # A signal published just before stop still owes peers a planner vote.
        stopping = state.async_worker_stop.is_set()
        if not state.rearrange_event.wait_for_record(timeout=0 if stopping else 0.1):
            if stopping:
                return
            continue
        # Preserve the signal's epoch even if waiting on the device fails.
        reset_epoch = state.rearrange_epoch
        eplb_cpu_group = state.rearrange_cpu_group
        try:
            state.rearrange_event.wait_on_device(stream)
            if state.async_worker_stop.is_set() and state.policy.window_planner is None:
                return
            # rearrange() records the group only under fault tolerance.
            if eplb_cpu_group is None:
                eplb_cpu_group = get_eplb_group().cpu_group
            _transfer_cycle(state, stream, is_profile, reset_epoch, eplb_cpu_group)
        except Exception as exc:
            if state.async_worker_stop.is_set():
                return
            if isinstance(exc, EplbPolicyProcessError) or not (
                state.parallel_config.enable_fault_tolerance
            ):
                raise
            # Check the epoch after the store: an FT recovery at any point
            # since the cycle started then leaves no stale error in place.
            state.async_worker_recoverable_error = (exc, reset_epoch)
            if state.ft_reset_epoch != reset_epoch:
                state.async_worker_recoverable_error = None
            # FT keeps the thread alive so EPLB can resume after a retry.
            logger.exception(
                "async loop error (Rank %d); continuing under fault tolerance",
                rank,
            )


def _transfer_cycle(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool,
    reset_epoch: int,
    eplb_cpu_group: ProcessGroup,
) -> None:
    """Run one rebalance pass over all model states and layers."""
    eplb_group = get_eplb_group().device_group
    ep_rank = eplb_group.rank()

    assert state.is_async
    for model_state in state.model_states.values():
        layer_idx = 0
        # Set the async worker's CUDA stream on the communicator
        communicator = model_state.communicator
        assert communicator is not None
        communicator.set_stream(stream)
        num_layers = model_state.model.num_moe_layers

        t_start = time.perf_counter()
        physical_to_logical_map_cpu = None
        policy_error = None
        pack_layers = False
        active = None
        new_physical_to_logical_map = None
        logical_load = None
        ready = (
            not state.async_worker_stop.is_set() and state.ft_reset_epoch == reset_epoch
        )
        if isinstance(model_state.eplb_stats, WindowContext):
            # All ranks must enter the window collectives or skip them together.
            if (
                state.ft_reset_epoch != reset_epoch
                and eplb_cpu_group is not get_eplb_group().cpu_group
            ):
                return
            vote = torch.tensor(int(ready), device="cpu")
            torch.distributed.all_reduce(vote, group=eplb_cpu_group)
            ready = vote.item() == eplb_cpu_group.size()
        if ready:
            # Snapshot the physical_to_logical_map (synchronized with
            # rearrange_event) and copy it to CPU
            with device_stream(stream):
                physical_to_logical_map_cpu = (
                    model_state.resident.host_map.clone()
                    if model_state.resident is not None
                    else model_state.physical_to_logical_map.cpu()
                )
            try:
                old = physical_to_logical_map_cpu
                result = run_rebalance_experts(
                    model_state, state, old, stream, eplb_cpu_group
                )
                if isinstance(result, WindowPlan):
                    pack_layers = communicator.supports_packed and not is_profile
                    if isinstance(result, ResidentPlan):
                        active = result.active
                    new_physical_to_logical_map = result.new_map
                    with device_stream(stream):
                        logical_load = result.logical_load.to(
                            model_state.last_expert_load.device, non_blocking=True
                        )
                else:
                    new_physical_to_logical_map = result
            except EplbPolicyProcessError as exc:
                policy_error = exc

        migration_batches_by_layer = None
        if (
            new_physical_to_logical_map is not None
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
            and state.parallel_config.eplb_config.migration_batching_enabled
        ):
            assert physical_to_logical_map_cpu is not None
            profile_name = "eplb: schedule migration batches"
            num_local_experts = model_state.model.expert_weights[0][0].shape[0]
            # The placement snapshots stay fixed for this rebalance cycle.
            # Precompute all layer schedules once, but execute transfers one
            # layer at a time below to preserve the migration lifecycle. This
            # profiling range therefore covers scheduling for every MoE layer.
            with torch.profiler.record_function(profile_name):
                migration_batches_by_layer = schedule_migration_batches_for_layers(
                    num_local_experts,
                    physical_to_logical_map_cpu.numpy(),
                    new_physical_to_logical_map.numpy(),
                )

        window_layers = None
        if active is not None:
            # The resident ring is already logical, even for mask-only changes.
            window_layers = ()
        elif (
            state.policy.window_planner is not None
            and new_physical_to_logical_map is not None
        ):
            assert physical_to_logical_map_cpu is not None
            window_layers = state._window_layers(
                model_state.eplb_stats,
                physical_to_logical_map_cpu,
                new_physical_to_logical_map,
                packed=pack_layers,
            )
            # Inactive slots during a placement transition are not a permutation.
            pack_layers = pack_layers and window_layers is not None

        # Coordinate one buffer transfer per forward pass across all ranks.
        while layer_idx < num_layers:
            # Preserve the rearrangement epoch and group so stale work joins
            # cancellation on its old group only while that group is current.
            if (
                state.ft_reset_epoch != reset_epoch
                and eplb_cpu_group is not get_eplb_group().cpu_group
            ):
                return
            if state.ft_reset_epoch == reset_epoch:
                model_state.worker_progress = 2 * layer_idx
            stopping = state.async_worker_stop.is_set()
            flag = torch.tensor(
                [
                    int(
                        model_state.rebalanced
                        and state.ft_reset_epoch == reset_epoch
                        and not stopping
                        and new_physical_to_logical_map is not None
                    ),
                    int(policy_error is not None and not stopping),
                ],
                dtype=torch.int32,
                device="cpu",
            )
            torch.distributed.all_reduce(flag, group=eplb_cpu_group)
            if int(flag[1].item()):
                raise EplbPolicyProcessError(
                    "EPLB policy process failed on at least one rank"
                ) from policy_error
            if int(flag[0].item()) != eplb_cpu_group.size():
                log = (
                    logger.debug if state.async_worker_stop.is_set() else logger.warning
                )
                log(
                    "async worker (rank=%d): layer %d coordinated stop "
                    "(flag_sum=%d, group_size=%d)",
                    ep_rank,
                    layer_idx,
                    int(flag[0].item()),
                    eplb_cpu_group.size(),
                )
                if state.ft_reset_epoch == reset_epoch:
                    for cancelled_model in state.model_states.values():
                        cancelled_model.rebalanced = False
                return

            assert physical_to_logical_map_cpu is not None
            assert new_physical_to_logical_map is not None
            first_layer = layer_idx == 0
            if pack_layers and migration_batches_by_layer is None:
                transfer_metadata = plan_packed_transfer(
                    physical_to_logical_map_cpu,
                    new_physical_to_logical_map,
                    layer_idx,
                    ep_rank,
                    model_state.expert_buffer[0].shape[0],
                    resident=active is not None,
                )
                if active is not None:
                    assert model_state.resident is not None
                    transfer_metadata.publish = model_state.resident.prepare(
                        model_state,
                        layer_idx,
                        transfer_metadata.physical_to_logical,
                        active,
                    )
                communicator.execute_packed(
                    transfer_metadata, model_state.model.expert_weights
                )
                layer_idx += len(transfer_metadata.physical_to_logical) - 1
            else:
                transfer_metadata = transfer_layer(
                    old_layer_indices=physical_to_logical_map_cpu[layer_idx],
                    new_layer_indices=new_physical_to_logical_map[layer_idx],
                    expert_weights=model_state.model.expert_weights[layer_idx],
                    expert_weights_buffer=model_state.expert_buffer,
                    communicator=communicator,
                    ep_group=eplb_group,
                    is_profile=is_profile,
                    stream=stream,
                    layer_idx=layer_idx,
                    enable_migration_batching=migration_batches_by_layer is not None,
                    migration_batches=(
                        migration_batches_by_layer[layer_idx]
                        if migration_batches_by_layer is not None
                        else None
                    ),
                )

            # Wait until all writes to expert_buffer have finished before making the
            # AsyncEplbLayerResult visible to the main thread.
            if stream is not None:
                stream.synchronize()

            # Do not publish a stale transfer. The next layer's collective
            # coordinates cancellation with peers still finishing this layer.
            if state.async_worker_stop.is_set():
                return
            if state.ft_reset_epoch == reset_epoch:
                if first_layer and state.policy.window_planner is not None:
                    if logical_load is not None:
                        model_state.last_expert_load = logical_load
                    if model_state.window_layers is not None:
                        model_state.window_layers = window_layers
                # This event guarantees that expert_buffer will not be overwritten by
                # subsequent iterations of this loop until the main thread has consumed
                # it. Record is called by the main thread after move_from_buffer().
                consumed_event = CpuGpuEvent()
                model_state.pending_result = AsyncEplbLayerResult(
                    layer_idx=layer_idx,
                    new_physical_to_logical_map=new_physical_to_logical_map[layer_idx],
                    transfer_metadata=transfer_metadata,
                    consumed_event=consumed_event,
                )
                model_state.worker_progress = 2 * layer_idx + 1
                if state.ft_reset_epoch != reset_epoch:
                    model_state.pending_result = None
                else:
                    # Wait for the main thread to consume or discard the buffer.
                    while not consumed_event.wait(stream=stream, timeout=0.1):
                        if state.async_worker_stop.is_set():
                            return
                    # Host-issued writes (e.g. RDMA reads) are not stream-ordered.
                    if stream is not None:
                        stream.synchronize()
                    assert model_state.pending_result is None
            layer_idx += 1
        if (
            ep_rank == 0
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
        ):
            logger.info(
                "Async EPLB rearranged %d/%d layers of %s in %.2f s.",
                layer_idx,
                num_layers,
                model_state.model_name,
                time.perf_counter() - t_start,
            )
