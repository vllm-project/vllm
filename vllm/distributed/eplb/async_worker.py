# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The async worker that transfers experts in the background."""

import threading
import time
from typing import TYPE_CHECKING

import torch

from vllm.distributed.parallel_state import get_eplb_group
from vllm.logger import init_logger

from .eplb_utils import CpuGpuEvent, device_stream
from .migration_scheduler import schedule_migration_batches_for_layers
from .policy_process import EplbPolicyProcess, EplbPolicyProcessError
from .rebalance_execute import (
    AsyncEplbCycleComplete,
    AsyncEplbLayerResult,
    AsyncEplbResult,
    transfer_layer,
)

if TYPE_CHECKING:
    from .eplb_state import EplbModelState, EplbState

logger = init_logger(__name__)


def _publish_result_and_wait(
    state: "EplbState",
    model_state: "EplbModelState",
    result: AsyncEplbResult,
    stream: torch.Stream | None,
    reset_epoch: int,
    progress: int,
) -> bool:
    """Hand `result` to the main thread and block until it is consumed.

    `progress` is the `worker_progress` reported while `result` is pending. After
    a fault recovery the main thread never consumes `result`, so it is dropped and
    the next collective stops every rank together.

    Returns:
        False if the worker was asked to stop, so the cycle must be abandoned.

    """
    if state.async_worker_stop.is_set():
        return False
    if state.ft_reset_epoch != reset_epoch:
        return True
    model_state.worker_progress = progress
    model_state.pending_result = result
    if state.ft_reset_epoch != reset_epoch:
        model_state.pending_result = None
        return True
    while not result.consumed_event.wait(stream=stream, timeout=0.1):
        if state.async_worker_stop.is_set():
            return False
    # Host-issued writes into expert_buffer (e.g. NIXL RDMA reads) are not
    # stream-ordered, so wait until move_from_buffer has run on the GPU.
    if stream is not None:
        stream.synchronize()
    assert model_state.pending_result is None
    return True


def _all_ranks_rebalancing(
    state: "EplbState",
    model_state: "EplbModelState",
    eplb_cpu_group: torch.distributed.ProcessGroup,
    ep_rank: int,
    reset_epoch: int,
    stage: str,
    policy_error: EplbPolicyProcessError | None = None,
) -> bool:
    """All-reduce whether the cycle goes on, so every EPLB rank continues or stops
    together.

    `stage` names where the worker is, for the log of a coordinated stop.
    `policy_error` is this rank's planner failure, which every rank then raises.

    Returns:
        False if the cycle must stop: a rank is stopping, was reset by a fault
        recovery, or no longer has `rebalanced` set. `rebalanced` is then cleared
        on every model, so none publishes a result that another rank's main
        thread will never consume.

    Raises:
        EplbPolicyProcessError: If the policy process failed on any rank.

    """
    if (
        state.ft_reset_epoch != reset_epoch
        and eplb_cpu_group is not get_eplb_group().cpu_group
    ):
        # The fault recovery retired the group, so no peer can join it.
        return False
    stopping = state.async_worker_stop.is_set()
    flag = torch.tensor(
        [
            int(
                model_state.rebalanced
                and state.ft_reset_epoch == reset_epoch
                and not stopping
                and policy_error is None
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
    flag_sum = int(flag[0].item())
    if flag_sum == eplb_cpu_group.size():
        return True
    log = logger.debug if state.async_worker_stop.is_set() else logger.warning
    log(
        "async worker (rank=%d): %s coordinated stop (flag_sum=%d, group_size=%d)",
        ep_rank,
        stage,
        flag_sum,
        eplb_cpu_group.size(),
    )
    if state.ft_reset_epoch == reset_epoch:
        for cancelled_model in state.model_states.values():
            cancelled_model.rebalanced = False
    return False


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
            state.async_worker_error = exc
            logger.exception("async loop error (Rank %d): %s", rank, str(exc))
        finally:
            if policy_process is not None:
                policy_process.close()

    thread = threading.Thread(target=thread_target, daemon=True)
    try:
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
) -> torch.Tensor:
    assert model_state.eplb_stats is not None
    eplb_stats = model_state.eplb_stats

    # Move the global expert load window to CPU for computation.
    with device_stream(stream):
        eplb_stats.global_expert_load_window = (
            eplb_stats.global_expert_load_window.cpu()
        )
    # Compute new expert mappings for the model
    policy = eplb_state.policy_process or eplb_state.policy
    new_physical_to_logical_map = policy.rebalance_experts(
        eplb_stats,
        physical_to_logical_map_cpu,
    )
    assert new_physical_to_logical_map.device == torch.device("cpu")
    assert new_physical_to_logical_map.shape == physical_to_logical_map_cpu.shape, (
        f"EPLB policy returned a placement of shape "
        f"{tuple(new_physical_to_logical_map.shape)}, expected "
        f"{tuple(physical_to_logical_map_cpu.shape)}"
    )

    return new_physical_to_logical_map


def transfer_run_periodically(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool = False,
) -> None:
    rank = get_eplb_group().device_group.rank()
    while not state.async_worker_stop.is_set():
        try:
            if not state.rearrange_event.wait(stream=stream, timeout=0.1):
                continue
            if state.async_worker_stop.is_set():
                return
            _transfer_cycle(state, stream, is_profile)
        except Exception as exc:
            if state.async_worker_stop.is_set():
                return
            if isinstance(exc, EplbPolicyProcessError) or not (
                state.parallel_config.enable_fault_tolerance
            ):
                raise
            # FT keeps the thread alive so EPLB can resume after a retry.
            logger.exception(
                "async loop error (Rank %d); continuing under fault tolerance",
                rank,
            )


def _transfer_cycle(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool,
) -> None:
    """Run one rebalance pass over all model states and layers."""
    # Snapshot the FT reset epoch. A change in this value means a fault
    # recovery happened, and the in-flight rebalance must be abandoned.
    reset_epoch = state.ft_reset_epoch

    eplb_group = get_eplb_group().device_group
    eplb_cpu_group = get_eplb_group().cpu_group
    ep_rank = eplb_group.rank()

    assert state.is_async
    for model_state in state.model_states.values():
        # Set the async worker's CUDA stream on the communicator
        communicator = model_state.communicator
        assert communicator is not None
        communicator.set_stream(stream)
        num_layers = model_state.model.num_moe_layers

        t_start = time.perf_counter()
        physical_to_logical_map_cpu = None
        policy_error = None
        new_physical_to_logical_map = None
        if state.ft_reset_epoch == reset_epoch and not state.async_worker_stop.is_set():
            # Snapshot the physical_to_logical_map (synchronized with
            # rearrange_event) and copy it to CPU
            with device_stream(stream):
                physical_to_logical_map_cpu = model_state.physical_to_logical_map.cpu()
            try:
                new_physical_to_logical_map = run_rebalance_experts(
                    model_state, state, physical_to_logical_map_cpu, stream
                )
            except EplbPolicyProcessError as exc:
                policy_error = exc

        changed_layers: list[int] = []
        if (
            physical_to_logical_map_cpu is not None
            and new_physical_to_logical_map is not None
        ):
            changed_layers = (
                (physical_to_logical_map_cpu != new_physical_to_logical_map)
                .any(dim=1)
                .nonzero()
                .flatten()
                .tolist()
            )
        if not changed_layers:
            # A rank without a new placement (planner failure, stop or fault
            # recovery) also joins this collective, which cancels the cycle on
            # every rank.
            if not _all_ranks_rebalancing(
                state,
                model_state,
                eplb_cpu_group,
                ep_rank,
                reset_epoch,
                "empty cycle",
                policy_error,
            ):
                return
            # Nothing to transfer, but the main thread still has to clear
            # model_state.rebalanced.
            empty_cycle = AsyncEplbCycleComplete(consumed_event=CpuGpuEvent())
            if not _publish_result_and_wait(
                state, model_state, empty_cycle, stream, reset_epoch, 2 * num_layers
            ):
                return

        migration_batches_by_layer = None
        if (
            changed_layers
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
            and state.parallel_config.eplb_config.migration_batching_enabled
        ):
            assert physical_to_logical_map_cpu is not None
            assert new_physical_to_logical_map is not None
            profile_name = "eplb: schedule migration batches"
            num_local_experts = model_state.model.expert_weights[0][0].shape[0]
            # The placement snapshots stay fixed for this rebalance cycle.
            # Precompute the changed layers' schedules once, but execute
            # transfers one layer at a time below to preserve the migration
            # lifecycle. This profiling range therefore covers scheduling for
            # every changed layer.
            with torch.profiler.record_function(profile_name):
                migration_batches_by_layer = dict(
                    zip(
                        changed_layers,
                        schedule_migration_batches_for_layers(
                            num_local_experts,
                            physical_to_logical_map_cpu[changed_layers].numpy(),
                            new_physical_to_logical_map[changed_layers].numpy(),
                        ),
                    )
                )

        # Execute one changed EPLB layer transfer per model forward pass. Each
        # iteration of this loop will copy the new set of expert weights into
        # model_state.expert_buffer, which will be consumed by the main thread in
        # move_to_workspace.
        # We sync the rebalanced flag across ranks before each iteration so
        # all ranks make a coordinated decision to continue or stop.
        num_transferred = 0
        for changed_idx, layer_idx in enumerate(changed_layers):
            if state.ft_reset_epoch == reset_epoch:
                model_state.worker_progress = 2 * layer_idx
            if not _all_ranks_rebalancing(
                state,
                model_state,
                eplb_cpu_group,
                ep_rank,
                reset_epoch,
                f"layer {layer_idx}",
            ):
                return

            assert physical_to_logical_map_cpu is not None
            assert new_physical_to_logical_map is not None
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
                enable_migration_batching=(
                    state.parallel_config.eplb_config.migration_batching_enabled
                ),
                migration_batches=(
                    # This is only the current layer's schedule; it does not
                    # combine transfers from different layers.
                    migration_batches_by_layer[layer_idx]
                    if migration_batches_by_layer is not None
                    else None
                ),
            )

            # Wait until all writes to expert_buffer have finished before making the
            # AsyncEplbLayerResult visible to the main thread.
            if stream is not None:
                stream.synchronize()

            # This event guarantees that expert_buffer will not be overwritten by
            # subsequent iterations of this loop until the main thread has consumed
            # it. Record is called by the main thread after move_from_buffer().
            consumed_event = CpuGpuEvent()

            result = AsyncEplbLayerResult(
                layer_idx=layer_idx,
                new_physical_to_logical_map=new_physical_to_logical_map[layer_idx],
                transfer_metadata=transfer_metadata,
                completes_cycle=changed_idx == len(changed_layers) - 1,
                consumed_event=consumed_event,
            )
            # Block this thread until the main thread and main stream
            # finish copying model_state.expert_buffer into
            # model_state.model.expert_weights[layer_idx]
            if not _publish_result_and_wait(
                state, model_state, result, stream, reset_epoch, 2 * layer_idx + 1
            ):
                return
            num_transferred += 1
        if (
            ep_rank == 0
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
        ):
            logger.info(
                "Async EPLB rearranged %d/%d layers of %s in %.2f s.",
                num_transferred,
                num_layers,
                model_state.model_name,
                time.perf_counter() - t_start,
            )
