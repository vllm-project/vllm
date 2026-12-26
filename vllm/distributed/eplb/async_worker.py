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
from .policy_process import EplbPolicyProcess, EplbPolicyProcessError
from .rebalance_execute import AsyncEplbLayerResult, RowIndexRing, transfer_layer

if TYPE_CHECKING:
    from .eplb_state import EplbModelState, EplbState

logger = init_logger(__name__)


class AsyncEplbStaging:
    """Per-model scratch shared across the worker and the layer commit thread."""

    @torch.inference_mode(False)
    def __init__(self, model_state: "EplbModelState"):
        # The worker writes these tensors outside the model's inference context.
        def pinned_like(tensor: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(tensor, device="cpu", pin_memory=True)

        self.physical_to_logical = pinned_like(
            model_state.physical_to_logical_map_buffer
        )
        self.logical_to_physical = pinned_like(model_state.logical_to_physical_map)
        self.replica_count = pinned_like(model_state.logical_replica_count)
        self.load_window = pinned_like(model_state.last_expert_load)
        device = model_state.physical_to_logical_map.device
        self.row_indices = (
            RowIndexRing(device, model_state.model.num_local_physical_experts)
            if device.type == "cuda"
            else None
        )

    def snapshot(
        self, placement: torch.Tensor, loads: torch.Tensor, stream: torch.Stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Copy both inputs on the worker stream before the CPU policy reads them.
        active = self.physical_to_logical[:, : placement.shape[1]]
        active.copy_(placement, non_blocking=True)
        self.load_window.copy_(loads, non_blocking=True)
        stream.synchronize()
        # Layer commits reuse the placement rows during this cycle.
        return active.clone(), self.load_window.clone()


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

    with device_stream(stream):
        if not eplb_stats.global_expert_load_window.is_cpu:
            eplb_stats.global_expert_load_window = (
                eplb_stats.global_expert_load_window.cpu()
            )
        if isinstance(eplb_stats, PhasedEplbStats):
            eplb_stats.prefill_expert_load_window = (
                eplb_stats.prefill_expert_load_window.cpu()
            )
    # Compute new expert mappings for the model
    policy = eplb_state.policy_process or eplb_state.policy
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
    while not state.async_worker_stop.is_set():
        if not state.rearrange_event.wait_for_record(timeout=0.1):
            continue
        # Preserve the signal's epoch even if waiting on the device fails.
        reset_epoch = state.rearrange_epoch
        eplb_cpu_group = state.rearrange_cpu_group
        try:
            state.rearrange_event.wait_on_device(stream)
            if state.async_worker_stop.is_set():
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
        new_physical_to_logical_map = None
        if state.ft_reset_epoch == reset_epoch and not state.async_worker_stop.is_set():
            # Snapshot the physical_to_logical_map (synchronized with
            # rearrange_event) and copy it to CPU
            with device_stream(stream):
                staging = model_state.async_staging
                placement = model_state.physical_to_logical_map
                if staging is not None and stream is not None:
                    stats = model_state.eplb_stats
                    assert stats is not None
                    physical_to_logical_map_cpu, stats.global_expert_load_window = (
                        staging.snapshot(
                            placement, stats.global_expert_load_window, stream
                        )
                    )
                else:
                    physical_to_logical_map_cpu = placement.cpu()
            try:
                new_physical_to_logical_map = run_rebalance_experts(
                    model_state, state, physical_to_logical_map_cpu, stream
                )
            except EplbPolicyProcessError as exc:
                policy_error = exc

        migration_batches_by_layer = None
        if (
            policy_error is None
            and new_physical_to_logical_map is not None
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

        # Execute one EPLB layer transfer per model forward pass. Each iteration
        # of this loop will copy the new set of expert weights into
        # model_state.expert_buffer, which will be consumed by the main thread in
        # move_to_workspace.
        # We sync the rebalanced flag across ranks before each iteration so
        # all ranks make a coordinated decision to continue or stop.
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

            # Do not publish a stale transfer. The next layer's collective
            # coordinates cancellation with peers still finishing this layer.
            if state.async_worker_stop.is_set():
                return
            if state.ft_reset_epoch == reset_epoch:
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
