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
from .rebalance_execute import AsyncEplbLayerResult, transfer_layer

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
    pending_meta = getattr(model_state, "_pending_window_meta", None)
    if pending_meta is not None:
        from .policy.abstract import CovarianceEplbStats
        from .policy.covariance import compute_load_gram_from_window_cpu

        num_replicas, num_groups, num_nodes, num_gpus = pending_meta
        model_state._pending_window_meta = None
        assert model_state._window_snapshot is not None

        with device_stream(stream):
            pin_win = getattr(model_state, "_pin_window_snapshot", None)
            if (
                pin_win is not None
                and model_state._window_snapshot.is_cuda
                and pin_win.shape == model_state._window_snapshot.shape
                and pin_win.dtype == model_state._window_snapshot.dtype
            ):
                pin_win.copy_(model_state._window_snapshot, non_blocking=True)
                if stream is not None:
                    stream.synchronize()
                win_cpu = pin_win.clone()
            else:
                win_cpu = model_state._window_snapshot.cpu()

        load_sum, load_gram, act_steps = compute_load_gram_from_window_cpu(
            expert_load_window_cpu=win_cpu,
            physical_to_logical_cpu=physical_to_logical_map_cpu,
            num_logical_experts=model_state.model.num_logical_experts,
            num_gpus=num_gpus,
            cpu_group=get_eplb_group().cpu_group,
            tile_m=model_state.moe_tile_m,
        )
        model_state.eplb_stats = CovarianceEplbStats(
            global_expert_load_window=load_sum,
            expert_load_gram=load_gram,
            active_steps=act_steps,
            num_replicas=num_replicas,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=num_gpus,
        )

    assert model_state.eplb_stats is not None
    eplb_stats = model_state.eplb_stats

    # Stage D2H via pre-allocated pinned memory so transfers do not stall the
    # main CUDA stream.
    copied_pinned: list[tuple[str, torch.Tensor]] = []
    with device_stream(stream):
        pin_pairs = (
            (
                "global_expert_load_window",
                getattr(model_state, "_pin_load_window", None),
            ),
            ("expert_load_gram", getattr(model_state, "_pin_load_gram", None)),
            ("active_steps", getattr(model_state, "_pin_active_steps", None)),
        )
        for attr, pin_buf in pin_pairs:
            gpu_t = getattr(eplb_stats, attr, None)
            if gpu_t is None or not gpu_t.is_cuda:
                continue
            if (
                pin_buf is not None
                and pin_buf.shape == gpu_t.shape
                and pin_buf.dtype == gpu_t.dtype
            ):
                pin_buf.copy_(gpu_t, non_blocking=True)
                copied_pinned.append((attr, pin_buf))
            else:
                setattr(eplb_stats, attr, gpu_t.cpu())
        if copied_pinned:
            if stream is not None:
                stream.synchronize()
            for attr, pin_buf in copied_pinned:
                setattr(eplb_stats, attr, pin_buf.clone())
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
        if not is_profile and not model_state.rebalanced:
            continue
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
                p2l = model_state.physical_to_logical_map
                pin_p2l = getattr(model_state, "_pin_p2l_layers", None)
                if (
                    pin_p2l is not None
                    and p2l.is_cuda
                    and pin_p2l.shape == p2l.shape
                    and pin_p2l.dtype == p2l.dtype
                ):
                    pin_p2l.copy_(p2l, non_blocking=True)
                    if stream is not None:
                        stream.synchronize()
                    physical_to_logical_map_cpu = pin_p2l.clone()
                else:
                    physical_to_logical_map_cpu = p2l.cpu()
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
        transferred_layers = 0
        while layer_idx < num_layers:
            if (
                state.ft_reset_epoch != reset_epoch
                and eplb_cpu_group is not get_eplb_group().cpu_group
            ):
                return
            if state.ft_reset_epoch == reset_epoch:
                model_state.worker_progress = 2 * layer_idx
            stopping = state.async_worker_stop.is_set()
            layer_changed = (
                is_profile
                or physical_to_logical_map_cpu is None
                or new_physical_to_logical_map is None
                or not torch.equal(
                    physical_to_logical_map_cpu[layer_idx],
                    new_physical_to_logical_map[layer_idx],
                )
            )
            flag = torch.tensor(
                [
                    int(
                        model_state.rebalanced
                        and state.ft_reset_epoch == reset_epoch
                        and not stopping
                        and policy_error is None
                    ),
                    int(policy_error is not None and not stopping),
                    int(layer_changed),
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
            if int(flag[2].item()) == 0:
                # Skip unchanged layers; keep a final-layer sentinel so
                # _move_to_workspace resets rebalanced cleanly.
                if layer_idx < num_layers - 1:
                    layer_idx += 1
                    continue
                transfer_metadata = None
            else:
                transferred_layers += 1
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

                # Wait until all writes to expert_buffer have finished before
                # making the AsyncEplbLayerResult visible to the main thread.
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
                "Async EPLB rearranged %d/%d layers (%d changed) of %s in %.2f s.",
                layer_idx,
                num_layers,
                transferred_layers,
                model_state.model_name,
                time.perf_counter() - t_start,
            )
