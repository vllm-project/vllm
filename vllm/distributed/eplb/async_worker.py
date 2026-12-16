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
    AsyncEplbLayerResult,
    plan_packed_layer_batches,
    transfer_layer,
    transfer_packed_layers,
)

if TYPE_CHECKING:
    from .eplb_state import EplbModelState, EplbState
    from .policy import AbstractEplbPolicy, CovarianceEplbStats

logger = init_logger(__name__)


def _transfer_packed_cycle(
    state: "EplbState",
    model_state: "EplbModelState",
    reset_epoch: int,
    stream: torch.Stream | None,
    eplb_group: torch.distributed.ProcessGroup,
    eplb_cpu_group: torch.distributed.ProcessGroup,
    physical_to_logical_map_cpu: torch.Tensor | None,
    new_physical_to_logical_map: torch.Tensor | None,
    policy_error: Exception | None,
) -> tuple[int, int] | None:
    """Pack changed layers into the existing 1-layer buffer (0 extra HBM)."""

    def _coord_continue(err: Exception | None) -> bool:
        stopping = state.async_worker_stop.is_set()
        flag = torch.tensor(
            [
                int(
                    model_state.rebalanced
                    and state.ft_reset_epoch == reset_epoch
                    and not stopping
                    and err is None
                ),
                int(err is not None and not stopping),
            ],
            dtype=torch.int32,
            device="cpu",
        )
        torch.distributed.all_reduce(flag, group=eplb_cpu_group)
        if int(flag[1].item()):
            raise EplbPolicyProcessError(
                "EPLB policy process failed on at least one rank"
            ) from err
        if int(flag[0].item()) != eplb_cpu_group.size():
            if state.ft_reset_epoch == reset_epoch:
                for cancelled in state.model_states.values():
                    cancelled.rebalanced = False
            return False
        return True

    if not _coord_continue(policy_error):
        return None
    assert physical_to_logical_map_cpu is not None
    assert new_physical_to_logical_map is not None
    assert model_state.communicator is not None

    num_layers = model_state.model.num_moe_layers
    packed_batches = plan_packed_layer_batches(
        physical_to_logical_map_cpu.numpy(),
        new_physical_to_logical_map.numpy(),
        num_local_experts=model_state.model.expert_weights[0][0].shape[0],
        ep_size=eplb_group.size(),
        max_layers_per_batch=8,
    )
    pre_l2p_all = pre_rep_all = None
    if packed_batches:
        from .eplb_state import compute_logical_maps

        pre_l2p_all, pre_rep_all = compute_logical_maps(
            new_physical_to_logical_map,
            model_state.logical_to_physical_map.shape[1],
        )

    work_batches: list[list[int]] = packed_batches or [[]]
    transferred_layers = 0
    for b_idx, batch_layers in enumerate(work_batches):
        if (
            state.ft_reset_epoch != reset_epoch
            and eplb_cpu_group is not get_eplb_group().cpu_group
        ):
            return None
        rep_layer = batch_layers[-1] if batch_layers else (num_layers - 1)
        if state.ft_reset_epoch == reset_epoch:
            model_state.worker_progress = 2 * rep_layer
        if b_idx > 0 and not _coord_continue(None):
            return None

        packed_commits = None
        if batch_layers:
            transferred_layers += len(batch_layers)
            packed_commits = transfer_packed_layers(
                batch_layers=batch_layers,
                old_indices_all_cpu=physical_to_logical_map_cpu,
                new_indices_all_cpu=new_physical_to_logical_map,
                all_expert_weights=model_state.model.expert_weights,
                ep_group=eplb_group,
                communicator=model_state.communicator,
                stream=stream,
            )
            if pre_l2p_all is not None and pre_rep_all is not None:
                for item in packed_commits:
                    item.logical_to_physical_map = pre_l2p_all[item.layer_idx]
                    item.logical_replica_count = pre_rep_all[item.layer_idx]
            if stream is not None:
                stream.synchronize()

        if state.async_worker_stop.is_set():
            return None
        if state.ft_reset_epoch == reset_epoch:
            consumed_event = CpuGpuEvent()
            model_state.pending_result = AsyncEplbLayerResult(
                layer_idx=rep_layer,
                new_physical_to_logical_map=new_physical_to_logical_map[rep_layer],
                transfer_metadata=None,
                consumed_event=consumed_event,
                packed_layers=packed_commits,
                is_last=(b_idx == len(work_batches) - 1),
            )
            model_state.worker_progress = 2 * rep_layer + 1
            if state.ft_reset_epoch != reset_epoch:
                model_state.pending_result = None
            else:
                while not consumed_event.wait(stream=stream, timeout=0.1):
                    if state.async_worker_stop.is_set():
                        return None
                if stream is not None:
                    stream.synchronize()
                assert model_state.pending_result is None
    return transferred_layers, len(packed_batches)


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


def _rebalance_covariance_shard(
    policy: "AbstractEplbPolicy | EplbPolicyProcess",
    stats: "CovarianceEplbStats",
    old_map: torch.Tensor,
    group: torch.distributed.ProcessGroup,
) -> torch.Tensor:
    """Solve a strided layer shard and exchange only the resulting slot maps."""
    from .policy.covariance import gather_layer_shards

    old = old_map[group.rank() :: group.size()].contiguous()
    error = None
    try:
        local = policy.rebalance_experts(stats, old) if len(old) else old.long()
    except Exception as exc:
        # All peers must enter the gather even if one child died.
        error = exc
        local = torch.full_like(old, -1, dtype=torch.long)
    plan = gather_layer_shards(local, len(old_map), group)
    if (plan[: group.size(), 0] < 0).any():
        raise EplbPolicyProcessError(
            "Covariance planning failed on at least one rank"
        ) from error
    return plan


def run_rebalance_experts(
    model_state: "EplbModelState",
    eplb_state: "EplbState",
    physical_to_logical_map_cpu: torch.Tensor,
    stream: torch.Stream,
) -> torch.Tensor:
    pending_meta = getattr(model_state, "_pending_window_meta", None)
    if pending_meta is not None:
        from .eplb_communicator import SymmMemEplbCommunicator
        from .policy.abstract import CovarianceEplbStats
        from .policy.covariance import (
            CovarianceEplbPolicy,
            compute_load_gram_from_window,
            infer_load_duplication,
            reduce_window_totals,
        )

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

        group = get_eplb_group().cpu_group
        single_domain = isinstance(model_state.communicator, SymmMemEplbCommunicator)
        # Built-in covariance solves layers independently. Keep arbitrary policies
        # and fault-tolerant deployments on the original collective sequence.
        shard = (
            type(eplb_state.policy) is CovarianceEplbPolicy
            and single_domain
            and not eplb_state.parallel_config.enable_fault_tolerance
            and not eplb_state.parallel_config.enable_elastic_ep
            and num_groups == 1
            and num_replicas == model_state.model.num_logical_experts
            and num_replicas % num_gpus == 0
            and num_gpus > 1
        )
        load_sum, load_gram, act_steps = compute_load_gram_from_window(
            expert_load_window_cpu=win_cpu,
            physical_to_logical_cpu=physical_to_logical_map_cpu,
            num_logical_experts=model_state.model.num_logical_experts,
            num_gpus=num_gpus,
            cpu_group=group,
            tile_m=model_state.moe_tile_m,
            shard_layers=shard,
        )
        stats = CovarianceEplbStats(
            global_expert_load_window=load_sum,
            expert_load_gram=load_gram,
            active_steps=act_steps,
            single_nvlink_domain=single_domain,
            num_replicas=num_replicas,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=num_gpus,
            step_interval=eplb_state.expert_rearrangement_step_interval,
            load_duplication=infer_load_duplication(
                model_state.model, eplb_state.parallel_config
            ),
        )
        if shard:
            stats.global_window_totals = reduce_window_totals(
                load_sum, act_steps, group
            )
            if group.rank() == 0:
                logger.info_once(
                    "Sharding covariance EPLB across %d NVLink ranks", num_gpus
                )
            return _rebalance_covariance_shard(
                eplb_state.policy_process or eplb_state.policy,
                stats,
                physical_to_logical_map_cpu,
                group,
            )
        model_state.eplb_stats = stats

    assert model_state.eplb_stats is not None
    eplb_stats = model_state.eplb_stats

    # Stage D2H via pre-allocated pinned memory so transfers do not stall the
    # main CUDA stream.
    with device_stream(stream):
        load_win = eplb_stats.global_expert_load_window
        pin_load = getattr(model_state, "_pin_load_window", None)
        if (
            pin_load is not None
            and load_win.is_cuda
            and pin_load.shape == load_win.shape
            and pin_load.dtype == load_win.dtype
        ):
            pin_load.copy_(load_win, non_blocking=True)
            if stream is not None:
                stream.synchronize()
            eplb_stats.global_expert_load_window = pin_load.clone()
        else:
            eplb_stats.global_expert_load_window = load_win.cpu()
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

        # Fast path: pack multiple changed layers into the existing 1-layer
        # symmetric-memory buffer (0 extra HBM) via 0-SM Copy Engine rounds.
        transferred_layers = 0
        num_batches = 0
        if (
            not is_profile
            and migration_batches_by_layer is None
            and getattr(model_state.communicator, "supports_packed_layers", False)
        ):
            packed_res = _transfer_packed_cycle(
                state=state,
                model_state=model_state,
                reset_epoch=reset_epoch,
                stream=stream,
                eplb_group=eplb_group,
                eplb_cpu_group=eplb_cpu_group,
                physical_to_logical_map_cpu=physical_to_logical_map_cpu,
                new_physical_to_logical_map=new_physical_to_logical_map,
                policy_error=policy_error,
            )
            if packed_res is None:
                return
            transferred_layers, num_batches = packed_res
            layer_idx = num_layers

        # Execute one EPLB layer transfer per model forward pass. Each iteration
        # of this loop will copy the new set of expert weights into
        # model_state.expert_buffer, which will be consumed by the main thread in
        # move_to_workspace.
        # We sync the rebalanced flag across ranks before each iteration so
        # all ranks make a coordinated decision to continue or stop.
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
                "Async EPLB rearranged %d/%d layers (%d changed, %d batches) of %s "
                "in %.2f s.",
                layer_idx,
                num_layers,
                transferred_layers,
                num_batches or transferred_layers,
                model_state.model_name,
                time.perf_counter() - t_start,
            )
