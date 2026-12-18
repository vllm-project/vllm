# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
from torch.distributed import TCPStore

from vllm.config import set_current_vllm_config
from vllm.config.utils import hash_config_cached
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_eplb_group,
    get_pp_group,
    get_tp_group,
    stateless_destroy_torch_distributed_process_group,
    stateless_init_torch_distributed_process_group,
)
from vllm.distributed.eplb.eplb_communicator import NixlEplbCommunicator
from vllm.distributed.utils import (
    allocate_group_ports,
    enter_steady_state,
    fetch_group_ports,
    get_cached_tcp_store_client,
    set_gloo_backend_timeout,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_ip
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.serial_utils import run_method
from vllm.v1.worker.sentinel.eplb_redistribute import (
    compute_dead_ep_ranks,
    mark_dead_expert_slots_inplace,
    redistribute_expert_placement,
    reload_experts_from_disk,
    reset_eplb_async_state,
)

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# All2all backends that support fault-tolerant timeout + rank masking,
# required for FT under DP+EP MoE deployments.
FT_BACKEND_SET = frozenset({"deepep_low_latency", "nixl_ep", "mooncake_ep"})


def _synchronize_expert_load_stats_iterations(
    model_runner: object,
    store: TCPStore,
    recovery_round: str,
    dead_ep_ranks: set[int],
    timeout: timedelta | None,
) -> list[int] | None:
    if getattr(model_runner, "eep_eplb_suppressed", False):
        return None
    stats = getattr(model_runner, "expert_load_stats", None)
    if stats is None:
        return None

    resume_iterations = stats.iterations
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, tracker in enumerate(stats.trackers):
        ep_group = tracker.ep_group
        ranks = tuple(ep_group.ranks) if ep_group is not None else (index,)
        groups.setdefault(ranks, []).append(index)

    for ranks, indices in groups.items():
        tracker = stats.trackers[indices[0]]
        ep_group = tracker.ep_group
        if ep_group is None or ep_group.world_size == 1:
            continue
        alive_ranks = [
            rank for rank in range(ep_group.world_size) if rank not in dead_ep_ranks
        ]
        if ep_group.rank_in_group not in alive_ranks:
            raise RuntimeError("Sentinel retry included a failed EP rank")

        group_key = "_".join(map(str, ranks))
        prefix = f"ft_stats_clock_{recovery_round}_{group_key}"
        local_iteration = max(stats.iteration_for_tracker(index) for index in indices)
        store.set(f"{prefix}_{ep_group.rank_in_group}", str(local_iteration).encode())
        keys = [f"{prefix}_{rank}" for rank in alive_ranks]
        if timeout is None:
            store.wait(keys)
        else:
            store.wait(keys, timeout)
        resume_iteration = max(int(store.get(key)) for key in keys)
        for index in indices:
            resume_iterations[index] = resume_iteration
    return resume_iterations


def _reinit_cpu_group(
    group: "GroupCoordinator",
    store: TCPStore,
    key: str,
    rank: int,
    size: int,
    timeout: timedelta | None = None,
) -> None:
    """Rebuild a group's Gloo cpu_group over a port coordinated via `store`"""
    # Rendezvous recovery groups on their actual leader hosts: DP replicas and
    # pipeline stages can span nodes independently of the deployment master.
    if rank == 0:
        store.set(f"{key}_host", get_ip())
    host = store.get(f"{key}_host").decode()
    if rank == 0:
        ports, socks = allocate_group_ports(store, key, host, 1)
        port, listen_socket = ports[0], socks[0]
    else:
        port, listen_socket = fetch_group_ports(store, key, 1)[0], None
    new_group = stateless_init_torch_distributed_process_group(
        host,
        port,
        rank,
        size,
        backend="gloo",
        listen_socket=listen_socket,
        timeout=timeout,
    )
    stateless_destroy_torch_distributed_process_group(group.cpu_group)
    group.cpu_group = new_group


class WorkerSentinel:
    """Holds FT state for a single worker (mask tensors, DP config).

    Methods are called via collective_rpc from EngineCoreSentinel.
    """

    def __init__(self, worker: "Worker"):
        self.worker = worker
        all2all_backend = worker.parallel_config.all2all_backend
        if all2all_backend not in FT_BACKEND_SET:
            raise ValueError(
                f"Fault tolerance requires an FT-capable all2all backend "
                f"(one of {sorted(FT_BACKEND_SET)}), but got '{all2all_backend}'."
            )
        # Recover registered draft experts: until draft reload is supported,
        # reject MoE drafts before serving rather than leaving stale EP mappings.
        spec_config = worker.vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.draft_model_config is not None
            and spec_config.draft_model_config.is_moe
        ):
            raise ValueError("Fault tolerance does not support MoE draft models yet.")
        if worker.parallel_config.prefill_context_parallel_size > 1:
            raise ValueError("Fault tolerance does not support PCP yet.")
        self._device_cleanup_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="FTDeviceCleanup"
        )

    def shutdown(self) -> None:
        # Finish communicator retirement before distributed shutdown so global
        # teardown cannot reach old NCCL groups before the cleanup aborts them.
        self._device_cleanup_executor.shutdown(wait=True)

    def handle_command(self, ft_request: FaultToleranceRequest):
        """Dispatch an FT command by instruction name."""
        with set_current_vllm_config(self.worker.vllm_config):
            return run_method(self, ft_request.instruction, (ft_request,), {})

    def activate_cpu_group_timeouts(self, ft_request: FaultToleranceRequest):
        enter_steady_state()
        parallel_config = self.worker.parallel_config
        timeout_seconds = parallel_config.cpu_distributed_timeout_seconds
        if timeout_seconds is None:
            return
        timeout = timedelta(seconds=timeout_seconds)
        groups = [get_dp_group(), get_tp_group(), get_pp_group()]
        if parallel_config.enable_expert_parallel:
            groups.append(get_ep_group())
        if parallel_config.enable_eplb and parallel_config.eplb_config.rebalance:
            groups.append(get_eplb_group())
        for group in groups:
            if group.world_size > 1:
                set_gloo_backend_timeout(group.cpu_group, timeout)
                # GroupCoordinator caches cpu_timeout at init (None under FT
                # startup); its cpu_all_reduce_ forwards it, so update both.
                group.cpu_timeout = timeout

    def pause(self, ft_request: FaultToleranceRequest):
        self.worker.synchronize_device()

    def retry(self, ft_request: FaultToleranceRequest):
        torch.accelerator.synchronize()
        params = ft_request.params
        # After a scale_down the DP master may be re-elected and the rebuilt
        # gloo group is dense over the alive slots.
        master_ip = params["dp_master_ip"]
        dp_group_rank = params["dp_group_rank"]
        dp_group_size = params["dp_group_size"]
        round_key = params["recovery_round"]
        store = get_cached_tcp_store_client(master_ip, params["recovery_store_port"])
        dead_ep_ranks = compute_dead_ep_ranks(
            params["dead_dp_ranks"],
            self.worker.parallel_config.tensor_parallel_size,
            self.worker.parallel_config.prefill_context_parallel_size,
        )
        stats_resume_iterations = _synchronize_expert_load_stats_iterations(
            self.worker.model_runner,
            store,
            str(round_key),
            dead_ep_ranks,
            self.worker.parallel_config.cpu_distributed_timeout,
        )
        self._clean_worker_state()
        reset_eplb_async_state(
            self.worker.model_runner.eplb_state,
            model_runner=self.worker.model_runner,
            stats_resume_iterations=stats_resume_iterations,
        )
        if self.worker.parallel_config.data_parallel_size > 1:
            get_ep_all2all_manager().clean_buffers()
            world_size = self.worker.parallel_config.world_size
            dp_index = self.worker.rank % world_size
            _reinit_cpu_group(
                get_dp_group(),
                store,
                f"ft_dp_port_{round_key}_{dp_index}",
                dp_group_rank,
                dp_group_size,
                timeout=self.worker.parallel_config.cpu_distributed_timeout,
            )
            get_dp_group().dead_dp_ranks = set(params["dead_dp_ranks"])

            # clean_buffers wiped the mask; replay masks for the cumulative dead set.
            tp_size = self.worker.parallel_config.tensor_parallel_size
            pcp_size = self.worker.parallel_config.prefill_context_parallel_size
            all2all_manager = get_ep_all2all_manager()
            for ep_rank in compute_dead_ep_ranks(
                params["dead_dp_ranks"], tp_size, pcp_size
            ):
                all2all_manager.update_mask(ep_rank, masked=True)

            if (
                self.worker.parallel_config.enable_eplb
                and self.worker.parallel_config.eplb_config.rebalance
                and not self.worker.model_runner.eep_eplb_suppressed
            ):
                self._reinit_eplb_groups(store, round_key)
        if self.worker.parallel_config.tensor_parallel_size > 1:
            # The per-step TP barrier (dp_utils) leaves the group in a
            # timed-out state on fault; rebuild it for a clean slate.
            tp_group = get_tp_group()
            # Pipeline-stage recovery ports: each stage owns a distinct TP group.
            pp_rank = get_pp_group().rank_in_group
            _reinit_cpu_group(
                tp_group,
                store,
                f"ft_tp_port_{round_key}_{dp_group_rank}_{pp_rank}",
                tp_group.rank_in_group,
                tp_group.world_size,
                timeout=self.worker.parallel_config.cpu_distributed_timeout,
            )

    def scale_down(self, ft_request: FaultToleranceRequest):
        model_runner = self.worker.model_runner
        eplb_config = self.worker.parallel_config.eplb_config
        if model_runner.eplb_state is None or eplb_config.num_redundant_experts <= 0:
            raise ValueError(
                "[FT] scale_down requires EPLB with num_redundant_experts > 0 "
                "to re-host the dead rank's experts."
            )
        tp_size = self.worker.parallel_config.tensor_parallel_size
        pcp_size = self.worker.parallel_config.prefill_context_parallel_size
        dead_dp_ranks = ft_request.params["dead_dp_ranks"]
        dead_ep_ranks = compute_dead_ep_ranks(dead_dp_ranks, tp_size, pcp_size)
        # Suppress EPLB async rebalancing before retry so it skips the EPLB
        # group reinit; placement is fixed by the redistribution below.
        model_runner.eep_eplb_suppressed = True
        self.retry(ft_request)
        eplb_state = model_runner.eplb_state
        async_worker = eplb_state.async_worker
        policy_process = eplb_state.policy_process
        eplb_state.async_worker_stop.set()

        def disconnect_eplb_peers() -> None:
            eplb_state.stop_async_loop()
            for ms in eplb_state.model_states.values():
                if isinstance(ms.communicator, NixlEplbCommunicator):
                    ms.communicator.disconnect_ranks(sorted(dead_ep_ranks))

        def wait_for_eplb() -> None:
            if policy_process is not None:
                policy_process.close()
            if async_worker is not None:
                async_worker.join()
            # Shutdown may have already closed the cleanup executor.
            with suppress(RuntimeError):
                self._device_cleanup_executor.submit(
                    self._run_device_cleanup, [disconnect_eplb_peers]
                )

        threading.Thread(
            target=wait_for_eplb, name="FTEplbCleanup", daemon=True
        ).start()

        if self.worker.parallel_config.all2all_backend == "nixl_ep":
            newly_dead_ep_ranks = compute_dead_ep_ranks(
                ft_request.params["newly_dead_dp_ranks"], tp_size, pcp_size
            )
            get_ep_all2all_manager().disconnect_failed_ranks(
                sorted(newly_dead_ep_ranks)
            )

        self._redistribute_experts(dead_ep_ranks)

        groups = [get_dp_group(), get_ep_group()]
        # Preserve static EPLB scale-down: disk reload needs no transfer group.
        if eplb_config.rebalance:
            groups.append(get_eplb_group())
        retired = []
        for group in groups:
            if (cleanup := group.retire_device_collectives()) is not None:
                retired.append(cleanup)
        self._device_cleanup_executor.submit(self._run_device_cleanup, retired)

        logger.info(
            "[FT] Worker scale_down complete: dp_group_size=%d, "
            "dp_group_rank=%d, dead_ep_ranks=%s, eplb_suppressed=True",
            ft_request.params["dp_group_size"],
            ft_request.params["dp_group_rank"],
            sorted(dead_ep_ranks),
        )

    def _run_device_cleanup(
        self,
        retired: Sequence[Callable[[], None]],
    ) -> None:
        device = self.worker.device
        assert device is not None
        current_platform.set_device(device)

        for cleanup in retired:
            try:
                cleanup()
            except Exception:
                logger.exception("[FT] Failed to retire device communicator")

    def query_mask(self, ft_request: FaultToleranceRequest) -> dict:
        """Query the mask on a side stream."""
        with torch.cuda.stream(torch.cuda.Stream()):
            mask = get_ep_all2all_manager().query_active_mask()
            return {"mask": mask.tolist()}

    def _reinit_eplb_groups(self, store: TCPStore, round_key: str) -> None:
        """Reinit the EP/EPLB Gloo groups and refresh the EPLB
        communicator's cpu_group reference."""
        # Pipeline-stage recovery ports: EP/EPLB leaders must not share keys.
        pp_rank = get_pp_group().rank_in_group
        for key_suffix, get_group in [
            ("ep", get_ep_group),
            ("eplb", get_eplb_group),
        ]:
            group = get_group()
            _reinit_cpu_group(
                group,
                store,
                f"ft_{key_suffix}_port_{round_key}_{pp_rank}",
                group.rank_in_group,
                group.world_size,
                timeout=self.worker.parallel_config.cpu_distributed_timeout,
            )
            logger.info("[FT] Reinited %s Gloo group", key_suffix)

        eplb_state = self.worker.model_runner.eplb_state
        assert eplb_state is not None
        eplb_group = get_eplb_group()
        for ms in eplb_state.model_states.values():
            if hasattr(ms.communicator, "_cpu_group"):
                ms.communicator._cpu_group = eplb_group.cpu_group

    def _eplb_model_state(self):
        model_runner = self.worker.model_runner
        assert model_runner.eplb_state is not None
        return model_runner.eplb_state.model_states[
            hash_config_cached(model_runner.model_config)
        ]

    def _redistribute_experts(self, dead_ep_ranks: set[int]) -> None:
        """One-shot expert redistribution after scale-down."""
        model_runner = self.worker.model_runner
        eplb_model_state = self._eplb_model_state()

        p2l = eplb_model_state.physical_to_logical_map
        num_logical = eplb_model_state.logical_replica_count.shape[1]
        ep_world_size = get_ep_group().world_size
        num_local_experts = p2l.shape[1] // ep_world_size

        mark_dead_expert_slots_inplace(p2l, dead_ep_ranks, num_local_experts)
        reassignments = redistribute_expert_placement(
            p2l, num_logical, num_local_experts
        )
        # p2l was updated in place; the commit derives l2p/lrc from it.
        eplb_model_state._commit_eplb_maps(p2l.cpu())
        # Preserve physical expert IDs: slot ownership is unchanged by EPLB;
        # only the logical expert stored in each surviving slot changes.

        if reassignments:
            reload_experts_from_disk(
                model_runner.model,
                self.worker.vllm_config,
                reassignments,
                p2l,
            )

        logger.info(
            "[FT] Expert redistribution: num_logical=%d, "
            "ep_world_size=%d, reassignments=%d",
            num_logical,
            ep_world_size,
            len(reassignments),
        )

    def _clean_worker_state(self):
        model_runner = self.worker.model_runner
        model_runner.execute_model_state = None
        for req_id in list(model_runner.req_states.req_id_to_index):
            model_runner._remove_request(req_id)
