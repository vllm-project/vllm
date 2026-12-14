# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.utils import multi_gpu_test
from vllm.config import EPLBConfig, ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.expert_load import ExpertLoadStatsConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_dcp_group,
    get_ep_group,
    get_pcp_group,
    get_tp_group,
)
from vllm.distributed.expert_load import ExpertLoadLayer, ExpertLoadState
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    init_distributed_environment,
)
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.expert_load_stats import ExpertLoadStats, ExpertLoadStatsGroup


def _deferred_stats_reduce_worker(rank: int, init_method: str) -> None:
    world_size = 2
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    stats = None
    try:
        torch.accelerator.set_device_index(rank)
        device = torch.device(current_platform.device_type, rank)
        ep_group = GroupCoordinator(
            group_ranks=[list(range(world_size))],
            local_rank=rank,
            torch_distributed_backend="nccl",
            use_device_communicator=False,
            group_name="expert_load_stats_order_test",
        )
        stats = ExpertLoadStats(
            ExpertLoadStatsConfig(enabled=True, log_interval=1, window_size=2),
            [0],
            2,
            {"ep_rank": rank},
            device,
            slot_owners=[np.array([0, 1])],
            ep_group_size=world_size,
        )
        stats.ep_group = ep_group
        stats.active = True
        stats_group = ExpertLoadStatsGroup([stats])
        forward_marker = torch.tensor([rank + 1], device=device)

        if rank == 0:
            stats_group.begin_step(0)
            stats_group.finish_step(defer_report=True)
            dist.all_reduce(forward_marker, group=ep_group.device_group)
            stats_group.flush_pending_reports()
        else:
            dist.all_reduce(forward_marker, group=ep_group.device_group)
            stats_group.begin_step(1)
            stats_group.finish_step()

        assert forward_marker.item() == world_size + 1
    finally:
        if stats is not None:
            stats.close()
        dist.destroy_process_group()


def _context_parallel_stats_worker(rank: int, init_method: str) -> None:
    world_size = 4
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.accelerator.set_device_index(rank)
        device = torch.device(current_platform.device_type, rank)
        init_distributed_environment(local_rank=rank)
        topologies = [
            (1, 1, 4, 1, [1, 1, 1, 1]),
            (2, 2, 1, 2, [1, 1, 0, 0]),
            (1, 2, 2, 2, [0, 0, 0, 4]),
            (2, 1, 2, 1, [2, 1, 1, 0]),
        ]
        for dp_size, tp_size, pcp_size, dcp_size, expected in topologies:
            dp_rank = rank // (tp_size * pcp_size)
            config = VllmConfig(
                parallel_config=ParallelConfig(
                    data_parallel_size=dp_size,
                    data_parallel_size_local=dp_size,
                    data_parallel_rank=dp_rank,
                    tensor_parallel_size=tp_size,
                    prefill_context_parallel_size=pcp_size,
                    decode_context_parallel_size=dcp_size,
                    enable_expert_parallel=True,
                    is_moe_model=True,
                    all2all_backend="allgather_reducescatter",
                )
            )
            with set_current_vllm_config(config):
                ensure_model_parallel_initialized(tp_size, 1, pcp_size, dcp_size)
                tp_rank = get_tp_group().rank_in_group
                pcp_rank = get_pcp_group().rank_in_group
                dcp_rank = get_dcp_group().rank_in_group
                if pcp_size == 4:
                    assert (tp_rank, pcp_rank, dcp_rank) == (0, rank, 0)
                    routed_ids = torch.tensor([[pcp_rank]], device=device)
                    valid_tokens = routed_ids.shape[0]
                    context_num_tokens = valid_tokens
                    expected_local = None
                elif dp_size == 2 and pcp_size == 2:
                    assert (tp_rank, pcp_rank, dcp_rank) == (0, rank % 2, 0)
                    routed_ids = torch.tensor(
                        [[0], [0], [1], [1], [2], [3]], device=device
                    )
                    valid_tokens = [2, 1, 1, 0][rank]
                    context_num_tokens = [2, 1][dp_rank]
                    expected_local = [
                        [2, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 0],
                    ][rank]
                elif dp_size == 2:
                    assert (tp_rank, pcp_rank, dcp_rank) == (rank % 2, 0, rank % 2)
                    routed_ids = torch.tensor([[0], [1]], device=device)
                    valid_tokens = 1
                    context_num_tokens = 1
                    expected_local = None
                else:
                    assert (tp_rank, pcp_rank, dcp_rank) == (
                        rank % 2,
                        rank // 2,
                        rank // 2,
                    )
                    routed_ids = torch.tensor([[3], [3]], device=device)
                    valid_tokens = routed_ids.shape[0]
                    context_num_tokens = valid_tokens
                    expected_local = None

                counts = torch.zeros(4, dtype=torch.int64, device=device)
                counter = ExpertLoadLayer(
                    counts,
                    torch.tensor(valid_tokens, dtype=torch.int32, device=device),
                    dp_rank,
                    tp_rank,
                    1,
                    dp_size > 1,
                    pcp_rank=pcp_rank,
                    pcp_size=pcp_size,
                )
                context_kwargs = (
                    {
                        "num_tokens_across_dp": torch.tensor(
                            [2, 1] if pcp_size == 2 else [1, 1]
                        )
                    }
                    if dp_size > 1
                    else {}
                )
                with set_forward_context(
                    None, config, num_tokens=context_num_tokens, **context_kwargs
                ):
                    if dp_size == 2 and pcp_size == 2:
                        metadata = get_forward_context().dp_metadata
                        assert metadata is not None
                        with metadata.sp_local_sizes(
                            1, pcp_size=pcp_size, use_ep=True
                        ) as local_sizes:
                            assert local_sizes == [2, 2, 1, 1]
                            counter.record(routed_ids)
                        assert counts.tolist() == expected_local
                    else:
                        counter.record(routed_ids)
                torch.distributed.all_reduce(counts, group=get_ep_group().device_group)
                assert counts.tolist() == expected
                destroy_model_parallel()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def _registered_stats_worker(rank: int, init_method: str, trace_dir: str) -> None:
    from unittest.mock import patch

    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP4,
        DeepGemmMegaMoEExperts,
        MegaMoEActivation,
    )

    world_size = 2
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    stats_group = None
    native_stats = None
    registered_trackers = []
    try:
        torch.accelerator.set_device_index(rank)
        device = torch.device(current_platform.device_type, rank)
        config = VllmConfig(
            expert_load_stats_config=ExpertLoadStatsConfig(
                enabled=True,
                log_interval=1,
                window_size=2,
                trace_output_dir=trace_dir,
            ),
            parallel_config=ParallelConfig(
                tensor_parallel_size=world_size,
                enable_expert_parallel=True,
                is_moe_model=True,
                all2all_backend="allgather_reducescatter",
            ),
        )
        with set_current_vllm_config(config):
            init_distributed_environment(local_rank=rank)
            ensure_model_parallel_initialized(world_size, 1)
            compatibility_config = VllmConfig(
                parallel_config=ParallelConfig(
                    tensor_parallel_size=world_size,
                    enable_expert_parallel=True,
                    enable_eplb=True,
                    is_moe_model=True,
                    all2all_backend="allgather_reducescatter",
                    eplb_config=EPLBConfig(log_balancedness=True),
                )
            )

            def create_with_one_rank_failure(cls, *args, **kwargs):
                if rank == 1:
                    raise ValueError("injected compatibility registration failure")
                return SimpleNamespace(close=lambda: None)

            with patch.object(
                ExpertLoadStats,
                "_create",
                classmethod(create_with_one_rank_failure),
            ):
                assert (
                    ExpertLoadStats.create(
                        compatibility_config,
                        torch.nn.Module(),
                        device,
                        compatibility_mode=True,
                    )
                    is None
                )
            assert not ExpertLoadStats.agree_optional_registration_attempt(
                rank == 0, device, "draft"
            )
            parallel_topology_config = VllmConfig(
                parallel_config=ParallelConfig(
                    tensor_parallel_size=1,
                    prefill_context_parallel_size=2,
                    enable_expert_parallel=True,
                    all2all_backend="allgather_reducescatter",
                )
            )
            assert ExpertLoadStats.validate(parallel_topology_config) is None
            ubatch_topology_config = VllmConfig(
                parallel_config=ParallelConfig(
                    tensor_parallel_size=world_size,
                    enable_expert_parallel=True,
                    ubatch_size=2,
                    all2all_backend="deepep_low_latency",
                )
            )
            assert ExpertLoadStats.validate(ubatch_topology_config) is None
            empty_stage_config = VllmConfig(
                expert_load_stats_config=config.expert_load_stats_config,
                parallel_config=ParallelConfig(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=2,
                    enable_expert_parallel=True,
                    is_moe_model=True,
                    all2all_backend="allgather_reducescatter",
                ),
            )
            assert (
                ExpertLoadStats.create(empty_stage_config, torch.nn.Module(), device)
                is None
            )
            model = torch.nn.ModuleList(
                [
                    FusedMoEFactory(
                        num_experts=4,
                        top_k=2,
                        hidden_size=16,
                        intermediate_size=16,
                        params_dtype=torch.bfloat16,
                        prefix="model.layers.0.moe",
                    )
                ]
            )
            stats = ExpertLoadStats.create(config, model, device)
            assert stats is not None
            assert stats.model_role == "target"
            assert stats.reporter.layers == [0]
            assert stats.report_snapshot.shape[1:] == (1, 4)
            assert len(stats.record_layers) == (
                1 if get_tp_group().rank_in_group == 0 else 0
            )
            draft_model = torch.nn.ModuleList(
                [
                    FusedMoEFactory(
                        num_experts=4,
                        top_k=2,
                        hidden_size=16,
                        intermediate_size=16,
                        params_dtype=torch.bfloat16,
                        prefix="model.layers.1.moe",
                    )
                ]
            )
            draft_stats = ExpertLoadStats.create_optional(
                config,
                draft_model,
                device,
                attempted=True,
                enabled=True,
                model_role="draft",
            )
            assert draft_stats is not None
            assert draft_stats.reporter.layers == [1]
            stats_group = ExpertLoadStatsGroup([stats, draft_stats])
            registered_trackers = stats_group.trackers
            assert [tracker.model_role for tracker in stats_group.trackers] == [
                "target",
                "draft",
            ]
            assert stats_group.report_groups[0].payload is not None
            assert stats_group.report_groups[0].payload.shape == (3, 2, 4)
            stats_group.active = True
            stats_group.begin_step(2)
            if stats.record_layers:
                routed_ids = torch.tensor(
                    [[0, 1], [2, 3]], dtype=torch.int64, device=device
                )
                stats.record_layers[0].record(routed_ids)
                draft_stats.record_layers[0].record(routed_ids)
                assert stats.counts.sum().item() == 4
                assert draft_stats.counts.sum().item() == 4
            else:
                assert not stats.counts.any()
                assert not draft_stats.counts.any()
            stats_group.finish_step()
            assert stats.iteration == 1
            if rank == 0:
                assert stats.report_snapshot[0].sum().item() == 4
                assert draft_stats.report_snapshot[0].sum().item() == 4

            mismatched_draft = torch.nn.Module() if rank else draft_model
            assert (
                ExpertLoadStats.create_optional(
                    config,
                    mismatched_draft,
                    device,
                    attempted=True,
                    enabled=True,
                    model_role="draft",
                )
                is None
            )

            error_model = torch.nn.ModuleList(
                [
                    FusedMoEFactory(
                        num_experts=4,
                        top_k=2,
                        hidden_size=16,
                        intermediate_size=16,
                        params_dtype=torch.bfloat16,
                        prefix="model.layers.2.moe",
                    )
                ]
            )
            if rank:
                error_model[0].routed_experts.expert_map_manager = None
            with pytest.raises(
                RuntimeError, match="different draft expert-load registration layouts"
            ):
                ExpertLoadStats.create(config, error_model, device, model_role="draft")
            assert (
                ExpertLoadStats.create_optional(
                    config,
                    error_model,
                    device,
                    attempted=True,
                    enabled=True,
                    model_role="draft",
                )
                is None
            )

            native_config = VllmConfig(
                expert_load_stats_config=ExpertLoadStatsConfig(
                    enabled=True, log_interval=1
                ),
                parallel_config=ParallelConfig(
                    tensor_parallel_size=world_size,
                    enable_expert_parallel=True,
                    enable_eplb=True,
                    is_moe_model=True,
                    all2all_backend="allgather_reducescatter",
                ),
            )
            native_model_config = SimpleNamespace(
                model="native-test",
                get_num_experts=lambda: 4,
                compile_factors=lambda: {},
            )
            native_config.model_config = native_model_config
            native_metadata = ExpertLoadStats.create_metadata_owner(native_config)
            assert native_metadata is not None
            native_metadata.register_model(
                hash_config_cached(native_model_config),
                None,
                world_size,
                2,
                1,
                4,
            )
            with (
                device,
                patch(
                    "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe."
                    "check_deep_gemm_mega_moe_supported",
                    lambda *args: None,
                ),
            ):
                native_experts = DeepGemmMegaMoEExperts(
                    native_config,
                    num_experts=4,
                    num_local_experts=2,
                    experts_start_idx=rank * 2,
                    num_logical_experts=4,
                    top_k=2,
                    hidden_size=128,
                    intermediate_size=128,
                    activation=MegaMoEActivation(),
                    weight_format=MEGA_MOE_MXFP4,
                    expert_load_sp_size=world_size,
                    prefix="model.layers.3.moe.experts",
                )
            native_load_owner = ExpertLoadState(device, history_size=0)
            native_load_state = native_load_owner.add_model(1, 4)
            native_load_buffer = native_load_state.current_buffer
            native_experts.set_eplb_state(
                0,
                native_load_buffer,
                torch.arange(4, device=device).view(1, 4, 1),
                torch.ones((1, 4), dtype=torch.int64, device=device),
            )
            native_experts.eplb_state.expert_load_state = native_load_state
            native_stats = ExpertLoadStats.create(
                native_config,
                torch.nn.ModuleList([native_experts]),
                device,
                map_metadata_owner=native_metadata,
            )
            assert native_stats is not None
            assert get_tp_group().rank_in_group == rank
            assert native_stats.shared_count_observers == [True]
            native_load_buffer[0].copy_(
                torch.tensor(
                    [1, 2, 0, 0] if rank == 0 else [0, 0, 3, 4],
                    dtype=torch.int32,
                    device=device,
                )
            )
            torch.distributed.all_reduce(
                native_stats.counts, group=get_ep_group().device_group
            )
            assert native_stats.counts.tolist() == [[1, 2, 3, 4]]
            native_stats.close()
            native_stats = None

            stats_group.flush_trace_window()
            stats_group.close()
            stats_group = None
            dist.barrier()
            if rank == 0:
                for tracker in registered_trackers:
                    assert tracker.reporter.path is not None
                    records = [
                        line
                        for line in tracker.reporter.path.read_text().splitlines()
                        if '"event":"vllm.expert_load.iteration"' in line
                    ]
                    assert records
    finally:
        if native_stats is not None:
            native_stats.close()
        if stats_group is not None:
            stats_group.close()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.distributed
@pytest.mark.skipif(
    not current_platform.is_cuda() or not dist.is_nccl_available(),
    reason="CUDA and NCCL required",
)
def test_deferred_stats_reduce_follows_paired_forward():
    port = get_open_port()
    init_method = f"tcp://127.0.0.1:{port}"
    mp.spawn(
        _deferred_stats_reduce_worker,
        args=(init_method,),
        nprocs=2,
        join=True,
    )


@pytest.mark.distributed
@pytest.mark.skipif(
    not current_platform.is_cuda() or not dist.is_nccl_available(),
    reason="CUDA and NCCL required",
)
def test_production_stats_registration_keeps_tp_replicas_in_report_groups(tmp_path):
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    if not is_deep_gemm_supported():
        pytest.skip("DeepGEMM MegaMoE is unavailable")
    port = get_open_port()
    init_method = f"tcp://127.0.0.1:{port}"
    mp.spawn(
        _registered_stats_worker,
        args=(init_method, str(tmp_path)),
        nprocs=2,
        join=True,
    )


@multi_gpu_test(num_gpus=4)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not dist.is_nccl_available(),
    reason="CUDA and NCCL required",
)
def test_context_parallel_stats_follow_production_group_ownership():
    port = get_open_port()
    init_method = f"tcp://127.0.0.1:{port}"
    mp.spawn(
        _context_parallel_stats_worker,
        args=(init_method,),
        nprocs=4,
        join=True,
    )
