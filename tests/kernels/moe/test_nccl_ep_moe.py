# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import tempfile
import threading
import weakref
from collections import deque
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import regex as re
import torch
from packaging.version import Version

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.utils import multi_gpu_test
from vllm import envs
from vllm.config import (
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.nccl_ep import (
    Algorithm,
    Layout,
    NcclEPAlgorithmLayout,
)
from vllm.distributed import (
    destroy_model_parallel,
    get_dp_group,
    get_ep_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
    BatchedDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
    BatchedTritonExperts,
    NaiveBatchedExperts,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
    TrtLlmBf16ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
    TrtLlmFp8ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4Mxfp8ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEActivationFormat,
    FusedMoEKernel,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp8 import select_mxfp8_moe_backend
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    convert_to_unquantized_kernel_format,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.nccl_ep import (
    NcclEPPrepareAndFinalize,
    _make_ht_expert_major_ids,
    _mask_ht_flat_padding,
    resolve_nccl_ep_layer,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.flashinfer import has_flashinfer_trtllm_fused_moe
from vllm.utils.import_utils import has_nccl_ep
from vllm.v1.worker.ubatching import (
    dbo_maybe_run_recv_hook,
    dbo_register_recv_hook,
    dbo_yield,
    make_ubatch_contexts,
)
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

from .parallel_utils import ProcessGroupInfo, parallel_launch


@pytest.mark.parametrize(
    "runtime, available",
    [
        (None, False),
        ("2.30.7", False),
        ("2.31.2", False),
        ("2.32.3", True),
        ("2.32.7", True),
    ],
)
def test_nccl_ep_runtime_version(monkeypatch, runtime, available):
    """Check the loaded NCCL version even when both Python packages import."""
    core = pytest.importorskip("nccl.core")
    pytest.importorskip("nccl.ep")
    lib = core.LibraryInfo(Version(runtime), None, None) if runtime else None
    versions = replace(core.get_version(), libnccl=lib)
    monkeypatch.setattr(core, "get_version", lambda: versions)

    assert has_nccl_ep() is available
    if not available:
        from vllm.utils.import_utils import nccl_ep_unavailable_reason

        reason = nccl_ep_unavailable_reason()
        assert reason is not None and "NCCL >= 2.32.3" in reason
        assert (runtime or "unknown") in reason


def _execute(
    adapter: NcclEPPrepareAndFinalize,
    activations: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    output: torch.Tensor,
    expert_map: torch.Tensor,
    first_local_expert: int,
    quant_config: FusedMoEQuantConfig = FUSED_MOE_UNQUANTIZED_CONFIG,
) -> tuple[torch.Size, torch.Tensor | None]:
    recv, recv_scales, metadata, recv_ids, recv_weights = adapter.prepare(
        activations,
        weights,
        ids,
        expert_map.numel(),
        expert_map,
        False,
        quant_config,
    )

    if quant_config.quant_dtype == "mxfp8":
        if adapter.activation_format.is_batched:
            # CuTeDSL quantizes only the valid rows of each expert.
            assert recv.dtype == activations.dtype and recv_scales is None
        else:
            assert recv.dtype == torch.float8_e4m3fn
            assert recv_scales is not None and recv_scales.dtype == torch.uint8
            assert recv_scales.shape == (recv.size(0), recv.size(1) // MXFP8_BLOCK_SIZE)
            recv = dequant_mxfp8_to_bf16(recv, recv_scales)
    elif quant_config.block_shape is not None:
        block_size = quant_config.block_shape[1]
        assert recv.dtype == quant_config.quant_dtype
        assert recv_scales is not None and recv_scales.dtype == torch.float32
        assert recv_scales.shape == (*recv.shape[:-1], recv.size(-1) // block_size)
        recv = (
            (recv.float().unflatten(-1, (-1, block_size)) * recv_scales.unsqueeze(-1))
            .flatten(-2)
            .to(activations.dtype)
        )

    # Model an expert as x -> (global expert ID + 1) * x. All values are
    # exactly representable in BF16, including the combined weighted result.
    if adapter.activation_format == FusedMoEActivationFormat.BatchedExperts:
        assert metadata is not None and metadata.expert_num_tokens is not None
        expert_scale = torch.arange(recv.shape[0], device=recv.device)
        expert_scale = (expert_scale + first_local_expert + 1).view(-1, 1, 1)
        positions = torch.arange(recv.shape[1], device=recv.device)
        valid = positions[None, :] < metadata.expert_num_tokens[:, None]
        expert_output = torch.where(valid[..., None], recv * expert_scale, 0)
        reducer = TopKWeightAndReduceDelegate()
    else:
        assert recv_ids is not None and recv_weights is not None
        expert_scale = (recv_ids + 1) * recv_weights
        weighted = recv[:, None, :] * expert_scale[..., None]
        expert_output = torch.where(recv_ids[..., None] >= 0, weighted, 0).sum(1)
        reducer = TopKWeightAndReduceNoOP()

    adapter.finalize(output, expert_output.to(recv.dtype), weights, ids, False, reducer)
    return recv.shape, recv_ids


def _run_dispatch_combine(
    pgi: ProcessGroupInfo,
    mode: NcclEPAlgorithmLayout | None,
    fill_capacity: int | None = None,
    block_fp8: bool = False,
    graph_replay: bool = False,
    small_capacity: int | None = None,
    tp_size: int = 1,
    input_dtype: torch.dtype = torch.bfloat16,
    hidden: int = 1024,
    block_rows: int = 128,
    check_deepgemm_stride: bool = False,
    quant_config: FusedMoEQuantConfig = FUSED_MOE_UNQUANTIZED_CONFIG,
):
    num_experts = 8
    num_local_experts = num_experts // pgi.world_size
    first_local_expert = pgi.rank * num_local_experts
    capacity = 64 if fill_capacity is None else fill_capacity
    if block_fp8:
        quant_config = FusedMoEQuantConfig.make(
            current_platform.fp8_dtype(), block_shape=[block_rows, 128]
        )
    block_size = MXFP8_BLOCK_SIZE if quant_config.quant_dtype == "mxfp8" else 128
    nccl_ep_config: dict[str, object] | None = None
    if mode is not None:
        mode_config: dict[str, object] = {
            "algorithm": mode.algorithm,
            "layout": mode.layout,
        }
        nccl_ep_config = mode_config
        if small_capacity is not None:
            nccl_ep_config = {
                "prefill": {**mode_config, "max_tokens_per_rank": "auto"},
                "decode": {**mode_config, "max_tokens_per_rank": small_capacity},
            }
    dp_size = pgi.world_size // tp_size
    dp_rank, tp_rank = divmod(pgi.rank, tp_size)
    parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        data_parallel_size=dp_size,
        data_parallel_size_local=dp_size,
        data_parallel_rank=dp_rank,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        nccl_ep_config=nccl_ep_config,
        distributed_executor_backend="mp",
    )
    vllm_config = VllmConfig(
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig(
            max_model_len=capacity,
            is_encoder_decoder=False,
            max_num_batched_tokens=capacity,
            max_num_seqs=capacity,
        ),
    )
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=tp_size, rank=tp_rank, local_rank=pgi.local_rank
        )
        initialize_model_parallel(tensor_model_parallel_size=tp_size)
        try:
            moe_config = make_dummy_moe_config(
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                hidden_dim=hidden,
                in_dtype=input_dtype,
                experts_per_token=2,
                max_num_tokens=capacity,
            )
            sp_size = tp_size if parallel_config.use_sequence_parallel_moe else 1
            moe_config = replace(
                moe_config,
                moe_parallel_config=FusedMoEParallelConfig.make(
                    tp_size, 1, dp_size, sp_size, parallel_config
                ),
            )
            adapter = maybe_make_prepare_finalize(
                moe_config, quant_config, allow_new_interface=True
            )
            if dp_size == 1:
                communicator = get_ep_group().device_communicator
                assert communicator is not None and communicator.all2all_manager is None
                assert adapter is not None and adapter.num_dispatchers() == 1
                assert adapter.activation_format == FusedMoEActivationFormat.Standard
                return
            assert isinstance(adapter, NcclEPPrepareAndFinalize)
            expected_format = (
                FusedMoEActivationFormat.BatchedExperts
                if mode is not None
                and mode.algorithm == "ll"
                and mode.layout == "expert_major"
                else FusedMoEActivationFormat.PaddedStandard
            )
            assert adapter.activation_format == expected_format
            if check_deepgemm_stride:
                experts = BatchedDeepGemmExperts(
                    moe_config, quant_config, capacity, pgi.world_size
                )
                if small_capacity is not None:
                    with pytest.raises(ValueError, match="Use a single NCCL-EP Group"):
                        adapter.post_init_setup(experts)
                    return
                adapter.post_init_setup(experts)
            if adapter.activation_format.is_batched and small_capacity is None:
                adapter.post_init_setup(
                    BatchedTritonExperts(
                        moe_config, quant_config, capacity, pgi.world_size
                    )
                )
            expert_ids = (
                torch.arange(num_experts, dtype=torch.int32, device=pgi.device)
                - first_local_expert
            )
            expert_map = torch.where(
                (expert_ids >= 0) & (expert_ids < num_local_experts), expert_ids, -1
            )

            def make_inputs(routes):
                ids = torch.tensor(routes, device=pgi.device, dtype=torch.int64)
                ids = ids.reshape(-1, 2)
                weights = torch.tensor([0.25, 0.75], device=pgi.device)
                weights = weights.expand_as(ids).contiguous()
                tokens = torch.arange(ids.shape[0], device=pgi.device) % 4
                tokens = tokens + 1 + 4 * pgi.rank
                features = torch.arange(hidden, device=pgi.device)
                if quant_config.is_quantized:
                    # Vary the scale by block and the FP8 payload by token.
                    magnitude = tokens[:, None] * (1 << (features // block_size % 4))
                    negative = (features + tokens[:, None]) % 8 < 4
                    acts = torch.where(negative, -magnitude, magnitude)
                else:
                    acts = tokens[:, None] + features % 2
                return acts.to(input_dtype), weights, ids

            def execute(acts, weights, ids, output):
                return _execute(
                    adapter,
                    acts,
                    weights,
                    ids,
                    output,
                    expert_map,
                    first_local_expert,
                    quant_config,
                )

            def check(acts, weights, ids, output):
                scale = ((ids + 1) * weights).sum(dim=1, keepdim=True)
                expected = (acts * scale).to(acts.dtype)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)

            if tp_size > 1:
                assert small_capacity is not None
                batches = ((1, 2 * small_capacity), (2 * small_capacity + 1, 3))
                for dp_rows, expected in zip(batches, (small_capacity, capacity)):
                    _check_sp_group_selection(
                        pgi,
                        vllm_config,
                        execute,
                        hidden,
                        num_local_experts,
                        dp_rows,
                        expected,
                    )
                return

            def check_receive_padding(recv_ids, routes, segment_capacity=capacity):
                if mode is not None and mode.layout == "expert_major":
                    if mode.algorithm == "ht":
                        assert recv_ids is not None
                        local_ids = sorted(
                            expert
                            for source_routes in routes
                            for row in source_routes
                            for expert in row
                            if expert // num_local_experts == pgi.rank
                        )
                        valid = recv_ids[: len(local_ids)]
                        expected = recv_ids.new_tensor(local_ids).unsqueeze(1)
                        torch.testing.assert_close(valid, expected)
                        padding = recv_ids[len(local_ids) :]
                        torch.testing.assert_close(
                            padding, torch.full_like(padding, -1)
                        )
                    return
                assert recv_ids is not None
                received = [
                    sum(
                        any(expert // num_local_experts == pgi.rank for expert in row)
                        for row in source_routes
                    )
                    for source_routes in routes
                ]
                if mode is not None and mode.layout == "flat":
                    segments = recv_ids.unsqueeze(0)
                    received = [sum(received)]
                else:
                    segments = recv_ids.view(pgi.world_size, segment_capacity, -1)
                for segment, count in zip(segments, received):
                    padding = segment[count:]
                    torch.testing.assert_close(padding, torch.full_like(padding, -1))

            routes = (
                (((0, 4), (1, 0)), ((7, 3),)),
                (((7, 6), (2, 3)), ((4, 1),)),
                ((), ((4, 0),)),
            )
            if small_capacity is not None:
                assert adapter.max_num_tokens_per_rank() == capacity
                batched = adapter.activation_format.is_batched
                if batched:
                    args = (moe_config, quant_config, capacity, pgi.world_size)
                    for expert_cls in (BatchedTritonExperts, NaiveBatchedExperts):
                        with pytest.raises(
                            ValueError, match="Use a single NCCL-EP Group"
                        ):
                            adapter.post_init_setup(expert_cls(*args))
                recv_rows_per_token = pgi.world_size
                if mode is not None and (mode.algorithm, mode.layout) == (
                    "ht",
                    "expert_major",
                ):
                    recv_rows_per_token *= min(
                        moe_config.experts_per_token, num_local_experts
                    )

                def dp_context(num_tokens, is_padding=None):
                    counts = torch.zeros(pgi.world_size, dtype=torch.int32)
                    counts[pgi.rank] = num_tokens
                    torch.distributed.all_reduce(counts, group=get_dp_group().cpu_group)
                    return set_forward_context(
                        None,
                        vllm_config,
                        num_tokens=num_tokens,
                        num_tokens_across_dp=counts,
                        is_padding=is_padding,
                    )

                def expected_shape(group_capacity):
                    rows = recv_rows_per_token * group_capacity
                    if batched:
                        return (num_local_experts, rows, hidden)
                    return (rows, hidden)

                # Only rank 1 exceeds the small capacity in the second call.
                large_routes = (((1, 5),), ((6, 2),) * (small_capacity + 1))
                for round_routes, expected_capacity in (
                    (routes[0], small_capacity),
                    (large_routes, capacity),
                    (routes[1], small_capacity),
                ):
                    acts, weights, ids = make_inputs(round_routes[pgi.rank])
                    output = torch.empty_like(acts)
                    with dp_context(acts.size(0)):
                        recv_shape, recv_ids = execute(acts, weights, ids, output)
                    assert recv_shape == expected_shape(expected_capacity)
                    check(acts, weights, ids, output)
                    check_receive_padding(recv_ids, round_routes, expected_capacity)

                # Capture padded inputs and remove all real tokens on rank 1 on replay.
                graph_routes = (routes[0][0], ((7, 3), (4, 5)))
                changed_routes = (routes[1][0], ())
                acts, weights, ids = make_inputs(graph_routes[pgi.rank])
                output = torch.empty_like(acts)
                is_padding = torch.ones(
                    acts.size(0), dtype=torch.bool, device=pgi.device
                )
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream(device=pgi.device)
                stream.wait_stream(torch.cuda.current_stream())
                with dp_context(acts.size(0), is_padding):
                    with torch.cuda.stream(stream):
                        execute(acts, weights, ids, output)
                    stream.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        recv_shape, recv_ids = execute(acts, weights, ids, output)
                    assert recv_shape == expected_shape(small_capacity)

                    is_padding.fill_(False)
                    graph.replay()
                    check(acts, weights, ids, output)
                    check_receive_padding(recv_ids, graph_routes, small_capacity)

                    if pgi.rank == 0:
                        ids.copy_(make_inputs(changed_routes[0])[-1])
                    else:
                        is_padding.fill_(True)
                    graph.replay()
                    if pgi.rank == 0:
                        check(acts, weights, ids, output)
                    else:
                        torch.testing.assert_close(
                            output, torch.zeros_like(output), rtol=0, atol=0
                        )
                    check_receive_padding(recv_ids, changed_routes, small_capacity)
                torch.accelerator.synchronize(pgi.device)
                graph.reset()
                return

            if mode is not None and not graph_replay:
                if fill_capacity is not None:
                    assert adapter.max_num_tokens_per_rank() == capacity
                    # Both senders fill the first two expert segments on rank 0.
                    acts, weights, ids = make_inputs(((0, 1),) * capacity)
                    output = torch.empty_like(acts)
                    recv_shape, _ = execute(acts, weights, ids, output)
                    assert recv_shape == (
                        2 * capacity * pgi.world_size,
                        hidden,
                    )
                    check(acts, weights, ids, output)
                    return
                for round_routes in routes:
                    acts, weights, ids = make_inputs(round_routes[pgi.rank])
                    output = torch.empty_like(acts)
                    _, recv_ids = execute(acts, weights, ids, output)
                    check(acts, weights, ids, output)
                    check_receive_padding(recv_ids, round_routes)
                return

            # Replay with changed contents at the captured addresses.
            acts, weights, ids = make_inputs(routes[0][pgi.rank])
            changed_routes = routes[1]
            output = torch.empty_like(acts)
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=pgi.device)
            stream.wait_stream(torch.cuda.current_stream())
            with set_forward_context(None, vllm_config), torch.cuda.stream(stream):
                execute(acts, weights, ids, output)
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    _, recv_ids = execute(acts, weights, ids, output)
                graph.replay()
                check(acts, weights, ids, output)
                check_receive_padding(recv_ids, routes[0])

                if mode is None:
                    # Rebind the same handle during a second capture and in eager.
                    routes_b = (((1, 4), (2, 5), (7, 0)), ((3, 6), (5, 1)))
                    acts_b, weights_b, ids_b = make_inputs(routes_b[pgi.rank])
                    output_b = torch.empty_like(acts_b)
                    graph_b = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph_b, stream=stream):
                        _, recv_ids_b = execute(acts_b, weights_b, ids_b, output_b)

                    eager_routes = (((3, 7),), ((0, 5), (6, 2), (1, 4)))
                    eager_acts, eager_weights, eager_ids = make_inputs(
                        eager_routes[pgi.rank]
                    )
                    eager_output = torch.empty_like(eager_acts)
                    execute(eager_acts, eager_weights, eager_ids, eager_output)
                    check(eager_acts, eager_weights, eager_ids, eager_output)

                    # The inactive source row must combine to zero.
                    changed_routes = (((7, 6), (-1, -1)), ((4, 1),))

                ids.copy_(
                    torch.tensor(
                        changed_routes[pgi.rank], dtype=ids.dtype, device=ids.device
                    )
                )
                if quant_config.is_quantized:
                    acts.mul_(2)
                graph.replay()
                check(acts, weights, ids, output)
                check_receive_padding(recv_ids, changed_routes)
                if mode is None:
                    graph_b.replay()
                    check(acts_b, weights_b, ids_b, output_b)
                    check_receive_padding(recv_ids_b, routes_b)
                torch.accelerator.synchronize(pgi.device)
                if mode is None:
                    graph_b.reset()
                graph.reset()
        finally:
            destroy_model_parallel()


def _check_sp_group_selection(
    pgi, config, execute, hidden, local_experts, dp_rows, expected_capacity
):
    dp_rank, tp_rank = divmod(pgi.rank, 2)
    # The model replicates the original batch across TP peers, then takes
    # one padded contiguous shard before routing each token to its experts.
    rows = dp_rows[dp_rank]
    positions = torch.arange(rows, device=pgi.device)
    acts = sequence_parallel_chunk(
        (positions + 1).to(torch.bfloat16)[:, None].expand(-1, hidden).contiguous()
    )
    local_rows = acts.shape[0]
    destination = (positions + dp_rank) % pgi.world_size
    expert = local_experts * destination
    ids = sequence_parallel_chunk(torch.stack((expert, expert + 1), 1))
    weights = torch.full_like(ids, 0.25, dtype=torch.float32)
    weights[:, 1] = 0.75
    mask = torch.zeros(rows, device=pgi.device, dtype=torch.bool)
    output = torch.empty_like(acts)
    with set_forward_context(
        None,
        config,
        num_tokens=rows,
        num_tokens_across_dp=torch.tensor(dp_rows),
        is_padding=mask,
    ):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=pgi.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            recv_shape, eager_ids = execute(acts, weights, ids, output)
        stream.synchronize()
        assert recv_shape[0] == pgi.world_size * expected_capacity

        def check(recv_ids, active_rows):
            position = (
                torch.arange(local_rows, device=pgi.device) + tp_rank * local_rows
            )
            scale = ((ids + 1) * weights).sum(1, keepdim=True)
            expected = torch.where(
                position[:, None] < active_rows[dp_rank], acts * scale, 0
            ).to(acts.dtype)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            # Every valid token routes to two experts on a single destination.
            # Count receive rows per sender to detect duplicate TP dispatch.
            per_sender = recv_ids.view(pgi.world_size, expected_capacity, 2)
            actual = (per_sender >= 0).any(-1).sum(-1)
            counts = []
            for source in range(pgi.world_size):
                dp, tp = divmod(source, 2)
                shard = (dp_rows[dp] + 1) // 2
                start = tp * shard
                stop = min(start + shard, active_rows[dp])
                counts.append(
                    sum(
                        (token + dp) % pgi.world_size == pgi.rank
                        for token in range(start, stop)
                    )
                )
            torch.testing.assert_close(
                actual, actual.new_tensor(counts), rtol=0, atol=0
            )

        check(eager_ids, dp_rows)
        with torch.cuda.graph(graph, stream=stream):
            graph_shape, graph_ids = execute(acts, weights, ids, output)
        assert graph_shape == recv_shape
        graph.replay()
        check(graph_ids, dp_rows)
        if dp_rank == 0:
            mask.fill_(True)
        graph.replay()
        check(graph_ids, (0, *dp_rows[1:]))
        torch.accelerator.synchronize(pgi.device)
        graph.reset()


def _run_bf16_routed_experts(
    pgi: ProcessGroupInfo,
    backend: UnquantizedMoeBackend,
    round_robin: bool,
):
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    num_experts = 128
    num_local_experts = num_experts // pgi.world_size
    hidden = 1024
    intermediate = 128
    capacity = 8
    parallel_config = ParallelConfig(
        data_parallel_size=pgi.world_size,
        data_parallel_size_local=pgi.world_size,
        data_parallel_rank=pgi.rank,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        nccl_ep_config={"algorithm": "ll", "layout": "rank_major", "decode": None},
        expert_placement_strategy="round_robin" if round_robin else "linear",
        distributed_executor_backend="mp",
    )
    vllm_config = VllmConfig(
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig(
            max_model_len=capacity,
            is_encoder_decoder=False,
            max_num_batched_tokens=capacity,
            max_num_seqs=capacity,
        ),
    )
    with torch.inference_mode(), set_current_vllm_config(vllm_config):
        init_distributed_environment(world_size=1, rank=0, local_rank=pgi.local_rank)
        initialize_model_parallel()
        init_workspace_manager(pgi.device)
        try:
            moe_config = make_dummy_moe_config(
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                hidden_dim=hidden,
                intermediate_size=intermediate,
                max_num_tokens=capacity,
            )
            moe_config = replace(
                moe_config,
                moe_parallel_config=FusedMoEParallelConfig.make(
                    1, 1, pgi.world_size, 1, parallel_config
                ),
            )
            quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
            with torch.device(pgi.device):
                placement = ExpertMapManager(
                    max_num_batched_tokens=capacity,
                    top_k=1,
                    global_num_experts=num_experts,
                    num_redundant_experts=0,
                    num_expert_group=2,
                    moe_parallel_config=moe_config.moe_parallel_config,
                    placement_strategy=parallel_config.expert_placement_strategy,
                    enable_eplb=False,
                )
            assert (
                placement.placement_strategy
                == parallel_config.expert_placement_strategy
            )
            adapter = maybe_make_prepare_finalize(
                moe_config,
                quant_config,
                allow_new_interface=True,
                routing_tables=placement.routing_tables,
            )
            assert isinstance(adapter, NcclEPPrepareAndFinalize)
            experts = (
                TrtLlmBf16ExpertsModular
                if backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM
                else TritonExperts
            )
            kernel = FusedMoEKernel(adapter, experts(moe_config, quant_config))

            tensor_args = {"device": pgi.device, "dtype": torch.bfloat16}
            local_ids = torch.arange(num_local_experts, device=pgi.device)
            global_ids = (
                local_ids * pgi.world_size + pgi.rank
                if round_robin
                else local_ids + pgi.rank * num_local_experts
            )
            down_weights = (global_ids + 1).to(torch.bfloat16) * 2**-7
            w1, w2 = convert_to_unquantized_kernel_format(
                backend,
                moe_config,
                torch.full(
                    (num_local_experts, 2 * intermediate, hidden), 2**-8, **tensor_args
                ),
                down_weights[:, None, None]
                .expand(-1, hidden, intermediate)
                .contiguous(),
            )
            acts = torch.full((2, hidden), (pgi.rank + 1) / 8, **tensor_args)
            router_weights = torch.tensor([[0.25], [0.75]], device=pgi.device)
            local_expert = (
                2 * pgi.world_size + pgi.rank
                if round_robin
                else pgi.rank * num_local_experts
            )
            peer = 1 - pgi.rank
            remote_expert = (
                3 * pgi.world_size + peer if round_robin else peer * num_local_experts
            )
            ids = torch.tensor(
                [[local_expert], [remote_expert]], dtype=torch.int32, device=pgi.device
            )
            with set_forward_context(None, vllm_config):
                expected = kernel.apply(
                    acts * router_weights.to(acts.dtype),
                    w1,
                    w2,
                    torch.ones_like(router_weights),
                    ids,
                    activation=moe_config.activation,
                    global_num_experts=num_experts,
                    expert_map=placement.expert_map,
                    apply_router_weight_on_input=False,
                )
                actual = kernel.apply(
                    acts,
                    w1,
                    w2,
                    router_weights,
                    ids,
                    activation=moe_config.activation,
                    global_num_experts=num_experts,
                    expert_map=placement.expert_map,
                    apply_router_weight_on_input=True,
                )
            assert isinstance(expected, torch.Tensor)
            assert isinstance(actual, torch.Tensor)
            # Each expert's down projection multiplies SwiGLU by its logical ID + 1.
            gate = acts[:, :1].float() * router_weights * (hidden * 2**-8)
            activated = (torch.nn.functional.silu(gate) * gate).to(acts.dtype)
            reference = (activated.float() * (ids + 1)).to(acts.dtype)
            torch.testing.assert_close(
                actual, reference.expand_as(actual), rtol=0.015, atol=0
            )
            torch.testing.assert_close(
                actual,
                expected,
                rtol=0,
                atol=0,
                msg="input routing weight was applied more than once",
            )
        finally:
            destroy_model_parallel()
            reset_workspace_manager()


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize(
    "mode, graph_replay",
    [
        pytest.param(
            NcclEPAlgorithmLayout(algorithm="ht", layout="flat"), False, id="ht-flat"
        ),
        pytest.param(
            NcclEPAlgorithmLayout(algorithm="ht", layout="flat"),
            True,
            id="ht-flat-replay",
        ),
        pytest.param(
            NcclEPAlgorithmLayout(algorithm="ht", layout="expert_major"),
            False,
            id="ht-em",
        ),
        pytest.param(
            NcclEPAlgorithmLayout(algorithm="ll", layout="rank_major"),
            False,
            id="ll-rm",
        ),
        pytest.param(
            NcclEPAlgorithmLayout(algorithm="ll", layout="expert_major"),
            False,
            id="ll-em",
        ),
        pytest.param(None, True, id="default-ll-rm-replay"),
    ],
)
def test_nccl_ep_dispatch_combine(
    mode: NcclEPAlgorithmLayout | None, graph_replay: bool
):
    """Check weighted combine for each layout and masks during graph replay."""
    parallel_launch(2, _run_dispatch_combine, mode, None, False, graph_replay)


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize(
    "algorithm, layout, native_fp8",
    [
        pytest.param("ht", "flat", False, id="ht-flat-forwarded"),
        pytest.param("ht", "expert_major", False, id="ht-em-forwarded"),
        pytest.param("ll", "rank_major", False, id="ll-rm-forwarded"),
        pytest.param("ll", "expert_major", False, id="ll-em-forwarded"),
        pytest.param("ll", "rank_major", True, id="ll-rm-native-default"),
        pytest.param("ll", "expert_major", True, id="ll-em-native-default"),
    ],
)
@pytest.mark.parametrize("graph_replay", [False, True], ids=["eager", "graph-replay"])
def test_nccl_ep_block_fp8_dispatch(
    algorithm: Algorithm,
    layout: Layout,
    native_fp8: bool,
    graph_replay: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """Check the native default and forwarded opt-out through BF16 combine."""
    env_var = "VLLM_NCCL_EP_USE_NATIVE_FP8_DISPATCH"
    if native_fp8:
        monkeypatch.delenv(env_var, raising=False)
    else:
        monkeypatch.setenv(env_var, "0")
    assert envs.VLLM_NCCL_EP_USE_NATIVE_FP8_DISPATCH is native_fp8
    mode = NcclEPAlgorithmLayout(algorithm=algorithm, layout=layout)
    parallel_launch(2, _run_dispatch_combine, mode, None, True, graph_replay)


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize(
    "algorithm, layout, hidden, replay",
    [
        pytest.param("ll", "rank_major", 1024, True, id="ll-rm-replay"),
        pytest.param("ht", "flat", 768, False, id="ht-flat-padded"),
        pytest.param("ht", "expert_major", 1024, True, id="ht-em-replay"),
        pytest.param("ll", "expert_major", 1024, False, id="ll-em-deferred"),
    ],
)
def test_nccl_ep_mxfp8_dispatch(algorithm, layout, hidden, replay):
    """Check per-token MXFP8 scales after routing and BF16 combine."""
    quant_config = FusedMoEQuantConfig.make(
        "mxfp8", block_shape=[1, MXFP8_BLOCK_SIZE], is_scale_swizzled=False
    )
    parallel_launch(
        2,
        partial(
            _run_dispatch_combine,
            mode=NcclEPAlgorithmLayout(algorithm=algorithm, layout=layout),
            hidden=hidden,
            graph_replay=replay,
            quant_config=quant_config,
        ),
    )


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "algorithm, layout",
    [
        ("ht", "flat"),
        ("ht", "expert_major"),
        ("ll", "rank_major"),
        ("ll", "expert_major"),
    ],
)
def test_nccl_ep_unquantized_transport_dtype(
    algorithm: Algorithm, layout: Layout, input_dtype: torch.dtype
):
    mode = NcclEPAlgorithmLayout(algorithm=algorithm, layout=layout)
    parallel_launch(
        2,
        partial(
            _run_dispatch_combine, mode=mode, graph_replay=True, input_dtype=input_dtype
        ),
    )


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
def test_nccl_ep_ll_fp8_forwards_scales_for_hidden_768():
    mode = NcclEPAlgorithmLayout(algorithm="ll", layout="rank_major")
    parallel_launch(
        2,
        partial(
            _run_dispatch_combine,
            mode=mode,
            graph_replay=True,
            block_fp8=True,
            hidden=768,
        ),
    )


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_nccl_ep_group128_dispatch(input_dtype: torch.dtype):
    mode = NcclEPAlgorithmLayout(algorithm="ll", layout="rank_major")
    parallel_launch(
        2,
        partial(
            _run_dispatch_combine,
            mode=mode,
            block_fp8=True,
            graph_replay=True,
            input_dtype=input_dtype,
            block_rows=1,
        ),
    )


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100)
    or not has_nccl_ep()
    or not has_flashinfer_trtllm_fused_moe(),
    reason="Requires NCCL-EP and FlashInfer TRTLLM BF16 fused MoE on SM100",
)
def test_nccl_ep_trtllm_bf16_input_router_weight_once():
    """Input weighting matches preweighted BF16 inputs and unit output weights."""
    parallel_launch(
        2, _run_bf16_routed_experts, UnquantizedMoeBackend.FLASHINFER_TRTLLM, False
    )


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(), reason="Requires NCCL-EP"
)
@pytest.mark.parametrize(
    "backend",
    [
        UnquantizedMoeBackend.TRITON,
        pytest.param(
            UnquantizedMoeBackend.FLASHINFER_TRTLLM,
            marks=pytest.mark.skipif(
                not current_platform.is_device_capability_family(100)
                or not has_flashinfer_trtllm_fused_moe(),
                reason="Requires FlashInfer TRTLLM BF16 fused MoE on SM100",
            ),
        ),
    ],
)
def test_nccl_ep_round_robin_expert_ownership(backend):
    parallel_launch(2, _run_bf16_routed_experts, backend, True)


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize("layout", ["rank_major", "expert_major"])
def test_nccl_ep_ll_capacity_buckets(layout):
    """Switch native LL Groups and replay with matching per-expert output strides."""
    small_capacity = 4
    mode = NcclEPAlgorithmLayout(algorithm="ll", layout=layout)
    parallel_launch(2, _run_dispatch_combine, mode, None, False, False, small_capacity)


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep() or not is_deep_gemm_supported(),
    reason="Requires NCCL-EP and masked DeepGEMM on CUDA",
)
@pytest.mark.parametrize(
    ("capacity", "small_capacity"),
    [(64, None), (128, 64)],
    ids=["single-group", "two-groups"],
)
def test_nccl_ep_ll_em_fixed_stride(capacity, small_capacity):
    """The chosen Group must match the batched expert output stride."""
    mode = NcclEPAlgorithmLayout(algorithm="ll", layout="expert_major")
    parallel_launch(
        2,
        partial(
            _run_dispatch_combine,
            mode=mode,
            fill_capacity=capacity,
            small_capacity=small_capacity,
            block_fp8=True,
            graph_replay=True,
            check_deepgemm_stride=True,
        ),
    )


@multi_gpu_test(num_gpus=4)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
def test_nccl_ep_sequence_parallel_groups():
    """All four EP ranks select by shard size and dispatch each DP token once."""
    mode = NcclEPAlgorithmLayout(algorithm="ll", layout="rank_major")
    parallel_launch(4, _run_dispatch_combine, mode, None, False, False, 4, 2)


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
def test_nccl_ep_tp_only_uses_local_experts():
    """Replicated TP inputs use local expert dispatch without an All2All manager."""
    parallel_launch(2, partial(_run_dispatch_combine, mode=None, tp_size=2))


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize("layout", ["flat", "expert_major"])
def test_nccl_ep_ht_prefill_decode_groups(layout: Layout):
    """Switch HT receive capacity and replay with changed routes and a padded rank."""
    mode = NcclEPAlgorithmLayout(algorithm="ht", layout=layout)
    parallel_launch(2, _run_dispatch_combine, mode, None, False, False, 4)


def _run_weight_reload_handle_reuse(pgi: ProcessGroupInfo):
    num_experts = 8
    num_local_experts = num_experts // pgi.world_size
    first_local_expert = pgi.rank * num_local_experts
    capacity = 64
    small_capacity = 4
    hidden = 1024
    nccl_ep_config: dict[str, object] = {
        "prefill": {
            "algorithm": "ll",
            "layout": "rank_major",
            "max_tokens_per_rank": "auto",
        },
        "decode": {
            "algorithm": "ll",
            "layout": "rank_major",
            "max_tokens_per_rank": small_capacity,
        },
    }
    parallel_config = ParallelConfig(
        data_parallel_size=pgi.world_size,
        data_parallel_size_local=pgi.world_size,
        data_parallel_rank=pgi.rank,
        enable_expert_parallel=True,
        enable_dbo=True,
        all2all_backend="nccl_ep",
        nccl_ep_config=nccl_ep_config,
        distributed_executor_backend="mp",
    )
    vllm_config = VllmConfig(
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig(
            max_model_len=capacity,
            is_encoder_decoder=False,
            max_num_batched_tokens=capacity,
            max_num_seqs=capacity,
        ),
    )
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(world_size=1, rank=0, local_rank=pgi.local_rank)
        initialize_model_parallel()
        try:
            moe_parallel_config = FusedMoEParallelConfig.make(
                1, 1, pgi.world_size, 1, parallel_config
            )

            def make_layer_config():
                cfg = make_dummy_moe_config(
                    num_experts=num_experts,
                    num_local_experts=num_local_experts,
                    hidden_dim=hidden,
                    in_dtype=torch.bfloat16,
                    experts_per_token=2,
                    max_num_tokens=capacity,
                )
                return replace(cfg, moe_parallel_config=moe_parallel_config)

            layer_0 = make_layer_config()
            layer_1 = make_layer_config()
            quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

            communicator = get_ep_group().device_communicator
            assert communicator is not None and communicator.all2all_manager is not None
            manager = communicator.all2all_manager

            mode = moe_parallel_config.nccl_ep_config
            assert mode is not None
            prefill, decode, token_bytes = resolve_nccl_ep_layer(
                mode=mode,
                max_num_tokens=capacity,
                hidden_size=hidden,
                input_dtype=torch.bfloat16,
                num_topk=2,
            )

            def get_handles():
                return manager.get_handle(
                    dict(
                        prefill=prefill,
                        decode=decode,
                        num_experts=num_experts,
                        num_topk=2,
                        token_bytes=token_bytes,
                        num_ubatches=parallel_config.num_ubatches or 1,
                    )
                )

            adapter_0 = maybe_make_prepare_finalize(
                layer_0, quant_config, allow_new_interface=True
            )
            adapter_1 = maybe_make_prepare_finalize(
                layer_1, quant_config, allow_new_interface=True
            )
            assert isinstance(adapter_0, NcclEPPrepareAndFinalize)
            assert isinstance(adapter_1, NcclEPPrepareAndFinalize)

            handles = get_handles()
            assert len(handles.prefill) == 2 and len(handles.decode) == 2
            assert len(set(handles.prefill + handles.decode)) == 4
            assert {h.group for h in handles.prefill} == {handles.prefill[0].group}
            assert {h.group for h in handles.decode} == {handles.decode[0].group}
            assert handles.prefill[0].group is not handles.decode[0].group

            expert_ids = (
                torch.arange(num_experts, dtype=torch.int32, device=pgi.device)
                - first_local_expert
            )
            expert_map = torch.where(
                (expert_ids >= 0) & (expert_ids < num_local_experts), expert_ids, -1
            )

            def make_inputs(routes):
                ids = torch.tensor(routes, device=pgi.device, dtype=torch.int64)
                ids = ids.reshape(-1, 2)
                weights = torch.tensor([0.25, 0.75], device=pgi.device)
                weights = weights.expand_as(ids).contiguous()
                tokens = torch.arange(ids.shape[0], device=pgi.device) % 4
                tokens = tokens + 1 + 4 * pgi.rank
                features = torch.arange(hidden, device=pgi.device)
                acts = (tokens[:, None] + features % 2).to(torch.bfloat16)
                return acts, weights, ids

            def check(acts, weights, ids, output):
                scale = ((ids + 1) * weights).sum(dim=1, keepdim=True)
                expected = (acts * scale).to(acts.dtype)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)

            def forward_context(num_tokens):
                counts = torch.zeros(pgi.world_size, dtype=torch.int32)
                counts[pgi.rank] = num_tokens
                torch.distributed.all_reduce(counts, group=get_dp_group().cpu_group)
                return set_forward_context(
                    None,
                    vllm_config,
                    num_tokens=num_tokens,
                    num_tokens_across_dp=counts,
                )

            routes_0a = (((0, 4), (1, 0)), ((7, 3),))
            routes_1a = (((3, 6), (5, 2)), ((1, 4),))
            routes_0b = (((7, 6), (2, 3)), ((4, 1),))
            routes_1b = (((2, 0), (4, 7)), ((6, 5),))
            prefill_routes = (((1, 5),), ((6, 2),) * (small_capacity + 1))
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=pgi.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                acts_0, weights_0, ids_0 = make_inputs(routes_0a[pgi.rank])
                out_0 = torch.empty_like(acts_0)
                acts_1, weights_1, ids_1 = make_inputs(routes_1a[pgi.rank])
                out_1 = torch.empty_like(acts_1)
                with forward_context(acts_0.size(0)):
                    _execute(
                        adapter_0,
                        acts_0,
                        weights_0,
                        ids_0,
                        out_0,
                        expert_map,
                        first_local_expert,
                    )
                    _execute(
                        adapter_1,
                        acts_1,
                        weights_1,
                        ids_1,
                        out_1,
                        expert_map,
                        first_local_expert,
                    )
                    stream.synchronize()
                    # Capture two layers sharing the same cached handle in one graph.
                    with torch.cuda.graph(graph, stream=stream):
                        _execute(
                            adapter_0,
                            acts_0,
                            weights_0,
                            ids_0,
                            out_0,
                            expert_map,
                            first_local_expert,
                        )
                        _execute(
                            adapter_1,
                            acts_1,
                            weights_1,
                            ids_1,
                            out_1,
                            expert_map,
                            first_local_expert,
                        )
                    graph.replay()
                    check(acts_0, weights_0, ids_0, out_0)
                    check(acts_1, weights_1, ids_1, out_1)

            # Drop initial adapters to confirm the manager does not pin them.
            old_refs = (weakref.ref(adapter_0), weakref.ref(adapter_1))
            del adapter_0, adapter_1
            gc.collect()
            assert all(ref() is None for ref in old_refs)

            # Repeated weight reloads rebuild adapters while reusing cached handles.
            for _ in range(4):
                adapter_0 = maybe_make_prepare_finalize(
                    layer_0, quant_config, allow_new_interface=True
                )
                adapter_1 = maybe_make_prepare_finalize(
                    layer_1, quant_config, allow_new_interface=True
                )
                assert isinstance(adapter_0, NcclEPPrepareAndFinalize)
                assert isinstance(adapter_1, NcclEPPrepareAndFinalize)
                reloaded = get_handles()
                assert all(
                    a is b
                    for a, b in zip(
                        reloaded.prefill + reloaded.decode,
                        handles.prefill + handles.decode,
                        strict=True,
                    )
                )

            with torch.cuda.stream(stream):
                with forward_context(acts_0.size(0)):
                    ids_0.copy_(
                        torch.tensor(
                            routes_0b[pgi.rank],
                            dtype=ids_0.dtype,
                            device=ids_0.device,
                        )
                    )
                    ids_1.copy_(
                        torch.tensor(
                            routes_1b[pgi.rank],
                            dtype=ids_1.dtype,
                            device=ids_1.device,
                        )
                    )
                    graph.replay()
                    check(acts_0, weights_0, ids_0, out_0)
                    check(acts_1, weights_1, ids_1, out_1)

                # Exercise rebuilt adapters on both the reused decode and prefill
                # handles, then verify the pre-reload CUDA graph still replays.
                for routes in (routes_0a, prefill_routes):
                    e_acts, e_weights, e_ids = make_inputs(routes[pgi.rank])
                    e_out = torch.empty_like(e_acts)
                    with forward_context(e_acts.size(0)):
                        for adapter in (adapter_0, adapter_1):
                            _execute(
                                adapter,
                                e_acts,
                                e_weights,
                                e_ids,
                                e_out,
                                expert_map,
                                first_local_expert,
                            )
                            check(e_acts, e_weights, e_ids, e_out)

                with forward_context(acts_0.size(0)):
                    graph.replay()
                    check(acts_0, weights_0, ids_0, out_0)
                    check(acts_1, weights_1, ids_1, out_1)

            torch.accelerator.synchronize(pgi.device)
            graph.reset()
        finally:
            destroy_model_parallel()


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
def test_nccl_ep_reuses_handles_across_weight_reloads():
    """Repeated adapter rebuilds reuse shared handles per Group and microbatch."""
    parallel_launch(2, _run_weight_reload_handle_reuse)


@triton.jit
def _dbo_u1_pre_dispatch_marker(ptr):
    tl.store(ptr, 1)


@triton.jit
def _dbo_u0_compute_marker(ptr):
    tl.store(ptr, 2)


@triton.jit
def _dbo_u1_compute_marker(ptr):
    tl.store(ptr, 3)


@triton.jit
def _dbo_u0_post_combine_marker(ptr):
    tl.store(ptr, 4)


def _parse_cudagraph_dot(
    dot: str,
) -> tuple[dict[str, str], dict[str, set[str]], dict[str, set[str]]]:
    labels: dict[str, str] = {}
    fwd: dict[str, set[str]] = {}
    rev: dict[str, set[str]] = {}
    for m in re.finditer(
        r'^\s*"?([A-Za-z0-9_]+)"?\s*\[[^\n]*label="((?:[^"\\]|\\.)*)"',
        dot,
        re.MULTILINE,
    ):
        labels[m.group(1)] = m.group(2)
    for m in re.finditer(
        r'^\s*"?([A-Za-z0-9_]+)"?\s*->\s*"?([A-Za-z0-9_]+)"?',
        dot,
        re.MULTILINE,
    ):
        src, dst = m.group(1), m.group(2)
        fwd.setdefault(src, set()).add(dst)
        rev.setdefault(dst, set()).add(src)
    return labels, fwd, rev


def _reachable(adj: dict[str, set[str]], start: str) -> set[str]:
    seen: set[str] = set()
    queue = deque(adj.get(start, ()))
    while queue:
        node = queue.popleft()
        if node not in seen:
            seen.add(node)
            queue.extend(adj.get(node, ()))
    return seen


def _run_dbo_stream_mode(
    pgi: ProcessGroupInfo,
    algorithm: Algorithm,
    layout: Layout,
):
    num_experts = 8
    num_local_experts = num_experts // pgi.world_size
    first_local_expert = pgi.rank * num_local_experts
    capacity = 16
    hidden = 1024
    parallel_config = ParallelConfig(
        data_parallel_size=pgi.world_size,
        data_parallel_size_local=pgi.world_size,
        data_parallel_rank=pgi.rank,
        enable_expert_parallel=True,
        enable_dbo=True,
        all2all_backend="nccl_ep",
        nccl_ep_config={"algorithm": algorithm, "layout": layout},
        distributed_executor_backend="mp",
    )
    vllm_config = VllmConfig(
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig(
            max_model_len=capacity,
            is_encoder_decoder=False,
            max_num_batched_tokens=capacity,
            max_num_seqs=capacity,
        ),
    )
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(world_size=1, rank=0, local_rank=pgi.local_rank)
        initialize_model_parallel()
        try:
            moe_parallel_config = FusedMoEParallelConfig.make(
                1, 1, pgi.world_size, 1, parallel_config
            )

            def make_adapter() -> NcclEPPrepareAndFinalize:
                cfg = make_dummy_moe_config(
                    num_experts=num_experts,
                    num_local_experts=num_local_experts,
                    hidden_dim=hidden,
                    in_dtype=torch.bfloat16,
                    experts_per_token=2,
                    max_num_tokens=capacity,
                )
                cfg = replace(cfg, moe_parallel_config=moe_parallel_config)
                adapter = maybe_make_prepare_finalize(
                    cfg, FUSED_MOE_UNQUANTIZED_CONFIG, allow_new_interface=True
                )
                assert isinstance(adapter, NcclEPPrepareAndFinalize)
                assert adapter.supports_async()
                return adapter

            adapters = (make_adapter(), make_adapter())
            communicator = get_ep_group().device_communicator
            assert communicator is not None and communicator.all2all_manager is not None
            expected_sms = 0 if algorithm == "ll" else None
            assert communicator.all2all_manager.max_sms_used() == expected_sms

            expert_ids = (
                torch.arange(num_experts, dtype=torch.int32, device=pgi.device)
                - first_local_expert
            )
            expert_map = torch.where(
                (expert_ids >= 0) & (expert_ids < num_local_experts), expert_ids, -1
            )

            def make_inputs(routes, offset: int):
                ids = torch.tensor(routes, device=pgi.device, dtype=torch.int64)
                ids = ids.reshape(-1, 2)
                weights = torch.tensor([0.25, 0.75], device=pgi.device)
                weights = weights.expand_as(ids).contiguous()
                tokens = (torch.arange(ids.shape[0], device=pgi.device) + offset) % 4
                tokens = tokens + 1 + 4 * pgi.rank
                features = torch.arange(hidden, device=pgi.device)
                acts = (tokens[:, None] + features % 2).to(torch.bfloat16)
                return acts, weights, ids

            def check(acts, weights, ids, output):
                scale = ((ids + 1) * weights).sum(dim=1, keepdim=True)
                expected = (acts * scale).to(acts.dtype)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)

            def make_forward_context(num_tokens: int):
                counts = torch.zeros(pgi.world_size, dtype=torch.int32)
                counts[pgi.rank] = num_tokens
                torch.distributed.all_reduce(counts, group=get_dp_group().cpu_group)
                with set_forward_context(
                    None,
                    vllm_config,
                    num_tokens=num_tokens,
                    num_tokens_across_dp=counts,
                ):
                    return get_forward_context()

            routes_a = (
                ((((0, 4), (1, 5)), ((7, 3),)), (((3, 6), (5, 2)), ((1, 4),))),
                ((((2, 7),), ((6, 0), (4, 1))), (((4, 1),), ((0, 5), (7, 2)))),
            )
            routes_b = (
                ((((7, 6), (2, 3)), ((4, 1),)), (((2, 0), (4, 7)), ((6, 5),))),
                ((((5, 1),), ((3, 6), (2, 0))), (((1, 7),), ((5, 4), (3, 6)))),
            )
            ubatch_layers = []
            for ub in range(2):
                layers = []
                for layer_idx in range(2):
                    acts, weights, ids = make_inputs(
                        routes_a[ub][layer_idx][pgi.rank], offset=ub * 2 + layer_idx
                    )
                    layers.append((acts, weights, ids, torch.empty_like(acts)))
                ubatch_layers.append(layers)

            forward_contexts = [
                make_forward_context(ubatch_layers[ub][0][0].size(0)) for ub in range(2)
            ]
            marker = torch.zeros(1, dtype=torch.int32, device=pgi.device)
            compute_stream = torch.cuda.Stream(device=pgi.device)
            comm_stream = torch.cuda.Stream(device=pgi.device)
            compute_stream.wait_stream(torch.cuda.current_stream(pgi.device))

            def run_layer(
                adapter: NcclEPPrepareAndFinalize,
                acts: torch.Tensor,
                weights: torch.Tensor,
                ids: torch.Tensor,
                output: torch.Tensor,
                ub: int,
                layer_idx: int,
            ) -> None:
                if layer_idx == 0 and ub == 1:
                    _dbo_u1_pre_dispatch_marker[(1,)](marker)
                dbo_maybe_run_recv_hook()
                prepare_ret = adapter.prepare_async(
                    acts,
                    weights,
                    ids,
                    num_experts,
                    expert_map,
                    False,
                    FUSED_MOE_UNQUANTIZED_CONFIG,
                )
                hook, receiver = (
                    prepare_ret
                    if isinstance(prepare_ret, tuple)
                    else (None, prepare_ret)
                )
                if hook is not None:
                    dbo_register_recv_hook(hook)
                    dbo_yield()
                recv, _, _, recv_ids, recv_weights = receiver()
                if layer_idx == 0:
                    if ub == 0:
                        _dbo_u0_compute_marker[(1,)](marker)
                    else:
                        _dbo_u1_compute_marker[(1,)](marker)
                assert recv_ids is not None and recv_weights is not None
                expert_scale = (recv_ids + 1) * recv_weights
                weighted = recv[:, None, :] * expert_scale[..., None]
                expert_output = torch.where(recv_ids[..., None] >= 0, weighted, 0).sum(
                    1
                )
                finalize_ret = adapter.finalize_async(
                    output,
                    expert_output.to(recv.dtype),
                    weights,
                    ids,
                    False,
                    TopKWeightAndReduceNoOP(),
                )
                hook, receiver = (
                    finalize_ret
                    if isinstance(finalize_ret, tuple)
                    else (None, finalize_ret)
                )
                if hook is not None:
                    dbo_register_recv_hook(hook)
                    dbo_yield()
                receiver()
                if layer_idx == 0 and ub == 0:
                    _dbo_u0_post_combine_marker[(1,)](marker)

            def run_step(capture_graph: torch.cuda.CUDAGraph | None = None) -> bool:
                ready_barrier = threading.Barrier(3)
                ctxs = make_ubatch_contexts(
                    num_micro_batches=2,
                    compute_stream=compute_stream,
                    comm_stream=comm_stream,
                    forward_contexts=forward_contexts,
                    ready_barrier=ready_barrier,
                    schedule=parallel_config.dbo_schedule,
                )
                errors: list[BaseException] = []

                def worker(ctx) -> None:
                    try:
                        torch.accelerator.set_device_index(pgi.device.index)
                        with ctx:
                            for layer_idx, adapter in enumerate(adapters):
                                acts, weights, ids, out = ubatch_layers[ctx.id][
                                    layer_idx
                                ]
                                run_layer(
                                    adapter, acts, weights, ids, out, ctx.id, layer_idx
                                )
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)
                        ctx.cpu_signal_event.set()

                threads = [threading.Thread(target=worker, args=(ctx,)) for ctx in ctxs]
                for thread in threads:
                    thread.start()
                ready_barrier.wait()

                comm_capturing = False
                if capture_graph is not None:
                    with torch.cuda.graph(capture_graph, stream=compute_stream):
                        ctxs[0].cpu_wait_event.set()
                        for thread in threads:
                            thread.join()
                        with torch.cuda.stream(comm_stream):
                            comm_capturing = torch.cuda.is_current_stream_capturing()
                else:
                    ctxs[0].cpu_wait_event.set()
                    for thread in threads:
                        thread.join()

                if errors:
                    raise errors[0]
                return comm_capturing

            run_step()
            torch.accelerator.synchronize(pgi.device)
            for ub in range(2):
                for acts, weights, ids, out in ubatch_layers[ub]:
                    check(acts, weights, ids, out)
                    out.zero_()

            graph = torch.cuda.CUDAGraph()
            graph.enable_debug_mode()
            comm_capturing = run_step(capture_graph=graph)
            assert comm_capturing is (algorithm == "ht")

            with tempfile.TemporaryDirectory() as tmpdir:
                dot_path = Path(tmpdir) / "dbo.dot"
                graph.debug_dump(str(dot_path))
                labels, fwd, rev = _parse_cudagraph_dot(dot_path.read_text())

            def find_marker(name: str) -> str:
                matches = [nid for nid, label in labels.items() if name in label]
                assert len(matches) == 1, f"Expected 1 {name} node, found {matches}"
                return matches[0]

            u1_pre = find_marker("_dbo_u1_pre_dispatch_marker")
            u0_comp = find_marker("_dbo_u0_compute_marker")
            u1_comp = find_marker("_dbo_u1_compute_marker")
            u0_post = find_marker("_dbo_u0_post_combine_marker")

            concurrent_u1_dispatch = (
                (_reachable(fwd, u1_pre) & _reachable(rev, u1_comp))
                - _reachable(rev, u0_comp)
                - {u0_comp}
                - _reachable(fwd, u0_comp)
            )
            concurrent_u0_combine = (
                (_reachable(fwd, u0_comp) & _reachable(rev, u0_post))
                - _reachable(rev, u1_comp)
                - {u1_comp}
                - _reachable(fwd, u1_comp)
            )
            if algorithm == "ht":
                assert concurrent_u1_dispatch, (
                    "u0 compute must not wait for u1 HT dispatch on comm_stream"
                )
                assert concurrent_u0_combine, (
                    "u1 compute must not wait for u0 HT combine on comm_stream"
                )
            else:
                assert not concurrent_u1_dispatch
                assert not concurrent_u0_combine

            with torch.cuda.stream(compute_stream):
                graph.replay()
                for ub in range(2):
                    for acts, weights, ids, out in ubatch_layers[ub]:
                        check(acts, weights, ids, out)
                for ub in range(2):
                    for layer_idx, (_, _, ids, out) in enumerate(ubatch_layers[ub]):
                        ids.copy_(
                            torch.tensor(
                                routes_b[ub][layer_idx][pgi.rank],
                                dtype=ids.dtype,
                                device=ids.device,
                            )
                        )
                        out.zero_()
                graph.replay()
                for ub in range(2):
                    for acts, weights, ids, out in ubatch_layers[ub]:
                        check(acts, weights, ids, out)

            torch.accelerator.synchronize(pgi.device)
            graph.reset()
        finally:
            destroy_model_parallel()


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
@pytest.mark.parametrize(
    ("algorithm", "layout"),
    [
        pytest.param("ll", "rank_major", id="ll-single-stream"),
        pytest.param("ht", "flat", id="ht-two-stream"),
    ],
)
def test_nccl_ep_dbo_stream_modes(algorithm: Algorithm, layout: Layout):
    """LL runs DBO on the compute stream; HT overlaps on comm_stream via events."""
    parallel_launch(2, _run_dbo_stream_mode, algorithm, layout)


@multi_gpu_test(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_nccl_ep(),
    reason="Requires NCCL-EP on CUDA",
)
def test_nccl_ep_configured_capacity():
    """Fill HT expert-major capacity using an explicit scheduler token limit."""
    mode = NcclEPAlgorithmLayout(algorithm="ht", layout="expert_major")
    parallel_launch(2, _run_dispatch_combine, mode, 128)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("offsets", "counts", "total"),
    [
        pytest.param((0, 3, 3, 8, 258), (3, 0, 2, 1, 1), 259, id="sparse-experts"),
        pytest.param((0, 0, 0, 0, 0), (0, 0, 0, 0, 0), 0, id="empty-dispatch"),
    ],
)
def test_nccl_ep_ht_expert_major_ids(offsets, counts, total):
    """Match the adapter's upper bound and in-place weight masking."""
    recv_offsets = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    recv_counts = torch.tensor(counts, dtype=torch.int32, device="cuda")
    recv_total = torch.tensor([total], dtype=torch.int32, device="cuda")
    rows = torch.arange(263, dtype=torch.int32, device="cuda")
    recv_weights = rows.to(torch.float32) + 1
    rank_expert_offset = len(offsets)

    local_ids = torch.searchsorted(recv_offsets, rows, right=True) - 1
    ends = (recv_offsets + recv_counts)[local_ids.clamp_min(0)]
    invalid = (rows >= recv_total) | (local_ids < 0) | (rows >= ends)
    expected_ids = (local_ids + rank_expert_offset).masked_fill(invalid, -1)
    expected_weights = recv_weights.masked_fill(invalid, 0)

    ids = _make_ht_expert_major_ids(
        recv_offsets, recv_counts, recv_total, recv_weights, rank_expert_offset
    )

    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(recv_weights, expected_weights, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    "num_received", [0, 161, 263], ids=["empty", "partial", "full"]
)
def test_nccl_ep_mask_ht_flat_padding(num_received):
    """Clear unused capacity and preserve metadata written by dispatch."""
    recv_ids = torch.arange(263 * 3, dtype=torch.int64, device="cuda").view(263, 3)
    recv_weights = recv_ids.to(torch.float32) + 1
    recv_total = torch.tensor([num_received], dtype=torch.int32, device="cuda")
    expected_ids = recv_ids.clone()
    expected_weights = recv_weights.clone()
    expected_ids[num_received:] = -1
    expected_weights[num_received:] = 0

    _mask_ht_flat_padding(recv_ids, recv_weights, recv_total)

    torch.testing.assert_close(recv_ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(recv_weights, expected_weights, rtol=0, atol=0)


def _nccl_ep_fp8_config(num_experts, activation, *, batched):
    config = make_dummy_moe_config(
        num_experts=num_experts,
        num_local_experts=num_experts // 2,
        hidden_dim=1024,
        intermediate_size=1024,
        activation=activation,
    )
    nccl_ep_config = NcclEPAlgorithmLayout(
        algorithm="ll",
        layout="expert_major" if batched else "rank_major",
    )
    config.moe_parallel_config = replace(
        config.moe_parallel_config,
        use_ep=True,
        dp_size=2,
        ep_size=2,
        all2all_backend="nccl_ep",
        nccl_ep_config=nccl_ep_config,
    )
    return config


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100)
    or not has_flashinfer_trtllm_fused_moe(),
    reason="Requires FlashInfer TRTLLM FP8 fused MoE on SM100",
)
def test_nccl_ep_trtllm_mxfp8():
    config = _nccl_ep_fp8_config(128, MoEActivation.SILU, batched=False)
    config.moe_backend = "flashinfer_trtllm"
    _, kernel = select_mxfp8_moe_backend(config)
    assert kernel is TrtLlmFp8ExpertsModular


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100)
    or not has_flashinfer_trtllm_fused_moe(),
    reason="Requires FlashInfer TRTLLM fused MoE on SM100",
)
def test_nccl_ep_deepseek_v4_mxfp4_auto_prefers_mxfp8():
    config = _nccl_ep_fp8_config(128, MoEActivation.SILU, batched=False)
    selected, kernel = select_deepseek_v4_mxfp4_moe_backend(config)
    assert selected == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8
    assert kernel is TrtLlmMxfp4Mxfp8ExpertsModular


@pytest.mark.usefixtures("default_vllm_config")
def test_nccl_ep_fp8_auto_supports_large_swiglustep(monkeypatch):
    monkeypatch.delenv("VLLM_USE_DEEP_GEMM", raising=False)
    monkeypatch.delenv("VLLM_MOE_USE_DEEP_GEMM", raising=False)
    if not is_deep_gemm_supported():
        pytest.skip("Requires an installed DeepGEMM backend and supported GPU")
    # TRTLLM cannot run SwiGLUStep; Triton cannot align 1024 padded experts.
    config = _nccl_ep_fp8_config(1024, MoEActivation.SWIGLUSTEP, batched=False)
    selected, kernel = select_fp8_moe_backend(
        config, kFp8Static128BlockSym, kFp8Dynamic128Sym
    )
    assert selected == Fp8MoeBackend.DEEPGEMM
    assert kernel is not None
    supported, reason = kernel.is_supported_config(
        kernel,
        config,
        kFp8Static128BlockSym,
        kFp8Dynamic128Sym,
        config.activation_format,
    )
    assert supported, reason


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("batched", "activation", "expected"),
    [
        (False, MoEActivation.SWIGLUSTEP, Fp8MoeBackend.DEEPGEMM),
        (True, MoEActivation.SILU, Fp8MoeBackend.BATCHED_DEEPGEMM),
    ],
)
def test_nccl_ep_fp8_auto_prefers_deep_gemm_over_triton(
    monkeypatch, batched, activation, expected
):
    monkeypatch.delenv("VLLM_USE_DEEP_GEMM", raising=False)
    monkeypatch.delenv("VLLM_MOE_USE_DEEP_GEMM", raising=False)
    if not is_deep_gemm_supported():
        pytest.skip("Requires an installed DeepGEMM backend and supported GPU")
    config = _nccl_ep_fp8_config(128, activation, batched=batched)
    selected, _ = select_fp8_moe_backend(
        config, kFp8Static128BlockSym, kFp8Dynamic128Sym
    )
    assert selected == expected


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("batched", "expected"),
    [
        (False, Fp8MoeBackend.DEEPGEMM),
        (True, Fp8MoeBackend.BATCHED_DEEPGEMM),
    ],
)
def test_nccl_ep_fp8_auto_honors_deep_gemm_request(monkeypatch, batched, expected):
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM", "1")
    monkeypatch.setenv("VLLM_MOE_USE_DEEP_GEMM", "1")
    if not is_deep_gemm_supported():
        pytest.skip("Requires an installed DeepGEMM backend and supported GPU")
    config = _nccl_ep_fp8_config(128, MoEActivation.SILU, batched=batched)
    selected, _ = select_fp8_moe_backend(
        config, kFp8Static128BlockSym, kFp8Dynamic128Sym
    )
    assert selected == expected
