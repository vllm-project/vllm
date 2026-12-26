# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import random
import threading
import time
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed

import vllm.distributed.eplb.eplb_communicator as eplb_comm
import vllm.distributed.eplb.rebalance_execute as rebalance_exec
import vllm.utils.gpu_sync_debug as gsd
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.eplb import async_worker
from vllm.distributed.eplb import eplb_state as eplb_state_module
from vllm.distributed.eplb.eplb_communicator import (
    NixlEplbCommunicator,
    create_eplb_communicator,
    has_nixl,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.distributed.eplb.rebalance_execute import (
    copy_rows,
    rearrange_expert_weights_inplace,
)
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_pp_group,
    get_tp_group,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import _load_hip_runtime
from vllm.v1.worker.sentinel.eplb_redistribute import reset_eplb_async_state

from .eplb_utils import (
    ASYNC_JOB_TIMEOUT_S,
    ExpertModel,
    assert_placements_match_applied,
    distributed_run,
    finish_async_cycle,
    make_async_eplb_state,
    make_eplb_state,
    run_forward,
    set_env_vars_and_device,
    start_async_rearrangement,
    step_until,
)


def _test_nixl_disconnect_releases_peer_metadata(env, world_size):
    set_env_vars_and_device(env)
    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )
    group = get_tp_group()
    rank = group.rank_in_group
    weights = [[torch.full((2, 16), float(rank), device="cuda")]]
    buffer = [torch.empty_like(weights[0][0])]
    communicator = create_eplb_communicator(group, "nixl", weights, buffer)
    assert isinstance(communicator, NixlEplbCommunicator)
    old = torch.arange(world_size * 2).reshape(1, -1)
    target = old.roll(2, dims=1)
    rearrange_expert_weights_inplace(
        old, target, weights, buffer, group.device_group, communicator
    )
    torch.testing.assert_close(
        weights[0][0], torch.full_like(weights[0][0], float((rank - 1) % world_size))
    )
    peer = (rank - 1) % world_size
    agent = communicator._remote_agents[peer]
    assert communicator._nixl_wrapper.check_remote_metadata(agent)
    communicator.disconnect_ranks([peer])
    assert not communicator._nixl_wrapper.check_remote_metadata(agent)
    assert peer not in communicator._remote_agents
    assert peer not in communicator._remote_send_meta
    communicator.disconnect_ranks([peer])
    for remaining in communicator._remote_agents.values():
        assert communicator._nixl_wrapper.check_remote_metadata(remaining)


@pytest.mark.skipif(not has_nixl(), reason="Requires NIXL")
@pytest.mark.parametrize("world_size", [2, 4])
def test_nixl_disconnect_releases_peer_metadata_after_reshuffle(world_size):
    """Disconnect invalidates a mapped peer without dropping surviving peers."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} CUDA GPUs")
    distributed_run(_test_nixl_disconnect_releases_peer_metadata, world_size)


def test_async_eplb_worker_stops_before_model_teardown(
    tmp_path,
    vllm_runner,
    enable_pickle,
):
    """Worker shutdown must not leave EPLB accessing released model resources."""
    import psutil
    from transformers import Qwen3MoeConfig

    from vllm import SamplingParams

    def worker_lifecycle(worker) -> tuple[bool, bool, int | None, bool]:
        state = worker.model_runner.eplb_state
        process = state.policy_process
        async_runner = state.async_runner
        committed = any(ms.num_committed_layers for ms in state.model_states.values())
        return (
            hasattr(worker.model_runner, "model"),
            async_runner is not None and async_runner._executor.thread.is_alive(),
            None if process is None else process._process.pid,
            # A cycle started: a layer is pending or committed.
            async_runner is not None and (async_runner.layers_pending or committed),
        )

    Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=1024,
        max_position_embeddings=128,
    ).save_pretrained(tmp_path)

    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config={
            "use_async": True,
            "step_interval": 4,
            "window_size": 2,
            "num_redundant_experts": 2,
        },
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        kv_cache_memory_bytes=16 * 1024 * 1024,
    ) as runner:
        outputs = runner.llm.generate(
            [{"prompt_token_ids": [10, 20, 30]}],
            SamplingParams(
                temperature=0,
                max_tokens=8,
                ignore_eos=True,
                detokenize=False,
            ),
            use_tqdm=False,
        )
        assert len(outputs[0].outputs[0].token_ids) == 8
        before = runner.llm.collective_rpc(worker_lifecycle, timeout=30)
        planner_pids = [pid for _, _, pid, _ in before]
        assert [(m, w, s) for m, w, _, s in before] == [(True, True, True)] * 2
        assert all(pid is not None and psutil.pid_exists(pid) for pid in planner_pids)
        assert len(set(planner_pids)) == 2

        runner.llm.collective_rpc("shutdown", timeout=30)

        after = runner.llm.collective_rpc(worker_lifecycle, timeout=30)
        assert [(m, w, pid) for m, w, pid, _ in after] == [(False, False, None)] * 2
        assert all(not psutil.pid_exists(pid) for pid in planner_pids if pid)


@pytest.mark.parametrize("dtype", [torch.float8_e8m0fnu, torch.float4_e2m1fn_x2])
def test_set_eplb_state_registers_byte_dtypes_as_uint8_views(dtype):
    """NCCL lacks these dtypes, so EPLB must see their bytes as uint8 views
    sharing storage with the parameter the kernel reads."""
    weight = torch.zeros(2, 8, dtype=torch.int32)
    scale = torch.zeros(2, 4, dtype=torch.uint8).view(dtype)
    layer = SimpleNamespace(
        get_expert_weights=lambda: [weight, scale],
        set_eplb_state=lambda **_: None,
    )
    model = SimpleNamespace(moe_layers=[layer])
    empty = torch.empty(0)
    MixtureOfExperts.set_eplb_state(model, empty, empty, empty)

    registered_weight, registered_scale = model.expert_weights[0]
    assert registered_weight is weight
    assert registered_scale.dtype == torch.uint8
    registered_scale.fill_(127)
    assert torch.equal(scale.view(torch.uint8), registered_scale)


def _skip_unless_symm_mem(world_size: int) -> None:
    if not current_platform.is_cuda() or not current_platform.is_fully_connected(
        [
            current_platform.visible_device_id_to_physical_device_id(i)
            for i in range(world_size)
        ]
    ):
        pytest.skip("symm_mem requires NVLink-connected CUDA GPUs")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gloo_receive_staging_does_not_force_gpu_sync(monkeypatch):
    """Gloo receives must reach the GPU without an implicit pageable copy."""
    monkeypatch.setattr(gsd, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gsd, "_sync_check_enabled", True)
    gsd._install_copy_checkers()
    monkeypatch.setattr(eplb_comm, "is_local_first_rank", lambda: False)

    monkeypatch.setattr(
        eplb_comm,
        "P2POp",
        lambda op, tensor, peer=None, group=None, tag=0, group_peer=None: tensor,
    )

    def receive(tensors):
        for tensor in tensors:
            tensor.fill_(7)
        return []

    monkeypatch.setattr(eplb_comm, "batch_isend_irecv", receive)
    communicator = eplb_comm.TorchDistGlooStagedEplbCommunicator(cpu_group=None)
    dst = torch.empty(32, device="cuda")
    communicator.add_recv([dst], src_rank=1, expert_id=0)
    gsd.with_gpu_sync_check(communicator.execute)()
    torch.testing.assert_close(dst.cpu(), torch.full((32,), 7.0))


def test_profile_buffer_reservation_gloo_skip_and_nccl_reuse(monkeypatch):
    """Profile mode skips NCCL reservation for gloo and reuses expert_buffer
    for NCCL communicators."""
    monkeypatch.setattr(eplb_comm, "is_local_first_rank", lambda: False)
    fake_group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    indices = torch.tensor([[0, 1, 2, 3]])
    weights = [[torch.ones(2, 4), torch.full((2, 2), 2.0)]]
    expert_buffer = [torch.empty_like(w) for w in weights[0]]

    captured_recv_lists: list[list[torch.Tensor]] = []
    barrier_calls = 0

    def fake_barrier(*args, **kwargs):
        nonlocal barrier_calls
        barrier_calls += 1

    def fake_all_gather(tensor_list, tensor, group=None):
        assert group is fake_group
        captured_recv_lists.append(list(tensor_list))

    monkeypatch.setattr(torch.distributed, "barrier", fake_barrier)
    monkeypatch.setattr(rebalance_exec, "all_gather", fake_all_gather)

    # Gloo stages through CPU and must not run dummy NCCL collectives.
    gloo = eplb_comm.TorchDistGlooStagedEplbCommunicator(cpu_group=None)
    assert gloo.needs_profile_buffer_reservation is False
    rearrange_expert_weights_inplace(
        indices, indices, weights, expert_buffer, fake_group, gloo, is_profile=True
    )
    assert barrier_calls == 0
    assert captured_recv_lists == []

    # NCCL keeps profile reservation and reuses expert_buffer in place.
    nccl = eplb_comm.TorchDistNcclEplbCommunicator(ep_group=fake_group)
    assert nccl.needs_profile_buffer_reservation is True
    rearrange_expert_weights_inplace(
        indices, indices, weights, expert_buffer, fake_group, nccl, is_profile=True
    )
    assert barrier_calls == len(weights[0])
    assert len(captured_recv_lists) == len(weights[0])
    for recv_list, expected_buf in zip(captured_recv_lists, expert_buffer):
        assert len(recv_list) == 2
        assert all(buf is expected_buf for buf in recv_list)


def create_expert_indices_with_redundancy(
    num_layers: int,
    num_logical_experts: int,
    total_physical_experts: int,
    redundancy_config: list[int],  # redundancy for each logical expert
) -> torch.Tensor:
    """Create expert indices with redundancy.

    Args:
        num_layers: number of layers
        num_logical_experts: number of logical experts
        total_physical_experts: total number of physical experts
        redundancy_config: redundancy for each logical expert

    Returns:
        indices: Shape (num_layers, total_physical_experts)

    """
    assert sum(redundancy_config) == total_physical_experts
    assert len(redundancy_config) == num_logical_experts

    indices = torch.zeros(num_layers, total_physical_experts, dtype=torch.long)

    for layer in range(num_layers):
        physical_pos = 0
        for logical_expert_id, redundancy in enumerate(redundancy_config):
            for _ in range(redundancy):
                indices[layer, physical_pos] = logical_expert_id
                physical_pos += 1

    # Shuffle the indices at dim 1
    for layer in range(num_layers):
        indices[layer] = indices[layer][torch.randperm(indices.shape[1])]

    return indices


def create_expert_weights(
    num_layers: int,
    num_local_experts: int,
    hidden_sizes: list[int],
    rank: int,
    device: torch.device,
    physical_to_logical_mapping: torch.Tensor,
) -> list[list[torch.Tensor]]:
    """Create fake expert weights tensor for testing.

    Use `arange` to generate predictable weights values, based on logical
    expert ID.
    All replicas of the same logical expert should have the same weights.

    Args:
        physical_to_logical_mapping: Shape (num_layers, num_local_experts)
            mapping[layer, physical_pos] = logical_expert_id

    """
    expert_weights = []

    for layer in range(num_layers):
        layer_weights = []
        for weight_idx, hidden_size in enumerate(hidden_sizes):
            weight_tensor = torch.zeros(
                num_local_experts, hidden_size, device=device, dtype=torch.float32
            )

            for local_expert in range(num_local_experts):
                # Get the logical expert ID for this physical expert
                global_pos = rank * num_local_experts + local_expert
                logical_expert_id = physical_to_logical_mapping[
                    layer, global_pos
                ].item()

                # Generate weights based on logical expert ID
                # (so that all replicas of the same logical expert have the
                # same weights)
                base_value = logical_expert_id * 1000 + layer * 100 + weight_idx * 10
                weight_tensor[local_expert] = torch.arange(
                    base_value,
                    base_value + hidden_size,
                    device=device,
                    dtype=torch.float32,
                )

            layer_weights.append(weight_tensor)
        expert_weights.append(layer_weights)

    return expert_weights


def create_redundancy_config(
    num_logical_experts: int,
    num_physical_experts: int,
) -> list[int]:
    """Create a redundancy configuration."""
    redundancy_config = [1] * num_logical_experts
    remaining = num_physical_experts - num_logical_experts
    # Randomly assign the remaining physical experts to the logical experts
    for _ in range(remaining):
        redundancy_config[random.choice(range(num_logical_experts))] += 1
    return redundancy_config


def verify_expert_weights_after_shuffle(
    expert_weights: list[list[torch.Tensor]],
    new_indices: torch.Tensor,
    hidden_sizes: list[int],
    ep_rank: int,
    num_local_experts: int,
) -> bool:
    """Verify the weights after shuffling are correct."""
    num_layers = len(expert_weights)
    ok = True

    for layer in range(num_layers):
        for weight_idx, hidden_size in enumerate(hidden_sizes):
            weight_tensor = expert_weights[layer][weight_idx]

            for local_expert in range(num_local_experts):
                # Calculate the global expert ID for this local expert
                global_pos = ep_rank * num_local_experts + local_expert
                expected_logical_expert = new_indices[layer, global_pos].item()

                # Check if the weights are correct
                actual_weights = weight_tensor[local_expert]
                expected_base = (
                    expected_logical_expert * 1000 + layer * 100 + weight_idx * 10
                )
                expected_weights = torch.arange(
                    expected_base,
                    expected_base + hidden_size,
                    device=actual_weights.device,
                    dtype=actual_weights.dtype,
                )

                if not torch.equal(actual_weights, expected_weights):
                    ok = False
                    actual_head = actual_weights[:8].detach().cpu().tolist()
                    expected_head = expected_weights[:8].detach().cpu().tolist()
                    print(
                        "verify_expert_weights_after_shuffle failed: "
                        f"rank={ep_rank}, "
                        f"layer={layer}, weight_idx={weight_idx}, "
                        f"local_expert={local_expert}, "
                        f"expected_logical_expert={expected_logical_expert}, "
                        f"actual_head={actual_head}, expected_head={expected_head}",
                        flush=True,
                    )

    return ok


def verify_redundant_experts_have_same_weights(
    expert_weights: list[list[torch.Tensor]],
    indices: torch.Tensor,
    hidden_sizes: list[int],
    ep_rank: int,
    world_size: int,
    num_local_experts: int,
    cpu_group,
) -> bool:
    """Verify that all replicas of the same logical expert have the same weights."""
    num_layers = len(expert_weights)
    total_physical_experts = world_size * num_local_experts
    # XPU: gloo does not support XPU tensors, so gather on CPU then move back.
    # CUDA: gloo supports CUDA tensors directly, keep original device.
    use_cpu_gather = current_platform.is_xpu()

    ok = True
    for layer in range(num_layers):
        # Collect weights for all physical experts for each weight matrix
        all_weights: list[torch.Tensor] = []

        for weight_idx, hidden_size in enumerate(hidden_sizes):
            orig_device = expert_weights[layer][weight_idx].device

            if use_cpu_gather:
                local_weights = expert_weights[layer][weight_idx].cpu()
                gather_device = "cpu"
            else:
                local_weights = expert_weights[layer][weight_idx]
                gather_device = orig_device

            # Create tensor to store all expert weights
            # Shape: [total_physical_experts, hidden_size]
            gathered_weights = torch.zeros(
                total_physical_experts,
                hidden_size,
                device=gather_device,
                dtype=local_weights.dtype,
            )

            # Split tensor along dim 0 into a list for all_gather
            gathered_weights_list = torch.chunk(gathered_weights, world_size, dim=0)

            torch.distributed.all_gather(
                list(gathered_weights_list),
                local_weights,
                group=cpu_group,
            )

            if use_cpu_gather:
                gathered_weights = gathered_weights.to(orig_device)
            all_weights.append(gathered_weights)

        # Verify that all replicas of the same logical expert have the same
        # weights
        logical_expert_weights: dict[int, dict[int, torch.Tensor]] = {}

        for physical_pos in range(total_physical_experts):
            logical_expert_id = int(indices[layer, physical_pos].item())

            if logical_expert_id not in logical_expert_weights:
                # First time encountering this logical expert, save its weights
                logical_expert_weights[logical_expert_id] = {
                    weight_idx: all_weights[weight_idx][physical_pos]
                    for weight_idx in range(len(hidden_sizes))
                }
            else:
                # Verify that current physical expert's weights match the
                # previously saved logical expert weights
                for weight_idx in range(len(hidden_sizes)):
                    if not torch.equal(
                        all_weights[weight_idx][physical_pos],
                        logical_expert_weights[logical_expert_id][weight_idx],
                    ):
                        ok = False
                        actual_head = (
                            all_weights[weight_idx][physical_pos][:8]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        reference_head = (
                            logical_expert_weights[logical_expert_id][weight_idx][:8]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        print(
                            "verify_redundant_experts_have_same_weights failed: "
                            f"rank={ep_rank}, "
                            f"layer={layer}, weight_idx={weight_idx}, "
                            f"logical_expert={logical_expert_id}, "
                            f"physical_pos={physical_pos}, "
                            f"actual_head={actual_head}, "
                            f"reference_head={reference_head}",
                            flush=True,
                        )

    return ok


def assert_verification_synced(local_ok: bool, msg: str, cpu_group) -> None:
    if current_platform.is_xpu():
        # XPU: default group backend (gloo) does not support XPU tensors;
        # use CPU tensor with cpu_group instead.
        ok_tensor = torch.tensor(
            [1 if local_ok else 0], device="cpu", dtype=torch.int32
        )
        torch.distributed.all_reduce(
            ok_tensor, op=torch.distributed.ReduceOp.MIN, group=cpu_group
        )
    else:
        # CUDA: nccl (default group) supports device tensors directly.
        device = torch.accelerator.current_accelerator()
        ok_tensor = torch.tensor(
            [1 if local_ok else 0], device=device, dtype=torch.int32
        )
        torch.distributed.all_reduce(ok_tensor, op=torch.distributed.ReduceOp.MIN)
    assert bool(ok_tensor.item()), msg


def create_eplb_communicator_or_raise(
    *, group_coordinator, backend, expert_weights, expert_buffer
):
    try:
        return create_eplb_communicator(
            group_coordinator=group_coordinator,
            backend=backend,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create EPLB communicator for backend={backend}: {exc}"
        ) from exc


@contextmanager
def _hold_back_copies_out_of_the_buffer(monkeypatch: pytest.MonkeyPatch):
    """Hold each copy out of the expert buffer on the GPU. Release it when the
    next layer's job waits for it, or has wrongly overwritten the buffer.
    """
    release = threading.Event()

    class ObservedEvent(torch.Event):
        def synchronize(self):
            release.set()
            super().synchronize()

    transfer_layer = rebalance_exec.transfer_layer
    move_from_buffer = rebalance_exec.move_from_buffer

    def observed_transfer_layer(*, stream, **kwargs):
        metadata = transfer_layer(stream=stream, **kwargs)
        stream.synchronize()
        release.set()
        return metadata

    @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    def wait_for_release(_):
        release.wait(ASYNC_JOB_TIMEOUT_S)

    def held_move_from_buffer(**kwargs):
        release.clear()
        if torch.cuda.is_available():
            launch_host_func = (
                _load_hip_runtime().hipLaunchHostFunc
                if torch.version.hip
                else ctypes.CDLL("libcuda.so.1").cuLaunchHostFunc
            )
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            assert launch_host_func(stream, wait_for_release, None) == 0
        move_from_buffer(**kwargs)

    monkeypatch.setattr(torch, "Event", ObservedEvent)
    monkeypatch.setattr(async_worker, "transfer_layer", observed_transfer_layer)
    monkeypatch.setattr(eplb_state_module, "move_from_buffer", held_move_from_buffer)
    try:
        yield
    finally:
        # The GPU must not call wait_for_release after it is freed.
        release.set()
        torch.accelerator.synchronize()


def _test_async_transfer_layer_without_mtp_worker(
    env,
    world_size: int,
    num_layers: int,
    num_local_experts: int,
    num_logical_experts: int,
    eplb_communicator: str,
) -> None:
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size
    vllm_config.parallel_config.enable_eplb = True
    vllm_config.parallel_config.eplb_config.communicator = eplb_communicator

    with (
        set_current_vllm_config(vllm_config),
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        cpu_group = get_tp_group().cpu_group
        ep_rank = torch.distributed.get_rank()
        device = torch.device(current_platform.device_type, ep_rank)

        num_physical_experts = world_size * num_local_experts
        hidden_sizes = [16, 32]
        old_indices = torch.tensor(
            EplbState.build_initial_global_physical_to_logical_map(
                num_logical_experts, num_physical_experts - num_logical_experts
            )
        ).repeat(num_layers, 1)
        # Swap the ranks' experts, so that each layer overwrites the buffer rows of
        # the previous one.
        new_indices = old_indices.roll(num_local_experts, dims=1)

        expert_weights = create_expert_weights(
            num_layers, num_local_experts, hidden_sizes, ep_rank, device, old_indices
        )
        model = ExpertModel(expert_weights, num_logical_experts, num_physical_experts)
        state = make_eplb_state(
            [model], device, eplb_communicator, shift=num_local_experts
        )
        with _hold_back_copies_out_of_the_buffer(monkeypatch):
            start_async_rearrangement(state)
            finish_async_cycle(state)
        state.stop_async_loop()

    local_ok = verify_expert_weights_after_shuffle(
        expert_weights,
        new_indices,
        hidden_sizes,
        ep_rank,
        num_local_experts,
    )
    local_ok = (
        verify_redundant_experts_have_same_weights(
            expert_weights,
            new_indices,
            hidden_sizes,
            ep_rank,
            world_size,
            num_local_experts,
            cpu_group=cpu_group,
        )
        and local_ok
    )
    assert_verification_synced(
        local_ok,
        "Async transfer verification failed on at least one rank. "
        "See logs for details.",
        cpu_group=cpu_group,
    )


def _queue_gpu_work(weights: list[torch.Tensor], buffer: list[torch.Tensor]) -> None:
    """Leave about one second of work queued on the current stream, so copies
    out of the expert buffer are still pending when the next layer's transfer
    starts, as when the GPU lags behind the host."""
    # Run the copy kernel once so its one-time setup does not hide the race.
    copy_rows(buffer, [0], weights, [0])
    busy = torch.randn(4096, 4096, device=weights[0].device)
    torch.mm(busy, busy)
    torch.accelerator.current_stream().synchronize()
    start = time.perf_counter()
    torch.mm(busy, busy)
    torch.accelerator.current_stream().synchronize()
    for _ in range(int(1.0 / (time.perf_counter() - start)) + 1):
        torch.mm(busy, busy)


def _test_rearrange_expert_weights_with_redundancy(
    env,
    world_size,
    num_layers,
    num_local_experts,
    num_logical_experts,
    eplb_communicator: str,
    busy_gpu: bool = False,
) -> None:
    # Initialize model parallel (using tensor parallel as an entrypoint
    # to expert parallel)
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        ep_group_coordinator = get_tp_group()
        ep_group = ep_group_coordinator.device_group
        cpu_group = ep_group_coordinator.cpu_group
        ep_rank = torch.distributed.get_rank()
        accelerator_type = torch.accelerator.current_accelerator().type
        device = torch.device(f"{accelerator_type}:{ep_rank}")

        # Test parameters
        total_physical_experts = world_size * num_local_experts
        hidden_sizes = [32, 64]  # Two different weight matrices

        # Create old expert indices (with redundancy)
        redundancy_config = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )

        old_indices = create_expert_indices_with_redundancy(
            num_layers,
            num_logical_experts,
            total_physical_experts,
            redundancy_config,
        )

        # Create new expert indices (with redundancy)
        new_redundancy_config = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )
        new_indices = create_expert_indices_with_redundancy(
            num_layers,
            num_logical_experts,
            total_physical_experts,
            new_redundancy_config,
        )

        # Create expert weights
        expert_weights = create_expert_weights(
            num_layers, num_local_experts, hidden_sizes, ep_rank, device, old_indices
        )

        expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group_coordinator,
            backend=eplb_communicator,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )
        expert_buffer = communicator.owned_expert_buffer or expert_buffer

        if busy_gpu:
            _queue_gpu_work(expert_weights[0], expert_buffer)

        # Execute weight rearrangement
        rearrange_expert_weights_inplace(
            old_indices,
            new_indices,
            expert_weights,
            expert_buffer,
            ep_group,
            communicator,
        )

    # Verify the rearrangement result
    local_ok = verify_expert_weights_after_shuffle(
        expert_weights,
        new_indices,
        hidden_sizes,
        ep_rank,
        num_local_experts,
    )

    local_ok = (
        verify_redundant_experts_have_same_weights(
            expert_weights,
            new_indices,
            hidden_sizes,
            ep_rank,
            world_size,
            num_local_experts,
            cpu_group=cpu_group,
        )
        and local_ok
    )
    assert_verification_synced(
        local_ok,
        "Rearrange verification failed on at least one rank. See logs for details.",
        cpu_group=cpu_group,
    )


@pytest.mark.parametrize(
    "world_size,num_layers,num_local_experts,num_logical_experts",
    [
        # 2 GPU, 2 experts per GPU
        # 3 logical experts, 4 physical experts, 1 redundant experts
        (2, 1, 2, 3),
        # 2 GPU, 3 experts per GPU
        # 4 logical experts, 6 physical experts, 2 redundant experts
        (2, 2, 3, 4),
        # 2 GPU, 8 experts per GPU
        # 16 logical experts, 16 physical experts, 0 redundant experts
        (2, 4, 8, 16),
        # 4 GPU, 2 experts per GPU
        # 6 logical experts, 8 physical experts, 2 redundant experts
        (4, 1, 2, 6),
        # 4 GPU, 2 experts per GPU
        # 5 logical experts, 8 physical experts, 3 redundant experts
        (4, 2, 2, 5),
        # 4 GPU, 8 experts per GPU
        # 16 logical experts, 32 physical experts, 16 redundant experts
        (4, 8, 8, 16),
    ],
)
@pytest.mark.parametrize(
    "eplb_communicator",
    ["torch_nccl", "torch_gloo", "torch_xccl", "pynccl", "nixl", "symm_mem"],
)
def test_rearrange_expert_weights_with_redundancy(
    world_size,
    num_layers,
    num_local_experts,
    num_logical_experts,
    eplb_communicator,
):
    """Test the functionality of rearranging expert weights with redundancy."""
    if eplb_communicator == "nixl" and not has_nixl():
        pytest.skip("NIXL is not available")
    if eplb_communicator == "nixl" and current_platform.is_xpu():
        pytest.skip("NIXL does not support XPU")
    if eplb_communicator in ("torch_nccl", "pynccl") and not torch.cuda.is_available():
        pytest.skip(f"{eplb_communicator} requires CUDA")
    if eplb_communicator == "torch_xccl" and not current_platform.is_xpu():
        pytest.skip("torch_xccl requires XPU")
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    if eplb_communicator == "symm_mem":
        _skip_unless_symm_mem(world_size)
    distributed_run(
        _test_rearrange_expert_weights_with_redundancy,
        world_size,
        num_layers,
        num_local_experts,
        num_logical_experts,
        eplb_communicator,
    )


def test_rearrange_expert_weights_nixl_with_busy_gpu():
    """NIXL READs are issued from the host, so they must not land in the expert
    buffer while copies out of it are still queued on the stream."""
    world_size = 2
    if not has_nixl():
        pytest.skip("NIXL is not available")
    if not current_platform.is_cuda():
        pytest.skip("requires CUDA")
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    # 2 layers, 3 experts per GPU, 4 logical experts
    distributed_run(
        _test_rearrange_expert_weights_with_redundancy,
        world_size,
        2,
        3,
        4,
        "nixl",
        True,
    )


def _test_rearrange_expert_weights_no_change(env, world_size) -> None:
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        ep_group_coordinator = get_tp_group()
        ep_group = ep_group_coordinator.device_group
        cpu_group = ep_group_coordinator.cpu_group
        ep_rank = torch.distributed.get_rank()
        accelerator_type = torch.accelerator.current_accelerator().type
        device = torch.device(f"{accelerator_type}:{ep_rank}")

        num_layers = 2
        num_local_experts = 2
        total_physical_experts = world_size * num_local_experts
        num_logical_experts = total_physical_experts // 2  # Some redundancy
        hidden_sizes = [32, 64]

        # Create redundancy configuration
        redundancy_config = [2] * num_logical_experts

        # Same indices - no change
        indices = create_expert_indices_with_redundancy(
            num_layers, num_logical_experts, total_physical_experts, redundancy_config
        )

        expert_weights = create_expert_weights(
            num_layers, num_local_experts, hidden_sizes, ep_rank, device, indices
        )

        # Save original weights
        original_weights = []
        for layer_weights in expert_weights:
            layer_copy = []
            for weight in layer_weights:
                layer_copy.append(weight.clone())
            original_weights.append(layer_copy)

        expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
        default_backend = "torch_xccl" if current_platform.is_xpu() else "torch_nccl"
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group_coordinator,
            backend=default_backend,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )

        # Execute rearrangement (should be no change)
        rearrange_expert_weights_inplace(
            indices,
            indices,  # Same indices
            expert_weights,
            expert_buffer,
            ep_group,
            communicator,
        )

    # Verify that the weights have not changed
    local_ok = True
    for layer in range(num_layers):
        for weight_idx in range(len(hidden_sizes)):
            if not torch.equal(
                expert_weights[layer][weight_idx],
                original_weights[layer][weight_idx],
            ):
                local_ok = False
                print(
                    "test_rearrange_expert_weights_no_change failed: "
                    f"layer={layer}, weight_idx={weight_idx}",
                    flush=True,
                )
    assert_verification_synced(
        local_ok,
        "No-change EPLB verification failed on at least one rank.",
        cpu_group=cpu_group,
    )


@pytest.mark.parametrize(
    "world_size,num_layers,num_local_experts,num_logical_experts",
    [
        (2, 3, 2, 3),
    ],
)
@pytest.mark.parametrize(
    "eplb_communicator", ["torch_gloo", "torch_xccl", "pynccl", "nixl", "symm_mem"]
)
def test_async_transfer_layer_without_mtp(
    world_size: int,
    num_layers: int,
    num_local_experts: int,
    num_logical_experts: int,
    eplb_communicator: str,
):
    """Several layers share one buffer. The transfer of a layer must wait until the
    previous layer is copied out.
    """
    if eplb_communicator == "nixl" and not has_nixl():
        pytest.skip("NIXL is not available")
    if eplb_communicator == "nixl" and current_platform.is_xpu():
        pytest.skip("NIXL does not support XPU")
    if eplb_communicator == "torch_xccl" and not current_platform.is_xpu():
        pytest.skip("torch_xccl requires XPU")
    if eplb_communicator == "pynccl" and not current_platform.is_cuda_alike():
        pytest.skip("pynccl requires CUDA or ROCm")
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    if eplb_communicator == "symm_mem":
        _skip_unless_symm_mem(world_size)

    distributed_run(
        _test_async_transfer_layer_without_mtp_worker,
        world_size,
        num_layers,
        num_local_experts,
        num_logical_experts,
        eplb_communicator,
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_rearrange_expert_weights_no_change(world_size):
    """Test that when the indices do not change, the weights should remain
    unchanged.
    """
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    distributed_run(
        _test_rearrange_expert_weights_no_change,
        world_size,
    )


def _test_rearrange_expert_weights_profile_mode(env, world_size) -> None:
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        ep_group_coordinator = get_tp_group()
        ep_group = ep_group_coordinator.device_group
        cpu_group = ep_group_coordinator.cpu_group
        ep_rank = torch.distributed.get_rank()
        accelerator_type = torch.accelerator.current_accelerator().type
        device = torch.device(f"{accelerator_type}:{ep_rank}")

        num_layers = 1
        num_local_experts = 2
        total_physical_experts = world_size * num_local_experts
        num_logical_experts = total_physical_experts // 2
        hidden_sizes = [32]

        # Create different index distributions
        old_redundancy = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )
        new_redundancy = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )

        old_indices = create_expert_indices_with_redundancy(
            num_layers, num_logical_experts, total_physical_experts, old_redundancy
        )
        new_indices = create_expert_indices_with_redundancy(
            num_layers, num_logical_experts, total_physical_experts, new_redundancy
        )

        expert_weights = create_expert_weights(
            num_layers, num_local_experts, hidden_sizes, ep_rank, device, old_indices
        )

        # Save original weights
        original_weights = []
        for layer_weights in expert_weights:
            layer_copy = []
            for weight in layer_weights:
                layer_copy.append(weight.clone())
            original_weights.append(layer_copy)

        expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
        default_backend = "torch_xccl" if current_platform.is_xpu() else "torch_nccl"
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group_coordinator,
            backend=default_backend,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )

        # Execute profile mode rearrangement
        rearrange_expert_weights_inplace(
            old_indices,
            new_indices,
            expert_weights,
            expert_buffer,
            ep_group,
            communicator,
            is_profile=True,
        )

    # In profile mode, the weights should remain unchanged
    local_ok = True
    for layer in range(num_layers):
        for weight_idx in range(len(hidden_sizes)):
            if not torch.equal(
                expert_weights[layer][weight_idx],
                original_weights[layer][weight_idx],
            ):
                local_ok = False
                print(
                    "test_rearrange_expert_weights_profile_mode failed: "
                    f"layer={layer}, weight_idx={weight_idx}",
                    flush=True,
                )
    assert_verification_synced(
        local_ok,
        "Profile-mode EPLB verification failed on at least one rank.",
        cpu_group=cpu_group,
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_rearrange_expert_weights_profile_mode(world_size):
    """Test profile mode (should not copy actual weights)"""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    distributed_run(
        _test_rearrange_expert_weights_profile_mode,
        world_size,
    )


def _test_profile_rearrange_uneven_models_per_pp_stage(env, world_size) -> None:
    # A short timeout turns a cross-stage hang into a watchdog failure.
    set_env_vars_and_device(env, timeout=timedelta(seconds=60))
    config = VllmConfig()
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.pipeline_parallel_size = world_size // 2

    with set_current_vllm_config(config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=world_size // 2,
        )
        ep_group = get_tp_group()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        num_layers, num_local_experts = 2, 2
        num_physical = 2 * num_local_experts
        indices = create_expert_indices_with_redundancy(
            num_layers,
            num_physical // 2,
            num_physical,
            create_redundancy_config(num_physical // 2, num_physical),
        )
        weights = create_expert_weights(
            num_layers, num_local_experts, [32], ep_group.rank_in_group, device, indices
        )
        buffer = [torch.empty_like(w) for w in weights[0]]
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group,
            backend="torch_nccl",
            expert_weights=weights,
            expert_buffer=buffer,
        )
        # The last PP stage also holds an EPLB-managed MTP drafter.
        pp_group = get_pp_group()
        for _ in range(2 if pp_group.is_last_rank else 1):
            rearrange_expert_weights_inplace(
                indices,
                indices,
                weights,
                buffer,
                ep_group.device_group,
                communicator,
                is_profile=True,
            )
        torch.accelerator.synchronize()


def test_profile_rearrange_uneven_models_per_pp_stage():
    """PP stages with different EPLB model counts finish profiling (#71119)."""
    if torch.accelerator.device_count() < 4:
        pytest.skip("Need at least 4 GPUs to run the test")
    distributed_run(_test_profile_rearrange_uneven_models_per_pp_stage, 4)


def _test_eplb_communicator_pipeline_parallel(env, world_size, backend):
    set_env_vars_and_device(env)
    config = VllmConfig()
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.pipeline_parallel_size = world_size // 2

    with set_current_vllm_config(config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=world_size // 2,
        )
        ep_group = get_tp_group()
        peer_rank = 1 - ep_group.rank_in_group
        rank = torch.distributed.get_rank()
        send_tensor = torch.full((16,), rank, device="cuda", dtype=torch.int32)
        recv_tensor = torch.empty_like(send_tensor)
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group,
            backend=backend,
            expert_weights=[[send_tensor]],
            expert_buffer=[recv_tensor],
        )
        communicator.add_send([send_tensor], peer_rank, expert_id=0)
        communicator.add_recv([recv_tensor], peer_rank, expert_id=0)
        communicator.execute()

        expected = torch.full_like(recv_tensor, ep_group.ranks[peer_rank])
        torch.testing.assert_close(recv_tensor, expected)


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("backend", ["torch_nccl", "torch_gloo"])
def test_eplb_communicator_pipeline_parallel(world_size, backend):
    """Transfer weights within each PP stage, including nonzero global ranks."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    distributed_run(_test_eplb_communicator_pipeline_parallel, world_size, backend)


def _test_async_eplb_rank_failure_worker(env, world_size: int) -> None:
    set_env_vars_and_device(env)
    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size
    vllm_config.parallel_config.enable_eplb = True
    with (
        set_current_vllm_config(vllm_config),
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )
        rank = torch.distributed.get_rank()
        device = torch.device(current_platform.device_type, rank)
        run = make_async_eplb_state(monkeypatch, device)
        state = run.state

        # Rank 1 fails while it prepares a job.
        with monkeypatch.context() as m:
            if rank == 1:
                (model_state,) = state.model_states.values()
                error = RuntimeError("injected setup error")
                set_stream = MagicMock(side_effect=error)
                m.setattr(model_state.communicator, "set_stream", set_stream)
            start_async_rearrangement(state)
            with pytest.raises(RuntimeError, match=r"EP ranks \[1\] failed"):
                finish_async_cycle(state)
        assert run.transfers == []
        reset_eplb_async_state(state)

        # Rank 1 fails in a transfer. Both ranks raise in the same step.
        if rank == 1:
            run.fail_transfer.add((0, 1))
        start_async_rearrangement(state)
        with pytest.raises(RuntimeError, match=r"EP ranks \[1\] failed") as exc_info:
            finish_async_cycle(state)
        error = exc_info.value.__cause__.__cause__
        assert ("injected" in str(error)) == (rank == 1)
        reset_eplb_async_state(state)
        run.fail_transfer.clear()

        # EPLB works again after the reset.
        start_async_rearrangement(state)
        finish_async_cycle(state)
        assert run.applied == [(0, 0), (0, 0), (0, 1)]
        assert_placements_match_applied(run)
        state.stop_async_loop()

        # Rank 1 fails to apply the first or the last layer. Both ranks raise
        # before the next forward.
        for failed_layer in range(2):
            run = make_async_eplb_state(monkeypatch, device)
            state = run.state
            if rank == 1:
                run.fail_apply.add((0, failed_layer))
            start_async_rearrangement(state)
            step_until(
                state,
                lambda run=run, layer=(0, failed_layer): (
                    layer in run.applied or run.state.async_runner.apply_error
                ),
            )
            assert len(run.applied) == failed_layer + (rank == 0)
            with pytest.raises(RuntimeError, match=r"EP ranks \[1\] failed"):
                run_forward(state)
            assert len(run.transfers) == failed_layer + 1
            state.stop_async_loop()


@pytest.mark.parametrize("world_size", [2])
def test_async_eplb_failure_on_one_rank_raises_on_every_rank(world_size):
    """A failure on one rank stops async EPLB on every rank. A reset resumes it."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    distributed_run(_test_async_eplb_rank_failure_worker, world_size)
