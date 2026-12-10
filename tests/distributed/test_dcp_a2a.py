# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DCP A2A communication backend (no GPU required).

Tests cover:
1. DCP A2A config validation (--dcp-comm-backend)
2. KVP group function exists
3. LSE-weighted combination correctness
"""

import math
import os

import multiprocess as mp
import pytest
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config.parallel import ParallelConfig
from vllm.utils.network_utils import get_file_store_init_method
from vllm.utils.system_utils import update_environment_variables

mp.set_start_method("spawn", force=True)


class _FakeCPGroup:
    def __init__(self, world_size: int, device_group: dist.ProcessGroup):
        self.world_size = world_size
        self.device_group = device_group


def _dtype_from_name(dtype_name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]


def _packed_a2a_reference(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    world_size: int,
    h_per_rank: int,
    is_lse_base_on_e: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.v1.attention.ops.dcp import _lse_weighted_combine

    B, _H, D = cp_attn_out.shape
    outputs = (
        cp_attn_out.view(B, world_size, h_per_rank, D)
        .permute(1, 0, 2, 3)
        .contiguous()
        .float()
    )
    lses = cp_attn_lse.view(B, world_size, h_per_rank).permute(1, 0, 2).contiguous()
    return _lse_weighted_combine(
        outputs,
        lses,
        return_lse=True,
        is_lse_base_on_e=is_lse_base_on_e,
    )


def _assert_packed_a2a_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
) -> None:
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=3e-2, atol=3e-2
        )


def _distributed_run(fn, world_size: int, extra_env: dict[str, str]) -> None:
    distributed_init_method = get_file_store_init_method()
    processes: list[mp.Process] = []
    for rank in range(world_size):
        env = {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_WORLD_SIZE": str(world_size),
            "DISTRIBUTED_INIT_METHOD": distributed_init_method,
            **extra_env,
        }
        process = mp.Process(target=fn, args=(env,))
        processes.append(process)
        process.start()

    for process in processes:
        process.join(timeout=120)

    for process in processes:
        if process.is_alive():
            process.kill()
            process.join()
        assert process.exitcode == 0


class TestDCPCommBackendConfig:
    """Test --dcp-comm-backend config validation."""

    def test_default_is_ag_rs(self):
        """Comm backend resolves to ag_rs unless the model asks otherwise."""
        config = ParallelConfig()
        config.set_dcp_defaults()
        assert config.dcp_comm_backend == "ag_rs"

    def test_a2a_with_dcp_valid(self):
        """A2A backend is valid when DCP > 1."""
        config = ParallelConfig(
            dcp_comm_backend="a2a",
            tensor_parallel_size=4,
            decode_context_parallel_size=4,
        )
        assert config.dcp_comm_backend == "a2a"

    def test_invalid_backend_rejected(self):
        """Invalid backend values are rejected."""
        with pytest.raises(ValueError, match="must be one of|Input should be"):
            ParallelConfig(
                dcp_comm_backend="invalid",
            )

    def test_ag_rs_with_dcp_1_valid(self):
        """ag_rs backend is valid with DCP=1 (no DCP)."""
        config = ParallelConfig(
            dcp_comm_backend="ag_rs",
            decode_context_parallel_size=1,
        )
        assert config.dcp_comm_backend == "ag_rs"


class TestLSEWeightedCombine:
    """Test LSE-weighted combination logic (CPU only, no GPU).

    The _lse_weighted_combine function is the reference implementation
    that verifies the Triton kernel's correctness. It computes:

        result[b,h,d] = sum_n(w_n * output_n[b,h,d])

    where w_n = softmax(lse_n) = exp(lse_n) / sum_k(exp(lse_k))
    """

    def test_importable(self):
        """Verify _lse_weighted_combine is importable."""
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        assert callable(_lse_weighted_combine)

    def test_single_rank(self):
        """Single rank: output unchanged."""
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        # N=1, B=2, H=4, D=8
        outputs = torch.randn(1, 2, 4, 8)
        lses = torch.randn(1, 2, 4)

        result = _lse_weighted_combine(outputs, lses)

        assert result.shape == (2, 4, 8)
        torch.testing.assert_close(result, outputs.squeeze(0), rtol=1e-5, atol=1e-5)

    def test_equal_lse(self):
        """Equal LSE values: outputs averaged equally."""
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        _N, B, H, D = 2, 1, 1, 4
        outputs = torch.tensor(
            [
                [[[1.0, 2.0, 3.0, 4.0]]],  # Rank 0
                [[[5.0, 6.0, 7.0, 8.0]]],  # Rank 1
            ]
        )
        lses = torch.tensor(
            [
                [[0.0]],  # Rank 0
                [[0.0]],  # Rank 1
            ]
        )

        result = _lse_weighted_combine(outputs, lses)

        expected = (outputs[0] + outputs[1]) / 2
        assert result.shape == (B, H, D)
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    def test_dominant_rank(self):
        """Different LSE values: larger LSE gets more weight."""
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        B, H, D = 1, 1, 2
        outputs = torch.tensor(
            [
                [[[0.0, 0.0]]],  # Rank 0
                [[[1.0, 1.0]]],  # Rank 1
            ]
        )
        lses = torch.tensor(
            [
                [[-100.0]],  # Rank 0: negligible contribution
                [[0.0]],  # Rank 1: dominant
            ]
        )

        result = _lse_weighted_combine(outputs, lses)

        assert result.shape == (B, H, D)
        torch.testing.assert_close(result, outputs[1], atol=1e-5, rtol=1e-5)

    def test_empty_shard_ignores_undefined_output(self):
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        outputs = torch.tensor([[[[float("nan")]]], [[[3.0]]]])
        lses = torch.tensor([[[-float("inf")]], [[0.0]]])

        result = _lse_weighted_combine(outputs, lses)

        torch.testing.assert_close(result, outputs[1])

    def test_ag_rs_masks_empty_shard_and_padded_lse(self, monkeypatch):
        import vllm.v1.attention.ops.dcp as dcp

        class FakeGroup:
            world_size = 2
            rank_in_group = 0

            def all_gather(self, tensor, dim):
                assert dim == 0
                return torch.cat((tensor, tensor), dim=dim)

        monkeypatch.setattr(
            dcp,
            "correct_attn_out",
            lambda output, lses, *args, **kwargs: (output, lses[0]),
        )
        output = torch.ones(7, 1, 1)
        lse = torch.ones(7, 1)
        seq_lens = torch.tensor([0, 2], dtype=torch.int32)
        query_start_loc = torch.tensor([0, 1, 5], dtype=torch.int32)

        _, masked_lse = dcp._cp_lse_common(
            output,
            lse,
            FakeGroup(),
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )

        assert torch.isneginf(masked_lse[:1]).all()
        torch.testing.assert_close(masked_lse[1:5], torch.ones_like(masked_lse[1:5]))
        assert torch.isneginf(masked_lse[5:]).all()

    def test_mathematically_correct(self):
        """Verify mathematical correctness of LSE combination."""
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        outputs = torch.tensor(
            [
                [[[2.0, 4.0]]],
                [[[6.0, 8.0]]],
            ]
        )
        lses = torch.tensor(
            [
                [[1.0]],  # exp(1) ≈ 2.718
                [[2.0]],  # exp(2) ≈ 7.389
            ]
        )

        result = _lse_weighted_combine(outputs, lses)

        w0 = math.exp(1) / (math.exp(1) + math.exp(2))
        w1 = math.exp(2) / (math.exp(1) + math.exp(2))
        expected = torch.tensor([[[w0 * 2.0 + w1 * 6.0, w0 * 4.0 + w1 * 8.0]]])

        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_return_lse(self):
        """return_lse=True returns global LSE (logsumexp of inputs)."""
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        B, H, D = 1, 1, 2
        outputs = torch.tensor(
            [
                [[[1.0, 2.0]]],
                [[[3.0, 4.0]]],
            ]
        )
        lses = torch.tensor(
            [
                [[1.0]],
                [[2.0]],
            ]
        )

        result, global_lse = _lse_weighted_combine(outputs, lses, return_lse=True)

        expected_global_lse = math.log(math.exp(1) + math.exp(2))

        assert result.shape == (B, H, D)
        assert global_lse.shape == (B, H)
        assert abs(global_lse.item() - expected_global_lse) < 1e-5

    def test_base2_return_lse(self):
        """Base-2 LSE mode returns log2-sum-exp2 global LSE."""
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        outputs = torch.tensor(
            [
                [[[1.0, 2.0]]],
                [[[3.0, 4.0]]],
            ]
        )
        lses = torch.tensor(
            [
                [[1.0]],
                [[2.0]],
            ]
        )

        result, global_lse = _lse_weighted_combine(
            outputs,
            lses,
            return_lse=True,
            is_lse_base_on_e=False,
        )

        expected_global_lse = math.log2(2**1 + 2**2)
        w0 = 2**1 / (2**1 + 2**2)
        w1 = 2**2 / (2**1 + 2**2)
        expected = torch.tensor([[[w0 * 1.0 + w1 * 3.0, w0 * 2.0 + w1 * 4.0]]])

        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            global_lse,
            torch.tensor([[expected_global_lse]]),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_lse_pack_dim(self):
        """Packed A2A stores one fp32 LSE in output-dtype lanes."""
        from vllm.v1.attention.ops.dcp import _dcp_a2a_lse_pack_dim

        assert _dcp_a2a_lse_pack_dim(torch.bfloat16) == 2
        assert _dcp_a2a_lse_pack_dim(torch.float16) == 2
        assert _dcp_a2a_lse_pack_dim(torch.float32) == 1


class TestPackedA2AKernels:
    @pytest.mark.skipif(
        torch.accelerator.device_count() < 1, reason="CUDA is required."
    )
    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
    @pytest.mark.parametrize("return_lse", [False, True])
    @pytest.mark.parametrize("is_lse_base_on_e", [False, True])
    def test_pack_unpack_combine_matches_reference(
        self,
        dtype_name: str,
        return_lse: bool,
        is_lse_base_on_e: bool,
    ):
        from vllm.v1.attention.ops.dcp import (
            _dcp_a2a_lse_pack_dim,
            _dcp_a2a_pack_send,
            _dcp_a2a_unpack_combine,
        )

        torch.manual_seed(0)
        dtype = _dtype_from_name(dtype_name)
        device = torch.device("cuda")
        world_size, B, h_per_rank, D = 4, 7, 2, 32
        H = world_size * h_per_rank
        cp_attn_out = torch.randn(B, H, D, device=device, dtype=dtype)
        cp_attn_lse = torch.randn(B, H, device=device, dtype=dtype)
        lse_pack_dim = _dcp_a2a_lse_pack_dim(dtype)
        send_buffer = torch.empty(
            (world_size, B, h_per_rank, D + lse_pack_dim),
            device=device,
            dtype=dtype,
        )

        _dcp_a2a_pack_send(
            cp_attn_out,
            cp_attn_lse,
            send_buffer,
            world_size,
            h_per_rank,
            D,
            lse_pack_dim,
        )
        actual = _dcp_a2a_unpack_combine(
            send_buffer, D, lse_pack_dim, return_lse, is_lse_base_on_e
        )
        expected_out, expected_lse = _packed_a2a_reference(
            cp_attn_out, cp_attn_lse, world_size, h_per_rank, is_lse_base_on_e
        )

        if return_lse:
            actual_out, actual_lse = actual
            _assert_packed_a2a_close(actual_out, expected_out, dtype)
            torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-4, atol=1e-4)
        else:
            _assert_packed_a2a_close(actual, expected_out, dtype)

    @pytest.mark.skipif(
        torch.accelerator.device_count() < 1, reason="CUDA is required."
    )
    def test_empty_seq_lens_ignore_undefined_output(self):
        from vllm.v1.attention.ops.dcp import (
            _dcp_a2a_lse_pack_dim,
            _dcp_a2a_pack_send,
            _dcp_a2a_unpack_combine,
        )

        device = torch.device("cuda")
        world_size, num_tokens, h_per_rank, head_dim = 2, 5, 1, 32
        num_heads = world_size * h_per_rank
        output = torch.randn(
            num_tokens,
            num_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        output[:1] = float("nan")
        lse = torch.randn(num_tokens, num_heads, device=device, dtype=output.dtype)
        seq_lens = torch.tensor([0, 2], device=device, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 1, 5], device=device, dtype=torch.int32)
        lse_pack_dim = _dcp_a2a_lse_pack_dim(output.dtype)
        send_buffer = torch.empty(
            (
                world_size,
                num_tokens,
                h_per_rank,
                head_dim + lse_pack_dim,
            ),
            device=device,
            dtype=output.dtype,
        )

        _dcp_a2a_pack_send(
            output,
            lse,
            send_buffer,
            world_size,
            h_per_rank,
            head_dim,
            lse_pack_dim,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
        actual_output, actual_lse = _dcp_a2a_unpack_combine(
            send_buffer,
            head_dim,
            lse_pack_dim,
            return_lse=True,
            is_lse_base_on_e=True,
        )

        torch.testing.assert_close(
            actual_output[:1], torch.zeros_like(actual_output[:1])
        )
        assert torch.isneginf(actual_lse[:1]).all()
        assert torch.isfinite(actual_output[1:]).all()


def _distributed_packed_a2a_worker(env: dict[str, str]) -> None:
    update_environment_variables(env)
    local_rank = int(env["LOCAL_RANK"])
    world_size = int(env["WORLD_SIZE"])
    torch.accelerator.set_device_index(local_rank)
    if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
        dist.init_process_group(
            backend="cpu:gloo,cuda:nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
            init_method=env["DISTRIBUTED_INIT_METHOD"],
            rank=local_rank,
            world_size=world_size,
        )
    else:
        dist.init_process_group(
            backend="nccl",
            init_method=env["DISTRIBUTED_INIT_METHOD"],
            rank=local_rank,
            world_size=world_size,
        )
    use_workspace = env.get("USE_WORKSPACE") == "1"
    if use_workspace:
        from vllm.v1.worker.workspace import init_workspace_manager

        init_workspace_manager(torch.device(f"cuda:{local_rank}"))
    try:
        from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

        dtype = _dtype_from_name(env["TEST_DTYPE"])
        return_lse = env["RETURN_LSE"] == "1"
        is_lse_base_on_e = env["LSE_BASE_E"] == "1"
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        B, h_per_rank, D = 5, 2, 32
        H = world_size * h_per_rank

        generator = torch.Generator(device=f"cuda:{local_rank}")
        generator.manual_seed(1234 + rank)
        cp_attn_out = torch.randn(
            B,
            H,
            D,
            device=f"cuda:{local_rank}",
            dtype=dtype,
            generator=generator,
        )
        cp_attn_lse = torch.randn(
            B,
            H,
            device=f"cuda:{local_rank}",
            dtype=dtype,
            generator=generator,
        )
        actual = dcp_a2a_lse_reduce(
            cp_attn_out,
            cp_attn_lse,
            _FakeCPGroup(world_size, dist.group.WORLD),
            return_lse=return_lse,
            is_lse_base_on_e=is_lse_base_on_e,
        )

        gathered_out = [torch.empty_like(cp_attn_out) for _ in range(world_size)]
        gathered_lse = [torch.empty_like(cp_attn_lse) for _ in range(world_size)]
        dist.all_gather(gathered_out, cp_attn_out)
        dist.all_gather(gathered_lse, cp_attn_lse)
        outputs = torch.stack(
            [
                t[:, rank * h_per_rank : (rank + 1) * h_per_rank, :]
                for t in gathered_out
            ],
            dim=0,
        ).float()
        lses = torch.stack(
            [t[:, rank * h_per_rank : (rank + 1) * h_per_rank] for t in gathered_lse],
            dim=0,
        )
        from vllm.v1.attention.ops.dcp import _lse_weighted_combine

        expected_out, expected_lse = _lse_weighted_combine(
            outputs,
            lses,
            return_lse=True,
            is_lse_base_on_e=is_lse_base_on_e,
        )

        if return_lse:
            actual_out, actual_lse = actual
            _assert_packed_a2a_close(actual_out, expected_out, dtype)
            torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-4, atol=1e-4)
        else:
            _assert_packed_a2a_close(actual, expected_out, dtype)
    finally:
        if use_workspace:
            from vllm.v1.worker.workspace import reset_workspace_manager

            reset_workspace_manager()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="Need at least 4 GPUs."
)
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_distributed_packed_a2a_matches_reference(dtype_name: str):
    _distributed_run(
        _distributed_packed_a2a_worker,
        world_size=4,
        extra_env={
            "TEST_DTYPE": dtype_name,
            "RETURN_LSE": "1",
            "LSE_BASE_E": "1",
        },
    )


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="Need at least 4 GPUs."
)
def test_distributed_packed_a2a_with_workspace_matches_reference():
    _distributed_run(
        _distributed_packed_a2a_worker,
        world_size=4,
        extra_env={
            "TEST_DTYPE": "bfloat16",
            "RETURN_LSE": "1",
            "LSE_BASE_E": "1",
            "USE_WORKSPACE": "1",
        },
    )


def _chunked_packed_a2a_worker(env: dict[str, str]) -> None:
    update_environment_variables(env)
    envs.disable_envs_cache()
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_dcp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.attention.ops.dcp import (
        _dcp_a2a_chunk_rows,
        _dcp_a2a_lse_pack_dim,
        dcp_a2a_lse_reduce,
    )

    rank, world = int(env["RANK"]), int(env["WORLD_SIZE"])
    torch.accelerator.set_device_index(rank)
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=world, decode_context_parallel_size=world
        )
    )
    with set_current_vllm_config(config):
        init_distributed_environment(
            world, rank, env["DISTRIBUTED_INIT_METHOD"], local_rank=rank
        )
        initialize_model_parallel(world, decode_context_model_parallel_size=world)
        try:
            group = get_dcp_group()
            if env["VLLM_DCP_A2A_USE_PYNCCL"] == "1":
                assert group.device_communicator.pynccl_comm is not None
                assert not group.device_communicator.pynccl_comm.disabled
            rows, heads, dim, chunk = 1023, 2, 512, 512
            # Forty-eight ragged requests and two padded rows. Each request
            # has one empty CP shard, exercising the tail's global row offset.
            counts = [22] * 13 + [21] * 35
            starts = torch.tensor(
                [0, *torch.tensor(counts).cumsum(0).tolist()],
                device="cuda",
                dtype=torch.int32,
            )
            lengths = torch.tensor(
                [0 if (i + rank) % world == 0 else 4096 for i in range(48)],
                device="cuda",
                dtype=torch.int32,
            )
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                torch.manual_seed(1234 + rank)
                partial = torch.randn(
                    rows, world * heads, dim, device="cuda", dtype=dtype
                )
                lse = torch.randn(rows, world * heads, device="cuda")
                for base_e in (True, False):
                    for return_lse in (True, False):
                        kwargs = dict(
                            return_lse=return_lse,
                            is_lse_base_on_e=base_e,
                            seq_lens=lengths,
                            query_start_loc=starts,
                        )
                        os.environ["VLLM_ROCM_DCP_A2A_CHUNK_ROWS"] = "0"
                        os.environ["VLLM_DCP_A2A_CHUNK_MB"] = "0"
                        _dcp_a2a_chunk_rows.cache_clear()
                        assert envs.VLLM_ROCM_DCP_A2A_CHUNK_ROWS == 0
                        expected = dcp_a2a_lse_reduce(partial, lse, group, **kwargs)
                        if env["TEST_A2A_BUDGET"] == "bytes":
                            os.environ["VLLM_DCP_A2A_CHUNK_MB"] = "1"
                            _dcp_a2a_chunk_rows.cache_clear()
                            chunk = _dcp_a2a_chunk_rows(
                                world,
                                heads,
                                dim + _dcp_a2a_lse_pack_dim(dtype),
                                partial.element_size(),
                            )
                            assert 0 < 2 * chunk < rows
                        else:
                            os.environ["VLLM_ROCM_DCP_A2A_CHUNK_ROWS"] = str(chunk)
                        torch.accelerator.synchronize()
                        baseline = torch.accelerator.memory_allocated()
                        torch.accelerator.reset_peak_memory_stats()
                        actual = dcp_a2a_lse_reduce(partial, lse, group, **kwargs)
                        torch.accelerator.synchronize()
                        extra = torch.accelerator.max_memory_allocated() - baseline
                        if env["VLLM_DCP_A2A_USE_PYNCCL"] == "1":
                            buffers = (
                                2
                                * world
                                * chunk
                                * heads
                                * (dim + 2)
                                * partial.element_size()
                            )
                            outputs = rows * heads * (dim * partial.element_size() + 4)
                            assert extra <= buffers + outputs + 128 * 1024, (
                                "Ragged PyNccl exchange duplicated tail buffers",
                                extra,
                                buffers + outputs,
                            )
                        actual_parts = actual if return_lse else (actual,)
                        expected_parts = expected if return_lse else (expected,)
                        for a, e in zip(actual_parts, expected_parts):
                            torch.testing.assert_close(a, e, rtol=0, atol=0)
                        del actual, expected, actual_parts, expected_parts, a, e
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs."
)
@pytest.mark.parametrize("use_pynccl", ["1", "0"])
@pytest.mark.parametrize("budget", ["rows", "bytes"])
def test_chunked_a2a_reuses_peer_views_and_matches_one_shot(
    use_pynccl: str, budget: str
):
    _distributed_run(
        _chunked_packed_a2a_worker,
        world_size=2,
        extra_env={
            "VLLM_DCP_A2A_USE_PYNCCL": use_pynccl,
            "TEST_A2A_BUDGET": budget,
        },
    )


def _distributed_chunked_a2a_worker(env: dict[str, str]) -> None:
    update_environment_variables(env)
    local_rank = int(env["LOCAL_RANK"])
    torch.accelerator.set_device_index(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method=env["DISTRIBUTED_INIT_METHOD"],
        rank=local_rank,
        world_size=int(env["WORLD_SIZE"]),
    )
    try:
        from vllm.v1.attention.ops import dcp

        rank, world_size = dist.get_rank(), dist.get_world_size()
        B, h_per_rank, D = 1501, 2, 128
        device = f"cuda:{local_rank}"
        generator = torch.Generator(device=device)
        generator.manual_seed(1234 + rank)
        cp_attn_out = torch.randn(
            B,
            world_size * h_per_rank,
            D,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        cp_attn_lse = torch.randn(
            world_size * h_per_rank, B, device=device, generator=generator
        ).t()
        # At 1 MiB a chunk is 496 rows. Requests and the padding from row 1490
        # on cross chunk boundaries, and empty shards change within a chunk.
        query_start_loc = torch.tensor(
            [0, 7, 490, 500, 1200, 1490], dtype=torch.int32, device=device
        )
        seq_lens = torch.tensor(
            [3, 0, 9, 5 * (rank % 2), 2], dtype=torch.int32, device=device
        )
        group = _FakeCPGroup(world_size, dist.group.WORLD)

        def reduce(return_lse: bool):
            return dcp.dcp_a2a_lse_reduce(
                cp_attn_out,
                cp_attn_lse,
                group,
                return_lse=return_lse,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
            )

        def chunk_rows(chunk_mb: str) -> int:
            os.environ["VLLM_DCP_A2A_CHUNK_MB"] = chunk_mb
            dcp._dcp_a2a_chunk_rows.cache_clear()
            return dcp._dcp_a2a_chunk_rows(world_size, h_per_rank, D + 2, 2)

        assert chunk_rows("0") == 0
        expected = (*reduce(True), reduce(False))
        assert chunk_rows("1") == 496
        actual = (*reduce(True), reduce(False))
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, rtol=0, atol=0, equal_nan=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="Need at least 4 GPUs."
)
def test_distributed_chunked_a2a_matches_unchunked():
    _distributed_run(_distributed_chunked_a2a_worker, world_size=4, extra_env={})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
