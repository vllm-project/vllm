# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DCP A2A communication backend (no GPU required).

Tests cover:
1. DCP A2A config validation (--dcp-comm-backend)
2. KVP group function exists
3. LSE-weighted combination correctness
"""

import functools
import math
from itertools import product

import multiprocess as mp
import pytest
import torch
import torch.distributed as dist

import vllm.envs as envs
from tests.utils import multi_gpu_marks
from vllm.config import ParallelConfig, VllmConfig
from vllm.utils.network_utils import get_file_store_init_method
from vllm.utils.system_utils import update_environment_variables
from vllm.v1.attention.ops.dcp import _V_UP_PROJ_FIRST_MIN_TOKENS

mp.set_start_method("spawn", force=True)


class _FakeCPGroup:
    def __init__(self, world_size: int, device_group: dist.ProcessGroup):
        self.world_size = world_size
        self.device_group = device_group
        self.rank_in_group = dist.get_rank(device_group)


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
    lses = (
        cp_attn_lse.view(B, world_size, h_per_rank)
        .permute(1, 0, 2)
        .contiguous()
        .float()
    )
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


def _distributed_pcp_dcp_a2a_worker(env: dict[str, str]) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    update_environment_variables(env)
    rank = int(env["LOCAL_RANK"])
    world_size = int(env["WORLD_SIZE"])
    tp_size = int(env["TP_SIZE"])
    pcp_size = world_size // tp_size
    dcp_size = int(env["DCP_SIZE"])
    torch.accelerator.set_device_index(rank)
    parallel = ParallelConfig(
        distributed_executor_backend="mp",
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        dcp_comm_backend="a2a",
    )
    config = VllmConfig(parallel_config=parallel)
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=env["DISTRIBUTED_INIT_METHOD"],
        )
        try:
            initialize_model_parallel(
                tensor_model_parallel_size=tp_size,
                prefill_context_model_parallel_size=pcp_size,
                decode_context_model_parallel_size=dcp_size,
            )
            if dcp_size > pcp_size:
                _check_pcp_decode_prefix(tp_size)
            for dtype, masked in product(
                (torch.bfloat16, torch.float16), (False, True)
            ):
                _check_pcp_dcp_a2a(config, dtype, masked)
        finally:
            cleanup_dist_env_and_memory()


def _check_pcp_decode_prefix(tp_size: int) -> None:
    """Only the decode prefix is merged. Prefills retain this TP rank's heads."""
    from vllm.v1.attention.ops.pcp import finalize_mla_pcp_decode

    heads = 128 // tp_size
    start = dist.get_rank() % tp_size * heads
    full = torch.arange(5 * 128 * 512, device="cuda").view(5, 128, 512)
    local = full[:, start : start + heads]
    for n in (0, 1, 5):
        expected = local.clone()
        expected[:n] += full.numel()
        for decode in (full[:n], local[:n]):
            combined = decode + full.numel() if n else None
            actual = finalize_mla_pcp_decode(full.clone(), heads, combined)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _check_pcp_dcp_a2a(config: VllmConfig, dtype: torch.dtype, masked: bool) -> None:
    from vllm.distributed import get_pcp_group, get_tp_group
    from vllm.v1.attention.ops.dcp import (
        MLADCPManager,
        _lse_weighted_combine,
        dcp_pcp_a2a_lse_reduce,
    )

    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    parallel = config.parallel_config
    tp_size = parallel.tensor_parallel_size
    scatter = (
        parallel.decode_context_parallel_size > parallel.prefill_context_parallel_size
    )
    batch, local_heads, head_dim = 4, 2, 32
    num_heads = local_heads * tp_size if scatter else local_heads
    base_e = dtype == torch.bfloat16
    manager = MLADCPManager(
        vllm_config=config,
        device=device,
        num_heads=local_heads,
        query_head_dim=head_dim,
        output_head_dim=head_dim,
        query_dtype=dtype,
        output_dtype=dtype,
        padded_num_heads=None,
        is_lse_base_on_e=base_e,
        use_pcp=True,
    )
    assert get_tp_group().world_size == tp_size
    assert isinstance(manager.combine, functools.partial)
    assert manager.combine.func is dcp_pcp_a2a_lse_reduce
    assert manager.combine.keywords["scatter_group"] is (
        get_tp_group() if scatter else None
    )
    assert manager.combine.keywords["reduce_group"] is get_pcp_group()

    seq_lens = query_start_loc = None
    if masked:
        seq_lens = torch.tensor([int(rank != 0), 2], device=device, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 1, 3], device=device, dtype=torch.int32)

    # Generate every rank's inputs locally so the reference needs no collectives.
    generator = torch.Generator(device=device).manual_seed(1234)
    shape = (dist.get_world_size(), batch, num_heads)
    outputs = torch.empty(*shape, head_dim, device=device, dtype=dtype)
    lses = torch.empty(shape, device=device, dtype=torch.float32)

    def refresh_inputs() -> torch.Tensor:
        outputs.normal_(generator=generator)
        lses.normal_(generator=generator)
        ref_lses = lses.clone()
        if masked:
            outputs[0, 0] = float("nan")
            ref_lses[0, 0] = -float("inf")
            ref_lses[:, -1] = -float("inf")  # Graph padding.
        sources = slice(None) if scatter else slice(rank % tp_size, None, tp_size)
        start = (rank % tp_size) * local_heads if scatter else 0
        heads = slice(start, start + local_heads)
        expected, _ = _lse_weighted_combine(
            outputs[sources, :, heads].float(),
            ref_lses[sources, :, heads],
            return_lse=True,
            is_lse_base_on_e=base_e,
        )
        return expected

    def combine() -> torch.Tensor:
        return manager.combine(
            outputs[rank],
            lses[rank],
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )

    expected = refresh_inputs()
    _assert_packed_a2a_close(combine(), expected, dtype)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = combine()
    expected = refresh_inputs()
    graph.replay()
    _assert_packed_a2a_close(actual, expected, dtype)


class TestDCPCommBackendConfig:
    """Test --dcp-comm-backend config validation."""

    def test_default_is_ag_rs(self):
        """Comm backend resolves to ag_rs unless the model asks otherwise."""
        config = ParallelConfig()
        config.set_dcp_defaults()
        assert config.dcp_comm_backend == "ag_rs"

    @pytest.mark.parametrize("tp_size,pcp_size", [(4, 1), (1, 4)])
    def test_a2a_with_dcp_valid(self, tp_size: int, pcp_size: int):
        """DCP can span TP or PCP with the A2A backend."""
        config = ParallelConfig(
            distributed_executor_backend="mp",
            dcp_comm_backend="a2a",
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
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
        assert isinstance(result, torch.Tensor)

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
        assert isinstance(result, torch.Tensor)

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
        assert isinstance(result, torch.Tensor)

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
            None,
            None,
            has_mask=False,
            world_size=world_size,
            h_per_rank=h_per_rank,
            head_dim=D,
            lse_pack_dim=lse_pack_dim,
        )
        # The send buffer stands in for the all-to-all receive buffer.
        out = torch.empty((B, h_per_rank, D), device=device, dtype=dtype)
        out_lse = torch.empty(
            (B, h_per_rank) if return_lse else (1, 1),
            device=device,
            dtype=torch.float32 if return_lse else dtype,
        )
        _dcp_a2a_unpack_combine(
            send_buffer,
            out,
            out_lse,
            head_dim=D,
            lse_pack_dim=lse_pack_dim,
            return_lse=return_lse,
            is_lse_base_on_e=is_lse_base_on_e,
        )
        actual = (out, out_lse) if return_lse else out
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
            seq_lens,
            query_start_loc,
            has_mask=True,
            world_size=world_size,
            h_per_rank=h_per_rank,
            head_dim=head_dim,
            lse_pack_dim=lse_pack_dim,
        )
        actual_output = torch.empty(
            (num_tokens, h_per_rank, head_dim), device=device, dtype=output.dtype
        )
        actual_lse = torch.empty(
            (num_tokens, h_per_rank), device=device, dtype=torch.float32
        )
        _dcp_a2a_unpack_combine(
            send_buffer,
            actual_output,
            actual_lse,
            head_dim=head_dim,
            lse_pack_dim=lse_pack_dim,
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
        ).float()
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


@pytest.mark.parametrize(
    "tp_size,pcp_size,dcp_size",
    [
        pytest.param(1, 2, 2, marks=multi_gpu_marks(num_gpus=2), id="tp1-pcp2"),
        pytest.param(1, 8, 8, marks=multi_gpu_marks(num_gpus=8), id="tp1-pcp8"),
        pytest.param(2, 2, 2, marks=multi_gpu_marks(num_gpus=4), id="tp2-pcp2"),
        pytest.param(2, 2, 4, marks=multi_gpu_marks(num_gpus=4), id="tp2-pcp2-scatter"),
        pytest.param(4, 2, 8, marks=multi_gpu_marks(num_gpus=8), id="tp4-pcp2-scatter"),
    ],
)
def test_distributed_pcp_dcp_packed_a2a_matches_reference(
    tp_size: int, pcp_size: int, dcp_size: int
):
    """TP=1 must still combine every PCP shard without scattering heads."""
    _distributed_run(
        _distributed_pcp_dcp_a2a_worker,
        world_size=tp_size * pcp_size,
        extra_env={"TP_SIZE": str(tp_size), "DCP_SIZE": str(dcp_size)},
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


def _distributed_v_up_proj_a2a_worker(env: dict[str, str]) -> None:
    update_environment_variables(env)
    local_rank = int(env["LOCAL_RANK"])
    world_size = int(env["WORLD_SIZE"])
    torch.accelerator.set_device_index(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method=env["DISTRIBUTED_INIT_METHOD"],
        rank=local_rank,
        world_size=world_size,
    )
    try:
        from vllm.v1.attention.ops.dcp import (
            dcp_a2a_lse_reduce,
            dcp_a2a_v_up_proj_lse_reduce,
        )

        dtype = _dtype_from_name(env["TEST_DTYPE"])
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
        B, h_per_rank, L, V = int(env["TEST_NUM_TOKENS"]), 2, 64, 32
        H = world_size * h_per_rank
        cp_group = _FakeCPGroup(world_size, dist.group.WORLD)

        generator = torch.Generator(device=device)
        generator.manual_seed(1234)
        w_uv = torch.randn(
            H, L, V, device=device, dtype=dtype, generator=generator
        ) / math.sqrt(L)
        generator.manual_seed(1235 + rank)
        cp_attn_out = torch.randn(
            B, H, L, device=device, dtype=dtype, generator=generator
        )
        cp_attn_lse = torch.randn(B, H, device=device, dtype=dtype, generator=generator)
        # Rank 0 holds no KV for the first request; its output there is undefined.
        seq_lens = torch.tensor([int(rank != 0), 3], device=device, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 2, B], device=device, dtype=torch.int32)
        if rank == 0:
            cp_attn_out[:2] = float("nan")

        actual = torch.empty(B, h_per_rank * V, device=device, dtype=dtype)
        dcp_a2a_v_up_proj_lse_reduce(
            cp_attn_out,
            cp_attn_lse,
            w_uv,
            actual,
            cp_group,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )

        latent = dcp_a2a_lse_reduce(
            cp_attn_out,
            cp_attn_lse,
            cp_group,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
        assert isinstance(latent, torch.Tensor)
        local_w_uv = w_uv[rank * h_per_rank : (rank + 1) * h_per_rank]
        expected = torch.bmm(latent.transpose(0, 1).float(), local_w_uv.float())
        _assert_packed_a2a_close(actual, expected.transpose(0, 1).reshape(B, -1), dtype)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs."
)
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
@pytest.mark.parametrize(
    "num_tokens",
    [_V_UP_PROJ_FIRST_MIN_TOKENS - 1, _V_UP_PROJ_FIRST_MIN_TOKENS],
)
def test_distributed_v_up_proj_a2a_matches_combine_then_v_up_proj(
    dtype_name: str, num_tokens: int
):
    _distributed_run(
        _distributed_v_up_proj_a2a_worker,
        world_size=2,
        extra_env={"TEST_DTYPE": dtype_name, "TEST_NUM_TOKENS": str(num_tokens)},
    )


@pytest.mark.parametrize(
    "tp_size,pcp_size,dcp_size",
    [(4, 1, 2), (4, 1, 4), (2, 2, 2), (2, 2, 4), (1, 4, 4)],
)
def test_dcp_group_ranks_match_collective_order(
    monkeypatch, tp_size: int, pcp_size: int, dcp_size: int
):
    """torch.distributed orders group members by global rank, so each DCP
    group must list them in that order or rank_in_group (which selects this
    rank's LSE in the DCP merge) disagrees with the all-gathered layout."""
    from types import SimpleNamespace

    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state

    world_size = tp_size * pcp_size
    group_sizes = (tp_size, dcp_size) == (4, 2)
    config = SimpleNamespace(
        model_config=None,
        parallel_config=ParallelConfig(
            distributed_executor_backend="mp",
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            tensor_parallel_group_sizes={"q_proj": 2} if group_sizes else {},
            prefill_context_parallel_group_sizes=(
                {"attention": 2} if group_sizes else {}
            ),
        ),
        engram_config=None,
    )
    for name in ("_TP", "_ETP", "_ENGRAM_DP", "_DCP", "_PCP", "_PP", "_DP"):
        monkeypatch.setattr(parallel_state, name, None)
    monkeypatch.setattr(parallel_state, "_EP", None)
    monkeypatch.setattr(parallel_state, "_EPLB", None)
    monkeypatch.setattr(parallel_state, "_TP_BY_GROUP", {})
    monkeypatch.setattr(parallel_state, "_PCP_BY_GROUP", {})
    monkeypatch.setattr(parallel_state, "_WORLD", SimpleNamespace(local_rank=0))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_node_count", lambda: 1)

    groups: dict[str, list[list[int]]] = {}

    def make_group(group_ranks, *args, group_name: str, **kwargs):
        groups[group_name] = group_ranks
        ranks = next(ranks for ranks in group_ranks if 0 in ranks)
        return SimpleNamespace(ranks=ranks, rank_in_group=0, world_size=len(ranks))

    monkeypatch.setattr(parallel_state, "init_model_parallel_group", make_group)
    with set_current_vllm_config(config):
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            prefill_context_model_parallel_size=pcp_size,
            decode_context_model_parallel_size=dcp_size,
            backend="gloo",
        )

    dcp_groups = groups["dcp"]
    assert all(len(ranks) == dcp_size for ranks in dcp_groups)
    assert all(ranks == sorted(ranks) for ranks in dcp_groups)
    assert sorted(r for ranks in dcp_groups for r in ranks) == list(range(world_size))
    if pcp_size > 1 and dcp_size == pcp_size:
        assert dcp_groups == groups["pcp"]
    if group_sizes:
        # Adjacent ranks hold the same query shard, and split each prefill.
        assert groups["tp.q_proj"] == [[0, 2], [1, 3]]
        assert groups["pcp.attention"] == [[0, 1], [2, 3]]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
