# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark ROCm token-sharded residual stream: row ownership and collectives."""

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_tensor_model_parallel_rank,
    get_tp_group,
)
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.models.interfaces import AuxHiddenStateReads
from vllm.platforms import current_platform

from ..utils import multi_gpu_test
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark ROCm model path"
)


def token_shard_round_trip(env: dict[str, str], world_size: int, num_tokens: int):
    set_env_vars_and_device(env)
    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
    from vllm.models.muse_spark.amd.model import TokenShard

    rank = get_tensor_model_parallel_rank()
    full = torch.arange(num_tokens * 64, device="cuda") % 61
    full = full.view(num_tokens, 64).to(torch.bfloat16)
    shard = TokenShard(num_tokens)
    local = shard.local(full)
    assert local.shape == (shard.rows, 64)
    owned = full[shard.start : shard.start + shard.rows]
    torch.testing.assert_close(local[: owned.shape[0]], owned, atol=0, rtol=0)
    assert not local[owned.shape[0] :].any()
    torch.testing.assert_close(shard.gather(local), full, atol=0, rtol=0)
    summed = shard.reduce_scatter(full * (rank + 1))
    expected = shard.local(full * sum(range(1, world_size + 1)))
    torch.testing.assert_close(summed, expected)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("num_tokens", [1, 5, 16, 1027])
def test_muse_spark_token_shard(num_tokens: int) -> None:
    distributed_run(token_shard_round_trip, 2, num_tokens)


def aux_gather_of_rows_read(
    env: dict[str, str],
    world_size: int,
    num_tokens: int,
    ranges: list[tuple[int, int]],
    quantization: str,
):
    env["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION"] = quantization
    set_env_vars_and_device(env)
    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
    from vllm.models.muse_spark.amd.model import MuseSparkModel, TokenShard

    width, num_states = 1024, 3
    g = torch.Generator(device="cuda").manual_seed(0)
    states = [
        torch.randn(num_tokens, width, generator=g, device="cuda")
        for _ in range(num_states)
    ]
    if quantization != "NONE":
        # The setting is live: it would take these rows as floats.
        num_rows = sum(end - start for start, end in ranges)
        floats = torch.zeros(
            num_rows, num_states * width, dtype=torch.bfloat16, device="cuda"
        )
        comm = get_tp_group().device_communicator
        assert isinstance(comm, CudaCommunicator) and comm.qr_comm is not None
        assert comm.qr_comm.should_quick_allreduce(floats)
    model = MuseSparkModel.__new__(MuseSparkModel)
    torch.nn.Module.__init__(model)
    model.aux_hidden_state_reads = AuxHiddenStateReads(torch.bfloat16, lambda _: ranges)
    shard = TokenShard(num_tokens)
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        query_start_loc_cpu=torch.tensor([0, num_tokens]),
    )
    local = [shard.local(state) for state in states]
    with override_forward_context(context):
        gathered = model._gather_aux_hidden_states(local, shard)
    assert len(gathered) == num_states
    # Memory is profiled with every row gathered; no step may need more.
    rows = torch.cat([state.bfloat16() for state in local], dim=1)
    peaks = []
    for gather in (shard.gather, lambda x: shard.gather_ranges(x, ranges)):
        torch.accelerator.reset_peak_memory_stats()
        gather(rows)
        peaks.append(torch.accelerator.max_memory_allocated())
    assert peaks[1] <= peaks[0]
    for got, state in zip(gathered, local):
        expected = shard.gather(state.bfloat16())
        assert got.shape == expected.shape
        for start, end in ranges:
            torch.testing.assert_close(
                got[start:end], expected[start:end], atol=0, rtol=0
            )


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    ("num_tokens", "ranges", "quantization"),
    [
        (4096, [(0, 31), (3000, 4096)], "NONE"),  # most rows on the last rank
        (4097, [(0, 31), (1500, 2600), (4000, 4097)], "NONE"),  # over both ranks
        (4096, [(0, 4096)], "NONE"),
        (4096, [(0, 31), (3000, 4096)], "INT8"),
    ],
)
def test_muse_spark_gathers_the_aux_rows_read(num_tokens, ranges, quantization) -> None:
    """Each rank gets the owners' values, also where float all-reduces are
    quantized."""
    distributed_run(aux_gather_of_rows_read, 2, num_tokens, ranges, quantization)
