# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM Loop's one-kernel vocab-parallel argmax at TP4 against the argmax of
the all-gathered logits (first maximum), eager and replayed from a CUDA graph."""

import pytest
import ray
import torch
import torch.distributed as dist

from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from vllm.platforms import current_platform

COLUMNS = 19360


@ray.remote(num_gpus=1, max_calls=1)
def _argmax(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.models.glm_loop.nvidia.specialized_decode.argmax_gather import (
        ArgmaxGather,
    )

    with monkeypatch.context() as m, set_current_vllm_config(VllmConfig()):
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group
        op = ArgmaxGather(columns=COLUMNS, valid=COLUMNS, capacity=32, device=device)

        def reference(local):
            parts = [torch.empty_like(local) for _ in range(tp_size)]
            dist.all_gather(parts, local, group=group)
            return torch.cat(parts, dim=-1).float().argmax(dim=-1)

        def logits(rows, seed, case):
            g = torch.Generator(device=device).manual_seed(1000 * seed + rank)
            x = torch.randn(rows, COLUMNS, generator=g, device=device).bfloat16()
            if case == "ties":
                # Every rank holds the global maximum, twice.
                x[:, 7 + rank] = 50.0
                x[:, COLUMNS - 3] = 50.0
            elif case == "negative":
                x = -x.abs() - 1
            elif case == "zeros":
                x = -x.abs()
                x[:, 11] = -0.0 if rank % 2 else 0.0
            return x.contiguous()

        for seed, (rows, case) in enumerate(
            (r, c)
            for r in (1, 2, 8, 32)
            for c in ("random", "ties", "negative", "zeros", "random")
        ):
            x = logits(rows, seed, case)
            expected = reference(x)
            got = op(x).clone()
            assert torch.equal(got, expected), (rows, case, got, expected)

        # Replays of one captured call advance the mailbox generations.
        static = logits(4, 99, "random")
        graph = torch.cuda.CUDAGraph()
        op(static)
        torch.accelerator.synchronize()
        with torch.cuda.graph(graph):
            out = op(static)
        for seed in range(5):
            static.copy_(logits(4, 200 + seed, "ties" if seed % 2 else "random"))
            expected = reference(static)
            graph.replay()
            assert torch.equal(out, expected), (seed, out, expected)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_loop_argmax_gather_matches_gathered_argmax(monkeypatch):
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _argmax)
