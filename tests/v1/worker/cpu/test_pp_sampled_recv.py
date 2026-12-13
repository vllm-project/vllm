# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_pp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu()
    or current_platform.uses_standalone_cpu_model_runner(),
    reason="requires a CPU platform using the shared PP handler",
)


def _run_sampled_recv(rank: int, rendezvous: str) -> None:
    # The x86 CPU runner uses the shared PP handler with these stream shims.
    # Load them in the worker only; they replace process-wide torch APIs.
    import vllm.v1.worker.cpu.shm  # noqa: F401
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    os.environ["VLLM_DIST_IDENT"] = sha256(rendezvous.encode()).hexdigest()[:16]
    timeout_seconds = 20
    config = VllmConfig(
        parallel_config=ParallelConfig(
            pipeline_parallel_size=2,
            distributed_timeout_seconds=timeout_seconds,
            cpu_distributed_timeout_seconds=timeout_seconds,
        )
    )
    with set_current_vllm_config(config):
        try:
            init_distributed_environment(
                world_size=2,
                rank=rank,
                local_rank=rank,
                backend="gloo",
                distributed_init_method=rendezvous,
                timeout=timedelta(seconds=timeout_seconds),
            )
            initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=2,
                backend="gloo",
            )
            activation_group = get_pp_group().device_group
            device = torch.device("cpu")
            handler = PPHandler(1, 0, device)
            batch = InputBatch.make_dummy(1, 1, InputBuffers(1, 1, device))
            num_sampled = torch.ones(1, dtype=torch.int32)
            num_rejected = torch.zeros(1, dtype=torch.int32)
            tokens = [71, 82, 93]
            if handler.is_last_rank:
                activation = torch.empty(1, dtype=torch.int64)
                for _ in tokens:
                    dist.recv(activation, src=0, group=activation_group)
                    handler.broadcast(
                        activation.reshape(1, 1),
                        num_sampled,
                        num_rejected,
                        batch,
                    )
            else:
                received = []
                for token in tokens:
                    outputs = handler.get_prev_sampled_outputs()
                    if outputs is not None:
                        received.append(outputs["sampled_tokens"].item())
                    dist.send(
                        torch.tensor([token], dtype=torch.int64),
                        dst=1,
                        group=activation_group,
                    )
                    assert handler.receive(batch, recv_drafts=False)
                for _ in range(2):
                    outputs = handler.get_prev_sampled_outputs(has_forward=False)
                    assert outputs is not None
                    received.append(outputs["sampled_tokens"].item())
                assert received == tokens
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_cpu_pipeline_receives_samples_before_next_activation(tmp_path: Path) -> None:
    """After the first broadcast, CPU receives still precede the next send."""
    torch.multiprocessing.spawn(
        _run_sampled_recv,
        args=((tmp_path / "store").as_uri(),),
        nprocs=2,
        join=True,
    )
