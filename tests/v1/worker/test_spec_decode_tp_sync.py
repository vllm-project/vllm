# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.tp_sync import SpecDecodeTPSync


def _run_sync(rank: int, rendezvous: str, use_cuda: bool) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    comm = None
    try:
        device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
        if use_cuda:
            # Gloo handles rendezvous only. CUDA tensors must travel through
            # the supplied communicator, as they do with the runner's TP group.
            torch.accelerator.set_device_index(rank)
            comm = PyNcclCommunicator(dist.group.WORLD, device=device)
            assert not comm.disabled
        sync = SpecDecodeTPSync(
            dist.group.WORLD,
            max_num_reqs=4,
            num_speculative_steps=2,
            device=device,
            pynccl_comm=comm,
        )
        # An empty step between sampling and verification must leave all
        # ranks ready to reuse the buffer for the next nonempty batch.
        for width, n in [(1, 3), (3, 0), (3, 2)]:
            ids = torch.arange(n * width, device=device).view(n, width)
            accepted = torch.tensor([1, width, 1][:n], dtype=torch.int32, device=device)
            output = SamplerOutput(
                sampled_token_ids=ids + rank,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=accepted - rank,
                num_rejected=width - accepted + rank,
            )
            sync.broadcast_sample(output)
            assert torch.equal(output.sampled_token_ids, ids)
            assert torch.equal(output.num_sampled, accepted)
            assert torch.equal(output.num_rejected, width - accepted)

            expected = torch.arange(n * 2, device=device).view(n, 2)
            drafts = expected + rank
            confidence = torch.full((4, 2), 0.25 + 0.5 * rank, device=device)
            adaptive = width == 3
            sync.broadcast_drafts(drafts, confidence if adaptive else None)
            assert torch.equal(drafts, expected)
            # Only active slots participate in adaptive verification.
            if adaptive:
                assert (confidence[:n] == 0.25).all()
            else:
                assert (confidence[:n] == 0.25 + 0.5 * rank).all()
            assert (confidence[n:] == 0.25 + 0.5 * rank).all()
    finally:
        if comm is not None:
            comm.destroy()
        dist.destroy_process_group()


# Only the child processes create a process group, and each cleans it up.
@pytest.mark.skip_global_cleanup
def test_replicated_spec_decode_follows_tp_rank_zero(tmp_path: Path) -> None:
    """Disagreement must not change accepted prefixes or verification budgets."""
    use_cuda = (
        current_platform.is_cuda_alike() and torch.accelerator.device_count() >= 2
    )
    torch.multiprocessing.spawn(
        _run_sync,
        args=((tmp_path / "rendezvous").as_uri(), use_cuda),
        nprocs=2,
    )
