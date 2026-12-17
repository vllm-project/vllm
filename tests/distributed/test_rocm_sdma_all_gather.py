# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`SdmaAllGather` (ROCm gfx950): over many exchanges of random row blocks,
split into random chunks and pushed with the ranks out of step, every rank's
gathered rows equal RCCL's all-gather of the same rows, bit for bit, in new
tensors or in given row-strided ones, or read in place in the slots after
`wait`, with the signal ring reused many times over.
Every exchange's RCCL all-gather also orders the next exchange's pushes after
this one's gathers, as `SdmaAllGather` requires."""

import itertools

import pytest
import ray
import torch

from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from vllm.platforms import current_platform

# bytes a row: an MXFP8 intermediate slice and its e8m0 scales, a BF16 hidden
# slice, and a width that is no power of two
WIDTHS = (512, 16, 2048, 24)
MAX_ROWS = 4096
MAX_CHUNKS = 4
EXCHANGES = 40
# exchanges in flight before `begin` re-arms the oldest: a tenth of them
RING = 4


def _rccl_gather(t: torch.Tensor) -> torch.Tensor:
    """`[rows, world * width]`: every rank's `t` side by side, by RCCL."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    out = t.new_empty(group.world_size * t.shape[0], t.shape[1])
    torch.distributed.all_gather_into_tensor(out, t, group=group.device_group)
    return out.view(group.world_size, *t.shape).transpose(0, 1).reshape(t.shape[0], -1)


def _check(rank: int, device) -> None:
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.rocm_sdma_all_gather import SdmaAllGather

    ag = SdmaAllGather(get_tp_group(), MAX_ROWS, WIDTHS, MAX_CHUNKS, RING)
    shapes = torch.Generator().manual_seed(0)  # alike on every rank
    data = torch.Generator(device=device).manual_seed(1 + rank)
    failures = []
    try:
        for ex in range(EXCHANGES):
            rows = int(torch.randint(1, MAX_ROWS + 1, (1,), generator=shapes))
            n = int(torch.randint(1, MAX_CHUNKS + 1, (1,), generator=shapes))
            cuts = torch.randint(1, rows, (n - 1,), generator=shapes).tolist()
            bounds = sorted({0, rows, *cuts})
            # one rank pushes one chunk late, so its peers' gathers wait
            late_rank, late_chunk = (
                int(torch.randint(0, k, (1,), generator=shapes))
                for k in (ag.world, len(bounds) - 1)
            )
            x = [
                torch.randint(
                    0, 256, (rows, w), generator=data, device=device, dtype=torch.uint8
                )
                for w in WIDTHS
            ]
            ag.begin()
            for c, (r0, r1) in enumerate(itertools.pairwise(bounds)):
                if rank == late_rank and c == late_chunk:
                    torch.cuda._sleep(20_000_000)
                ag.push(c, r0, [t[r0:r1] for t in x])
            chunks = list(itertools.pairwise(bounds))
            if ex % 3 == 2:
                # every third exchange reads the rows where they landed
                for c in range(len(chunks)):
                    ag.wait(c)
                outs = [s[:, :rows].transpose(0, 1).reshape(rows, -1) for s in ag.slots]
            else:
                # odd exchanges gather into the leading columns of wider rows
                wide = [x[0].new_empty(rows, ag.world * w + 64) for w in WIDTHS]
                got = [
                    ag.gather(
                        c,
                        r0,
                        r1 - r0,
                        [t[r0:r1, : ag.world * w] for t, w in zip(wide, WIDTHS)]
                        if ex % 2
                        else None,
                    )
                    for c, (r0, r1) in enumerate(chunks)
                ]
                outs = [torch.cat([g[i] for g in got]) for i in range(len(WIDTHS))]
            for i, t in enumerate(x):
                out = outs[i]
                if not torch.equal(out, _rccl_gather(t)):
                    failures.append((ex, rows, bounds, WIDTHS[i]))
        torch.accelerator.synchronize()
    finally:
        ag.close()
    assert not failures, failures


def _remote():
    @ray.remote(num_gpus=1, max_calls=1)
    def worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        with monkeypatch.context() as m:
            m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
            device = torch.device(f"cuda:{rank}")
            torch.accelerator.set_device_index(device)
            init_test_distributed_environment(
                tp_size, pp_size, rank, distributed_init_port
            )
            ensure_model_parallel_initialized(tp_size, pp_size)
            _check(rank, device)

    return worker


def _gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


@pytest.mark.skipif(not _gfx950(), reason="SDMA engine copies on gfx950")
@pytest.mark.parametrize("world", [2, 4, 8])
def test_sdma_all_gather_matches_rccl(monkeypatch: pytest.MonkeyPatch, world: int):
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    multi_process_parallel(monkeypatch, world, 1, _remote())
