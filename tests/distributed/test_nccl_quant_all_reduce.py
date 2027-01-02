# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing as mp
import os

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators import nccl_quant_all_reduce as qar
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")


def _activations(shape, seed, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape, generator=g, device=device)
    x[..., :8] *= 30  # outlier channels, as in residual streams
    return x.to(torch.bfloat16)


def _rel_rms(y: torch.Tensor, ref: torch.Tensor) -> float:
    return ((y.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


@pytest.mark.parametrize("numel", [1, 31, 5120, 3 * 5120 + 7, 1 << 20])
@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_pack_unpack_roundtrip(numel, world_size, dtype):
    x = _activations((numel,), 0).to(dtype)
    packed = qar.quant_pack(x, world_size)
    blocks_per_chunk, chunk_bytes = qar.packed_layout(numel, world_size)
    assert packed.shape == (world_size, chunk_bytes)
    y = qar.dequant_unpack(packed, numel, dtype)
    assert y.dtype == dtype and y.shape == x.shape
    # Symmetric INT8 per 32 values: at most half a quantization step, plus the
    # rounding of the dequantized value to the output dtype.
    pad = (-numel) % qar.BLOCK
    xb = torch.nn.functional.pad(x.float(), (0, pad)).view(-1, qar.BLOCK)
    yb = torch.nn.functional.pad(y.float(), (0, pad)).view(-1, qar.BLOCK)
    step = xb.abs().amax(-1, keepdim=True) / 127.0
    bound = step * 0.5 * 1.001 + yb.abs() * 2.0**-7 + 1e-6
    assert ((yb - xb).abs() <= bound).all()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_sum_requant_matches_fp32_sum(world_size):
    numel = 8192 * 4
    xs = [_activations((numel,), s) for s in range(world_size)]
    # Chunk-major layout: row w holds rank w's copy of the same chunk.
    packed = torch.cat([qar.quant_pack(x, 1) for x in xs], 0)
    blocks_per_chunk, _ = qar.packed_layout(numel, 1)
    reduced = qar.sum_requant(packed, blocks_per_chunk)
    y = qar.dequant_unpack(reduced, numel, torch.bfloat16)
    ref = torch.stack([x.float() for x in xs]).sum(0)
    assert _rel_rms(y, ref) < 0.02


def test_should_use_gating(monkeypatch):
    big = torch.empty((1024, 5120), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv("VLLM_NCCL_QUANT_ALLREDUCE", "NONE")
    assert not qar.should_use_nccl_quant_all_reduce(big)
    monkeypatch.setenv("VLLM_NCCL_QUANT_ALLREDUCE", "INT8")
    monkeypatch.setenv("VLLM_NCCL_QUANT_ALLREDUCE_MIN_SIZE_KB", "4096")
    assert qar.should_use_nccl_quant_all_reduce(big)  # 10 MiB
    assert not qar.should_use_nccl_quant_all_reduce(big[:64])  # 640 KiB
    assert not qar.should_use_nccl_quant_all_reduce(big.float())
    assert envs.VLLM_NCCL_QUANT_ALLREDUCE == "INT8"


def _worker(rank, world_size, port, q):
    try:
        os.environ.update(
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            WORLD_SIZE=str(world_size),
            MASTER_ADDR="localhost",
            MASTER_PORT=str(port),
        )
        torch.accelerator.set_device_index(rank)
        torch.distributed.init_process_group("gloo")
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        comm = PyNcclCommunicator(
            group=torch.distributed.group.WORLD, device=torch.device("cuda", rank)
        )
        errs = []
        for shape in [(1024, 5120), (3633, 5120), (8192, 1024), (5, 7)]:
            x = _activations(shape, 100 + rank)
            ref = comm.all_reduce(x.float().contiguous())
            y = qar.nccl_quant_all_reduce(x, comm)
            assert y.shape == x.shape and y.dtype == x.dtype
            errs.append(_rel_rms(y, ref))
        torch.distributed.destroy_process_group()
        q.put((rank, errs))
    except Exception as e:  # pragma: no cover - reported to the parent
        q.put((rank, repr(e)))


@pytest.mark.parametrize("world_size", [2, 4])
def test_nccl_quant_all_reduce_multi_gpu(world_size):
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, world_size, 29613 + world_size, q))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = dict(q.get(timeout=600) for _ in procs)
    for p in procs:
        p.join()
    for rank, errs in results.items():
        assert isinstance(errs, list), f"rank {rank}: {errs}"
        assert max(errs) < 0.02, f"rank {rank}: relative RMS errors {errs}"
