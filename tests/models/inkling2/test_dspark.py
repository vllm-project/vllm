# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 DSpark draft components against torch ports of the reference
implementation."""

from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from vllm.models.inkling2.amd import is_supported_rocm_arch
from vllm.platforms import current_platform

_is_rocm = current_platform.is_rocm()
if not (
    current_platform.is_device_capability_family(100)
    or current_platform.is_device_capability(90)
    or current_platform.is_device_capability_family(120)
    or (_is_rocm and is_supported_rocm_arch())
):
    pytest.skip(
        "Inkling2 requires Hopper, Blackwell, gfx942 or gfx950", allow_module_level=True
    )

from vllm.models.inkling2 import (  # noqa: E402
    Inkling2MarkovHead,
    add_softcap,
    block_decode_attention,
    markov_gate,
    mix_rmsnorm,
)

DEVICE = "cuda"


@pytest.mark.parametrize("rows,taps,width", [(1, 3, 128), (17, 8, 4608)])
@pytest.mark.parametrize("strided", [False, True])
def test_mix_rmsnorm_rounds_once(rows, taps, width, strided):
    g = torch.Generator().manual_seed(851)
    features = torch.randn(rows, taps, width * 2, generator=g).bfloat16().to(DEVICE)
    features = features[..., ::2] if strided else features[..., :width]
    alpha = torch.randn(taps, generator=g).softmax(-1).bfloat16().to(DEVICE)
    weight = (0.5 + torch.rand(width, generator=g)).bfloat16().to(DEVICE)
    mixed = (features.float() * alpha.float()[:, None]).sum(1)
    ref = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6)
    ref = (ref * weight.float()).bfloat16()
    out = mix_rmsnorm(features, alpha, weight, 1e-6)
    torch.testing.assert_close(out, ref, atol=0, rtol=1e-2)


def test_markov_head_fold_and_softcapped_logits(dist_init, default_vllm_config):
    """The rank-r latent goes through `hidden_out` and the LM head folded
    once in fp64; step logits are softcap(bf16(base + bias)); the recurrent
    gating rounds as the reference's torch ops."""
    g = torch.Generator().manual_seed(852)
    width, rank, vocab, cap = 128, 32, 256, 30.0

    def normal(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().to(DEVICE)

    config = SimpleNamespace(
        hidden_size=width, markov_rank=rank, padded_vocab_size=vocab, rms_norm_eps=1e-6
    )
    with torch.device(DEVICE):
        head = Inkling2MarkovHead(config).bfloat16()
    head.hidden_out.weight.data = normal(width, rank, scale=0.03)
    head.hidden_out.bias.data = normal(width, scale=0.03)
    lm_head = normal(vocab, width, scale=0.03)
    head.fold(lm_head)
    projection = lm_head.double() @ head.hidden_out.weight.double()
    assert torch.equal(head.fold_weight, projection.bfloat16())
    assert torch.equal(
        head.fold_bias, (lm_head.double() @ head.hidden_out.bias.double()).bfloat16()
    )
    # A refold after a weight update refills the same tensors (CUDA graphs).
    pointers = head.fold_weight.data_ptr(), head.fold_bias.data_ptr()
    lm_head.copy_(normal(vocab, width, scale=0.03))
    head.fold(lm_head)
    assert (head.fold_weight.data_ptr(), head.fold_bias.data_ptr()) == pointers
    projection = lm_head.double() @ head.hidden_out.weight.double()
    assert torch.equal(head.fold_weight, projection.bfloat16())

    base, bias = normal(3, vocab, scale=20.0), normal(3, vocab)
    ref = ((base + bias).float() / cap).tanh().mul(cap).bfloat16()
    torch.testing.assert_close(add_softcap(base, bias, cap), ref, atol=0, rtol=1e-2)

    # The fused gating matches the reference's bf16 torch ops bitwise.
    raw = torch.randn(512, 3 * rank, generator=g).mul(4).to(DEVICE)
    state = normal(512, rank)
    gate_raw, cand_raw, out_raw = raw.bfloat16().chunk(3, dim=-1)
    gate = torch.sigmoid(gate_raw)
    new_state, latent = markov_gate(raw, state)
    assert torch.equal(new_state, gate * state + (1.0 - gate) * torch.tanh(cand_raw))
    assert torch.equal(latent, torch.tanh(out_raw))


@pytest.mark.parametrize("is_local", [True, False])
@pytest.mark.parametrize("num_splits", [1, 3])
def test_block_attention_anchored_window(is_local, num_splits):
    """Every query of a block sees the whole block and, for local layers, the
    `window` positions before the block; a padding request (no keys) comes
    out zero."""
    g = torch.Generator().manual_seed(854)
    block, window, num_heads, num_kv_heads, head_dim, page = 8, 64, 6, 2, 128, 16
    context_lens, num_pages = [5, 70, 150, 300], 20

    def rand(*shape):
        return torch.randn(*shape, generator=g).bfloat16().to(DEVICE)

    num_reqs = len(context_lens) + 1
    # The model's [blocks, block_size, kv_heads, (K | V)] cache layout.
    kv = rand(num_reqs * num_pages, page, num_kv_heads, 2 * head_dim)
    key_cache, value_cache = kv.split(head_dim, dim=-1)
    block_table = torch.arange(num_reqs * num_pages, dtype=torch.int32, device=DEVICE)
    seq_lens = [n + block for n in context_lens] + [0]
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE)
    q = rand(block * num_reqs, num_heads, head_dim)
    out = torch.full((q.shape[0], num_heads * head_dim), float("nan"), device=DEVICE)
    out = out.bfloat16()
    block_decode_attention(
        q,
        key_cache,
        value_cache,
        out,
        block_table=block_table.view(num_reqs, num_pages),
        cache_seqlens=seq_lens,
        cu_seqlens_q=torch.arange(num_reqs + 1, device=DEVICE).int() * block,
        block=block,
        window=window + block if is_local else 0,
        num_splits=num_splits,
    )
    out = out.view(-1, num_heads, head_dim)

    group = num_heads // num_kv_heads
    for i, n in enumerate(context_lens):
        start = max(0, n - window) if is_local else 0
        flat = slice(i * num_pages * page + start, i * num_pages * page + n + block)
        keys = key_cache.flatten(0, 1)[flat].float().repeat_interleave(group, 1)
        vals = value_cache.flatten(0, 1)[flat].float().repeat_interleave(group, 1)
        rows = slice(i * block, (i + 1) * block)
        scores = torch.einsum("qhd,khd->hqk", q[rows].float(), keys) * head_dim**-0.5
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vals)
        torch.testing.assert_close(out[rows].float(), ref, atol=2e-2, rtol=2e-2)
    assert (out[len(context_lens) * block :] == 0).all()


def _all_reduce_norm_worker(rank: int, world: int, port: int, queue) -> None:
    from tests.utils import init_test_distributed_environment
    from vllm.distributed import (
        get_tp_group,
        tensor_model_parallel_all_gather,
        tensor_model_parallel_all_reduce,
    )
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.models.inkling2.nvidia.dspark import _RMSNorm, all_reduce_add_rmsnorm

    torch.accelerator.set_device_index(rank)
    init_test_distributed_environment(world, 1, rank, str(port), rank)
    comm = get_tp_group().device_communicator
    assert isinstance(comm, CudaCommunicator) and comm.fi_ar_comm is not None
    dim = 4608
    norm = _RMSNorm(dim, 1e-6).to(DEVICE, torch.bfloat16)
    failures, stats = [], {}
    # One shot, two shots, and just above the workspace (unfused). The
    # workspace size depends on the GPU and the world size.
    max_rows = comm.fi_ar_comm.max_workspace_size // (dim * 2)
    for rows in (8, 64, 256, max_rows + 1):
        g = torch.Generator().manual_seed(rows)  # shared by all ranks
        residual = torch.randn(rows, dim, generator=g).bfloat16().to(DEVICE)
        norm.weight.copy_(0.5 + torch.rand(dim, generator=g))
        g.manual_seed(rows + 1 + rank)
        x = torch.randn(rows, dim, generator=g).bfloat16().to(DEVICE)
        fused_res, ref_res = residual.clone(), residual.clone()
        out = all_reduce_add_rmsnorm(x.clone(), fused_res, norm)
        reduced = tensor_model_parallel_all_reduce(x)
        exact = reduced.double() + residual.double()
        ref = norm(reduced, ref_res)
        exact = exact * torch.rsqrt(exact.square().mean(-1, keepdim=True) + 1e-6)
        exact = exact * norm.weight.double()
        ulp = torch.finfo(torch.bfloat16).eps * exact.abs().clamp_min(1e-30)
        stats[rows] = [
            ((o.double() - exact).abs() / ulp).mean().item() for o in (out, ref)
        ]
        gathered = tensor_model_parallel_all_gather(out[None], 0)
        checks = {
            "fused iff it fits": comm.fi_ar_comm.should_use_fi_ar(x)
            == (rows <= max_rows),
            "same on all ranks": all(torch.equal(o, out) for o in gathered),
            "residual": torch.equal(fused_res, ref_res),
            # The norm reads the bf16-rounded residual.
            "norm": torch.allclose(out.float(), ref.float(), atol=0, rtol=2**-7),
        }
        failures += [f"rows={rows}: {k}" for k, ok in checks.items() if not ok]
    queue.put((rank, failures, stats))


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="FlashInfer's fused all-reduce + RMSNorm is CUDA-only (ROCm runs "
    "all_reduce_add_rmsnorm unfused)",
)
@pytest.mark.parametrize("world", [2, 4])
def test_all_reduce_add_rmsnorm_matches_unfused(world):
    """The fused all-reduce + residual add + RMSNorm keeps the unfused bf16
    residual bits and gives the same norm output on every rank."""
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    queue = mp.get_context("spawn").Queue()
    mp.spawn(_all_reduce_norm_worker, args=(world, 29620 + world, queue), nprocs=world)
    results = [queue.get() for _ in range(world)]
    assert all(not failures for _, failures, _ in results), results


@pytest.mark.skipif(not _is_rocm, reason="the fused Markov step is ROCm's")
@pytest.mark.parametrize("rows", [1, 2, 7, 16, 17, 40, 64, 100])
@pytest.mark.parametrize("token_dtype", [torch.int64, torch.int32])
def test_markov_step_matches_torch_ops(rows, token_dtype):
    """The embedding gather, the `[state, embedding]` GEMM onto the fp32
    context and the gate in one launch match the torch ops plus
    `markov_gate`; only the GEMM's fp32 accumulation order differs."""
    from vllm.models.inkling2.amd.ops.dspark import markov_step

    g = torch.Generator().manual_seed(855 + rows)
    rank, hidden, vocab = 256, 2304, 4096
    embed = (torch.randn(vocab, rank, generator=g) * 0.5).bfloat16().to(DEVICE)
    rnn_proj = torch.randn(3 * rank, 2 * rank + 2 * hidden, generator=g)
    # A row-strided column block of `rnn_proj`, as `Inkling2MarkovHead.step`.
    weight = (rnn_proj * (2 * rank) ** -0.5).bfloat16().to(DEVICE)[:, : 2 * rank]
    state = torch.tanh(torch.randn(rows, rank, generator=g)).bfloat16().to(DEVICE)
    prev = torch.randint(0, vocab, (rows,), generator=g).to(token_dtype).to(DEVICE)
    context = torch.randn(rows, 3 * rank, generator=g).to(DEVICE)

    inputs = torch.cat([state, torch.nn.functional.embedding(prev, embed)], dim=-1)
    raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
    ref_state, ref_latent = markov_gate(raw, state)
    new_state, latent = markov_step(state, prev, embed, weight, context)
    # The gate rounds its inputs to bf16, so a rare element moves by one ulp.
    for out, ref in ((new_state, ref_state), (latent, ref_latent)):
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out, ref, atol=2e-3, rtol=1e-2)
        assert (out != ref).float().mean().item() < 2e-3


@pytest.mark.skipif(not _is_rocm, reason="the one-pass softcap is ROCm's")
@pytest.mark.parametrize("rows", [1, 8, 40, 324, 513])
@pytest.mark.parametrize("width", [201024, 8191])
def test_logits_softcap_matches_torch_ops(rows, width):
    """In place on fp32 logits with padded rows: the scalar division is
    torch's reciprocal product, and libdevice's tanh is within one fp32 ulp
    of torch's."""
    from vllm.models.inkling2.amd.ops.logits import softcap_

    g = torch.Generator().manual_seed(856 + rows)
    logits = (torch.randn(rows, width + 64, generator=g) * 25).to(DEVICE)
    logits[0, :4] = torch.tensor([float("inf"), float("-inf"), 0.0, -0.0])
    view = logits[:, :width]
    ref = torch.tanh(view / 30.0) * 30.0
    out = softcap_(view, 30.0)
    assert out.data_ptr() == view.data_ptr()
    torch.testing.assert_close(out, ref, atol=0, rtol=2.4e-7)
    assert (out != ref).float().mean().item() < 0.1
