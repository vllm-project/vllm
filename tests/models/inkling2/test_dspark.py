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

_cuda_sm12x = (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
)

_is_rocm = current_platform.is_rocm()
if not (
    current_platform.is_device_capability_family(100)
    or current_platform.is_device_capability(90)
    or _cuda_sm12x
    or (_is_rocm and is_supported_rocm_arch())
    or current_platform.is_xpu()
):
    pytest.skip(
        "Inkling2 requires Hopper, Blackwell, gfx942, gfx950, RDNA4 or an Intel GPU",
        allow_module_level=True,
    )

from vllm.models.inkling2 import (  # noqa: E402
    Inkling2DSparkModel,
    Inkling2MarkovHead,
    add_softcap,
    block_decode_attention,
    markov_gate,
    mix_rmsnorm,
)

DEVICE = current_platform.device_type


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


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Local-argmax DSpark Triton kernels are CUDA-only",
)
@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("rows", [0, 1, 7])
def test_add_softcap_local_argmax_tp_parity(tp_size, rows):
    """Sharded `add_softcap_local_argmax` + `merge_tp_argmax` matches full-vocab
    `greedy_argmax(add_softcap(...))` bitwise, including NaNs, all-NaN rows,
    softcap-saturation ties across shards, and padded trailing vocab columns."""
    from vllm.models.inkling2.nvidia.ops.dspark import (
        add_softcap_local_argmax,
        merge_tp_argmax,
    )
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    g = torch.Generator().manual_seed(860 + tp_size * 10 + rows)
    shard_size = 4096
    padded_vocab = shard_size * tp_size
    vocab_size = padded_vocab - 37  # non-aligned trailing padding on last shard
    cap = 30.0

    base = (torch.randn(rows, padded_vocab, generator=g) * 5.0).bfloat16().to(DEVICE)
    bias = (torch.randn(rows, padded_vocab, generator=g) * 2.0).bfloat16().to(DEVICE)
    if rows >= 1:
        # Inject NaNs and high-value padding beyond vocab_size.
        base[0, 17] = float("nan")
        base[0, vocab_size:] = 1000.0
    if rows >= 3:
        # Row 1: all NaN -> must resolve to index 0.
        base[1, :] = float("nan")
        # Row 2: softcap saturation tie across shards -> must pick smallest index.
        base[2, :] = 0.0
        bias[2, :] = 0.0
        base[2, 123] = 500.0
        if tp_size > 1:
            base[2, shard_size + 5] = 600.0

    ref_logits = add_softcap(base, bias, cap)[:, :vocab_size]
    ref_idx = greedy_argmax(ref_logits)

    shards = []
    for rank in range(tp_size):
        s = slice(rank * shard_size, (rank + 1) * shard_size)
        shards.append(
            add_softcap_local_argmax(
                base[:, s].contiguous(),
                bias[:, s].contiguous(),
                cap,
                vocab_size,
                shard_offset=rank * shard_size,
            )
        )
    gathered = torch.cat(shards, dim=0)
    out_idx = merge_tp_argmax(gathered, tp_size)
    assert out_idx.dtype == torch.int64
    assert torch.equal(out_idx, ref_idx)


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Local-argmax DSpark Triton kernels are CUDA-only",
)
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("rows", [1, 4, 8])
def test_fused_markov_local_argmax_tp_parity_and_cudagraph(tp_size, rows):
    """Fused Markov head + local argmax matches the unfused `addmm` + `add_softcap`
    + `greedy_argmax` path at real Inkling2-Mini shapes and is CUDA-graph safe."""
    from vllm.models.inkling2.nvidia.ops.dspark import (
        fused_markov_local_argmax,
        merge_tp_argmax,
    )
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    g = torch.Generator().manual_seed(870 + tp_size * 10 + rows)
    vocab_size = 201024
    shard_size = vocab_size // tp_size
    rank_dim = 256
    cap = 30.0

    base = (torch.randn(rows, vocab_size, generator=g) * 4.0).bfloat16().to(DEVICE)
    fold_bias = (torch.randn(vocab_size, generator=g) * 0.5).bfloat16().to(DEVICE)
    fold_weight = (
        (torch.randn(vocab_size, rank_dim, generator=g) * 0.05).bfloat16().to(DEVICE)
    )
    latent = (torch.randn(rows, rank_dim, generator=g) * 0.5).bfloat16().to(DEVICE)

    ref_bias = torch.addmm(fold_bias, latent, fold_weight.T)
    ref_idx = greedy_argmax(add_softcap(base, ref_bias, cap))

    def run_sharded() -> torch.Tensor:
        shards = []
        for r in range(tp_size):
            s = slice(r * shard_size, (r + 1) * shard_size)
            shards.append(
                fused_markov_local_argmax(
                    base[:, s].contiguous(),
                    fold_bias[s].contiguous(),
                    fold_weight[s].contiguous(),
                    latent,
                    cap,
                    vocab_size,
                    shard_offset=r * shard_size,
                )
            )
        return merge_tp_argmax(torch.cat(shards, dim=0), tp_size)

    out_idx = run_sharded()
    assert out_idx.dtype == torch.int64
    assert torch.equal(out_idx, ref_idx)

    # Verify CUDA graph capture and replay.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = run_sharded()
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(graph_out, ref_idx)


@pytest.mark.parametrize("rows", [0, 1, 4])
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_markov_step_argmax_branches(
    dist_init, default_vllm_config, monkeypatch, rows, batch_invariant
):
    """`Inkling2DSparkModel.markov_step_argmax` (shared speculator contract across
    CUDA and ROCm) matches `markov_step` + `greedy_argmax(markov_logits)` across
    empty, single-row fused, batched, and batch-invariant branches."""
    from vllm import envs
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    g = torch.Generator().manual_seed(890 + rows * 3 + int(batch_invariant))
    width, rank, vocab, cap = 128, 64, 512, 30.0
    cfg = SimpleNamespace(
        hidden_size=width,
        markov_rank=rank,
        padded_vocab_size=vocab,
        vocab_size=vocab - 19,
        rms_norm_eps=1e-6,
        final_logit_softcapping=cap,
    )
    with torch.device(DEVICE):
        head = Inkling2MarkovHead(cfg).bfloat16()
    head.hidden_out.weight.data = (
        torch.randn(width, rank, generator=g).mul(0.03).bfloat16().to(DEVICE)
    )
    head.hidden_out.bias.data = (
        torch.randn(width, generator=g).mul(0.03).bfloat16().to(DEVICE)
    )
    head.fold(torch.randn(vocab, width, generator=g).mul(0.03).bfloat16().to(DEVICE))

    holder = SimpleNamespace(config=cfg, model=SimpleNamespace(markov_head=head))
    holder.markov_step = Inkling2DSparkModel.markov_step.__get__(holder)
    holder.markov_logits = Inkling2DSparkModel.markov_logits.__get__(holder)
    holder.markov_argmax = Inkling2DSparkModel.markov_argmax.__get__(holder)
    step_argmax = Inkling2DSparkModel.markov_step_argmax.__get__(holder)

    state0 = torch.randn(rows, rank, generator=g).mul(0.2).bfloat16().to(DEVICE)
    prev = torch.randint(0, cfg.vocab_size, (rows,), generator=g).to(DEVICE)
    ctx = torch.randn(rows, 3 * rank, generator=g).mul(0.5).to(DEVICE)
    base = torch.randn(rows, vocab, generator=g).mul(3.0).bfloat16().to(DEVICE)
    if rows:
        base[:, cfg.vocab_size :] = 999.0

    ref_state, ref_bias = holder.markov_step(state0.clone(), prev, ctx)
    ref_tok = greedy_argmax(holder.markov_logits(base, ref_bias))
    out_state, out_tok = step_argmax(state0.clone(), prev, ctx, base)

    assert out_tok.dtype == torch.int64
    assert torch.equal(out_state, ref_state)
    assert torch.equal(out_tok, ref_tok)
