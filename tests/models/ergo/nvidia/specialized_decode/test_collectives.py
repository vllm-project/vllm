# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo specialized decode collectives on multiple TP ranks (NVLink multicast)."""

import tempfile

import pytest
import torch
import torch.distributed as dist

from vllm.platforms import current_platform

E, TOP_K, H = 256, 8, 8192

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="needs SM100 GPUs",
)


def _rank(rank, store, check, tp):
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=tp, device_id=dev
    )
    try:
        check(rank, dev)
    finally:
        dist.destroy_process_group()


def _run(check, tp):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} SM100 GPUs")
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(_rank, args=(f"{tmp}/store", check, tp), nprocs=tp)


def _boundary_reference(partials, stream, w, eps, parts):
    post_w, bc, rc, next_w, scale = w
    total = partials.float().sum(0).bfloat16().float()
    branch = total[:, :H]
    if parts == 2:
        shared = total[:, H:]
        rms = torch.sqrt(shared.pow(2).mean(-1, keepdim=True) + eps)
        branch = (branch + (shared / rms * scale).bfloat16().float()).bfloat16()
        branch = branch.float()
    branch = branch * torch.rsqrt(branch.pow(2).mean(-1, keepdim=True) + eps) * post_w
    stream = bc * branch + rc * stream
    out = stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + eps) * next_w
    return stream, out.bfloat16()


def _tp_experts_reference(
    rows, permuted, ids, weights, shared, scales, shared_scale, eps
):
    """The routes summed over ranks and rounded, each normed with its expert's
    scale and rounded, then weighted and summed in FP32 with the normed shared
    row."""
    valid = (ids >= 0) & (permuted >= 0)
    summed = rows.float().sum(0).bfloat16().float()[permuted.clamp_min(0).long()]
    normed = summed * torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + eps)
    normed = normed * scales.view(E, H)[ids.clamp_min(0).long()]
    routed = normed.bfloat16().float() * (weights * valid)[..., None]
    shared_sum = shared.float().sum(0).bfloat16().float()
    var = shared_sum.pow(2).mean(-1, keepdim=True)
    shared_out = shared_sum * torch.rsqrt(var + eps) * shared_scale
    return (routed.sum(1) + shared_out).bfloat16()[None]


def _check_early_send(fb, bound, inputs, stream0):
    """Stand in for FC2's own sends by filling every route's slot. The rowless
    send must keep the live routes and replace the shared partial."""
    rows, permuted, ids, weights, shared = inputs
    results = []
    for early in (False, True):
        stream = stream0.clone()
        out = torch.empty_like(stream, dtype=torch.bfloat16)
        if early:
            live = permuted.clamp_min(0), ids.clamp_min(0)
            fb.tp_send(rows, *live, shared + 1)
            fb.tp_send(None, permuted, ids, shared)
            # No owner may poll the values that get replaced.
            torch.accelerator.synchronize()
            dist.barrier()
            bound.publish(None, permuted, ids, weights)
        else:
            bound.publish(*inputs)
        bound.run(None, stream, out)
        results.append((stream, out))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])


def _check_rotated_owners(bound, inputs, stream0):
    """Rotate the masked batch across owners through a mailbox wrap."""
    from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common import (
        primitives,
    )

    rows, *per_token = inputs
    stream = stream0.clone()
    out = torch.empty_like(stream, dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bound.publish(rows, *per_token)
        bound.run(None, stream, out)
    graph.replay()
    expected = stream.clone(), out.clone()
    for _ in range(primitives.LAMPORT_GENERATIONS + 1):
        for tensor in (*per_token, stream0, *expected):
            tensor.copy_(tensor.roll(1, 0))
        stream.copy_(stream0)
        graph.replay()
        assert torch.equal(stream, expected[0])
        assert torch.equal(out, expected[1])


def _boundary(rank, dev):
    from vllm.model_executor.layers.fused_moe.post_expert_norm import (
        fused_post_expert_finalize,
    )
    from vllm.models.ergo.nvidia.specialized_decode import decode
    from vllm.models.ergo.nvidia.specialized_decode.boundary import (
        FusedBoundary,
    )
    from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common import (
        primitives,
    )

    tp = dist.get_world_size()
    eps, expert_eps, local = 1e-12, 1e-6, E // tp
    # Exercise uneven ownership and masked routes in one graph replay.
    replay_rows = 7 * 9
    # (parts, TP-sharded experts: every route and the shared row reduced and
    # finalized by their token's owner rank)
    for parts, tp_experts in ((1, False), (2, False), (2, True)):
        # A partial second O-proj tile and a final, incomplete group of owners.
        wide = () if tp_experts else (399,)
        gemm_rows = (1, 9, 16, replay_rows, 64, 72, 117, 126, 128, *wide)
        fb = FusedBoundary(
            dist.group.WORLD,
            tp=tp,
            rank=rank,
            capacity=max(256, *gemm_rows),
            parts=parts,
            device=dev,
            tp_experts=tp_experts,
            replicated_rows=(*gemm_rows, 256),
        )
        g = torch.Generator(device=dev).manual_seed(0)
        w = [torch.rand(H, device=dev, generator=g) + 0.5 for _ in range(5)]
        scales = torch.rand(tp, local, H, device=dev, generator=g) + 0.5
        experts = None
        if tp_experts:
            experts = (scales.view(E, H), 0, expert_eps)
        elif parts == 2:
            experts = (scales[rank], rank * local, expert_eps)
        bound = fb.bind(eps, (*w[:4], w[4] if parts == 2 else None), experts)
        # wo or shared down (with TP experts the publisher sends it)
        mailbox = None if tp_experts else fb.mailboxes[-1]
        k = H // tp if parts == 1 else 1024
        weight = torch.randint(-2, 3, (H, k), device=dev, generator=g).bfloat16()
        linear = decode.Gemm(
            weight,
            mailbox,
            rows=gemm_rows,
            shared_expert=parts == 2,
        )
        # Vary the row count across wraps of the three mailbox stages.
        for m in (*gemm_rows, 256, 9):
            stream0 = torch.randn(m, H, device=dev, generator=g) * 3
            stream = stream0.clone()
            out = torch.empty(m, H, device=dev, dtype=torch.bfloat16)
            partial = shared = None
            if m in gemm_rows:
                x = torch.randint(-2, 3, (tp, m, k), device=dev, generator=g).bfloat16()
                shared = linear.run(x[rank], torch.empty_like(out))
                partials = (x.float() @ weight.float().t()).bfloat16()
            else:
                partials = torch.randn(tp, m, H, device=dev, generator=g).bfloat16()
                if parts == 1:
                    partial = partials[rank]
                elif tp_experts:
                    shared = partials[rank]
                else:
                    mailbox.publish(fb.publisher, partials[rank])
            if parts == 2:
                ids = torch.stack(
                    [
                        torch.randperm(E, device=dev, generator=g)[:TOP_K]
                        for _ in range(m)
                    ]
                ).to(torch.int32)
                if m == 117:
                    # Every token on the same eight experts.
                    ids[:] = torch.arange(TOP_K, device=dev)
                if m == replay_rows:
                    ids[0, 0] = -1
                weights = torch.rand(m, TOP_K, device=dev, generator=g)
            if tp_experts:
                permuted = torch.randperm(m * TOP_K, device=dev, generator=g)
                permuted = permuted.int().view(m, TOP_K)
                if m == replay_rows:
                    permuted[-1, -1] = -1
                # Every rank's partial of every route (its intermediate slice).
                rows = torch.randn(tp, m * TOP_K, H, device=dev, generator=g)
                rows = rows.bfloat16()
                bound.publish(rows[rank], permuted, ids, weights, shared)
            elif parts == 2:
                routed = torch.empty(tp, m, H, device=dev, dtype=torch.bfloat16)
                for r in range(tp):
                    expert_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
                    expert_map[r * local : (r + 1) * local] = torch.arange(
                        local, dtype=torch.int32, device=dev
                    )
                    mask = (ids >= r * local) & (ids < (r + 1) * local)
                    n = int(mask.sum())
                    permuted = torch.full_like(ids, -1)
                    permuted[mask] = torch.randperm(n, device=dev, generator=g).int()
                    if m == replay_rows:
                        permuted[-1, -1] = -1
                    rows = torch.randn(n + 5, H, device=dev, generator=g).bfloat16()
                    fused_post_expert_finalize(
                        rows,
                        scales[r],
                        weights,
                        expert_eps,
                        0.0,
                        False,
                        routed[r],
                        topk_ids=ids,
                        expert_map=expert_map,
                        permuted_idx=permuted,
                        round_routes=True,
                    )
                    if r == rank:
                        mine = (rows, permuted, ids, weights)
                shared = partials[rank]
                partials = torch.cat([routed, partials], dim=-1)
                bound.publish(*mine)
            bound.run(partial, stream, out)
            torch.accelerator.synchronize()
            if tp_experts:
                partials = _tp_experts_reference(
                    rows, permuted, ids, weights, partials, scales, w[4], expert_eps
                )
            ref_stream, ref_out = _boundary_reference(
                partials, stream0, w, eps, 1 if tp_experts else parts
            )
            err = (stream - ref_stream).abs()
            if parts == 1:
                assert err.max().item() < 1e-2
            else:  # Isolated BF16 rounding flips vs the reference's finalize.
                assert err.max().item() < 0.05 and err.mean().item() < 1e-5
            assert (out.float() - ref_out.float()).abs().max().item() < 0.05

            if m in (replay_rows, 117) or m in wide:
                # Alternate layouts on the same mailbox through a stage wrap.
                sp = fb.bind(
                    eps, (*w[:4], w[4] if parts == 2 else None), experts, sp_rows=(m,)
                )
                if parts == 1:
                    proj = decode.Gemm(weight, mailbox, rows=(m,), scatter_rows=(m,))
                residual, gathered = stream0.clone(), torch.empty_like(out)
                snapshot = torch.empty_like(out) if parts == 2 and m != 117 else None
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    if parts == 1:
                        linear.run(x[rank], out)
                        bound.run(None, stream, out)
                        proj.run(x[rank], gathered)
                        sp.run(None, residual, gathered)
                    else:
                        if tp_experts:
                            inputs = rows[rank], permuted, ids, weights, shared
                            bound.publish(*inputs)
                        else:
                            mailbox.publish(fb.publisher, shared)
                            bound.publish(*mine)
                            inputs = *mine, shared
                        bound.run(None, stream, out)
                        sp.publish(*inputs, sharded=(residual, gathered, snapshot))
                for _ in range(primitives.LAMPORT_GENERATIONS + 1):
                    if parts == 1:
                        x[rank].neg_()
                    else:
                        inputs[0].neg_()
                        shared.neg_()
                    stream.copy_(stream0.neg_())
                    residual.copy_(stream)
                    graph.replay()
                    assert torch.equal(residual[rank::tp], stream[rank::tp])
                    assert torch.equal(gathered, out)
                    if snapshot is not None:
                        assert torch.equal(snapshot, stream.bfloat16())

            if tp_experts and m == replay_rows:
                inputs = rows[rank], permuted, ids, weights, shared
                _check_early_send(fb, bound, inputs, stream0)
                _check_rotated_owners(bound, inputs, stream0)


@pytest.mark.parametrize("tp", (4, 8))
def test_boundary(tp):
    """The fused attention (one part) and MoE (two parts: each rank's routes
    finalized and published first, vs fused_post_expert_finalize; or, with
    TP-sharded experts, every route and shared partial sent to its token's
    owner rank, which finalizes the row, vs an FP32 reference) boundaries."""
    _run(_boundary, tp)


def _markov_select(rank, dev):
    from vllm.models.ergo.nvidia.specialized_decode.drafter.comm import (
        PAIR_SENT,
        ROWS_CAP,
        LamportRows,
        compile_markov_select,
    )

    tp, k, cap = dist.get_world_size(), 8, 16
    for nb in (100, 320, 512):
        select = compile_markov_select(tp, nb, cap, k, dev)
        boxes = [
            LamportRows(dist.group.WORLD, dev, (ROWS_CAP, 4 * tp), PAIR_SENT)
            for _ in range(2)
        ]
        for rows in (1, 9, 16, 3):
            g = torch.Generator(device=dev).manual_seed(rows * nb)
            # Coarse values: ties across programs and ranks.
            maxima = torch.randint(0, 20, (tp, cap, nb), generator=g, device=dev) / 2
            tokens = torch.randint(0, 1 << 20, (tp, cap, nb), generator=g, device=dev)
            prev = torch.zeros(rows, dtype=torch.int64, device=dev)
            draft = torch.zeros(rows, k, dtype=torch.int64, device=dev)
            for step in range(k):
                box, mc = boxes[step % 2].view()
                select(maxima[rank], tokens[rank], box, mc, rank, prev, draft, step)
            flat = maxima[:, :rows].permute(1, 0, 2).reshape(rows, -1)
            ref = tokens[:, :rows].permute(1, 0, 2).reshape(rows, -1)
            ref = ref.gather(1, flat.argmax(-1, keepdim=True))[:, 0]
            assert torch.equal(prev, ref)
            assert torch.equal(draft, ref[:, None].expand(-1, k))


@pytest.mark.parametrize("tp", (4, 8))
def test_markov_select(tp):
    """One sharded Markov step's token: the first largest maximum over
    (rank, program), as the replicated select picks it."""
    _run(_markov_select, tp)


def _draft_sampler(rank, dev):
    from types import SimpleNamespace

    from vllm.models.ergo.nvidia.specialized_decode.drafter.markov import (
        MarkovSampler,
    )
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    k, vs = MarkovSampler.STEPS, MarkovSampler.VOCAB_SHARD
    stride = k + 1
    g = torch.Generator(device=dev).manual_seed(0)

    def ints(low, high, *shape):  # sums of small integers are exact
        return torch.randint(low, high, shape, generator=g, device=dev)

    w1, w2 = (ints(-2, 3, 8 * vs, MarkovSampler.MARKOV_RANK).bfloat16() for _ in "12")
    cache = SimpleNamespace(values=torch.zeros(6, k, 8 * vs, device=dev))
    comm = SimpleNamespace(rank=rank, tp=8, group=dist.group.WORLD)
    sharded = SimpleNamespace(comm=comm, device=dev, vs=vs)
    sampler = MarkovSampler(sharded, cache, k)
    # Reuse slots after shorter batches, including both kernel variants.
    steps = torch.arange(k, device=dev)
    for reqs in (2, 8, 1, 19, 5, 19, 3, 48):
        base = ints(0, 100, reqs, k, 8 * vs).float()
        spec = SimpleNamespace(
            input_buffers=SimpleNamespace(
                input_ids=ints(0, 8 * vs, reqs * stride).int()
            ),
            sample_idx_mapping=torch.arange(reqs, device=dev).repeat_interleave(k),
            sample_pos=torch.arange(1, reqs * k + 1, device=dev),
            temperature=torch.zeros(reqs, device=dev),
            seeds=ints(1, 2**31, reqs),
            draft_tokens=torch.zeros(reqs, k, dtype=torch.int64, device=dev),
            num_query_per_req=stride,
        )
        # Exact binary scaling keeps logits comparable and makes noise count.
        if reqs in (3, 48):
            spec.temperature.fill_(0.5)
            base.div_(32)
            embed = w1 / 32
        else:
            embed = w1
        shard = base[..., rank * vs :][..., :vs].contiguous()
        sampler.run(spec, shard, embed, w2)
        prev = spec.input_buffers.input_ids[::stride]
        logits = torch.empty_like(base)
        for step in range(k):
            scores = base[:, step] + embed[prev].float() @ w2.float().T
            prev = gumbel_sample(
                scores,
                spec.sample_idx_mapping[step::k],
                spec.temperature,
                spec.seeds,
                spec.sample_pos[step::k] - 1,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=logits,
                logits_cache_col=steps[step],
            )
            assert torch.equal(spec.draft_tokens[:, step], prev)
        torch.accelerator.synchronize(dev)
        dist.barrier()  # the peers have stored their logits
        own = logits[rank::8]
        assert torch.equal(cache.values[: len(own)], own)
        dist.barrier()  # the next call overwrites them


def test_draft_sampler():
    """The fused sampler's greedy and sampled tokens, and the logits on the rank that
    verifies each request, over calls with different request counts."""
    _run(_draft_sampler, 8)


def _drafter_comm(rank, dev):
    from types import SimpleNamespace

    from vllm.models.ergo.nvidia.specialized_decode.drafter import comm as dc

    tp, eps = dist.get_world_size(), 1e-6
    comm = dc.DrafterComm(
        dist.group.WORLD, dev, tp, rank, H, vocab_shard=H, logits_dtype=torch.float32
    )
    comm.warmup((1, 9, 27), {(H, 1024)})
    g = torch.Generator(device=dev).manual_seed(0)

    for rows in (9, 81, dc.CONTEXT_ROWS_CAP):
        full = torch.randn(rows, H, device=dev, generator=g).bfloat16()
        shard = full.chunk(tp, 1)[rank].contiguous()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            in_graph = comm.gather_context(shard)
        for _ in range(3):  # the end of a prompt: an eager gather, then the graph's
            full.neg_()
            shard.neg_()
            eager = comm.gather_context(shard)
            graph.replay()
            assert torch.equal(eager, full)
            assert torch.equal(in_graph, full)

    # First use is a capture, even when the largest graph bypasses the gather.
    logits = torch.randn(8, tp * H, device=dev, generator=g)
    local = logits.chunk(tp, 1)[rank].contiguous()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gathered = comm.gather_logits(local)
    graph.replay()
    assert torch.equal(gathered, logits)

    weight = (torch.rand(H, device=dev, generator=g) + 0.5).bfloat16()
    norm = SimpleNamespace(weight=weight, variance_epsilon=eps)
    for rows in (1, 8, 16, 64):
        partials = torch.randint(-3, 4, (tp, rows, H), device=dev, generator=g)
        partials = partials.bfloat16()  # small integers sum exactly
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, residual = comm.embedding_ar_norm(partials[rank], norm)
        graph.replay()
        ref = partials.float().sum(0)
        assert torch.equal(residual, ref.bfloat16())
        ref = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + eps) * weight
        torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-6)

    # The projection's own all-reduce, through more replays than mailbox stages.
    proj = torch.randint(-1, 2, (H, 1024), device=dev, generator=g).bfloat16()
    for rows in (1, 9, 27):
        x = torch.randint(-1, 2, (tp, rows, 1024), device=dev, generator=g).bfloat16()
        old = torch.randint(-3, 4, (rows, H), device=dev, generator=g).bfloat16()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, residual = comm.project_ar_norm(x[rank], proj, old, norm)
        for _ in range(5):
            x.copy_(x.roll(1, 1))
            old.neg_()
            graph.replay()
            partials = (x.float() @ proj.float().t()).bfloat16().float()
            ref = partials.sum(0).bfloat16().float() + old.float()
            assert torch.equal(residual, ref.bfloat16())
            ref = residual.float()
            ref = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + eps) * weight
            torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-6)


def test_drafter_comm():
    """The drafter's context gathers and its all-reduce + RMSNorm."""
    _run(_drafter_comm, 8)
